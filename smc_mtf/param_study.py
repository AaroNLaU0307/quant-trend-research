"""
param_study.py —— 参数研究共享层（敏感性扫描 + walk-forward 复用）
====================================================================
- 数据只加载一次（M5 缓存于模块字典），供大量 backtest 复用。
- run_pooled(cfg, combos)：在若干 (品种×时段) 上跑、池化 trade R，返回 E[R]+bootstrapCI+N+PF。
- slice_window(m5, start, end)：取时间窗（walk-forward 用），无前视由引擎自身保证。
判定纪律：看 **稳健高原 + OOS**，不看 in-sample 单点峰值。
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .backtester import Backtester
from .config import StrategyConfig
from .data_loader import load_for_backtest
from .instrument import get_default_instrument

# Directory holding the extracted HistData folders (HISTDATA_COM_XLSX_<SYM>_M1<YEAR>/...).
# Override with the SMC_DATA_DIR environment variable; defaults to <repo>/data.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("SMC_DATA_DIR", os.path.join(_REPO, "data"))
CACHE_DIR = os.path.join(_REPO, "data_cache")

# (key, symbol, years)
EUR_XAU_BOTH_REGIMES: List[Tuple[str, str, Tuple[int, ...]]] = [
    ("EURUSD_15_19", "EURUSD", (2015, 2016, 2017, 2018, 2019)),
    ("EURUSD_20_23", "EURUSD", (2020, 2021, 2022, 2023)),
    ("XAUUSD_15_19", "XAUUSD", (2015, 2016, 2017, 2018, 2019)),
    ("XAUUSD_20_23", "XAUUSD", (2020, 2021, 2022, 2023)),
]
FULL_SPAN = {  # walk-forward 用：连续多年单序列
    "EURUSD": (2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023),
    "XAUUSD": (2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023),
}

_M5_CACHE: Dict[str, pd.DataFrame] = {}


def load_m5(symbol: str, years: Tuple[int, ...], key: str) -> pd.DataFrame:
    if key not in _M5_CACHE:
        m5, _ = load_for_backtest(DATA_DIR, symbol, years=years, cache_dir=CACHE_DIR, verbose=False)
        _M5_CACHE[key] = m5
    return _M5_CACHE[key]


def bootstrap_ci(x: np.ndarray, n_boot: int = 5000, seed: int = 7) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _stats(r: np.ndarray, pnl: np.ndarray) -> Dict:
    n = len(r)
    if n == 0:
        return dict(n=0, exp_r=float("nan"), ci=(float("nan"), float("nan")), pf=float("nan"),
                    win=float("nan"), net_r=0.0)
    gw, gl = pnl[pnl > 0].sum(), pnl[pnl < 0].sum()
    return dict(
        n=n, exp_r=float(r.mean()), ci=bootstrap_ci(r),
        pf=float(gw / abs(gl)) if gl != 0 else float("inf"),
        win=float((r > 0).mean()), net_r=float(r.sum()),
    )


def run_pooled(cfg: StrategyConfig, combos=EUR_XAU_BOTH_REGIMES) -> Dict:
    """在 combos 上各跑一次、池化 trade R/PNL，返回汇总统计。"""
    rs, ps = [], []
    per = {}
    for key, symbol, years in combos:
        m5 = load_m5(symbol, years, key)
        res = Backtester(cfg).run(m5, get_default_instrument(symbol))
        tl = res.trade_log
        rr = tl["realized_r"].to_numpy(dtype=float) if len(tl) else np.array([])
        pp = tl["realized_pnl"].to_numpy(dtype=float) if len(tl) else np.array([])
        rs.append(rr); ps.append(pp)
        per[key] = len(tl)
    r = np.concatenate(rs) if rs else np.array([])
    pnl = np.concatenate(ps) if ps else np.array([])
    out = _stats(r, pnl)
    out["per_combo_n"] = per
    out["R"] = r
    return out


def run_single(cfg: StrategyConfig, symbol: str, m5: pd.DataFrame) -> pd.DataFrame:
    """单序列回测 → 返回 trade_log（walk-forward 用，已切好窗口的 m5）。"""
    return Backtester(cfg).run(m5, get_default_instrument(symbol)).trade_log


def slice_window(m5: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return m5.loc[(m5.index >= start) & (m5.index < end)]
