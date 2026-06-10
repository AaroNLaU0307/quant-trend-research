"""
run_stratified.py —— 分层回测（默认参数，不优化）：扩时间 + 加品种
====================================================================
6 个 (品种 × 时段) 组合，各自独立、默认参数 StrategyConfig() 跑，产出带标签的 trade log：
  EURUSD 2015-2019 / 2020-2023；XAUUSD 2015-2019 / 2020-2023；GBPUSD 2020-2023；GBPJPY 2020-2023。
逐组报告：信号漏斗逐层计数 + N + 回测时间覆盖 + 退出/来源分布 + 漏斗坍缩(>10×)自检。
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import pandas as pd

from .backtester import Backtester
from .config import StrategyConfig
from .data_loader import load_for_backtest
from .instrument import get_default_instrument

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Extracted HistData folders dir; override via SMC_DATA_DIR env var (defaults to <repo>/data).
DATA_DIR = os.environ.get("SMC_DATA_DIR", os.path.join(_REPO, "data"))
CACHE_DIR = os.path.join(_REPO, "data_cache")
OUT = os.path.join(_REPO, "stratified_output")

COMBOS: List[Tuple[str, str, Tuple[int, ...]]] = [
    ("EURUSD", "2015-2019", (2015, 2016, 2017, 2018, 2019)),
    ("EURUSD", "2020-2023", (2020, 2021, 2022, 2023)),
    ("XAUUSD", "2015-2019", (2015, 2016, 2017, 2018, 2019)),
    ("XAUUSD", "2020-2023", (2020, 2021, 2022, 2023)),
    ("GBPUSD", "2020-2023", (2020, 2021, 2022, 2023)),
    ("GBPJPY", "2020-2023", (2020, 2021, 2022, 2023)),
]


def _kind(reason: str) -> str:
    for k in ("MSS", "DB", "CB"):
        if f"_{k}+" in str(reason):
            return k
    return "?"


def _collapse_flags(m: Dict) -> List[str]:
    layers = [("BOS", m["n_bos"]), ("POI", m["n_pois"]), ("pierced", m["n_pierced"]),
              ("candidates", m["n_candidates"]), ("trades", m["n_trades"])]
    out = []
    for (a, va), (b, vb) in zip(layers, layers[1:]):
        if vb > 0 and va / vb > 10:
            out.append(f"{a}→{b}={va/vb:.1f}×>10")
    return out


def run_one(symbol: str, label: str, years: Tuple[int, ...], cfg: StrategyConfig) -> Dict:
    m5, summary = load_for_backtest(DATA_DIR, symbol, years=years, cache_dir=CACHE_DIR, verbose=False)
    res = Backtester(cfg).run(m5, get_default_instrument(symbol))
    tl = res.trade_log
    os.makedirs(OUT, exist_ok=True)
    tl.to_csv(os.path.join(OUT, f"trade_log_{symbol}_{label}.csv"), index=False)
    m = res.meta
    return {"symbol": symbol, "label": label, "meta": m, "summary": summary, "tl": tl}


def fmt(r: Dict) -> str:
    m, s, tl = r["meta"], r["summary"], r["tl"]
    n = len(tl)
    sig = m["n_signals"]; passed = sig - m["n_filtered"]
    L = [f"── {r['symbol']} {r['label']}  (M5={s['n_M5']} H1={s['n_H1']} D1={s['n_D1']}) ──",
         f"   漏斗: HTFbias={m['n_htf_bias_bars']} → BOS={m['n_bos']} → POI={m['n_pois']} → "
         f"pierced={m['n_pierced']} → candidates={m['n_candidates']} → signals={sig} → "
         f"通过过滤={passed} → trades={n}   [M5_FVGs={m['n_m5_fvgs']}]"]
    flags = _collapse_flags(m)
    L.append(f"   坍缩自检: {'⚠ ' + ', '.join(flags) if flags else 'OK(无 >10× 病态坍缩)'}")
    if n:
        span = (tl["entry_ts"].min(), tl["exit_ts"].max())
        exitd = tl["exit_reason"].value_counts().to_dict()
        srcd = {k: int((tl["entry_reason"].map(_kind) == k).sum()) for k in ("MSS", "CB", "DB")}
        L.append(f"   N={n}  覆盖 {span[0]} → {span[1]}")
        L.append(f"   退出={exitd}  来源={srcd}")
    else:
        L.append("   N=0（无成交）")
    return "\n".join(L)


def main() -> None:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(OUT, exist_ok=True)
    cfg = StrategyConfig.default()
    cfg.save(os.path.join(OUT, "config_snapshot.json"))
    lines = ["=" * 78, "分层回测（默认参数 StrategyConfig，不优化）", "=" * 78]
    for symbol, label, years in COMBOS:
        r = run_one(symbol, label, years, cfg)
        block = fmt(r)
        lines.append(block)
        print(block)
    with open(os.path.join(OUT, "stratified_funnels.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\n[artifacts] {OUT}")


if __name__ == "__main__":
    main()
