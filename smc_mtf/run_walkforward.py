"""
run_walkforward.py —— 滚动 walk-forward（OOS 为最终裁决）· 可断点续跑
=========================================================================
每窗口：IS(18个月)内对小参数网格选 IS 期望R 最优(带最小成交护栏) → 紧邻 OOS(6个月)用该参数评估。
**可续跑**：逐窗口 append CSV（含 OOS 每笔 R 的 json），跳过已完成窗口。被超时杀掉后重启即继续。
无前视：OOS 在 [is_start, oos_end] 回测（IS 段 warmup），仅统计 entry 落在 OOS 窗内的交易。
汇总见 run_walkforward_report.py。
"""
from __future__ import annotations

import json
import os
from itertools import product
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import StrategyConfig
from .param_study import FULL_SPAN, load_m5, run_single

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "walkforward_output")
WIN_CSV = os.path.join(OUT, "walkforward_windows.csv")
IS_MONTHS, OOS_MONTHS, STEP_MONTHS = 18, 6, 6
MIN_IS_TRADES = 8
GRID_PATHS = ["poi.min_confluence_score", "poi.min_retracement"]
GRID_VALUES = [[1, 2, 3], [0.5, 0.618, 0.786]]


def grid_combos() -> List[Dict]:
    return [dict(zip(GRID_PATHS, vals)) for vals in product(*GRID_VALUES)]


def windows(start: pd.Timestamp, end: pd.Timestamp):
    out, is_start = [], start
    while True:
        is_end = is_start + pd.DateOffset(months=IS_MONTHS)
        oos_end = is_end + pd.DateOffset(months=OOS_MONTHS)
        if oos_end > end:
            break
        out.append((is_start, is_end, oos_end))
        is_start = is_start + pd.DateOffset(months=STEP_MONTHS)
    return out


def _mean_r(tl: pd.DataFrame, lo, hi) -> Tuple[float, int, np.ndarray]:
    if tl.empty:
        return float("nan"), 0, np.array([])
    ts = pd.to_datetime(tl["entry_ts"])
    r = tl[(ts >= lo) & (ts < hi)]["realized_r"].to_numpy(dtype=float)
    return (float(r.mean()) if len(r) else float("nan")), len(r), r


def _done() -> set:
    if not os.path.exists(WIN_CSV):
        return set()
    df = pd.read_csv(WIN_CSV)
    return {(r["symbol"], r["oos_start"]) for _, r in df.iterrows()}


def main() -> None:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(OUT, exist_ok=True)
    done = _done()
    print(f"resume: {len(done)} windows done", flush=True)

    for symbol in ("EURUSD", "XAUUSD"):
        m5 = load_m5(symbol, FULL_SPAN[symbol], f"{symbol}_FULL")
        start, end = m5.index[0].normalize(), m5.index[-1]
        for (is_start, is_end, oos_end) in windows(start, end):
            if (symbol, str(is_end.date())) in done:
                continue
            is_m5 = m5.loc[(m5.index >= is_start) & (m5.index < is_end)]
            best, best_r, best_n = None, -1e9, 0
            for combo in grid_combos():
                tl_is = run_single(StrategyConfig.default().override(**combo), symbol, is_m5)
                mr, nn, _ = _mean_r(tl_is, is_start, is_end)
                if nn >= MIN_IS_TRADES and mr > best_r:
                    best, best_r, best_n = combo, mr, nn
            if best is None:
                best, best_r, best_n = {}, float("nan"), 0
            cfg_best = StrategyConfig.default().override(**best) if best else StrategyConfig.default()
            full = m5.loc[(m5.index >= is_start) & (m5.index < oos_end)]
            tl_oos = run_single(cfg_best, symbol, full)
            oos_r, oos_n, oos_R = _mean_r(tl_oos, is_end, oos_end)
            row = dict(symbol=symbol, is_start=str(is_start.date()), oos_start=str(is_end.date()),
                       oos_end=str(oos_end.date()), best=json.dumps(best), is_r=round(best_r, 3),
                       is_n=best_n, oos_r=round(oos_r, 3) if not np.isnan(oos_r) else "",
                       oos_n=oos_n, oos_R_json=json.dumps([round(x, 4) for x in oos_R.tolist()]))
            pd.DataFrame([row]).to_csv(WIN_CSV, mode="a", header=not os.path.exists(WIN_CSV), index=False)
            print(f"{symbol} OOS {is_end.date()}..{oos_end.date()} best={best} IS_r={best_r:+.2f}(N{best_n})"
                  f" OOS_r={oos_r:+.2f}(N{oos_n})", flush=True)

    print("WF_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
