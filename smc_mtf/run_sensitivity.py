"""
run_sensitivity.py —— 参数敏感性扫描（看形状，不挑峰值）· 可断点续跑
====================================================================
池化 EUR+XAU × 双 regime。单变量宽范围 + 1 个 2D 热图。每点 E[R]+bootstrapCI+N+PF。
**可续跑**：读已有 CSV、跳过已完成点；增量保存。被 10 分钟超时杀掉后重启即继续。
图与判读见 run_sensitivity_report.py（CSV 完成后单独跑）。
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import pandas as pd

from .config import StrategyConfig
from .param_study import run_pooled

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robustness_output")
SINGLE_CSV = os.path.join(OUT, "sensitivity_single.csv")
HEAT_CSV = os.path.join(OUT, "sensitivity_heatmap.csv")

SINGLE: Dict[str, List] = {
    "structure.disp_atr_mult": [1.0, 1.5, 2.0],
    "structure.fvg_min_atr_mult": [0.05, 0.10, 0.20],
    "poi.min_confluence_score": [1, 2, 3],
    "poi.min_retracement": [0.5, 0.618, 0.786],
    "signal.atr_buffer": [0.25, 0.5, 0.75],
    "signal.monitor_window_ltf_bars": [48, 96, 144],
    "structure.cbdb_dominant_min": [2, 3, 5],
}
HEAT_A = ("poi.min_confluence_score", [1, 2, 3])
HEAT_B = ("poi.min_retracement", [0.5, 0.618, 0.786])


def _done_single() -> set:
    if not os.path.exists(SINGLE_CSV):
        return set()
    df = pd.read_csv(SINGLE_CSV)
    return {(r["param"], str(r["value"])) for _, r in df.iterrows()}


def _done_heat() -> set:
    if not os.path.exists(HEAT_CSV):
        return set()
    df = pd.read_csv(HEAT_CSV)
    return {(str(r["min_confluence"]), str(r["min_retracement"])) for _, r in df.iterrows()}


def _append(path: str, row: Dict) -> None:
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def main() -> None:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(OUT, exist_ok=True)
    done_s, done_h = _done_single(), _done_heat()
    total_s = sum(len(v) for v in SINGLE.values())
    total_h = len(HEAT_A[1]) * len(HEAT_B[1])
    print(f"resume: single {len(done_s)}/{total_s}, heatmap {len(done_h)}/{total_h}", flush=True)

    for path, values in SINGLE.items():
        for v in values:
            if (path, str(v)) in done_s:
                continue
            d = run_pooled(StrategyConfig.default().override(**{path: v}))
            lo, hi = d["ci"]
            _append(SINGLE_CSV, dict(param=path, value=v, N=d["n"], exp_r=round(d["exp_r"], 4),
                                     ci_lo=round(lo, 4), ci_hi=round(hi, 4), pf=round(d["pf"], 3),
                                     win=round(d["win"], 3), net_r=round(d["net_r"], 2),
                                     ci_cross0=bool(lo < 0 < hi), positive=bool(d["exp_r"] > 0)))
            print(f"{path}={v}: N={d['n']} E[R]={d['exp_r']:+.3f} CI=[{lo:+.3f},{hi:+.3f}] PF={d['pf']:.2f}", flush=True)

    pa, va = HEAT_A
    pb, vb = HEAT_B
    for a in va:
        for b in vb:
            if (str(a), str(b)) in done_h:
                continue
            d = run_pooled(StrategyConfig.default().override(**{pa: a, pb: b}))
            _append(HEAT_CSV, dict(min_confluence=a, min_retracement=b, N=d["n"],
                                   exp_r=round(d["exp_r"], 4), pf=round(d["pf"], 3)))
            print(f"[2D] confl={a} retr={b}: N={d['n']} E[R]={d['exp_r']:+.3f}", flush=True)

    print("SCAN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
