"""
run_real_data.py —— 真实历史数据(HistData M1)信号漏斗诊断 + 第一批真实成交
============================================================================
用 **默认参数 StrategyConfig()**（不动任何策略阈值）在 EURUSD / XAUUSD 真实数据上跑通：
  - 逐层信号漏斗计数（含坍缩诊断输入）；
  - 真实 trade log（落盘 CSV）；
  - 退出原因分布 + 进场来源(MSS/CB/DB)分布；
  - 抽样若干笔逐笔明细（供人工核对 discount 进场 / SL 结构位 / 顺 HTF）。

仅诊断管道是否健康，不下任何 edge / 期望值结论。
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

import pandas as pd

from .backtester import Backtester, BacktestResult
from .config import StrategyConfig
from .data_loader import load_for_backtest
from .instrument import get_default_instrument

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Extracted HistData folders dir; override via SMC_DATA_DIR env var (defaults to <repo>/data).
DATA_DIR = os.environ.get("SMC_DATA_DIR", os.path.join(_REPO, "data"))
CACHE_DIR = os.path.join(_REPO, "data_cache")
OUT_DIR = os.path.join(_REPO, "real_data_output")


def _entry_kind(reason: str) -> str:
    for k in ("MSS", "DB", "CB"):
        if f"_{k}+" in reason:
            return k
    return "?"


def _funnel_rows(m: Dict) -> List:
    sig = m["n_signals"]
    passed = sig - m["n_filtered"]
    return [
        ("HTF 趋势通过 bar 数", m["n_htf_bias_bars"]),
        ("H1 BOS 数", m["n_bos"]),
        ("POI 形成数", m["n_pois"]),
        ("POI 被刺入数 (pierced)", m["n_pierced"]),
        ("M5 触发候选数 (candidates)", m["n_candidates"]),
        ("候选触发并尝试进场 (signals)", sig),
        ("通过过滤器数 (signals - filtered)", passed),
        ("实际成交数 (trades)", m["n_trades"]),
        ("[附] M5_FVGs 总数", m["n_m5_fvgs"]),
        ("[附] 过滤拒绝 / 风控拒绝", f"{m['n_filtered']} / {m['n_risk_reject']}"),
    ]


def run_one(symbol: str, cfg: StrategyConfig) -> BacktestResult:
    m5, summary = load_for_backtest(DATA_DIR, symbol, cache_dir=CACHE_DIR, verbose=True)
    res = Backtester(cfg).run(m5, get_default_instrument(symbol))
    res.meta["data_summary"] = summary
    return res


def report_one(symbol: str, res: BacktestResult, n_samples: int = 5) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    tl = res.trade_log
    tl.to_csv(os.path.join(OUT_DIR, f"trade_log_{symbol}.csv"), index=False)
    m = res.meta
    s = m["data_summary"]
    L = [f"{'='*72}", f"{symbol} —— 真实数据信号漏斗 + 成交诊断（默认参数）", f"{'='*72}"]
    rng = s["range"]
    L.append(f"数据范围 {rng[0]} → {rng[1]}  |  bars M1={s['n_M1']} M5={s['n_M5']} "
             f"H1={s['n_H1']} D1={s['n_D1']}  |  gaps={s['gaps']}")
    L.append("-" * 72)
    L.append("信号漏斗逐层计数：")
    for name, val in _funnel_rows(m):
        L.append(f"    {name:32s}: {val}")
    L.append("-" * 72)
    if tl.empty:
        L.append("无成交。")
        return "\n".join(L)

    n = len(tl)
    exit_dist = tl["exit_reason"].value_counts().to_dict()
    src_dist: Dict[str, int] = {"MSS": 0, "CB": 0, "DB": 0}
    for r in tl["entry_reason"]:
        src_dist[_entry_kind(r)] = src_dist.get(_entry_kind(r), 0) + 1
    span = (tl["entry_ts"].min(), tl["exit_ts"].max())
    L.append(f"成交笔数 N={n}   时间跨度 {span[0]} → {span[1]}")
    if n < 30:
        L.append(f"⚠ N={n} < 30：样本不足，无法支撑任何统计结论（仅看管道健康度）。")
    L.append(f"退出原因分布：{exit_dist}")
    L.append(f"进场来源分布(MSS/CB/DB)：{src_dist}")
    L.append("-" * 72)

    # 抽样：均匀取 n_samples 笔逐笔明细
    idxs = sorted(set(int(round(k)) for k in
                      [j * (n - 1) / max(1, n_samples - 1) for j in range(min(n_samples, n))]))
    L.append(f"抽样 {len(idxs)} 笔逐笔明细（供人工核对 discount 进场 / SL 结构位 / 顺 HTF 方向）：")
    for k in idxs:
        t = tl.iloc[k]
        zlo, zhi = t["poi_zone_low"], t["poi_zone_high"]
        d = t["direction"]
        if d == "long":
            in_disc = "entry≈刺入折价区上沿" if zlo <= t["entry_price"] else "entry 在区上方(M5触发处)"
            sl_ok = "SL 在 POI 下沿之下(结构低点)" if t["initial_sl_price"] <= zhi else "SL 偏高?"
        else:
            in_disc = "entry≈刺入溢价区下沿" if t["entry_price"] <= zhi else "entry 在区下方(M5触发处)"
            sl_ok = "SL 在 POI 上沿之上(结构高点)" if t["initial_sl_price"] >= zlo else "SL 偏低?"
        L.append(
            f"  #{k:<3d} {t['entry_ts']}  {d:5s} [{_entry_kind(t['entry_reason'])}]  "
            f"entry={t['entry_price']:.5g}  POI区=[{zlo:.5g},{zhi:.5g}]  SL={t['initial_sl_price']:.5g}\n"
            f"        → exit {t['exit_ts']} @ {t['exit_price']:.5g} ({t['exit_reason']})  "
            f"R={t['realized_r']:+.2f}   [{in_disc}; {sl_ok}; 方向=HTF偏置({d})]")
    return "\n".join(L)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = StrategyConfig.default()        # ★ 默认参数，不动
    cfg.save(os.path.join(OUT_DIR, "config_snapshot.json"))
    full = []
    for symbol in ("EURUSD", "XAUUSD"):
        res = run_one(symbol, cfg)
        txt = report_one(symbol, res)
        full.append(txt)
        print("\n" + txt)
    with open(os.path.join(OUT_DIR, "funnel_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(full) + "\n")
    print(f"\n[artifacts] {OUT_DIR}")


if __name__ == "__main__":
    main()
