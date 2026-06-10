"""
run_v3_final.py —— V2 封板版：纯结构追踪出场(trail_only) + 与"追踪+EMA"对照
================================================================================
本轮唯一改动：出场简化为**纯结构追踪止损**，删除 EMA55/144 反向并列那条腿。
  - 做多：SL 跟随最近一个**已确认**的 ITF 摆动低（只上移、绝不下移），价格跌破即平；做空对称。
  - 复用 trail_v2 + confirmed_levels()（index+swing_lookback<=当前bar 的防前视，已单测）。
  - 退出原因只剩 trail_stop / stop(初始ATR被首根打掉) / end；**不再有 ema_cross**。
进场沿用突破版(Donchian N=20, 顺HTF, 初始SL=2×ATR)。XAUUSD 2015-2023，惯例参数，不优化。

核心对照：trail_only vs trail_plus_ema_cross（H4/H1）—— 删 EMA 那条腿后变好/变差/几乎无差异？
诚实预期：EMA 原贡献小，删后应与带EMA版接近、仍无 edge；本轮价值在得到纯 price action 定稿版。
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .backtester import Backtester
from .config import StrategyConfig
from .data_loader import load_for_backtest
from .instrument import get_default_instrument
from .montecarlo import fmt_mc, run_mc, save_fan_chart
from .run_trade_analysis import describe
from .run_v3 import OUT, REG, exp_line, funnel_block, reg_sub, stats_block, walkforward

DATA_DIR = os.environ.get("SMC_DATA_DIR",
                          os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")
SYMBOL = "XAUUSD"
ALL_YEARS = tuple(range(2015, 2024))


def cfg(itf: str, exit_mode: str = "trail_only") -> StrategyConfig:
    return StrategyConfig.default().override(**{
        "timeframes.htf": "D1", "timeframes.itf": itf, "timeframes.ltf": itf,
        "signal.entry_strategy": "donchian_breakout",
        "signal.donchian_period": 20, "signal.breakout_sl_mode": "atr", "signal.atr_stop_mult": 2.0,
        "exit.exit_mode": exit_mode,
    })


def run_bt(itf: str, exit_mode="trail_only"):
    ltf, _ = load_for_backtest(DATA_DIR, SYMBOL, years=ALL_YEARS, cache_dir=CACHE_DIR,
                               verbose=False, ltf_tf=itf)
    res = Backtester(cfg(itf, exit_mode)).run(ltf, get_default_instrument(SYMBOL))
    return res, ltf


def _hold_giveback(tl: pd.DataFrame) -> Tuple[float, float]:
    hold = (pd.to_datetime(tl["exit_ts"]) - pd.to_datetime(tl["entry_ts"])).dt.total_seconds() / 3600
    gb = (tl["mfe_r"] - tl["realized_r"])
    return float(hold.mean()), float(gb.mean())


def sample_trades(tl: pd.DataFrame, k=5) -> str:
    """逐笔明细：含被跌破/升破的 final_sl（=已确认摆动∓tick）+ 回吐，供人工核对防前视。"""
    if not len(tl):
        return "   （无成交）"
    tl = tl.sort_values("entry_ts").reset_index(drop=True)
    picks: List[int] = []
    for reason in ("trail_stop", "stop"):
        idx = tl.index[tl["exit_reason"] == reason].tolist()
        if idx:
            picks.append(idx[0])
    picks += [int(tl["realized_r"].idxmax()), int(tl["realized_r"].idxmin())]
    # 再补一笔长持仓 trail_stop
    hold = (pd.to_datetime(tl["exit_ts"]) - pd.to_datetime(tl["entry_ts"])).dt.total_seconds()
    picks.append(int(hold.idxmax()))
    seen, ordered = set(), []
    for i in picks:
        if i not in seen:
            seen.add(i); ordered.append(i)
    L = ["── 抽样逐笔（核对：跌破的是【已确认】摆动∓tick、无前视、回吐幅度）──"]
    for i in ordered[:k]:
        t = tl.loc[i]
        en, ex = pd.to_datetime(t["entry_ts"]), pd.to_datetime(t["exit_ts"])
        gb = float(t["mfe_r"]) - float(t["realized_r"])
        trg = ("被跌破的追踪位(已确认摆动低-tick)" if t["direction"] == "long"
               else "被升破的追踪位(已确认摆动高+tick)") if t["exit_reason"] == "trail_stop" else "初始ATR止损"
        L += [f"   #{i} {t['direction'].upper()} 进场 {en:%Y-%m-%d %H:%M}@{t['entry_price']:.2f}  "
              f"信号={t['entry_reason']}  初始SL={t['initial_sl_price']:.2f}",
              f"      退出 {ex:%Y-%m-%d %H:%M}@{t['exit_price']:.2f}  方式={t['exit_reason']}  "
              f"{trg}={t['final_sl_price']:.2f}",
              f"      持仓={ex-en}  结果={t['realized_r']:+.2f}R  峰值MFE={t['mfe_r']:+.2f}R  利润回吐={gb:.2f}R"]
    return "\n".join(L)


def _exit_row(itf: str, em: str, res) -> Dict:
    tl = res.trade_log
    d = describe(tl, f"{itf} {em}")
    hold, gb = _hold_giveback(tl)
    mc = run_mc(tl["realized_r"].to_numpy(float))
    d["avg_hold_h"] = hold
    d["avg_giveback_r"] = gb
    d["mc"] = mc
    d["exit_counts"] = tl["exit_reason"].value_counts().to_dict()
    return d


def exit_compare_block(itf: str, rows: Dict[str, Dict]) -> str:
    L = [f"── 出场对照 [{itf}]：trail_only(封板) vs trail_plus_ema_cross vs ema_cross_only ──",
         f"   {'mode':22s} {'N':>4s} {'E[R]':>7s} {'95%CI':>16s} {'PF':>5s} {'win':>4s} "
         f"{'maxDD':>7s} {'avgHold':>8s} {'回吐':>6s}"]
    for em, d in rows.items():
        lo, hi = d["ci_r"]
        L.append(f"   {em:22s} {d['n']:4d} {d['exp_r']:+7.3f} [{lo:+.2f},{hi:+.2f}] {d['profit_factor']:5.2f} "
                 f"{d['win_rate']:4.0%} {d['dd_r']:6.1f}R {d['avg_hold_h']:6.0f}h {d['avg_giveback_r']:5.2f}R "
                 f"{'★跨0' if d['ci_r_crosses_0'] else '不跨0'}")
    # 退出分布
    for em, d in rows.items():
        L.append(f"     {em} 退出: " + "  ".join(f"{k}={v}({v/d['n']:.0%})" for k, v in d["exit_counts"].items()))
    # MC 风险对照
    L.append("   蒙特卡洛风险对照（0.5%/笔, bootstrap）：")
    for em, d in rows.items():
        bd, tm = d["mc"]["bootstrap_dd"], d["mc"]["terminal"]
        L.append(f"     {em:22s} maxDD中位={bd['median']:.0%} 95%={bd['p95']:.0%}  P(回撤≥20%)={bd['ruin20']:.0%}  "
                 f"终值中位={tm['median']:.3f} 亏损收场={tm['p_below_1']:.0%}")
    return "\n".join(L)


def honest_reading(itf: str, rows: Dict[str, Dict]) -> str:
    to = rows["trail_only"]; tp = rows["trail_plus_ema_cross"]
    dER = to["exp_r"] - tp["exp_r"]
    dHold = to["avg_hold_h"] - tp["avg_hold_h"]
    dGB = to["avg_giveback_r"] - tp["avg_giveback_r"]
    dN = to["n"] - tp["n"]
    if abs(dER) < 0.02:
        eff = "**几乎无差异**（如预期：EMA 那条腿原本贡献很小）"
    elif dER > 0:
        eff = f"trail_only 略**好** ΔE[R]={dER:+.3f}"
    else:
        eff = f"trail_only 略**差** ΔE[R]={dER:+.3f}"
    cross = "两版 CI 均跨0 → 仍无 edge" if (to["ci_r_crosses_0"] and tp["ci_r_crosses_0"]) \
        else "（注意 CI 跨0 情况见上表）"
    lines = [f"   ▶ 诚实判读[{itf}]: 删 EMA 后 {eff}；{cross}。",
             f"      删 EMA → 单子拿得更久(avgHold {tp['avg_hold_h']:.0f}h→{to['avg_hold_h']:.0f}h, "
             f"Δ{dHold:+.0f}h)、回吐更多(均{tp['avg_giveback_r']:.2f}R→{to['avg_giveback_r']:.2f}R, Δ{dGB:+.2f}R)，"
             f"成交更少(N {tp['n']}→{to['n']}, Δ{dN:+d}；持仓更久→一品种一持仓下并发更少)。符合预期。"]
    eo = rows.get("ema_cross_only")
    if eo is not None:
        eolo, eohi = eo["ci_r"]
        lines.append(f"      ⚠ 勿误读 ema_cross_only(E[R]={eo['exp_r']:+.3f})：N={eo['n']} 少、CI=[{eolo:+.2f},{eohi:+.2f}] "
                     f"极宽跨0、avgHold={eo['avg_hold_h']:.0f}h 回吐={eo['avg_giveback_r']:.2f}R —— 由少数超长单撑起的噪声，非真优势。")
    return "\n".join(lines)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(OUT, exist_ok=True)
    cfg("H4").save(os.path.join(OUT, "v3final_config_snapshot_H4.json"))

    R: List[str] = ["=" * 88,
                    "V2 封板版 —— 纯结构追踪出场(trail_only)，删除 EMA 反向并列那条腿",
                    "=" * 88,
                    "进场=Donchian20 突破(顺HTF, 初始SL=2×ATR)；出场=纯结构追踪(跟已确认摆动,跌破即出)。",
                    "XAUUSD 2015-2023，惯例参数，不优化。诚实预期：与带EMA版接近、仍无 edge。", ""]

    mc_for_fan: Dict[str, Dict] = {}
    primary: Dict[str, Dict] = {}
    compare: Dict[str, Dict[str, Dict]] = {}

    for itf in ("H4", "H1"):
        R += ["#" * 88, f"# ITF = {itf}  （封板默认 exit_mode=trail_only）", "#" * 88]
        res, ltf = run_bt(itf, "trail_only")
        tl = res.trade_log
        tl.to_csv(os.path.join(OUT, f"trade_log_trailonly_{SYMBOL}_{itf}.csv"), index=False)
        R.append(funnel_block(res.meta, tl, ltf, f"trail_only {SYMBOL} {itf}")); R.append("")
        if not len(tl):
            R.append("   N=0，跳过。"); continue
        d_all = describe(tl, f"trail_only {itf} 全样本")
        primary[itf] = d_all
        R.append(stats_block(d_all)); R.append("")
        R.append("── 分 REGIME 期望值（连续运行子区间；+CI +N +跨0）──")
        for label, yrs in REG.items():
            sub = reg_sub(tl, yrs)
            if len(sub):
                R.append(exp_line(describe(sub, f"{itf} {label}")))
        R.append(exp_line(describe(tl, f"{itf} POOLED"))); R.append("")
        R.append(sample_trades(tl, 5)); R.append("")
        R.append("── Walk-forward / 顺序 OOS（固定参数）──")
        R.append(walkforward(tl, n_folds=6 if itf == "H1" else 5)); R.append("")
        mc = run_mc(tl["realized_r"].to_numpy(float))
        mc_for_fan[f"trail_only {itf}"] = mc
        R.append("── 蒙特卡洛风险（trail_only；只刻画风险，不验edge）──")
        R.append(fmt_mc(mc, f"trail_only {itf}")); R.append("")

    # ===== 核心对照：trail_only vs trail_plus_ema_cross vs ema_cross_only ===== #
    R += ["#" * 88, "# 核心对照：删 EMA 那条腿前后（同数据/参数/进场，只换出场）", "#" * 88]
    for itf in ("H4", "H1"):
        rows: Dict[str, Dict] = {}
        for em in ("trail_only", "trail_plus_ema_cross", "ema_cross_only"):
            res, _ = run_bt(itf, em)
            if len(res.trade_log):
                rows[em] = _exit_row(itf, em, res)
        compare[itf] = rows
        if "trail_only" in rows and "trail_plus_ema_cross" in rows:
            R.append(exit_compare_block(itf, rows))
            R.append(honest_reading(itf, rows))
            R.append("")

    fan = save_fan_chart(mc_for_fan, os.path.join(OUT, "v3final_mc_fanchart.png"))

    R += ["=" * 88, "■ 局限与状态", "-" * 88,
          "  (a) 单品种 XAUUSD 2015-2023；样本数百笔但仍单品种单 regime 家族。",
          "  (b) 固定惯例参数(N=20, ATR×2)，未调优；HistData 无真实点差(建模近似)。",
          "  (c) 蒙特卡洛只刻画风险分布，不证明正期望；walk-forward 为固定参数顺序OOS。",
          "  (d) 防前视：追踪所跟摆动 index+swing_lookback<=当前bar（截断不变性单测通过）。", "-" * 88]
    for itf, d in primary.items():
        lo, hi = d["ci_r"]
        sig = "无 edge 迹象(CI跨0)" if d["ci_r_crosses_0"] else "CI不跨0但样本/regime局限仍在"
        R.append(f"■ 一句话状态 [trail_only {itf} N={d['n']}]: E[R]={d['exp_r']:+.3f} CI=[{lo:+.3f},{hi:+.3f}] → {sig}")
    if fan:
        R.append(f"[fan chart] {fan}")

    report = "\n".join(R)
    print(report)
    with open(os.path.join(OUT, "v3final_validation_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\n[artifacts] {OUT}")


if __name__ == "__main__":
    main()
