"""
run_v3.py —— V2(突破版) 验证：客观突破进场 + 蒙特卡洛 + ADX 对照（XAUUSD 2015-2023）
================================================================================
本轮 V2 的**结构性差异**（非参数优化）：
  改动一：进场从"主观形态(price action/FVG/Fib)"换成"客观突破(Donchian/海龟式)"——
          收盘突破过去 N(=20) 根已收盘极值 + 顺 HTF(EMA55/144) 方向；初始 SL=2×ATR。
          出场沿用已验证的 V2 框架（结构追踪止损 ⊕ EMA 反向并列，谁先到）。
  改动二：蒙特卡洛风险分析（shuffle 顺序风险 + bootstrap 构成风险）——回撤分布/破产风险/
          终值区间/fan chart。**只刻画风险，不验证 edge**。
  改动三：ADX(=25 惯例阈值) regime 过滤 + 严格"加前 vs 加后"对照——诚实判读是真改善期望
          还是只减少交易、CI 是否仍跨0。

诚实纪律：差异来自机制替换+分析模块，非调参。所有 CI 跨0/无 edge/ADX 无用，如实突出。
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
from .run_trade_analysis import bootstrap_ci, describe

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("SMC_DATA_DIR", os.path.join(_REPO, "data"))
CACHE_DIR = os.path.join(_REPO, "data_cache")
OUT = os.path.join(_REPO, "v2_output")
SYMBOL = "XAUUSD"
ALL_YEARS = tuple(range(2015, 2024))
REG = {"2015-2019": range(2015, 2020), "2020-2023": range(2020, 2024)}


# --------------------------------------------------------------------------- #
def cfg(itf: str, strategy: str = "donchian_breakout", adx: bool = False) -> StrategyConfig:
    return StrategyConfig.default().override(**{
        "timeframes.htf": "D1", "timeframes.itf": itf, "timeframes.ltf": itf,
        "exit.exit_mode": "trail_plus_ema_cross",
        "signal.entry_strategy": strategy,
        "signal.donchian_period": 20, "signal.breakout_sl_mode": "atr", "signal.atr_stop_mult": 2.0,
        "signal.enable_adx_filter": adx, "signal.adx_threshold": 25.0,
    })


def run_bt(itf: str, strategy="donchian_breakout", adx=False):
    ltf, _ = load_for_backtest(DATA_DIR, SYMBOL, years=ALL_YEARS, cache_dir=CACHE_DIR,
                               verbose=False, ltf_tf=itf)
    res = Backtester(cfg(itf, strategy, adx)).run(ltf, get_default_instrument(SYMBOL))
    return res, ltf


def reg_sub(tl: pd.DataFrame, years) -> pd.DataFrame:
    yr = pd.to_datetime(tl["entry_ts"]).dt.year
    return tl[yr.isin(list(years))].reset_index(drop=True)


# --------------------------------------------------------------------------- #
def funnel_block(meta, tl, ltf, label) -> str:
    passed = meta["n_breakout_signals"] - meta["n_filtered"]
    # HTFbias 是"在趋势中的 *K线* 数"（上下文），breakout_raw 起才是离散*事件*。
    # >10× 坍缩自检只在事件层之间做（bar 数 vs 事件数不可比，否则误报）。
    chain = (f"HTFbias(趋势bar)={meta['n_htf_bias_bars']} ‖ "
             + " → ".join([f"breakout_raw={meta['n_breakout_raw']}",
                           f"afterADX={meta['n_breakout_signals']}",
                           f"passedFilter={passed}", f"trades={len(tl)}"]))
    event_layers = [("breakout_raw", meta["n_breakout_raw"]), ("afterADX", meta["n_breakout_signals"]),
                    ("passedFilter", passed), ("trades", len(tl))]
    flags = [f"{a}→{b}={va/vb:.1f}×>10" for (a, va), (b, vb) in zip(event_layers, event_layers[1:])
             if vb > 0 and va / vb > 10]
    collapse = "⚠ " + ", ".join(flags) if flags else "OK（事件层无 >10× 病态坍缩）"
    L = [f"── 信号漏斗 [{label}] (LTF bars={len(ltf)} {ltf.index[0].date()}→{ltf.index[-1].date()}) ──",
         f"   {chain}    [ADX拦截={meta['n_adx_blocked']}  风控拒单={meta['n_risk_reject']}]",
         f"   坍缩自检: {collapse}"]
    if len(tl):
        last = pd.to_datetime(tl["exit_ts"]).max()
        cov = (last - ltf.index[0]).days / max((ltf.index[-1] - ltf.index[0]).days, 1)
        yrs = sorted(pd.to_datetime(tl["entry_ts"]).dt.year.unique().tolist())
        L.append(f"   完整性: 成交年份={yrs} 覆盖≈{cov:.0%} → {'未腰斩' if cov > 0.9 else '⚠ 提前终止'}")
    return "\n".join(L)


def stats_block(d: Dict) -> str:
    L = [f"── 全样本统计 [{d['label']}] N={d['n']} ──",
         f"   E[R]={d['exp_r']:+.3f}  net={d['net_r']:+.1f}R  胜率={d['win_rate']:.0%}  PF={d['profit_factor']:.2f}  "
         f"平均盈/亏R={d['avg_win_r']:+.2f}/{d['avg_loss_r']:+.2f}",
         f"   最大单笔 盈{d['max_win_r']:+.2f}R/亏{d['max_loss_r']:+.2f}R   最大回撤={d['dd_r']:.1f}R/{d['dd_m']:,.0f}货币",
         f"   大R主导: 最大盈利={d['top1_r']:+.2f}R；剔除后 E[R]={d['exp_r_excl_top1']:+.3f}；前3盈利占{d['top3_share']:.0%}",
         "   退出原因（计数,占比,均R）："]
    for k, c in sorted(d["exit_counts"].items(), key=lambda kv: -kv[1]):
        L.append(f"      {k:11s} n={c:3d} ({c/d['n']:.0%})  avgR={d['exit_avg_r'][k]:+.2f}")
    return "\n".join(L)


def exp_line(d: Dict, lowthr=60) -> str:
    lo, hi = d["ci_r"]
    cross = "★CI跨0" if d["ci_r_crosses_0"] else "CI不跨0"
    warn = f"  ⚠低置信(N<{lowthr})" if d["n"] < lowthr else ""
    return (f"   【{d['label']:16s}】 N={d['n']:3d}{warn}  E[R]={d['exp_r']:+.3f}  "
            f"CI=[{lo:+.3f},{hi:+.3f}]  PF={d['profit_factor']:.2f}  胜率={d['win_rate']:.0%}  net={d['net_r']:+.1f}R → {cross}")


def sample_trades(tl: pd.DataFrame, k=5) -> str:
    if not len(tl):
        return "   （无成交）"
    tl = tl.sort_values("entry_ts").reset_index(drop=True)
    picks: List[int] = []
    for reason in ("ema_cross", "trail_stop", "stop"):
        idx = tl.index[tl["exit_reason"] == reason].tolist()
        if idx:
            picks.append(idx[0])
    picks += [int(tl["realized_r"].idxmax()), int(tl["realized_r"].idxmin())]
    seen, ordered = set(), []
    for i in picks:
        if i not in seen:
            seen.add(i); ordered.append(i)
    L = ["── 抽样逐笔（核对突破客观性/SL/顺HTF/防前视/退出触发）──"]
    for i in ordered[:k]:
        t = tl.loc[i]
        en, ex = pd.to_datetime(t["entry_ts"]), pd.to_datetime(t["exit_ts"])
        gb = float(t["mfe_r"]) - float(t["realized_r"])
        L += [f"   #{i} {t['direction'].upper()} 进场 {en:%Y-%m-%d %H:%M}@{t['entry_price']:.2f}  "
              f"信号={t['entry_reason']}  初始SL={t['initial_sl_price']:.2f}(风险{abs(t['entry_price']-t['initial_sl_price']):.2f})",
              f"      退出 {ex:%Y-%m-%d %H:%M}@{t['exit_price']:.2f} 方式={t['exit_reason']} 持仓={ex-en} "
              f"结果={t['realized_r']:+.2f}R 峰值MFE={t['mfe_r']:+.2f}R 回吐={gb:.2f}R"]
    return "\n".join(L)


def walkforward(tl: pd.DataFrame, n_folds: int) -> str:
    if len(tl) < 4 * n_folds:
        return f"   样本 N={len(tl)} 不足 {n_folds} 折，跳过。"
    tl = tl.sort_values("entry_ts").reset_index(drop=True)
    r = tl["realized_r"].to_numpy(float)
    folds = np.array_split(np.arange(len(tl)), n_folds)
    L, signs = [], []
    for j, f in enumerate(folds, 1):
        rr = r[f]; lo, hi = bootstrap_ci(rr)
        per = pd.to_datetime(tl.loc[f, "entry_ts"]); signs.append(rr.mean() > 0)
        L.append(f"      Fold{j}[{per.min():%Y-%m}→{per.max():%Y-%m}] n={len(rr):3d} "
                 f"E[R]={rr.mean():+.3f} CI=[{lo:+.2f},{hi:+.2f}] {'跨0' if lo<0<hi else '不跨0'}")
    L.append(f"      → 正期望折数 {sum(signs)}/{n_folds}（固定参数顺序OOS；非再优化WF）")
    return "\n".join(L)


def adx_compare(itf: str, off_tl: pd.DataFrame) -> Tuple[str, Dict, Dict]:
    res_on, _ = run_bt(itf, adx=True)           # 仅多跑 ADX-on；off 复用上游结果
    off, on = off_tl, res_on.trade_log
    d_off, d_on = describe(off, f"{itf} ADX off"), describe(on, f"{itf} ADX on")
    L = [f"── 改动三 ADX 对照实验 [{itf}]（阈值25惯例，防前视已测）──",
         "   " + exp_line(d_off).strip(),
         "   " + exp_line(d_on).strip(),
         f"   回撤: off={d_off['dd_r']:.1f}R  on={d_on['dd_r']:.1f}R    "
         f"ADX 拦截突破={res_on.meta['n_adx_blocked']} 笔，成交 {d_off['n']}→{d_on['n']}（{(d_on['n']-d_off['n'])/max(d_off['n'],1):+.0%}）"]
    # 分 regime
    for label, yrs in REG.items():
        ro, rn = reg_sub(off, yrs), reg_sub(on, yrs)
        if len(ro) and len(rn):
            do, dn = describe(ro, f"off {label}"), describe(rn, f"on {label}")
            L.append(f"      {label}: off N={do['n']} E[R]={do['exp_r']:+.3f} | "
                     f"on N={dn['n']} E[R]={dn['exp_r']:+.3f}")
    # 诚实判读
    dER = d_on["exp_r"] - d_off["exp_r"]
    still_cross = d_on["ci_r_crosses_0"]
    verdict = []
    dd_off, dd_on = d_off["dd_r"], d_on["dd_r"]
    verdict.append(f"E[R] {d_off['exp_r']:+.3f}→{d_on['exp_r']:+.3f}（Δ{dER:+.3f}），回撤 {dd_off:.1f}R→{dd_on:.1f}R")
    if abs(dER) < 0.03:
        verdict.append("单笔期望≈无实质改善，ADX 主要是**减少交易/回撤**而非提升期望")
    elif dER > 0:
        verdict.append("单笔期望有改善且回撤下降（风险调整变好）")
    else:
        verdict.append("单笔期望**反而变差**")
    verdict.append("加 ADX 后 CI 仍跨0 → 仍无法确认 edge" if still_cross else "加 ADX 后 CI 不跨0（但样本/regime 局限仍在）")
    L.append("   ▶ 诚实判读: " + "；".join(verdict))
    return "\n".join(L), d_off, d_on


# --------------------------------------------------------------------------- #
def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(OUT, exist_ok=True)
    cfg("H4").save(os.path.join(OUT, "v3_config_snapshot_H4.json"))

    R: List[str] = ["=" * 88,
                    "V2(突破版) 验证 —— XAUUSD 2015-2023（机制替换+分析模块，非调参；诚实报告）",
                    "=" * 88,
                    "改动一 客观突破进场 | 改动二 蒙特卡洛风险 | 改动三 ADX对照。V1/V2形态法已证无edge，",
                    "本轮换'客观突破'再验：结果好坏如实报。MC只刻画风险不验edge。", ""]

    mc_for_fan: Dict[str, Dict] = {}
    headline: Dict[str, Dict] = {}

    for itf in ("H4", "H1"):
        R += ["#" * 88, f"# ITF = {itf}", "#" * 88]
        res, ltf = run_bt(itf, adx=False)
        tl = res.trade_log
        tl.to_csv(os.path.join(OUT, f"trade_log_breakout_{SYMBOL}_{itf}.csv"), index=False)
        R.append(funnel_block(res.meta, tl, ltf, f"突破 {SYMBOL} {itf}")); R.append("")
        if not len(tl):
            R.append("   N=0，跳过。"); continue
        d_all = describe(tl, f"突破 {itf} 全样本")
        headline[itf] = d_all
        R.append(stats_block(d_all)); R.append("")

        # 分 regime（连续运行的子区间）
        R.append("── 分 REGIME 期望值（连续运行子区间；+CI +N +跨0）──")
        for label, yrs in REG.items():
            sub = reg_sub(tl, yrs)
            if len(sub):
                R.append(exp_line(describe(sub, f"{itf} {label}")))
        R.append(exp_line(describe(tl, f"{itf} POOLED")))
        R.append("")

        # 抽样
        R.append(sample_trades(tl, 5)); R.append("")

        # walk-forward（样本现已够）
        R.append("── Walk-forward / 顺序 OOS（固定参数）──")
        R.append(walkforward(tl, n_folds=6 if itf == "H1" else 5)); R.append("")

        # 改动二：蒙特卡洛
        mc = run_mc(tl["realized_r"].to_numpy(float))
        mc_for_fan[f"breakout {itf}"] = mc
        R.append("── 改动二 蒙特卡洛风险（基于真实R序列；只刻画风险，不验edge）──")
        R.append(fmt_mc(mc, f"突破 {itf}")); R.append("")

        # 改动三：ADX 对照
        block, _, _ = adx_compare(itf, tl)
        R.append(block); R.append("")

    # 改动一对照：突破 vs 形态（V2 baseline）
    R += ["#" * 88, "# 改动一对照：客观突破 vs 主观形态（同引擎同出场，只换进场）", "#" * 88]
    for itf in ("H4", "H1"):
        res_f, _ = run_bt(itf, strategy="poi_formation", adx=False)
        df_ = describe(res_f.trade_log, f"形态 {itf}") if len(res_f.trade_log) else None
        bo = headline.get(itf)
        if df_ and bo:
            R.append(f"   {itf}: 形态 N={df_['n']:3d} E[R]={df_['exp_r']:+.3f} CI=[{df_['ci_r'][0]:+.2f},{df_['ci_r'][1]:+.2f}] PF={df_['profit_factor']:.2f}"
                     f"  ‖  突破 N={bo['n']:3d} E[R]={bo['exp_r']:+.3f} CI=[{bo['ci_r'][0]:+.2f},{bo['ci_r'][1]:+.2f}] PF={bo['profit_factor']:.2f}")
    R.append("")

    fan = save_fan_chart(mc_for_fan, os.path.join(OUT, "v3_mc_fanchart.png"))

    # 结语
    R += ["=" * 88, "■ 局限与状态", "-" * 88,
          "  (a) 单品种 XAUUSD 2015-2023；样本虽较形态法大增(数百笔)，仍是单品种单 regime 家族。",
          "  (b) 固定惯例参数(N=20, ATR×2, ADX=25)，未调优；HistData 无真实点差(建模近似)。",
          "  (c) 蒙特卡洛刻画风险分布，**不**证明正期望；walk-forward 为固定参数顺序OOS，非再优化。",
          "  (d) 引擎无隐性 regime/波动率过滤；仅 session/news(占位)/spread + 本轮可选 ADX。", "-" * 88]
    if headline:
        for itf, d in headline.items():
            lo, hi = d["ci_r"]
            sig = "无 edge 迹象(CI跨0)" if d["ci_r_crosses_0"] else "CI不跨0但样本/regime局限仍在"
            R.append(f"■ 一句话状态 [突破 {itf} N={d['n']}]: E[R]={d['exp_r']:+.3f} CI=[{lo:+.3f},{hi:+.3f}] → {sig}")
    if fan:
        R.append(f"[fan chart] {fan}")

    report = "\n".join(R)
    print(report)
    with open(os.path.join(OUT, "v3_validation_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\n[artifacts] {OUT}")


if __name__ == "__main__":
    main()
