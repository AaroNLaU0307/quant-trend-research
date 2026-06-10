"""
run_v2.py —— V2 纯趋势跟踪 baseline 验证（XAUUSD 2015-2023，默认参数，不优化）
================================================================================
V2 = 在 V1 引擎之上**只换出场逻辑层**的简化纯趋势变体：
  ① 趋势方向(HTF=D1)：EMA55 与 EMA144 并列 —— 价在两者上→只多；下→只空；夹中→不做。
  ② 进场(ITF=H4，可切 H1)：顺势 price-action 信号 + **FVG 硬性必要** + Fib(min_retr=0.5)。
     进场直接在 ITF 完成（不使用 M5/M15 触发：本配置令 LTF=ITF）。
  ③ 初始 SL：结构前低(多)/前高(空) + ATR 缓冲（复用 protective swing + atr_buffer）。
  ④ 出场 = 结构性追踪止损 ⊕ EMA 反向并列，**谁先到算谁**（exit_mode=trail_plus_ema_cross）：
       (a) 追踪止损跟随最近**已确认**摆动低/高（index+swing_lookback<=当前bar，防前视），只锁不退，盘中触及即出；
       (b) ITF EMA55 收盘穿越 EMA144 反向 → 收盘出场。
     每根 K 线：先盘中查 SL，再收盘查 EMA。退出原因标注 trail_stop / ema_cross / stop。
  ⑤ 本轮**不加震荡过滤**（纯趋势 baseline）。引擎内无隐性 regime/波动率过滤（仅 session/news/spread）。

本脚本输出（全部如实，不为好看调整）：
  - 信号漏斗 + >10× 坍缩自检 + 回测完整性（未腰斩）
  - 分 regime(2015-2019 vs 2020-2023) + 池化 期望值 + bootstrap 95%CI + N + 是否跨0
  - PF/胜率/平均盈亏R/退出原因分布(trail_stop vs ema_cross 各计数+均R)/最大回撤/R分布图
  - 3-5 笔抽样逐笔明细（进场时间价、信号、初始SL、退出方式+触发、持仓时长、利润回吐）
  - exit_mode=ema_cross_only 对比项
  - 时间外样本一致性（固定参数下的 walk-forward 退化为顺序 OOS；样本不足则如实说明）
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
from .run_trade_analysis import bootstrap_ci, describe, max_drawdown

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("SMC_DATA_DIR", os.path.join(_REPO, "data"))
CACHE_DIR = os.path.join(_REPO, "data_cache")
OUT = os.path.join(_REPO, "v2_output")

SYMBOL = "XAUUSD"
REGIMES: List[Tuple[str, Tuple[int, ...]]] = [
    ("2015-2019", (2015, 2016, 2017, 2018, 2019)),
    ("2020-2023", (2020, 2021, 2022, 2023)),
]
ALL_YEARS = tuple(range(2015, 2024))


# --------------------------------------------------------------------------- #
# 配置工厂
# --------------------------------------------------------------------------- #
def v2_cfg(itf: str, exit_mode: str = "trail_plus_ema_cross") -> StrategyConfig:
    return StrategyConfig.default().override(**{
        "timeframes.htf": "D1", "timeframes.itf": itf, "timeframes.ltf": itf,
        "exit.exit_mode": exit_mode,
        "poi.min_retracement": 0.5,
        "structure.require_fvg": True,
    })


def run_bt(itf: str, years: Tuple[int, ...], exit_mode: str = "trail_plus_ema_cross"):
    cfg = v2_cfg(itf, exit_mode)
    ltf, summary = load_for_backtest(DATA_DIR, SYMBOL, years=years, cache_dir=CACHE_DIR,
                                     verbose=False, ltf_tf=itf)
    res = Backtester(cfg).run(ltf, get_default_instrument(SYMBOL))
    return res, summary, ltf


# --------------------------------------------------------------------------- #
# 漏斗 + 坍缩自检 + 完整性
# --------------------------------------------------------------------------- #
def funnel_block(res, ltf, label: str) -> str:
    m = res.meta
    tl = res.trade_log
    passed = m["n_signals"] - m["n_filtered"]
    layers = [("HTFbias", m["n_htf_bias_bars"]), ("BOS", m["n_bos"]), ("POI", m["n_pois"]),
              ("pierced", m["n_pierced"]), ("candidates", m["n_candidates"]),
              ("signals", m["n_signals"]), ("passedFilter", passed), ("trades", len(tl))]
    chain = " → ".join(f"{a}={b}" for a, b in layers)
    flags = []
    for (a, va), (b, vb) in zip(layers, layers[1:]):
        if vb > 0 and va / vb > 10:
            flags.append(f"{a}→{b}={va/vb:.1f}×>10")
    collapse = "⚠ " + ", ".join(flags) if flags else "OK（无 >10× 病态坍缩）"
    # 完整性：首末成交是否覆盖数据全程、是否被熔断腰斩
    L = [f"── 信号漏斗  [{label}]  (LTF bars={len(ltf)}  {ltf.index[0].date()}→{ltf.index[-1].date()}) ──",
         f"   {chain}",
         f"   坍缩自检: {collapse}    [合格FVG总数={m['n_m5_fvgs']}  风控拒单={m['n_risk_reject']}]"]
    if len(tl):
        first, last = pd.to_datetime(tl["entry_ts"]).min(), pd.to_datetime(tl["exit_ts"]).max()
        cov = (last - ltf.index[0]).days / max((ltf.index[-1] - ltf.index[0]).days, 1)
        yrs = sorted(pd.to_datetime(tl["entry_ts"]).dt.year.unique().tolist())
        L.append(f"   完整性: 成交覆盖 {first.date()}→{last.date()} (≈{cov:.0%} 数据跨度)  "
                 f"成交年份={yrs}  → {'未腰斩' if cov > 0.9 else '⚠ 疑似提前终止'}")
    else:
        L.append("   完整性: N=0（无成交）")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# 期望值块（复用 describe）
# --------------------------------------------------------------------------- #
def exp_line(d: Dict) -> str:
    lo, hi = d["ci_r"]
    cross = "★CI跨0：无法区分本策略与零edge" if d["ci_r_crosses_0"] else "CI不跨0"
    warn = "  ⚠低置信(N<60)" if d["n"] < 60 else ("  ⚠低置信(N<100)" if d["n"] < 100 else "")
    return (f"   【{d['label']:18s}】 N={d['n']:3d}{warn}  E[R]={d['exp_r']:+.3f}  "
            f"95%CI=[{lo:+.3f},{hi:+.3f}]  中位={d['median_r']:+.2f}  PF={d['profit_factor']:.2f}  "
            f"胜率={d['win_rate']:.0%}  → {cross}")


def stats_block(d: Dict) -> str:
    L = [f"── 全样本统计  [{d['label']}]  N={d['n']} ──",
         f"   E[R]={d['exp_r']:+.3f}  net={d['net_r']:+.1f}R  胜率={d['win_rate']:.0%}  PF={d['profit_factor']:.2f}  "
         f"平均盈/亏R={d['avg_win_r']:+.2f}/{d['avg_loss_r']:+.2f}",
         f"   最大单笔: 盈{d['max_win_r']:+.2f}R / 亏{d['max_loss_r']:+.2f}R   "
         f"最大回撤={d['dd_r']:.1f}R / {d['dd_m']:,.0f}货币",
         f"   大R主导: 最大盈利单={d['top1_r']:+.2f}R；剔除后 E[R]={d['exp_r_excl_top1']:+.3f}；前3盈利占{d['top3_share']:.0%}",
         "   退出原因分布（计数, 占比, 平均R）："]
    for k, c in sorted(d["exit_counts"].items(), key=lambda kv: -kv[1]):
        L.append(f"      {k:11s} n={c:3d} ({c/d['n']:.0%})  avgR={d['exit_avg_r'][k]:+.2f}")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# 抽样逐笔
# --------------------------------------------------------------------------- #
def sample_trades(tl: pd.DataFrame, k: int = 5) -> str:
    if not len(tl):
        return "   （无成交，无法抽样）"
    tl = tl.sort_values("entry_ts").reset_index(drop=True)
    picks: List[int] = []
    # 覆盖：每种退出方式各取代表 + 最大盈利单 + 最大亏损单
    for reason in ("ema_cross", "trail_stop", "stop"):
        idx = tl.index[tl["exit_reason"] == reason].tolist()
        if idx:
            picks.append(idx[0])
    picks.append(int(tl["realized_r"].idxmax()))
    picks.append(int(tl["realized_r"].idxmin()))
    seen, ordered = set(), []
    for i in picks:
        if i not in seen:
            seen.add(i); ordered.append(i)
    ordered = ordered[:k]
    L = ["── 抽样逐笔明细（人工核对追踪止损/防前视/退出触发比例）──"]
    for i in ordered:
        t = tl.loc[i]
        entry = pd.to_datetime(t["entry_ts"]); exit_ = pd.to_datetime(t["exit_ts"])
        hold = exit_ - entry
        giveback = float(t["mfe_r"]) - float(t["realized_r"])  # 自峰值回吐的 R
        L += [
            f"   #{i}  {t['direction'].upper()}  进场 {entry:%Y-%m-%d %H:%M} @ {t['entry_price']:.2f}",
            f"        信号={t['entry_reason']}   初始SL={t['initial_sl_price']:.2f} "
            f"(风险={abs(t['entry_price']-t['initial_sl_price']):.2f})",
            f"        退出 {exit_:%Y-%m-%d %H:%M} @ {t['exit_price']:.2f}  方式={t['exit_reason']}  "
            f"持仓={hold}  ",
            f"        结果={t['realized_r']:+.2f}R  峰值MFE={t['mfe_r']:+.2f}R  利润回吐={giveback:.2f}R  "
            f"最差MAE={t['mae_r']:+.2f}R",
        ]
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# 时间外一致性（固定参数 → walk-forward 退化为顺序 OOS）
# --------------------------------------------------------------------------- #
def temporal_oos(tl_all: pd.DataFrame, n_folds: int = 4) -> str:
    if len(tl_all) < 8:
        return f"   样本 N={len(tl_all)} 过小，顺序 OOS 无意义 → 跳过。"
    tl = tl_all.sort_values("entry_ts").reset_index(drop=True)
    r = tl["realized_r"].to_numpy(float)
    folds = np.array_split(np.arange(len(tl)), n_folds)
    L = []
    signs = []
    for j, f in enumerate(folds, 1):
        rr = r[f]
        lo, hi = bootstrap_ci(rr) if len(rr) >= 2 else (float("nan"), float("nan"))
        per = pd.to_datetime(tl.loc[f, "entry_ts"])
        signs.append(np.sign(rr.mean()))
        cross = "跨0" if (lo < 0 < hi) else "不跨0"
        L.append(f"      Fold{j} [{per.min():%Y-%m}→{per.max():%Y-%m}]  n={len(rr):2d}  "
                 f"E[R]={rr.mean():+.3f}  CI=[{lo:+.2f},{hi:+.2f}] {cross}")
    pos = sum(1 for s in signs if s > 0)
    L.append(f"      → 正期望折数 {pos}/{n_folds}（符号一致性；折内 N 极小，仅供参考）")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# R 直方图 + 权益曲线
# --------------------------------------------------------------------------- #
def save_figs(by_itf: Dict[str, Dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    items = list(by_itf.items())
    fig, axes = plt.subplots(2, len(items), figsize=(6 * len(items), 8))
    if len(items) == 1:
        axes = axes.reshape(2, 1)
    for col, (itf, d) in enumerate(items):
        r = d["r"]
        ax = axes[0, col]
        rng = max(abs(r.min()), abs(r.max()), 1.0)
        ax.hist(r, bins=24, range=(-rng, rng), color="#3b7dd8", edgecolor="k")
        ax.axvline(0, color="k", lw=1)
        ax.axvline(d["exp_r"], color="crimson", ls="--", lw=1.5, label=f"E[R]={d['exp_r']:+.2f}")
        ax.set_title(f"V2 {itf}  R-dist  N={d['n']}"); ax.set_xlabel("Realized R"); ax.legend()
        ax2 = axes[1, col]
        ax2.plot(d["ts"], d["cum_r"], color="#e76f51")
        ax2.axhline(0, color="k", lw=0.8)
        ax2.set_title(f"V2 {itf}  equity (cum R, DD={d['dd_r']:.1f}R)")
        ax2.set_xlabel("date"); ax2.set_ylabel("cumulative R"); ax2.tick_params(axis="x", rotation=30)
    fig.suptitle("V2 pure-trend baseline — XAUUSD 2015-2023 (default params, no optimization)")
    fig.tight_layout()
    p = os.path.join(OUT, "v2_r_and_equity.png")
    fig.savefig(p, dpi=110); plt.close(fig)
    return p


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(OUT, exist_ok=True)
    v2_cfg("H4").save(os.path.join(OUT, "v2_config_snapshot_H4.json"))

    R: List[str] = ["=" * 84,
                    "V2 纯趋势跟踪 baseline 验证 —— XAUUSD 2015-2023（默认参数，不优化，不加震荡过滤）",
                    "=" * 84,
                    "诚实预期：V1 已被 OOS 证伪；V2 复用其入场组件，正 edge 先验不高。如实报告，跨0/为负同等突出。",
                    ""]

    by_itf: Dict[str, Dict] = {}
    # ITF=H4 为主基线（D1/H4/H4）；ITF=H1 为更大样本交叉核验
    for itf, role in (("H4", "主基线 D1/H4/H4"), ("H1", "更大样本交叉核验 D1/H1/H1")):
        R += ["#" * 84, f"# ITF = {itf}   （{role}）", "#" * 84]
        # 全样本
        res_all, summ_all, ltf_all = run_bt(itf, ALL_YEARS)
        tl_all = res_all.trade_log
        tl_all.to_csv(os.path.join(OUT, f"trade_log_{SYMBOL}_{itf}_2015-2023.csv"), index=False)
        R.append(funnel_block(res_all, ltf_all, f"{SYMBOL} {itf} 2015-2023"))
        R.append("")
        if len(tl_all):
            d_all = describe(tl_all, f"{SYMBOL} {itf} 全样本")
            by_itf[itf] = d_all
            R.append(stats_block(d_all)); R.append("")

        # 分 regime
        R.append("── 分 REGIME 期望值（+bootstrap 95%CI +N +是否跨0）──")
        reg_ds = []
        for label, years in REGIMES:
            res_r, _, _ = run_bt(itf, years)
            tlr = res_r.trade_log
            if len(tlr):
                dr = describe(tlr, f"{itf} {label}")
                reg_ds.append(dr)
                R.append(exp_line(dr))
            else:
                R.append(f"   【{itf} {label:11s}】 N=0（无成交）")
        if len(tl_all):
            R.append(exp_line(describe(tl_all, f"{itf} POOLED 15-23")))
        if len(reg_ds) == 2:
            a, b = reg_ds
            R.append(f"   ▶ regime 对比: {a['label']} E[R]={a['exp_r']:+.3f} vs "
                     f"{b['label']} E[R]={b['exp_r']:+.3f}  "
                     f"（符号{'一致' if np.sign(a['exp_r'])==np.sign(b['exp_r']) else '相反'}）")
        R.append("")

        # ema_cross_only 对比项
        res_ec, _, _ = run_bt(itf, ALL_YEARS, exit_mode="ema_cross_only")
        tl_ec = res_ec.trade_log
        if len(tl_ec):
            dec = describe(tl_ec, f"{itf} ema_cross_only")
            lo, hi = dec["ci_r"]
            R.append(f"── 出场对比 [exit_mode=ema_cross_only]  N={dec['n']}  E[R]={dec['exp_r']:+.3f}  "
                     f"CI=[{lo:+.3f},{hi:+.3f}]  PF={dec['profit_factor']:.2f}  胜率={dec['win_rate']:.0%}  "
                     f"net={dec['net_r']:+.1f}R")
            R.append(f"   （对照默认 trail_plus_ema_cross N={d_all['n'] if len(tl_all) else 0}  "
                     f"E[R]={d_all['exp_r']:+.3f}  net={d_all['net_r']:+.1f}R） → 追踪止损是否改善锁利？")
        R.append("")

        # 抽样逐笔（主基线 H4 优先展示；H1 也给）
        R.append(sample_trades(tl_all, k=5)); R.append("")

        # 时间外一致性
        R.append("── 时间外样本一致性（固定参数 → walk-forward 退化为顺序 OOS）──")
        R.append(temporal_oos(tl_all, n_folds=4 if itf == "H1" else 3)); R.append("")

    figpath = save_figs(by_itf)

    # 结语
    R += ["=" * 84, "■ 局限与状态（与数字同等重要）", "-" * 84,
          "  (a) 样本极小：H4 单品种 9 年仅数十笔；多数分层 N<60，CI 必然很宽 —— 结论偏弱。",
          "  (b) 单品种单 regime 家族：XAUUSD 2015-2023，无跨品种/危机段；正负皆可能是 regime 产物。",
          "  (c) 固定默认参数、未做敏感性/参数 walk-forward；HistData 无真实点差（建模近似）。",
          "  (d) 引擎内无隐性 regime/波动率过滤；仅 session(亚盘禁开)/news(占位关)/spread 三项执行过滤。",
          "-" * 84]
    if by_itf:
        hp = by_itf.get("H4")
        if hp:
            lo, hi = hp["ci_r"]
            verdict = ("无 edge 迹象（CI 跨0/为负）" if (lo < 0 < hi or hp["exp_r"] <= 0)
                       else "微弱正迹象但样本不足以确认")
            R.append(f"■ 一句话状态(H4主基线 N={hp['n']}): E[R]={hp['exp_r']:+.3f} CI=[{lo:+.3f},{hi:+.3f}] "
                     f"→ {verdict}；与 V1 相比 **无实质不同**（仍无法在样本上证明正 edge）。")
    if figpath:
        R.append(f"[figure] {figpath}")

    report = "\n".join(R)
    print(report)
    with open(os.path.join(OUT, "v2_validation_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\n[artifacts] {OUT}")


if __name__ == "__main__":
    main()
