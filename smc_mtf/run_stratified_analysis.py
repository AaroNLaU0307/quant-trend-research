"""
run_stratified_analysis.py —— 分层期望值估计（本轮重点）
=========================================================
**分层，不笼统池化**。三个维度，每个都配 bootstrap 95% CI + N + 是否跨0 + 剔除最大盈利单敏感性：
  1) 按 regime：2015-2019(EUR+XAU) vs 2020-2023(EUR+XAU) —— 检验 edge 的 regime 依赖（本轮灵魂）；
  2) 按品种：EURUSD / XAUUSD / GBPUSD / GBPJPY —— 检验 edge 方向的品种一致性；
  3) 全样本池化（参考，强调掩盖 regime 与品种差异）。
复用 run_trade_analysis 的 bootstrap/描述统计；不做 walk-forward/参数扫描/蒙特卡洛。
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd

from .run_trade_analysis import bootstrap_ci, describe, entry_kind  # 复用

STRAT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stratified_output")
OUT = STRAT


def _load(symbol: str, label: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(STRAT, f"trade_log_{symbol}_{label}.csv"))


def lowconf(n: int, pooled: bool) -> str:
    thr = 150 if pooled else 60
    return f"  ⚠低置信(N<{thr})" if n < thr else ""


def block(d: Dict, pooled: bool = False) -> str:
    lo, hi = d["ci_r"]; mlo, mhi = d["ci_m"]
    cross = "★CI跨越0：此层无法区分策略与零edge" if d["ci_r_crosses_0"] else "CI不跨越0"
    return "\n".join([
        f"【{d['label']}】 N={d['n']}{lowconf(d['n'], pooled)}",
        f"   E[R]={d['exp_r']:+.3f}  95%CI=[{lo:+.3f},{hi:+.3f}]  中位数={d['median_r']:+.3f}  → {cross}",
        f"   E[货币]={d['exp_m']:+,.1f}  95%CI=[{mlo:+,.1f},{mhi:+,.1f}]"
        + ("  ★跨越0" if d["ci_m_crosses_0"] else ""),
        f"   胜率={d['win_rate']:.0%}  PF={d['profit_factor']:.2f}  平均盈/亏R={d['avg_win_r']:+.2f}/{d['avg_loss_r']:+.2f}"
        f"  净={d['net_r']:+.1f}R",
        f"   敏感性: 最大单笔={d['top1_r']:+.2f}R；**剔除最大盈利单后 E[R]={d['exp_r_excl_top1']:+.3f}**（前3盈利占总盈利{d['top3_share']:.0%}）",
        f"   最大回撤={d['dd_r']:.1f}R / {d['dd_m']:,.0f}货币",
    ])


def save_figs(by_regime: List[Dict], by_inst: List[Dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    # R 直方图：regime（2）+ 品种（4）
    groups = by_regime + by_inst
    fig, axes = plt.subplots(2, 3, figsize=(15, 8)); axes = axes.ravel()
    for ax, d in zip(axes, groups):
        rng = max(abs(d["r"].min()), abs(d["r"].max()), 1.0)
        ax.hist(d["r"], bins=20, range=(-rng, rng), color="#3b7dd8", edgecolor="k")
        ax.axvline(0, color="k", lw=1)
        ax.axvline(d["exp_r"], color="crimson", ls="--", lw=1.5, label=f"E[R]={d['exp_r']:+.2f}")
        ax.set_title(f"{d['label']}  N={d['n']}"); ax.set_xlabel("R"); ax.legend(fontsize=8)
    for ax in axes[len(groups):]:
        ax.axis("off")
    fig.suptitle("R distribution by regime (top) / by instrument")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "strat_r_hist.png"), dpi=110); plt.close(fig)
    # 权益曲线：四品种（累计R）
    fig, ax = plt.subplots(figsize=(9, 5))
    for d in by_inst:
        ax.plot(range(len(d["cum_r"])), d["cum_r"], label=f"{d['label']} (N={d['n']})")
    ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("trade #"); ax.set_ylabel("cumulative R")
    ax.set_title("Equity (cumulative R) by instrument"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "strat_equity_R.png"), dpi=110); plt.close(fig)


def main() -> None:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    eur19, eur23 = _load("EURUSD", "2015-2019"), _load("EURUSD", "2020-2023")
    xau19, xau23 = _load("XAUUSD", "2015-2019"), _load("XAUUSD", "2020-2023")
    gbpusd, gbpjpy = _load("GBPUSD", "2020-2023"), _load("GBPJPY", "2020-2023")

    # 1) 按 regime（EUR+XAU 同组跨 regime 对比）
    reg19 = describe(pd.concat([eur19, xau19], ignore_index=True), "2015-2019 (EUR+XAU)")
    reg23 = describe(pd.concat([eur23, xau23], ignore_index=True), "2020-2023 (EUR+XAU)")
    # 2) 按品种
    di_eur = describe(pd.concat([eur19, eur23], ignore_index=True), "EURUSD (2015-2023)")
    di_xau = describe(pd.concat([xau19, xau23], ignore_index=True), "XAUUSD (2015-2023)")
    di_gu = describe(gbpusd, "GBPUSD (2020-2023)")
    di_gj = describe(gbpjpy, "GBPJPY (2020-2023)")
    # 3) 池化
    pooled = describe(pd.concat([eur19, eur23, xau19, xau23, gbpusd, gbpjpy], ignore_index=True),
                      "POOLED (全品种全时段)")

    save_figs([reg19, reg23], [di_eur, di_xau, di_gu, di_gj])

    R = ["=" * 80, "分层期望值估计（默认参数，真实数据；本轮不下 edge 结论）", "=" * 80, "",
         "■ 维度1 — 按 REGIME（本轮灵魂：edge 是 regime 产物还是真 edge？）", "-" * 80,
         block(reg19), "", block(reg23), "",
         f"   ▶ regime 对比：2015-2019 E[R]={reg19['exp_r']:+.3f} (CI[{reg19['ci_r'][0]:+.2f},{reg19['ci_r'][1]:+.2f}]) "
         f"vs 2020-2023 E[R]={reg23['exp_r']:+.3f} (CI[{reg23['ci_r'][0]:+.2f},{reg23['ci_r'][1]:+.2f}])",
         "",
         "■ 维度2 — 按品种（edge 方向是否品种一致？少数贡献 vs 拖累？）", "-" * 80,
         block(di_eur), "", block(di_xau), "", block(di_gu), "", block(di_gj), "",
         "■ 维度3 — 全样本池化（参考，掩盖 regime 与品种差异，不应单独依赖）", "-" * 80,
         block(pooled, pooled=True), "",
         "-" * 80, "‼ 局限声明：",
         "  (a) 即便扩充到 N=351，对高R低胜率策略可能仍不足；多数分层仍 N<60 低置信。",
         "  (b) 本轮未做 walk-forward / 参数扫描 / 蒙特卡洛 —— 参数依赖未检验。",
         "  (c) 2015-2019 虽较平淡，但仍非完整覆盖所有 regime（无 2008/2010 级危机段）。",
         "  (d) HistData 无真实点差；GBPJPY 亚洲盘成交的实盘点差成本可能被低估（建模值）。",
         "-" * 80]
    report = "\n".join(R)
    print(report)
    with open(os.path.join(OUT, "stratified_expectancy.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\n[figures] {os.path.join(OUT, 'strat_r_hist.png')} ; {os.path.join(OUT, 'strat_equity_R.png')}")


if __name__ == "__main__":
    main()
