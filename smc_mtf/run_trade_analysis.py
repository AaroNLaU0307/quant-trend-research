"""
run_trade_analysis.py —— 真实 trade log 的描述性统计 + 不确定性量化（本轮重点）
==================================================================================
**本轮只做"现有样本的描述性统计 + bootstrap 置信区间"，不做 walk-forward / 参数扫描 /
蒙特卡洛，不下任何 edge / go-no-go 结论。** 所有期望值必配 N 与 95% bootstrap CI，
并显式标注低置信与三点局限（样本量 / regime / 参数依赖）。

输入：real_data_output/trade_log_{EURUSD,XAUUSD}.csv（默认参数真实回测产出）。
输出：控制台 + expectancy_report.txt + r_hist.png + equity_curves.png。
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "real_data_output")
SEED = 7
N_BOOT = 10_000


def bootstrap_ci(x: np.ndarray, n_boot: int = N_BOOT, alpha: float = 0.05, seed: int = SEED):
    """重采样 trade 序列（有放回）→ 均值分布 → 百分位 CI。"""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def entry_kind(reason: str) -> str:
    for k in ("MSS", "DB", "CB"):
        if f"_{k}+" in str(reason):
            return k
    return "?"


def max_drawdown(curve: np.ndarray):
    """返回 (max_dd, trough_idx, peak_idx)；curve 为累计权益序列。"""
    peak = np.maximum.accumulate(curve)
    dd = peak - curve
    trough = int(np.argmax(dd))
    peak_idx = int(np.argmax(curve[: trough + 1])) if trough > 0 else 0
    return float(dd[trough]), trough, peak_idx


def describe(tl: pd.DataFrame, label: str) -> Dict:
    tl = tl.sort_values("entry_ts").reset_index(drop=True)
    r = tl["realized_r"].to_numpy(dtype=float)
    pnl = tl["realized_pnl"].to_numpy(dtype=float)
    n = len(r)
    wins_r, losses_r = r[r > 0], r[r < 0]
    gross_win, gross_loss = pnl[pnl > 0].sum(), pnl[pnl < 0].sum()
    pf = (gross_win / abs(gross_loss)) if gross_loss != 0 else float("inf")

    exp_r, exp_m = float(r.mean()), float(pnl.mean())
    ci_r, ci_m = bootstrap_ci(r), bootstrap_ci(pnl)

    # 极少数大 R 主导性
    order = np.sort(r)[::-1]
    top1 = float(order[0]) if n else float("nan")
    exp_r_excl_top1 = float(r[r != order[0]].mean()) if n > 1 else float("nan")
    pos_sum = float(wins_r.sum()) if len(wins_r) else 0.0
    top3_share = float(order[:3][order[:3] > 0].sum() / pos_sum) if pos_sum > 0 else float("nan")

    # 权益曲线（货币 + R）与最大回撤
    cum_r = np.cumsum(r)
    cum_m = np.cumsum(pnl)
    dd_r, tr_r, pk_r = max_drawdown(cum_r)
    dd_m, tr_m, pk_m = max_drawdown(cum_m)
    ts = pd.to_datetime(tl["entry_ts"])
    dd_period = (ts.iloc[pk_m], ts.iloc[tr_m]) if n else (None, None)

    return dict(
        label=label, n=n, r=r, pnl=pnl, cum_r=cum_r, cum_m=cum_m, ts=ts,
        win_rate=float((r > 0).mean()),
        exp_r=exp_r, ci_r=ci_r, exp_m=exp_m, ci_m=ci_m,
        ci_r_crosses_0=(ci_r[0] < 0 < ci_r[1]),
        ci_m_crosses_0=(ci_m[0] < 0 < ci_m[1]),
        median_r=float(np.median(r)),
        profit_factor=pf,
        avg_win_r=float(wins_r.mean()) if len(wins_r) else 0.0,
        avg_loss_r=float(losses_r.mean()) if len(losses_r) else 0.0,
        max_win_r=float(r.max()), max_loss_r=float(r.min()),
        max_win_m=float(pnl.max()), max_loss_m=float(pnl.min()),
        net_r=float(r.sum()), net_m=float(pnl.sum()),
        top1_r=top1, exp_r_excl_top1=exp_r_excl_top1, top3_share=top3_share,
        dd_r=dd_r, dd_m=dd_m, dd_period=dd_period,
        exit_counts=tl["exit_reason"].value_counts().to_dict(),
        exit_avg_r={k: float(tl.loc[tl.exit_reason == k, "realized_r"].mean())
                    for k in tl["exit_reason"].unique()},
        src_counts={k: int((tl["entry_reason"].map(entry_kind) == k).sum()) for k in ("MSS", "CB", "DB")},
        src_avg_r={k: float(tl.loc[tl["entry_reason"].map(entry_kind) == k, "realized_r"].mean())
                   if (tl["entry_reason"].map(entry_kind) == k).any() else float("nan")
                   for k in ("MSS", "CB", "DB")},
    )


def lowconf(label: str, n: int) -> str:
    thr = 100 if label == "POOLED" else 60
    return "  ⚠低置信(N<%d)" % thr if n < thr else ""


def fmt_block(d: Dict) -> str:
    lo, hi = d["ci_r"]; mlo, mhi = d["ci_m"]
    cross = "★跨越0：该样本无法区分本策略与'无 edge'" if d["ci_r_crosses_0"] else "不跨越0(但仍受样本/regime局限)"
    L = [
        f"【{d['label']}】 N={d['n']}{lowconf(d['label'], d['n'])}",
        f"  期望值(R)        : mean={d['exp_r']:+.3f} R   95%CI=[{lo:+.3f}, {hi:+.3f}]   中位数={d['median_r']:+.3f}",
        f"     → 95%CI {cross}",
        f"  期望值(货币)     : mean={d['exp_m']:+,.2f}   95%CI=[{mlo:+,.2f}, {mhi:+,.2f}]"
        + ("   ★跨越0" if d["ci_m_crosses_0"] else ""),
        f"  胜率 / PF        : {d['win_rate']:.1%} / {d['profit_factor']:.2f}",
        f"  平均盈/亏(R)     : {d['avg_win_r']:+.2f} / {d['avg_loss_r']:+.2f}",
        f"  最大单笔(R/货币) : 盈 {d['max_win_r']:+.2f}R / {d['max_win_m']:+,.0f}    亏 {d['max_loss_r']:+.2f}R / {d['max_loss_m']:+,.0f}",
        f"  净额(R/货币)     : {d['net_r']:+.2f}R / {d['net_m']:+,.2f}",
        f"  大R主导性        : 最大单笔={d['top1_r']:+.2f}R；剔除最大盈利后期望={d['exp_r_excl_top1']:+.3f}R；"
        f"前3盈利占总盈利{d['top3_share']:.0%}",
        f"  最大回撤         : {d['dd_r']:.2f} R / {d['dd_m']:,.2f} 货币   回撤期 {d['dd_period'][0]} → {d['dd_period'][1]}",
        "  退出原因(占比, 平均R)：",
    ]
    for k, c in d["exit_counts"].items():
        L.append(f"      {k:11s} n={c:2d} ({c/d['n']:.0%})  avgR={d['exit_avg_r'][k]:+.2f}")
    L.append("  进场来源(笔数, 平均R)：")
    for k in ("MSS", "CB", "DB"):
        nn = d["src_counts"][k]
        ar = d["src_avg_r"][k]
        tag = "  ⚠子样本小" if nn < 20 else ""
        L.append(f"      {k:3s} n={nn:2d}  avgR={ar:+.2f}{tag}")
    return "\n".join(L)


def save_figs(results: List[Dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    # R 直方图
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    for ax, d in zip(axes, results):
        rng = max(abs(d["r"].min()), abs(d["r"].max()), 1.0)
        ax.hist(d["r"], bins=20, range=(-rng, rng), color="#3b7dd8", edgecolor="k")
        ax.axvline(0, color="k", lw=1)
        ax.axvline(d["exp_r"], color="crimson", ls="--", lw=1.5, label=f"E[R]={d['exp_r']:+.2f}")
        ax.set_title(f"{d['label']}  N={d['n']}"); ax.set_xlabel("Realized R"); ax.legend()
    fig.suptitle("R distribution (real data, default params)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "r_hist.png"), dpi=110); plt.close(fig)

    # 权益曲线（货币 + 累计R）
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    for ax, d in zip(axes, results):
        ax.plot(d["ts"], d["cum_m"], color="#2a9d8f", label="cum money")
        ax2 = ax.twinx(); ax2.plot(d["ts"], d["cum_r"], color="#e76f51", alpha=0.7, label="cum R")
        ax.set_title(f"{d['label']} equity (DD={d['dd_r']:.1f}R)")
        ax.set_ylabel("cum money", color="#2a9d8f"); ax2.set_ylabel("cum R", color="#e76f51")
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Equity curves (trade-by-trade)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "equity_curves.png"), dpi=110); plt.close(fig)


def main() -> None:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    eur = pd.read_csv(os.path.join(OUT, "trade_log_EURUSD.csv"))
    xau = pd.read_csv(os.path.join(OUT, "trade_log_XAUUSD.csv"))
    pooled = pd.concat([eur, xau], ignore_index=True)
    results = [describe(eur, "EURUSD"), describe(xau, "XAUUSD"), describe(pooled, "POOLED")]
    save_figs(results)

    header = [
        "=" * 78,
        "真实数据期望值估计 + 不确定性量化（本轮：描述性统计，不下 edge 结论）",
        "=" * 78,
    ]
    disclaimer = [
        "─" * 78,
        "‼ 局限声明（与所有数字同等重要，不可省略）：",
        "  (a) 样本量严重不足：pooled N=99（<100 低置信）、单品种 N=59/40（<60 低置信）；",
        "      对高R低胜率策略，几十笔无法稳定估计期望值。",
        "  (b) Regime 偏倚：全部成交落在 2020–2023，这段对趋势策略异常友好；正期望值很可能",
        "      是 regime 产物而非真 edge，换 regime 可能消失。",
        "  (c) 参数依赖：这 99 笔由一组 *未经敏感性检验* 的默认参数塑造，存在参数依赖；",
        "      本轮未做 walk-forward / 参数扫描 / 蒙特卡洛（留待后续）。",
        "  → 本轮产出是『期望值的方向 + 它有多不可信』，**不是** go/no-go 结论。",
        "─" * 78,
    ]
    body = "\n\n".join(fmt_block(d) for d in results)
    report = "\n".join(header) + "\n\n" + body + "\n\n" + "\n".join(disclaimer)
    print(report)
    with open(os.path.join(OUT, "expectancy_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\n[figures] {os.path.join(OUT, 'r_hist.png')} ; {os.path.join(OUT, 'equity_curves.png')}")


if __name__ == "__main__":
    main()
