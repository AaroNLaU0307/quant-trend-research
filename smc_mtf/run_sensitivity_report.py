"""读敏感性 CSV → 曲线/热图 + 形状判读（大片负 / 连续正高原 / 孤立尖峰）。"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robustness_output")


def main() -> None:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    df = pd.read_csv(os.path.join(OUT, "sensitivity_single.csv"))
    hm = pd.read_csv(os.path.join(OUT, "sensitivity_heatmap.csv")) if \
        os.path.exists(os.path.join(OUT, "sensitivity_heatmap.csv")) else pd.DataFrame()

    n_pos = int((df["exp_r"] > 0).sum())
    n_pos_sig = int(((df["exp_r"] > 0) & (~df["ci_cross0"].astype(bool))).sum())
    hm_pos = int((hm["exp_r"] > 0).sum()) if len(hm) else 0
    best = df.loc[df["exp_r"].idxmax()]

    lines = ["=" * 72, "参数敏感性 — 形状判读", "=" * 72,
             f"单变量扫描点 {len(df)}：E[R]>0 共 {n_pos}；其中 CI 不跨0(显著正) {n_pos_sig}。",
             f"2D 热图 {len(hm)} 格：E[R]>0 共 {hm_pos}。",
             f"全场最佳单点：{best['param']}={best['value']} E[R]={best['exp_r']:+.3f} "
             f"CI=[{best['ci_lo']:+.3f},{best['ci_hi']:+.3f}] N={best['N']}"
             + ("  (CI 跨0=噪声尖峰)" if bool(best["ci_cross0"]) else ""),
             "-" * 72]
    if n_pos_sig == 0 and hm_pos <= 1:
        verdict = "【判读】整片为负、无任何显著正点 → **无稳健正区域**（参数空间整体为负）。"
    elif n_pos_sig == 0:
        verdict = "【判读】有少量 E[R]>0 但 **全部 CI 跨0**=噪声，无显著正点 → 等同无 edge。"
    else:
        verdict = f"【判读】存在 {n_pos_sig} 个显著正点，需查邻域是否同样为正(高原)还是迅速转负(尖峰)。"
    lines.append(verdict)
    # 逐参数形状（min/max E[R]）
    lines.append("-" * 72)
    lines.append("逐参数 E[R] 范围（看是否有单调高原）：")
    for p, sub in df.groupby("param"):
        sub = sub.sort_values("value")
        seq = ", ".join(f"{v}:{r:+.2f}" for v, r in zip(sub["value"], sub["exp_r"]))
        lines.append(f"   {p.split('.')[-1]:22s} {seq}")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(OUT, "sensitivity_verdict.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")

    _figs(df, hm)
    print(f"\n[artifacts] {OUT}")


def _figs(df: pd.DataFrame, hm: pd.DataFrame) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    params = list(dict.fromkeys(df["param"]))
    ncol = 4
    nrow = (len(params) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.5 * nrow)); axes = np.array(axes).ravel()
    for ax, p in zip(axes, params):
        sub = df[df["param"] == p].sort_values("value")
        x = range(len(sub))
        ax.errorbar(x, sub["exp_r"], yerr=[sub["exp_r"] - sub["ci_lo"], sub["ci_hi"] - sub["exp_r"]],
                    fmt="o-", capsize=3, color="#3b7dd8")
        ax.axhline(0, color="crimson", lw=1)
        ax.set_xticks(list(x)); ax.set_xticklabels([str(v) for v in sub["value"]], fontsize=8)
        ax.set_title(p.split(".")[-1], fontsize=9); ax.set_ylabel("E[R]")
    for ax in axes[len(params):]:
        ax.axis("off")
    fig.suptitle("Param sensitivity: E[R] ± 95% CI (pooled EUR+XAU, both regimes)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "sensitivity_curves.png"), dpi=110); plt.close(fig)

    if len(hm):
        va = sorted(hm["min_confluence"].unique()); vb = sorted(hm["min_retracement"].unique())
        grid = np.full((len(va), len(vb)), np.nan)
        for _, r in hm.iterrows():
            grid[va.index(r["min_confluence"]), vb.index(r["min_retracement"])] = r["exp_r"]
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap="RdYlGn", vmin=-0.5, vmax=0.5)
        ax.set_xticks(range(len(vb))); ax.set_xticklabels(vb); ax.set_yticks(range(len(va))); ax.set_yticklabels(va)
        ax.set_xlabel("min_retracement"); ax.set_ylabel("min_confluence_score")
        for i in range(len(va)):
            for j in range(len(vb)):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i,j]:+.2f}", ha="center", va="center", fontsize=9)
        ax.set_title("E[R] heatmap (green=positive)"); fig.colorbar(im, ax=ax)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "sensitivity_heatmap.png"), dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
