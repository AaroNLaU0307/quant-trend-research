"""
montecarlo.py —— V2 改动二：蒙特卡洛风险分析（基于真实 trade log 的 R 序列）
================================================================================
**用途界定（重要）**：蒙特卡洛在此**只刻画风险分布**（同一组交易在不同顺序/重采样下
回撤与终值会有多糟），**不验证 edge、不提升期望**。期望由真实回测 + bootstrap CI 判，
MC 回答的是"即便期望为真，运气差时能亏到什么程度"。

两种重采样：
  - shuffle（顺序风险）：对真实 R 序列做无放回置换。乘式复利下**终值对顺序不变**
    （乘法可交换），故 shuffle 只用于回撤/路径风险（同一批交易、不同到达顺序）。
  - bootstrap（构成风险）：有放回重采样，长度不变 → 终值与回撤都变化，给出结果分布。

账户模型：固定分数复利。每笔风险 risk_frac（默认 0.5%）于**当前**权益，
单笔权益乘子 = (1 + risk_frac × R_i)。初始权益归一为 1.0。
最大回撤 = 自运行峰值的相对回撤 max((peak−eq)/peak)。
破产风险(阈值T) = P(最大回撤 ≥ T)，报告 T=20% / 30%。
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

DEFAULT_RISK = 0.005          # 每笔 0.5% 风险
DEFAULT_SIMS = 10_000         # ≥5000
SEED = 7
_PCTL = [5, 25, 50, 75, 95]


def _equity_paths(seqs: np.ndarray, risk_frac: float) -> np.ndarray:
    """seqs: (n_sims, N) 的 R 矩阵 → (n_sims, N+1) 归一权益路径（首列=1.0）。"""
    mult = 1.0 + risk_frac * seqs
    # 数值保护：单笔乘子不应 <=0（R 极端为负时）；clip 到极小正数，避免 log/破产畸变
    mult = np.clip(mult, 1e-6, None)
    eq = np.cumprod(mult, axis=1)
    ones = np.ones((seqs.shape[0], 1))
    return np.concatenate([ones, eq], axis=1)


def _max_dd(eq: np.ndarray) -> np.ndarray:
    """每条路径自峰值的最大相对回撤（0..1）。eq: (n_sims, N+1)。"""
    peak = np.maximum.accumulate(eq, axis=1)
    dd = (peak - eq) / peak
    return dd.max(axis=1)


def run_mc(r: np.ndarray, risk_frac: float = DEFAULT_RISK,
           n_sims: int = DEFAULT_SIMS, seed: int = SEED) -> Dict:
    """对 R 序列做 shuffle + bootstrap 蒙特卡洛，返回风险分布汇总 + fan chart 数据。"""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    N = len(r)
    out: Dict = {"n_trades": N, "risk_frac": risk_frac, "n_sims": n_sims}
    if N < 5:
        out["insufficient"] = True
        return out
    rng = np.random.default_rng(seed)

    # ---- shuffle（顺序风险）---- #
    sh = rng.permuted(np.tile(r, (n_sims, 1)), axis=1)
    sh_eq = _equity_paths(sh, risk_frac)
    sh_dd = _max_dd(sh_eq)

    # ---- bootstrap（构成风险）---- #
    bs = rng.choice(r, size=(n_sims, N), replace=True)
    bs_eq = _equity_paths(bs, risk_frac)
    bs_dd = _max_dd(bs_eq)
    bs_term = bs_eq[:, -1]

    def _dd_block(dd: np.ndarray) -> Dict:
        return {
            "median": float(np.percentile(dd, 50)),
            "p95": float(np.percentile(dd, 95)),
            "worst": float(dd.max()),
            "ruin20": float((dd >= 0.20).mean()),
            "ruin30": float((dd >= 0.30).mean()),
        }

    out["shuffle_dd"] = _dd_block(sh_dd)
    out["bootstrap_dd"] = _dd_block(bs_dd)
    out["real_terminal"] = float(_equity_paths(r[None, :], risk_frac)[0, -1])
    out["terminal"] = {
        "median": float(np.percentile(bs_term, 50)),
        "p05": float(np.percentile(bs_term, 5)),
        "p95": float(np.percentile(bs_term, 95)),
        "mean": float(bs_term.mean()),
        "p_below_1": float((bs_term < 1.0).mean()),   # 亏损收场概率
    }
    # fan chart：bootstrap 权益分位带（终值有分布）+ shuffle 中位（同终点的顺序云）
    out["fan_x"] = np.arange(bs_eq.shape[1])
    out["fan_bs"] = {p: np.percentile(bs_eq, p, axis=0) for p in _PCTL}
    out["fan_sh"] = {p: np.percentile(sh_eq, p, axis=0) for p in _PCTL}
    return out


def fmt_mc(mc: Dict, label: str) -> str:
    if mc.get("insufficient"):
        return f"【{label}】 N={mc['n_trades']} 过小（<5），蒙特卡洛跳过。"
    sd, bd, tm = mc["shuffle_dd"], mc["bootstrap_dd"], mc["terminal"]
    rf = mc["risk_frac"]
    return "\n".join([
        f"【{label}】 N={mc['n_trades']}  每笔风险={rf:.1%}  sims={mc['n_sims']:,}（shuffle+bootstrap）",
        f"   最大回撤(shuffle/顺序风险)  : 中位={sd['median']:.1%}  95%={sd['p95']:.1%}  最坏={sd['worst']:.1%}",
        f"   最大回撤(bootstrap/构成风险): 中位={bd['median']:.1%}  95%={bd['p95']:.1%}  最坏={bd['worst']:.1%}",
        f"   破产风险 P(回撤≥20%): shuffle={sd['ruin20']:.1%}  bootstrap={bd['ruin20']:.1%}",
        f"   破产风险 P(回撤≥30%): shuffle={sd['ruin30']:.1%}  bootstrap={bd['ruin30']:.1%}",
        f"   终值分布(bootstrap, 初始=1.0): 中位={tm['median']:.3f}  95%区间=[{tm['p05']:.3f}, {tm['p95']:.3f}]"
        f"  亏损收场概率={tm['p_below_1']:.1%}",
        f"   （真实顺序终值={mc['real_terminal']:.3f}；注：shuffle 复利终值恒等于此 → 仅用于回撤）",
    ])


def save_fan_chart(mcs: Dict[str, Dict], path: str) -> Optional[str]:
    """每个 (label→mc) 一张子图：bootstrap 分位带 + shuffle 中位线。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    items = [(k, v) for k, v in mcs.items() if not v.get("insufficient")]
    if not items:
        return None
    fig, axes = plt.subplots(1, len(items), figsize=(7 * len(items), 5), squeeze=False)
    for ax, (label, mc) in zip(axes[0], items):
        x = mc["fan_x"]; fb = mc["fan_bs"]
        ax.fill_between(x, fb[5], fb[95], color="#3b7dd8", alpha=0.18, label="bootstrap 5–95%")
        ax.fill_between(x, fb[25], fb[75], color="#3b7dd8", alpha=0.30, label="bootstrap 25–75%")
        ax.plot(x, fb[50], color="#1f3f7a", lw=1.6, label="bootstrap median")
        ax.plot(x, mc["fan_sh"][50], color="#e76f51", lw=1.2, ls="--", label="shuffle median")
        ax.axhline(1.0, color="k", lw=0.8)
        ax.axhline(0.8, color="crimson", lw=0.8, ls=":", label="−20% 线")
        ax.set_title(f"MC fan — {label}  (N={mc['n_trades']}, risk={mc['risk_frac']:.1%})")
        ax.set_xlabel("trade #"); ax.set_ylabel("normalized equity"); ax.legend(fontsize=7)
    fig.suptitle("Monte Carlo equity fan charts (risk distribution, NOT edge validation)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path
