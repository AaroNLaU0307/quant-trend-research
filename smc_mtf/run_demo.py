"""
run_demo.py —— Phase 1 端到端运行脚手架
==========================================
不接经纪商 / 行情源（Phase 1 范围外）：用确定性 **合成数据** 跑通完整链路，并落盘
§11 要求的交付物：config 快照、完整 trade log、权益曲线、绩效报告、R 分布直方图。

把真实历史 OHLC 喂给 DataHandler 即可在同一引擎上做真正的 edge 验证；本脚本的合成
数据仅用于证明引擎正确、无前视、成本闭合、可复现，**不代表策略具备正期望值**。

用法：
    python -m smc_mtf.run_demo            # 单品种默认演示
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import pandas as pd

from .analytics import Analytics, PerfReport
from .backtester import Backtester, BacktestResult
from .config import StrategyConfig
from .instrument import InstrumentSpec, get_default_instrument
from .synthetic import regime_ohlc, trending_ohlc_with_fvgs


def generate_universe_data(symbols: List[str], n: int, seed: int = 7,
                           freq: str = "5min") -> Dict[str, pd.DataFrame]:
    """为每个品种生成一段确定性合成 M5 数据（不同 seed → 不同路径）。"""
    data: Dict[str, pd.DataFrame] = {}
    for k, sym in enumerate(symbols):
        data[sym] = regime_ohlc(n=n, freq=freq, base_price=100.0,
                                 trend_strength=0.09, cycle_bars=3000,
                                 step_vol=0.30, seed=seed + 17 * k)
    return data


def save_r_histogram(rep: PerfReport, path: str) -> Optional[str]:
    """R 分布直方图 → PNG（matplotlib Agg，无显示依赖）。"""
    if not rep.r_hist_counts:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    edges = rep.r_hist_edges
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
    widths = [(edges[i + 1] - edges[i]) * 0.9 for i in range(len(edges) - 1)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(centers, rep.r_hist_counts, width=widths, color="#3b7dd8", edgecolor="k")
    ax.axvline(0, color="k", lw=1)
    ax.axvline(rep.expectancy_r, color="crimson", ls="--", lw=1.5,
               label=f"E[R]={rep.expectancy_r:+.2f}")
    ax.set_xlabel("Realized R"); ax.set_ylabel("Trades"); ax.legend()
    ax.set_title("R distribution")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return path


def run_and_report(
    cfg: StrategyConfig,
    data: Dict[str, pd.DataFrame],
    instruments: Dict[str, InstrumentSpec],
    outdir: str,
) -> Dict[str, BacktestResult]:
    os.makedirs(outdir, exist_ok=True)
    # 1) config 快照（复现性，§2.5）
    cfg.save(os.path.join(outdir, "config_snapshot.json"))

    # 2) 运行（多品种共享 Portfolio）
    bt = Backtester(cfg)
    results = bt.run_multi(data, instruments)

    # 3) 汇总 trade log + 权益曲线
    all_trades = pd.concat([r.trade_log for r in results.values()], ignore_index=True) \
        if results else pd.DataFrame()
    equity_curves = {sym: r.equity_curve for sym, r in results.items()}
    all_trades.to_csv(os.path.join(outdir, "trade_log.csv"), index=False)
    for sym, eq in equity_curves.items():
        eq.to_csv(os.path.join(outdir, f"equity_{sym}.csv"))

    # 4) 报告：跨品种汇总（原始 edge）+ holdout（永不调参的样本外）
    an = Analytics(cfg)
    pooled = an.report(all_trades, _stitch_equity(equity_curves))
    is_df, oos_df = an.split_holdout(all_trades, cfg.backtest.holdout_frac)
    pooled_is = an.report(is_df, None)
    pooled_oos = an.report(oos_df, None)
    per_sym = an.per_symbol(all_trades, equity_curves)

    save_r_histogram(pooled, os.path.join(outdir, "r_hist_pooled.png"))

    # 5) 落盘文字报告 + 元信息
    report_txt = _format_full_report(cfg, results, pooled, pooled_is, pooled_oos, per_sym)
    with open(os.path.join(outdir, "performance_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report_txt)
    meta = {sym: r.meta for sym, r in results.items()}
    with open(os.path.join(outdir, "run_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    print(report_txt)
    print(f"\n[artifacts] {os.path.abspath(outdir)}")
    return results


def _stitch_equity(equity_curves: Dict[str, pd.DataFrame]) -> Optional[pd.DataFrame]:
    """把各品种权益曲线按时间合并为组合权益（求和增量近似；仅用于汇总曲线指标）。"""
    if not equity_curves:
        return None
    eqs = [eq["equity"].rename(sym) for sym, eq in equity_curves.items()]
    merged = pd.concat(eqs, axis=1).sort_index().ffill().bfill()
    combined = merged.sum(axis=1)
    return pd.DataFrame({"equity": combined})


def _format_full_report(cfg, results, pooled, pooled_is, pooled_oos, per_sym) -> str:
    lines = ["=" * 70, "SMC / MTF 趋势跟踪系统 —— Phase 1 绩效报告（合成数据）", "=" * 70,
             "[免责] 合成数据仅证明引擎正确/无前视/成本闭合/可复现；非真实 edge。",
             "[点差] 实盘点差过滤器在回测中为占位/近似（base_spread × 时段乘子）。", ""]
    counts = {sym: r.meta for sym, r in results.items()}
    lines.append("运行计数（每品种 · 信号漏斗 HTF→BOS→POI→pierced→candidates→trades）：")
    for sym, m in counts.items():
        lines.append(
            f"  {sym:8s} HTF_bias_bars={m.get('n_htf_bias_bars', 0):6d} → "
            f"BOS={m.get('n_bos', 0):4d} → POIs={m['n_pois']:4d} → "
            f"pierced={m.get('n_pierced', 0):4d} → candidates={m.get('n_candidates', 0):4d} → "
            f"signals={m['n_signals']:4d} (filtered={m['n_filtered']:d}/"
            f"risk_reject={m['n_risk_reject']:d}) → trades={m['n_trades']:4d}")
        lines.append(
            f"           [诊断] M5_FVGs={m.get('n_m5_fvgs', 0)}（FVG 为唯一强制门槛；"
            f"=0 则 candidates 必为 0，根因是合成数据无位移驱动 FVG，非逻辑 bug）")
    lines += ["", "-" * 70, "跨品种汇总（pooled，原始 edge）：", pooled.format(), ""]
    lines += ["-" * 70, f"样本内 (in-sample, 前 {1 - cfg.backtest.holdout_frac:.0%})：",
              pooled_is.format(), ""]
    lines += ["-" * 70,
              f"样本外 holdout（后 {cfg.backtest.holdout_frac:.0%}，从不调参）：",
              pooled_oos.format(), ""]
    lines += ["-" * 70, "分品种："]
    for sym, rep in per_sym.items():
        lines.append(f"  ▶ {sym}")
        lines.append("    " + rep.format().replace("\n", "\n    "))
    lines.append("=" * 70)
    return "\n".join(lines)


def save_heatmap(grid: pd.DataFrame, path: str, title: str) -> Optional[str]:
    """参数网格 → 热图 PNG（看连续盈利高原 vs 孤立尖峰）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(grid.to_numpy(dtype=float), origin="lower", aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(grid.columns))); ax.set_xticklabels(grid.columns)
    ax.set_yticks(range(len(grid.index))); ax.set_yticklabels(grid.index)
    ax.set_xlabel(grid.columns.name); ax.set_ylabel(grid.index.name); ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return path


def run_robustness_demo(outdir: str) -> None:
    """演示 §11.3 稳健性脚手架：参数网格热图 + walk-forward + 蒙特卡洛（若有成交）。
    用更短 EMA + 关时段过滤的快速 profile 与较小数据，仅证明脚手架可运行并产物落盘。"""
    from .robustness import Robustness, metric_net_profit

    os.makedirs(outdir, exist_ok=True)
    cfg = StrategyConfig.default().override(**{
        "indicator.ema_fast": 8, "indicator.ema_slow": 21,
        "filters.enable_session_filter": False,
    })
    inst = get_default_instrument("EURUSD")
    data = regime_ohlc(n=6000, base_price=100.0, trend_strength=0.09,
                       cycle_bars=1500, step_vol=0.30, seed=11)
    rob = Robustness(cfg)

    # 1) 参数网格（★ disp_atr_mult × atr_buffer）
    grid = rob.param_grid(
        data, inst,
        "structure.disp_atr_mult", [1.0, 1.5, 2.0],
        "signal.atr_buffer", [0.25, 0.5, 0.75],
        metric=metric_net_profit,
    )
    grid.to_csv(os.path.join(outdir, "param_grid_net_profit.csv"))
    save_heatmap(grid, os.path.join(outdir, "param_grid_heatmap.png"),
                 "Net profit: disp_atr_mult × atr_buffer")

    # 2) walk-forward（滚动 OOS）
    folds = rob.walk_forward(data, inst, is_bars=2000, oos_bars=1000, step_bars=1000)
    wf_rows = [{"fold": f.fold, "oos_start": f.oos_span[0], "oos_end": f.oos_span[1],
                "n_trades": f.oos_report.n_trades,
                "expectancy_r": f.oos_report.expectancy_r} for f in folds]
    pd.DataFrame(wf_rows).to_csv(os.path.join(outdir, "walk_forward_oos.csv"), index=False)

    # 3) 蒙特卡洛（仅当有成交）—— 刻画风险，不验证 edge
    pooled = rob.pooled_oos(folds)
    note = "MC 跳过：样本外无成交（合成数据稀有性所致）"
    if not pooled.empty:
        mc = rob.monte_carlo(pooled, n_sims=3000, mode="bootstrap")
        note = (f"MC(bootstrap, N={len(pooled)}): risk_of_ruin={mc.risk_of_ruin:.3f}, "
                f"DD p50={mc.dd_pct['p50']:.1%} p95={mc.dd_pct['p95']:.1%}, "
                f"terminal p50={mc.terminal_return['p50']:+.1%}")
    with open(os.path.join(outdir, "robustness_note.txt"), "w", encoding="utf-8") as fh:
        fh.write(note + "\n")
    print("[robustness] " + note)
    print(f"[robustness artifacts] {os.path.abspath(outdir)}")


def run_validation_demo(outdir: str) -> None:
    """端到端 **流水线验证**（证明 v2 修正生效）：用含位移/FVG 的真实性合成数据
    （EURUSD 量纲）跑通完整漏斗，候选/成交 > 0，且进场来源同时含 MSS / CB / DB。

    注意：用 **默认策略阈值**（含问题2 后的结构性 POI 失效 + 安全上限 240）；仅关时段
    （合成数据 24/7）。这是 **数据真实性** 演示（真实行情本就有位移与跳空），非策略调参。
    合成数据非真实 edge。
    """
    from .backtester import Backtester
    os.makedirs(outdir, exist_ok=True)
    data = trending_ohlc_with_fvgs(n=220 * 288, base_price=1.10, trend_strength=0.0004,
                                   step_vol=0.0018, wick=0.0006, disp_jump=0.012, seed=7)
    inst = get_default_instrument("EURUSD")
    # 默认策略阈值（POI 现靠收盘穿越结构性失效）；仅关时段（合成数据 24/7）
    cfg = StrategyConfig.default().override(**{"filters.enable_session_filter": False})
    res = Backtester(cfg).run(data, inst)
    m = res.meta
    lines = ["=" * 70, "流水线验证（FVG-含位移 真实性合成数据；证明 v2 修正端到端生效）", "=" * 70,
             f"M5_FVGs={m['n_m5_fvgs']}  (对比：原始平滑合成数据 M5_FVGs=0)",
             f"漏斗 HTF_bias={m['n_htf_bias_bars']} → BOS={m['n_bos']} → POIs={m['n_pois']} → "
             f"pierced={m['n_pierced']} → candidates={m['n_candidates']} → "
             f"signals={m['n_signals']} → trades={m['n_trades']}"]
    if not res.trade_log.empty:
        kinds = res.trade_log["entry_reason"].value_counts().to_dict()
        # 按 MSS / CB / DB 三来源拆分成交笔数
        src = {"MSS": 0, "CB": 0, "DB": 0}
        for r in res.trade_log["entry_reason"]:
            for key in src:
                if f"_{key}+" in r:
                    src[key] += 1
        lines.append(f"进场来源成交笔数（验证 MSS / CB / DB 三者都能触发）：{src}")
        lines.append(f"（明细 entry_reason：{kinds}）")
        lines.append(f"net_pnl={res.trade_log['realized_pnl'].sum():+.2f}（合成数据非 edge）")
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "pipeline_validation.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    res.trade_log.to_csv(os.path.join(outdir, "validation_trade_log.csv"), index=False)
    print("\n" + txt)


def main() -> None:
    import sys
    try:  # Windows 控制台默认 cp1252 → 切到 utf-8 以打印中文报告
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # Phase 1 用 *默认参数*（§11.2）。合成数据需足够长以让 D1 EMA144 偏置可用。
    cfg = StrategyConfig.default()
    symbols = ["EURUSD"]
    instruments = {s: get_default_instrument(s) for s in symbols}
    # ~220 天 M5（D1≈220 根 → EMA144 在 ~144 天后可用）
    data = generate_universe_data(symbols, n=220 * 288, seed=7)
    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "smc_mtf_output")
    run_and_report(cfg, data, instruments, outdir)
    # 诚实漏斗(原始数据 candidates=0, M5_FVGs=0) 之后，附一段流水线验证(含 FVG 数据)
    run_validation_demo(outdir)


if __name__ == "__main__":
    main()
