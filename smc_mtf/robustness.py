"""
robustness.py —— §11.3 稳健性脚手架（本阶段实现，供后续运行）
================================================================
三件套，全部复用同一个 config 驱动的 Backtester：

  1. **参数网格 runner**：对 ★ 参数做 2D 扫描 → 敏感性热图数据。
     目标是看到 **连续盈利高原**（稳健）而非 **孤立尖峰**（过拟合）。

  2. **Walk-forward harness**：滚动 in/out 切分。Phase 1 不优化（optimize_fn 默认返回基准
     config），harness 仍演示滚动样本外评估；后续可传入 optimize_fn 在 IS 上选参、OOS 评估。

  3. **蒙特卡洛**：(a) trade log 顺序重排（刻画 *路径/回撤* 风险，终值不变）
     + (b) 自助重采样（刻画终值/回撤/破产分布）。
     **MC 刻画风险，不验证 edge**（edge 由原始 + holdout 的期望值与置信区间判定）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .analytics import Analytics, PerfReport
from .backtester import BacktestResult, Backtester
from .config import StrategyConfig
from .instrument import InstrumentSpec

# 指标取值函数签名：(BacktestResult, Analytics) -> float
MetricFn = Callable[[BacktestResult, Analytics], float]


def metric_net_profit(res: BacktestResult, an: Analytics) -> float:
    return float(res.portfolio.balance - res.cfg.backtest.initial_equity)


def metric_expectancy_r(res: BacktestResult, an: Analytics) -> float:
    rep = an.report(res.trade_log, res.equity_curve, n_boot=1)
    return rep.expectancy_r if rep.n_trades > 0 else float("nan")


def metric_profit_factor(res: BacktestResult, an: Analytics) -> float:
    rep = an.report(res.trade_log, res.equity_curve, n_boot=1)
    return rep.profit_factor if rep.n_trades > 0 else float("nan")


def metric_trades(res: BacktestResult, an: Analytics) -> float:
    return float(res.meta.get("n_trades", 0))


# --------------------------------------------------------------------------- #
@dataclass
class WalkForwardFold:
    fold: int
    is_span: Tuple[pd.Timestamp, pd.Timestamp]
    oos_span: Tuple[pd.Timestamp, pd.Timestamp]
    cfg_used: StrategyConfig
    oos_report: PerfReport
    oos_trades: pd.DataFrame


@dataclass
class MonteCarloResult:
    mode: str
    n_sims: int
    risk_of_ruin: float
    dd_pct: Dict[str, float]        # 回撤百分比分布（均值/各分位）
    terminal_return: Dict[str, float]
    expectancy_ci: Tuple[float, float]
    raw_max_dd_pct: np.ndarray = field(repr=False, default=None)
    raw_terminal: np.ndarray = field(repr=False, default=None)


class Robustness:
    def __init__(self, base_cfg: StrategyConfig, calendar=None) -> None:
        self.base_cfg = base_cfg
        self.calendar = calendar
        self.analytics = Analytics(base_cfg)

    # ================================================================== #
    # 1) 参数网格（2D 敏感性热图数据）
    # ================================================================== #
    def param_grid(
        self,
        data: pd.DataFrame,
        instrument: InstrumentSpec,
        param_a: str, values_a: List,
        param_b: str, values_b: List,
        metric: MetricFn = metric_net_profit,
    ) -> pd.DataFrame:
        """对 (param_a × param_b) 做 2D 扫描，返回 metric 的二维表（行=a, 列=b）。
        仅改参数不改逻辑（通过 cfg.override）。供画热图找连续高原。"""
        grid = np.full((len(values_a), len(values_b)), np.nan)
        for ia, va in enumerate(values_a):
            for ib, vb in enumerate(values_b):
                cfg = self.base_cfg.override(**{param_a: va, param_b: vb})
                bt = Backtester(cfg, self.calendar)
                res = bt.run(data, instrument)
                grid[ia, ib] = metric(res, Analytics(cfg))
        return pd.DataFrame(grid, index=pd.Index(values_a, name=param_a),
                            columns=pd.Index(values_b, name=param_b))

    # ================================================================== #
    # 2) Walk-forward（滚动 in/out）
    # ================================================================== #
    def walk_forward(
        self,
        data: pd.DataFrame,
        instrument: InstrumentSpec,
        is_bars: int,
        oos_bars: int,
        step_bars: Optional[int] = None,
        optimize_fn: Optional[Callable[[pd.DataFrame, StrategyConfig], StrategyConfig]] = None,
    ) -> List[WalkForwardFold]:
        """滚动窗口：每折用 IS 段（可选优化）得到 cfg，再在紧随的 OOS 段评估。
        为保留指标 warmup 与无前视，回测跑在 [IS起, OOS止] 连续段上，仅统计 OOS 段内入场的交易。"""
        step = step_bars or oos_bars
        n = len(data)
        folds: List[WalkForwardFold] = []
        fold_id = 0
        start = 0
        while start + is_bars + oos_bars <= n:
            is_slice = data.iloc[start:start + is_bars]
            oos_slice = data.iloc[start + is_bars:start + is_bars + oos_bars]
            full_slice = data.iloc[start:start + is_bars + oos_bars]
            oos_start_ts, oos_end_ts = oos_slice.index[0], oos_slice.index[-1]

            cfg = (optimize_fn(is_slice, self.base_cfg) if optimize_fn else self.base_cfg)
            res = Backtester(cfg, self.calendar).run(full_slice, instrument)
            tl = res.trade_log
            oos_tl = tl[(tl["entry_ts"] >= oos_start_ts) & (tl["entry_ts"] <= oos_end_ts)] \
                if not tl.empty else tl
            rep = Analytics(cfg).report(oos_tl, None)
            folds.append(WalkForwardFold(
                fold=fold_id,
                is_span=(is_slice.index[0], is_slice.index[-1]),
                oos_span=(oos_start_ts, oos_end_ts),
                cfg_used=cfg, oos_report=rep, oos_trades=oos_tl,
            ))
            fold_id += 1
            start += step
        return folds

    @staticmethod
    def pooled_oos(folds: List[WalkForwardFold]) -> pd.DataFrame:
        """把各折 OOS 交易拼起来（供整体样本外评估）。"""
        frames = [f.oos_trades for f in folds if not f.oos_trades.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # ================================================================== #
    # 3) 蒙特卡洛（重排 / 自助）—— 刻画风险，不验证 edge
    # ================================================================== #
    def monte_carlo(
        self,
        trade_log: pd.DataFrame,
        initial_equity: Optional[float] = None,
        n_sims: int = 5000,
        seed: Optional[int] = None,
        mode: str = "bootstrap",        # 'bootstrap' | 'reshuffle'
        ruin_drawdown_frac: float = 0.5,
        horizon: Optional[int] = None,
    ) -> MonteCarloResult:
        if trade_log.empty:
            raise ValueError("monte_carlo 需要非空 trade_log")
        pnl = trade_log["realized_pnl"].to_numpy(dtype=float)
        n = len(pnl)
        eq0 = initial_equity if initial_equity is not None else self.base_cfg.backtest.initial_equity
        rng = np.random.default_rng(self.base_cfg.backtest.seed if seed is None else seed)
        H = horizon or n
        ruin_level = eq0 * (1.0 - ruin_drawdown_frac)

        max_dds = np.empty(n_sims)
        terminals = np.empty(n_sims)
        means = np.empty(n_sims)
        ruined = 0
        for s in range(n_sims):
            if mode == "bootstrap":
                sample = rng.choice(pnl, size=H, replace=True)
            elif mode == "reshuffle":
                sample = pnl.copy(); rng.shuffle(sample)
            else:
                raise ValueError("mode 必须为 'bootstrap' 或 'reshuffle'")
            curve = eq0 + np.concatenate([[0.0], np.cumsum(sample)])
            peak = np.maximum.accumulate(curve)
            max_dds[s] = float((1 - curve / peak).max())
            terminals[s] = curve[-1] / eq0 - 1.0
            means[s] = float(sample.mean())
            if (curve <= ruin_level).any():
                ruined += 1

        pct = [5, 25, 50, 75, 95]
        return MonteCarloResult(
            mode=mode, n_sims=n_sims, risk_of_ruin=ruined / n_sims,
            dd_pct={f"p{p}": float(np.percentile(max_dds, p)) for p in pct}
            | {"mean": float(max_dds.mean()), "worst": float(max_dds.max())},
            terminal_return={f"p{p}": float(np.percentile(terminals, p)) for p in pct}
            | {"mean": float(terminals.mean())},
            expectancy_ci=(float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))),
            raw_max_dd_pct=max_dds, raw_terminal=terminals,
        )
