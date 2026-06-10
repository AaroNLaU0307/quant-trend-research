"""
analytics.py —— §11 绩效与统计有效性
=======================================
口径要点：
  - **期望值** 以 R 和货币两种口径给出，并带 **标准误 + bootstrap 置信区间**，同时报 N。
  - 高 R 趋势系统成交少 → **N 太小显式警告**（pooled N < low_confidence_min_trades）。
  - 盈利因子 / 胜率 / 平均盈亏R / Sharpe / Sortino / Calmar / 最大回撤 / 恢复因子 /
    R 分布直方图。
  - 提供 holdout 切分（按时间），用于报一段从不调参的样本外结果。

注意：Sharpe/Sortino/Calmar 由权益曲线的日度收益估计（年化 252）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import StrategyConfig

_ANNUAL = 252.0


@dataclass
class PerfReport:
    n_trades: int
    win_rate: float
    expectancy_r: float
    expectancy_r_se: float
    expectancy_r_ci: Tuple[float, float]
    expectancy_money: float
    expectancy_money_ci: Tuple[float, float]
    profit_factor: float
    avg_win_r: float
    avg_loss_r: float
    payoff_ratio: float
    net_profit: float
    gross_profit: float
    gross_loss: float
    total_costs: float
    max_drawdown_pct: float
    max_drawdown_money: float
    recovery_factor: float
    sharpe: float
    sortino: float
    calmar: float
    r_hist_edges: List[float]
    r_hist_counts: List[int]
    low_confidence: bool
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        d = dict(self.__dict__)
        d["expectancy_r_ci"] = list(self.expectancy_r_ci)
        d["expectancy_money_ci"] = list(self.expectancy_money_ci)
        return d

    def format(self) -> str:
        lo, hi = self.expectancy_r_ci
        mlo, mhi = self.expectancy_money_ci
        lines = [
            f"N trades            : {self.n_trades}"
            + ("   [LOW CONFIDENCE: N too small]" if self.low_confidence else ""),
            f"Win rate            : {self.win_rate:6.1%}",
            f"Expectancy (R)      : {self.expectancy_r:+.3f} R  "
            f"(SE {self.expectancy_r_se:.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}])",
            f"Expectancy (money)  : {self.expectancy_money:+,.2f}  "
            f"(95% CI [{mlo:+,.2f}, {mhi:+,.2f}])",
            f"Profit factor       : {self.profit_factor:.2f}",
            f"Avg win / loss (R)  : {self.avg_win_r:+.2f} / {self.avg_loss_r:+.2f}  "
            f"(payoff {self.payoff_ratio:.2f})",
            f"Net / Gross P / L    : {self.net_profit:+,.2f} / "
            f"{self.gross_profit:,.2f} / {self.gross_loss:,.2f}",
            f"Total costs         : {self.total_costs:,.2f}",
            f"Max drawdown        : {self.max_drawdown_pct:.1%} ({self.max_drawdown_money:,.2f})",
            f"Recovery factor     : {self.recovery_factor:.2f}",
            f"Sharpe / Sortino    : {self.sharpe:.2f} / {self.sortino:.2f}",
            f"Calmar              : {self.calmar:.2f}",
        ]
        if self.notes:
            lines.append("Notes: " + "; ".join(self.notes))
        return "\n".join(lines)


class Analytics:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    # ------------------------------------------------------------------ #
    def report(self, trade_log: pd.DataFrame,
               equity_curve: Optional[pd.DataFrame] = None,
               n_boot: int = 10_000) -> PerfReport:
        notes: List[str] = []
        n = len(trade_log)
        low_conf = n < self.cfg.backtest.low_confidence_min_trades
        if low_conf:
            notes.append(f"pooled N={n} < {self.cfg.backtest.low_confidence_min_trades} → 低置信")

        if n == 0:
            return self._empty_report(notes)

        r = trade_log["realized_r"].to_numpy(dtype=float)
        r = r[~np.isnan(r)]
        pnl = trade_log["realized_pnl"].to_numpy(dtype=float)

        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        win_rate = len(wins) / n
        gross_profit = float(wins.sum())
        gross_loss = float(losses.sum())
        net = float(pnl.sum())
        profit_factor = gross_profit / abs(gross_loss) if gross_loss != 0 else float("inf")

        r_wins = r[r > 0]; r_losses = r[r < 0]
        avg_win_r = float(r_wins.mean()) if len(r_wins) else 0.0
        avg_loss_r = float(r_losses.mean()) if len(r_losses) else 0.0
        payoff = abs(avg_win_r / avg_loss_r) if avg_loss_r != 0 else float("inf")

        exp_r = float(r.mean()) if len(r) else float("nan")
        exp_r_se = float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else float("nan")
        exp_r_ci = self._bootstrap_ci(r, n_boot)
        exp_money = float(pnl.mean())
        exp_money_ci = self._bootstrap_ci(pnl, n_boot)

        total_costs = float((trade_log["commission"] + trade_log["swap"].abs()
                             + trade_log["spread_cost"]).sum())

        dd_pct, dd_money = self._max_drawdown(equity_curve)
        recovery = net / dd_money if dd_money > 0 else float("inf")
        sharpe, sortino = self._sharpe_sortino(equity_curve)
        calmar = self._calmar(equity_curve, dd_pct)

        edges, counts = self._r_histogram(r)

        return PerfReport(
            n_trades=n, win_rate=win_rate,
            expectancy_r=exp_r, expectancy_r_se=exp_r_se, expectancy_r_ci=exp_r_ci,
            expectancy_money=exp_money, expectancy_money_ci=exp_money_ci,
            profit_factor=profit_factor, avg_win_r=avg_win_r, avg_loss_r=avg_loss_r,
            payoff_ratio=payoff, net_profit=net, gross_profit=gross_profit,
            gross_loss=gross_loss, total_costs=total_costs,
            max_drawdown_pct=dd_pct, max_drawdown_money=dd_money, recovery_factor=recovery,
            sharpe=sharpe, sortino=sortino, calmar=calmar,
            r_hist_edges=edges, r_hist_counts=counts,
            low_confidence=low_conf, notes=notes,
        )

    # ------------------------------------------------------------------ #
    # 跨品种汇总 / 分品种
    # ------------------------------------------------------------------ #
    def per_symbol(self, trade_log: pd.DataFrame,
                   equity_curves: Optional[Dict[str, pd.DataFrame]] = None
                   ) -> Dict[str, PerfReport]:
        out: Dict[str, PerfReport] = {}
        for sym, grp in trade_log.groupby("symbol"):
            eq = equity_curves.get(sym) if equity_curves else None
            out[sym] = self.report(grp, eq)
        return out

    # ------------------------------------------------------------------ #
    # holdout 切分（按入场时间；后 frac 为永不调参的样本外）
    # ------------------------------------------------------------------ #
    @staticmethod
    def split_holdout(trade_log: pd.DataFrame, frac: float
                      ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if trade_log.empty or frac <= 0:
            return trade_log, trade_log.iloc[0:0]
        cut = trade_log["entry_ts"].quantile(1 - frac)
        is_df = trade_log[trade_log["entry_ts"] <= cut]
        oos_df = trade_log[trade_log["entry_ts"] > cut]
        return is_df, oos_df

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _bootstrap_ci(self, x: np.ndarray, n_boot: int,
                      alpha: float = 0.05) -> Tuple[float, float]:
        if len(x) < 2:
            return (float("nan"), float("nan"))
        rng = np.random.default_rng(self.cfg.backtest.seed)
        means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
        lo = float(np.percentile(means, 100 * alpha / 2))
        hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
        return (lo, hi)

    @staticmethod
    def _max_drawdown(eq: Optional[pd.DataFrame]) -> Tuple[float, float]:
        if eq is None or eq.empty or "equity" not in eq.columns:
            return (0.0, 0.0)
        e = eq["equity"].to_numpy(dtype=float)
        peak = np.maximum.accumulate(e)
        dd_money = float((peak - e).max())
        dd_pct = float((1 - e / peak).max()) if (peak > 0).all() else 0.0
        return (dd_pct, dd_money)

    @staticmethod
    def _daily_returns(eq: Optional[pd.DataFrame]) -> Optional[np.ndarray]:
        if eq is None or eq.empty or "equity" not in eq.columns:
            return None
        daily = eq["equity"].resample("1D").last().dropna()
        if len(daily) < 3:
            return None
        return daily.pct_change().dropna().to_numpy()

    def _sharpe_sortino(self, eq: Optional[pd.DataFrame]) -> Tuple[float, float]:
        rets = self._daily_returns(eq)
        if rets is None or len(rets) < 2 or rets.std(ddof=1) == 0:
            sharpe = 0.0
        else:
            sharpe = float(rets.mean() / rets.std(ddof=1) * np.sqrt(_ANNUAL))
        if rets is None:
            return (sharpe, 0.0)
        downside = rets[rets < 0]
        if len(downside) < 2 or downside.std(ddof=1) == 0:
            sortino = 0.0
        else:
            sortino = float(rets.mean() / downside.std(ddof=1) * np.sqrt(_ANNUAL))
        return (sharpe, sortino)

    @staticmethod
    def _calmar(eq: Optional[pd.DataFrame], dd_pct: float) -> float:
        if eq is None or eq.empty or dd_pct <= 0:
            return 0.0
        e = eq["equity"]
        years = max((e.index[-1] - e.index[0]).days / 365.25, 1e-9)
        cagr = (e.iloc[-1] / e.iloc[0]) ** (1 / years) - 1 if e.iloc[0] > 0 else 0.0
        return float(cagr / dd_pct)

    @staticmethod
    def _r_histogram(r: np.ndarray, bins: int = 21) -> Tuple[List[float], List[int]]:
        if len(r) == 0:
            return ([], [])
        rng = max(abs(float(r.min())), abs(float(r.max())), 1.0)
        counts, edges = np.histogram(r, bins=bins, range=(-rng, rng))
        return (edges.tolist(), counts.tolist())

    def _empty_report(self, notes: List[str]) -> PerfReport:
        notes.append("无成交：无法评估期望值")
        nan = float("nan")
        return PerfReport(
            0, nan, nan, nan, (nan, nan), nan, (nan, nan), nan, nan, nan, nan,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [], [], True, notes,
        )
