"""
portfolio.py —— 账户与持仓账本（供 RiskManager 读取、Backtester 维护）
========================================================================
跟踪：已实现权益(balance)、在场持仓、当日已实现盈亏与日初权益（日熔断用）、
连亏计数（连亏熔断用）、相关组归属、权益峰值（回撤用）。

口径裁决：手数/风险按 **已实现权益**（balance）计；不把浮盈计入 sizing（保守）。
"""
from __future__ import annotations

from typing import List, Optional

import pandas as pd

from .config import StrategyConfig
from .positions import ClosedTrade, Position


class Portfolio:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg
        self.initial_equity: float = cfg.backtest.initial_equity
        self.balance: float = self.initial_equity        # 已实现权益
        self.open_positions: List[Position] = []
        self.closed_trades: List[ClosedTrade] = []
        self.peak_balance: float = self.balance
        self.max_drawdown: float = 0.0
        # 当日统计（日熔断）
        self._day: Optional[pd.Timestamp] = None
        self.day_start_balance: float = self.balance
        self.realized_today: float = 0.0
        # 连亏熔断
        self.consecutive_losses: int = 0

    # ------------------------------------------------------------------ #
    # 日界处理
    # ------------------------------------------------------------------ #
    def roll_day(self, ts: pd.Timestamp) -> None:
        day = ts.normalize()
        if self._day is None or day != self._day:
            self._day = day
            self.day_start_balance = self.balance
            self.realized_today = 0.0
            # 连亏熔断按日复位（与日内亏损熔断对称）：新交易日清零计数、解除停摆。
            # 修复永久停摆 bug —— 否则停摆后不再开仓→无盈利→计数永不归零→自锁死。
            if self.cfg.risk.consecutive_loss_reset_daily:
                self.consecutive_losses = 0

    # ------------------------------------------------------------------ #
    # 相关组 / 风险查询
    # ------------------------------------------------------------------ #
    def group_of(self, symbol: str) -> Optional[str]:
        for name, members in self.cfg.risk.correlation_groups.items():
            if symbol in members:
                return name
        return None

    def open_risk_money(self) -> float:
        return sum(p.risk_money_now() for p in self.open_positions)

    def group_dir_risk_money(self, group: str, direction: str) -> float:
        return sum(
            p.risk_money_now() for p in self.open_positions
            if p.group == group and p.direction == direction
        )

    def has_open(self, symbol: str) -> bool:
        return any(p.symbol == symbol for p in self.open_positions)

    # ------------------------------------------------------------------ #
    # 登记开/平仓
    # ------------------------------------------------------------------ #
    def register_open(self, pos: Position) -> None:
        self.open_positions.append(pos)

    def register_close(self, trade: ClosedTrade, pos: Position) -> None:
        self.open_positions = [p for p in self.open_positions if p is not pos]
        self.closed_trades.append(trade)
        self.balance += trade.realized_pnl
        self.realized_today += trade.realized_pnl
        # 连亏计数
        if trade.realized_pnl < 0:
            self.consecutive_losses += 1
        elif trade.realized_pnl > 0:
            self.consecutive_losses = 0
        # 回撤（按已实现权益）
        self.peak_balance = max(self.peak_balance, self.balance)
        dd = (self.peak_balance - self.balance) / self.peak_balance if self.peak_balance > 0 else 0.0
        self.max_drawdown = max(self.max_drawdown, dd)

    # ------------------------------------------------------------------ #
    # 熔断查询
    # ------------------------------------------------------------------ #
    def daily_loss_halted(self) -> bool:
        limit = self.cfg.risk.max_daily_loss * self.day_start_balance
        return self.realized_today <= -limit

    def consecutive_loss_halted(self) -> bool:
        return self.consecutive_losses >= self.cfg.risk.max_consecutive_losses

    def floating_pnl(self, mark_prices: dict) -> float:
        """按给定 mark 价计算浮动盈亏（权益曲线/回撤用，不用于 sizing）。
        点差已含于不利成交价（entry_fill）→ 此处不再减 spread_cost，与已实现净额口径一致
        （否则在场持仓的浮动权益会重复计一次进场端点差）。"""
        total = 0.0
        for p in self.open_positions:
            mp = mark_prices.get(p.symbol)
            if mp is not None:
                total += p.gross_pnl(mp) - (p.commission + p.swap)
        return total
