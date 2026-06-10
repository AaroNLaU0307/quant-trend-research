"""
positions.py —— 持仓与成交记录数据结构（被 risk / trade_manager / portfolio 共享）
====================================================================================
Position：在场持仓（带 FSM 状态、MAE/MFE、成本累计）。
ClosedTrade：§11.1 完整 trade log 记录（含初始R/实现R、各项成本、退出原因）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple

import pandas as pd


class PositionState(str, Enum):
    PRE_BE = "pre_be"          # 未保本
    TRAILING = "trailing"      # 保本后结构性追踪


@dataclass
class Position:
    symbol: str
    direction: str             # 'long' / 'short'
    entry_ts: pd.Timestamp
    entry_index: int
    entry_price: float         # 实际成交价（含点差/滑点）
    lots: float
    sl_price: float
    initial_sl_price: float
    risk_distance: float       # 初始 |entry - initial_sl|（价格）
    risk_money: float          # 初始货币风险（含成本影响前的名义风险）
    money_per_point: float     # 每 1.0 价格、每手货币价值（成交时快照）
    ext_be: float              # 1.618 延伸（保本锚点之一）
    ext_tp: float              # 4.236 延伸（核心止盈）
    tp_price: Optional[float] = None
    state: PositionState = PositionState.PRE_BE
    be_done: bool = False
    trailed: bool = False       # 追踪是否曾把 SL 推过保本位（用于区分 be_stop/trail_stop）
    group: Optional[str] = None
    entry_reason: str = ""
    poi_zone: Optional[Tuple[float, float]] = None   # 入场所依 POI 的 discount/premium 价带（核对用）
    # 成本累计（货币）
    commission: float = 0.0
    swap: float = 0.0
    spread_cost: float = 0.0
    # 极值追踪（价格）
    mfe_price: float = field(default=float("nan"))   # 最有利价
    mae_price: float = field(default=float("nan"))   # 最不利价

    # ------------------------------------------------------------------ #
    def signed(self) -> int:
        return 1 if self.direction == "long" else -1

    def risk_money_now(self) -> float:
        """当前在场风险（潜在亏损至现 SL）。保本后通常 ≤0 → 计 0。"""
        adverse = (self.entry_price - self.sl_price) if self.direction == "long" \
            else (self.sl_price - self.entry_price)
        return max(0.0, adverse) * self.money_per_point * self.lots

    def update_excursion(self, bar_high: float, bar_low: float) -> None:
        fav = bar_high if self.direction == "long" else bar_low
        adv = bar_low if self.direction == "long" else bar_high
        if pd.isna(self.mfe_price):
            self.mfe_price, self.mae_price = fav, adv
        else:
            if self.direction == "long":
                self.mfe_price = max(self.mfe_price, fav)
                self.mae_price = min(self.mae_price, adv)
            else:
                self.mfe_price = min(self.mfe_price, fav)
                self.mae_price = max(self.mae_price, adv)

    def gross_pnl(self, exit_price: float) -> float:
        return (exit_price - self.entry_price) * self.signed() * self.money_per_point * self.lots


@dataclass
class ClosedTrade:
    """§11.1 trade log 记录。"""
    symbol: str
    direction: str
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    entry_price: float
    exit_price: float
    lots: float
    entry_reason: str          # 入场依据（POI/触发）
    exit_reason: str           # be_stop / trail_stop / stop / tp / time / eod
    initial_risk_money: float  # 初始货币风险（1R 的货币口径）
    realized_pnl: float        # 净盈亏（已扣全部成本）
    realized_r: float          # 实现R = 净盈亏 / 初始风险
    mae_price: float
    mfe_price: float
    mae_r: float               # 最大不利波动（R）
    mfe_r: float               # 最大有利波动（R）
    commission: float
    swap: float
    spread_cost: float
    nights: int
    initial_sl_price: float = float("nan")    # 初始结构止损价（核对 SL 是否在结构位）
    final_sl_price: float = float("nan")      # 出场时的止损价（trail_stop 时=被跌破/升破的已确认摆动∓tick）
    poi_zone_low: float = float("nan")        # 入场 POI 价带下沿（核对是否在 discount 区）
    poi_zone_high: float = float("nan")

    @staticmethod
    def from_position(pos: Position, exit_ts, exit_price, exit_reason, nights: int) -> "ClosedTrade":
        # 点差只计一次：不利成交价（execution.entry_fill/exit_fill 的半点差）已把完整点差计入
        # gross_pnl。净额只再扣佣金/swap；spread_cost 仅作透明披露（已含于成交价），不可在此再减
        # 一次——否则每个 round-turn 会被重复扣一个点差（保守偏差，低估净值）。
        gross = pos.gross_pnl(exit_price)
        net = gross - pos.commission - pos.swap
        r0 = pos.risk_money if pos.risk_money > 0 else float("nan")
        mpp_lots = pos.money_per_point * pos.lots
        sgn = pos.signed()
        mfe_money = (pos.mfe_price - pos.entry_price) * sgn * mpp_lots
        mae_money = (pos.mae_price - pos.entry_price) * sgn * mpp_lots
        return ClosedTrade(
            symbol=pos.symbol, direction=pos.direction,
            entry_ts=pos.entry_ts, exit_ts=exit_ts,
            entry_price=pos.entry_price, exit_price=exit_price, lots=pos.lots,
            entry_reason=pos.entry_reason, exit_reason=exit_reason,
            initial_risk_money=r0, realized_pnl=net,
            realized_r=(net / r0) if r0 and not pd.isna(r0) else float("nan"),
            mae_price=pos.mae_price, mfe_price=pos.mfe_price,
            mae_r=(mae_money / r0) if r0 and not pd.isna(r0) else float("nan"),
            mfe_r=(mfe_money / r0) if r0 and not pd.isna(r0) else float("nan"),
            commission=pos.commission, swap=pos.swap, spread_cost=pos.spread_cost,
            nights=nights,
            initial_sl_price=pos.initial_sl_price,
            final_sl_price=pos.sl_price,
            poi_zone_low=(pos.poi_zone[0] if pos.poi_zone else float("nan")),
            poi_zone_high=(pos.poi_zone[1] if pos.poi_zone else float("nan")),
        )
