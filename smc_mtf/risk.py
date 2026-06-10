"""
risk.py —— §7 RiskManager：动态手数 + 组合/相关组上限 + 熔断（含冲突裁决）
============================================================================
裁决优先级（拒绝早返回）：
  1. 日熔断（当日已实现亏损达 max_daily_loss）→ 拒绝。
  2. 连亏熔断（达 max_consecutive_losses）→ STOP 拒绝 / REDUCE 降档。
  3. 单笔风险 = risk_per_trade × 已实现权益。
  4. 组合总风险：受 max_portfolio_risk 约束 → 不足以容纳则按剩余预算缩减手数。
  5. 相关组：同向合计风险受 max_corr_group_risk 约束 → 同样缩减。
  6. 反解手数并取整、夹 [min_lot, max_lot] 与 max_lots_per_trade；不足最小手数 → 拒绝。
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import ConsecutiveLossAction, StrategyConfig
from .instrument import InstrumentSpec
from .portfolio import Portfolio
from .signals import Signal


@dataclass
class RiskDecision:
    accepted: bool
    lots: float
    risk_money: float       # 该笔实际名义风险（取整手数后的核对值）
    reason: str = ""


class RiskManager:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    def size(self, signal: Signal, instrument: InstrumentSpec,
             portfolio: Portfolio) -> RiskDecision:
        rc = self.cfg.risk
        equity = portfolio.balance

        # 1) 日熔断
        if portfolio.daily_loss_halted():
            return RiskDecision(False, 0.0, 0.0, "daily_loss_halt")

        # 2) 连亏熔断
        risk_frac = rc.risk_per_trade
        if portfolio.consecutive_loss_halted():
            if rc.consecutive_loss_action == ConsecutiveLossAction.STOP:
                return RiskDecision(False, 0.0, 0.0, "consecutive_loss_halt")
            risk_frac *= rc.consecutive_reduce_factor   # REDUCE 降档

        # 3) 单笔风险预算
        risk_money = risk_frac * equity

        # 4) 组合总风险上限
        remaining_port = rc.max_portfolio_risk * equity - portfolio.open_risk_money()
        if remaining_port <= 0:
            return RiskDecision(False, 0.0, 0.0, "portfolio_risk_full")
        risk_money = min(risk_money, remaining_port)

        # 5) 相关组同向上限
        group = portfolio.group_of(instrument.symbol)
        if group is not None:
            remaining_grp = rc.max_corr_group_risk * equity - \
                portfolio.group_dir_risk_money(group, signal.direction)
            if remaining_grp <= 0:
                return RiskDecision(False, 0.0, 0.0, "corr_group_full")
            risk_money = min(risk_money, remaining_grp)

        # 6) 反解手数 + 取整 + 上限
        lots_raw = instrument.lots_for_risk(risk_money, signal.risk_distance)
        lots_raw = min(lots_raw, rc.max_lots_per_trade)   # 手数合理性硬顶（防 SL 极小爆仓）
        lots = instrument.round_lot(lots_raw)
        if lots <= 0:
            return RiskDecision(False, 0.0, 0.0, "below_min_lot")

        actual_risk = instrument.risk_money_at_stop(signal.risk_distance, lots)
        return RiskDecision(True, lots, actual_risk, "ok")
