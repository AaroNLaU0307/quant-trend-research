"""TradeManager FSM：保本(2R/1.618先到)、保本后追踪(只收紧)、hybrid TP、退出归类。"""
import pandas as pd
import pytest

from smc_mtf.config import StrategyConfig
from smc_mtf.instrument import get_default_instrument
from smc_mtf.positions import Position, PositionState
from smc_mtf.trade_manager import TradeContext, TradeManager

XAU = get_default_instrument("XAUUSD")  # tick 0.01, comm 3.5, base_spread 2.0pip(=0.2), mpp=100


def mk_pos(direction="long", entry=100.0, risk_distance=1.0, ext_be=103.0, ext_tp=110.0):
    sl = entry - risk_distance if direction == "long" else entry + risk_distance
    return Position(
        symbol="XAUUSD", direction=direction, entry_ts=pd.Timestamp("2024-06-03", tz="UTC"),
        entry_index=0, entry_price=entry, lots=1.0, sl_price=sl, initial_sl_price=sl,
        risk_distance=risk_distance, risk_money=risk_distance * XAU.money_per_price_unit_per_lot,
        money_per_point=XAU.money_per_price_unit_per_lot, ext_be=ext_be, ext_tp=ext_tp,
    )


def test_be_trigger_nearer_anchor_and_stop_price():
    tm = TradeManager(StrategyConfig.default())
    pos = mk_pos(entry=100.0, risk_distance=1.0, ext_be=103.0)  # 2R=102 < ext 103 → 触发=102
    assert tm.be_trigger_price(pos) == pytest.approx(102.0)
    # MFE 未达 → 不保本
    pos.update_excursion(bar_high=101.5, bar_low=100.0)
    tm.manage(pos, TradeContext(), XAU)
    assert pos.be_done is False
    # MFE 达 102 → 保本，SL = entry + 1tick(0.01) + fee(0.07+0.2=0.27) = 100.28
    pos.update_excursion(bar_high=102.1, bar_low=101.0)
    tm.manage(pos, TradeContext(), XAU)
    assert pos.be_done is True and pos.state == PositionState.TRAILING
    assert pos.sl_price == pytest.approx(100.28)


def test_be_uses_1618_when_nearer():
    tm = TradeManager(StrategyConfig.default())
    pos = mk_pos(entry=100.0, risk_distance=1.0, ext_be=101.5)  # ext 101.5 < 2R 102 → 触发=101.5
    assert tm.be_trigger_price(pos) == pytest.approx(101.5)


def test_trailing_only_after_be_and_monotonic():
    tm = TradeManager(StrategyConfig.default())  # trailing_mode=m5_swing, trail_only_after_be=True
    pos = mk_pos(entry=100.0, risk_distance=1.0)
    ctx = TradeContext(m5_swing_low=100.9)
    # 保本前：追踪不启动 → SL 不变
    pos.update_excursion(101.0, 100.0)
    tm.manage(pos, ctx, XAU)
    assert pos.sl_price == pytest.approx(99.0)
    # 触发保本后：追踪到 swing_low-1tick=100.89（> BE 100.28）→ 收紧，trailed=True
    pos.update_excursion(102.5, 101.0)
    tm.manage(pos, ctx, XAU)
    assert pos.sl_price == pytest.approx(100.89) and pos.trailed is True
    # 给一个更低的 swing → 不放松
    tm.manage(pos, TradeContext(m5_swing_low=100.0), XAU)
    assert pos.sl_price == pytest.approx(100.89)


def test_hybrid_tp_takes_nearer():
    tm = TradeManager(StrategyConfig.default())  # tp_mode=hybrid
    pos = mk_pos(ext_tp=110.0)
    assert tm.compute_tp(pos, TradeContext(liquidity_long=108.0)) == pytest.approx(108.0)
    assert tm.compute_tp(pos, TradeContext(liquidity_long=115.0)) == pytest.approx(110.0)
    assert tm.compute_tp(pos, TradeContext(liquidity_long=None)) == pytest.approx(110.0)


def test_tp_modes_fixed_and_liquidity():
    cfg_fixed = StrategyConfig.default().override(**{"exit.tp_mode": "fixed_4236"})
    cfg_liq = StrategyConfig.default().override(**{"exit.tp_mode": "liquidity_only"})
    pos = mk_pos(ext_tp=110.0)
    assert TradeManager(cfg_fixed).compute_tp(pos, TradeContext(liquidity_long=108.0)) == pytest.approx(110.0)
    assert TradeManager(cfg_liq).compute_tp(pos, TradeContext(liquidity_long=108.0)) == pytest.approx(108.0)


def test_tp_guard_ignores_wrong_side_liquidity():
    """回归：TP 必须在盈利方向之外；错侧流动性被忽略（防亏损 tp 退出）。"""
    tm = TradeManager(StrategyConfig.default())  # hybrid
    # 多头进场100，流动性98(<进场，错侧) → 忽略 → 退回 ext_tp=110（高于进场）
    long_pos = mk_pos(direction="long", entry=100.0, ext_tp=110.0)
    assert tm.compute_tp(long_pos, TradeContext(liquidity_long=98.0)) == pytest.approx(110.0)
    # 空头进场100，流动性102(>进场，错侧) → 忽略 → 退回 ext_tp=90（低于进场）
    short_pos = mk_pos(direction="short", entry=100.0, ext_be=97.0, ext_tp=90.0)
    assert tm.compute_tp(short_pos, TradeContext(liquidity_short=102.0)) == pytest.approx(90.0)


def test_stop_exit_reason_classification():
    tm = TradeManager(StrategyConfig.default())
    pos = mk_pos()
    assert tm.stop_exit_reason(pos) == "stop"          # 未保本
    pos.be_done = True
    assert tm.stop_exit_reason(pos) == "be_stop"       # 保本未追踪
    pos.trailed = True
    assert tm.stop_exit_reason(pos) == "trail_stop"    # 已追踪


def test_short_side_be_and_trail():
    tm = TradeManager(StrategyConfig.default())
    pos = mk_pos(direction="short", entry=100.0, risk_distance=1.0, ext_be=97.0)  # 2R=98 nearer
    assert tm.be_trigger_price(pos) == pytest.approx(98.0)
    pos.update_excursion(bar_high=100.0, bar_low=97.9)  # MFE(空头=低点) 达 98
    # 无摆动参考 → 仅保本：SL = entry - buffer - fee = 99.72
    tm.manage(pos, TradeContext(), XAU)
    assert pos.be_done and pos.sl_price == pytest.approx(99.72)
    # 再给一个更紧的摆动高 99.1 → 追踪收紧到 99.11（空头取 min）
    tm.manage(pos, TradeContext(m5_swing_high=99.1), XAU)
    assert pos.sl_price == pytest.approx(99.11) and pos.trailed is True
