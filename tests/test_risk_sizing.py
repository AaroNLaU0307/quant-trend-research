"""
§12.4.3 成本与手数：给定 SL 距离断言手数与风险吻合；并覆盖组合/相关组上限与熔断裁决。
"""
import pandas as pd
import pytest

from smc_mtf.config import EntryMode, StrategyConfig
from smc_mtf.instrument import get_default_instrument
from smc_mtf.portfolio import Portfolio
from smc_mtf.positions import ClosedTrade, Position, PositionState
from smc_mtf.risk import RiskManager
from smc_mtf.signals import Signal


def mk_signal(direction: str, risk_distance: float) -> Signal:
    return Signal(
        direction=direction, poi=None, mss=None, trigger_index=0,
        trigger_ts=pd.Timestamp("2024-06-03 10:00", tz="UTC"),
        entry_mode=EntryMode.MARKET_ON_FVG, entry_ref_price=100.0, is_pending=False,
        sl_price=0.0, fvg_zone=(0.0, 0.0), risk_distance=risk_distance,
        ext_be=0.0, ext_tp=0.0, atr_at_trigger=1.0,
    )


def mk_open_pos(symbol, direction, entry, sl, lots, mpp) -> Position:
    return Position(
        symbol=symbol, direction=direction, entry_ts=pd.Timestamp("2024-06-03", tz="UTC"),
        entry_index=0, entry_price=entry, lots=lots, sl_price=sl, initial_sl_price=sl,
        risk_distance=abs(entry - sl), risk_money=abs(entry - sl) * mpp * lots,
        money_per_point=mpp, ext_be=0.0, ext_tp=0.0, state=PositionState.PRE_BE,
    )


def test_sizing_matches_risk():
    eu = get_default_instrument("EURUSD")
    pf = Portfolio(StrategyConfig.default())  # equity 100k, risk 0.5% = $500
    rm = RiskManager(StrategyConfig.default())
    # SL=25 pip → lots = 500/(0.0025*100000)=2.0；实际风险=500
    d = rm.size(mk_signal("long", 25 * eu.pip_size), eu, pf)
    assert d.accepted and d.lots == pytest.approx(2.0)
    assert d.risk_money == pytest.approx(500.0)
    # SL=50 pip → lots=1.0
    d2 = rm.size(mk_signal("long", 50 * eu.pip_size), eu, pf)
    assert d2.lots == pytest.approx(1.0)


def test_lot_sanity_cap_on_tiny_sl():
    eu = get_default_instrument("EURUSD")
    pf = Portfolio(StrategyConfig.default())
    rm = RiskManager(StrategyConfig.default())
    # SL=0.5 pip → 名义 lots=100，被 max_lots_per_trade(50) 截断
    d = rm.size(mk_signal("long", 0.5 * eu.pip_size), eu, pf)
    assert d.accepted and d.lots == pytest.approx(50.0)


def test_below_min_lot_rejected():
    eu = get_default_instrument("EURUSD")
    pf = Portfolio(StrategyConfig.default())
    rm = RiskManager(StrategyConfig.default())
    d = rm.size(mk_signal("long", 1.0), eu, pf)  # 巨大 SL → lots<min → 拒绝
    assert not d.accepted and d.reason == "below_min_lot"


def test_portfolio_risk_cap_scales_down():
    xau = get_default_instrument("XAUUSD")  # 不在相关组，便于隔离组合上限
    cfg = StrategyConfig.default()
    pf, rm = Portfolio(cfg), RiskManager(cfg)
    # 已占用 $1800 风险（max_portfolio_risk=2%→$2000，剩 $200）
    pf.open_positions.append(mk_open_pos("XAUUSD", "long", 2000.0, 1982.0, 1.0, xau.money_per_price_unit_per_lot))
    assert pf.open_risk_money() == pytest.approx(1800.0)
    # 新单 SL=5.0 价格 → 若无上限 lots=1.0；受剩余 $200 限 → lots=0.4
    d = rm.size(mk_signal("long", 5.0), xau, pf)
    assert d.accepted and d.lots == pytest.approx(0.4)
    assert d.risk_money == pytest.approx(200.0)


def test_corr_group_cap_scales_down():
    cfg = StrategyConfig.default()
    pf, rm = Portfolio(cfg), RiskManager(cfg)
    eu = get_default_instrument("EURUSD")
    gu = get_default_instrument("GBPUSD")
    # EURUSD/GBPUSD 同组，max_corr_group_risk=1%→$1000。先占 $700。
    eu_pos = mk_open_pos("EURUSD", "long", 1.1000, 1.1000 - 0.007, 1.0, eu.money_per_price_unit_per_lot)
    eu_pos.group = pf.group_of("EURUSD")
    pf.open_positions.append(eu_pos)
    assert pf.group_dir_risk_money(pf.group_of("EURUSD"), "long") == pytest.approx(700.0)
    # 新 GBPUSD 多单 SL=30pip → 受剩余组预算 $300 限 → lots=1.0（而非 1.667）
    d = rm.size(mk_signal("long", 30 * gu.pip_size), gu, pf)
    assert d.accepted and d.lots == pytest.approx(1.0)
    assert d.risk_money == pytest.approx(300.0)


def test_circuit_breakers():
    cfg = StrategyConfig.default()
    eu = get_default_instrument("EURUSD")
    rm = RiskManager(cfg)
    # 日熔断
    pf = Portfolio(cfg)
    pf.day_start_balance = 100_000.0
    pf.realized_today = -2_001.0       # < -2%
    assert rm.size(mk_signal("long", 25 * eu.pip_size), eu, pf).reason == "daily_loss_halt"
    # 连亏熔断（STOP）
    pf2 = Portfolio(cfg)
    pf2.consecutive_losses = 5
    assert rm.size(mk_signal("long", 25 * eu.pip_size), eu, pf2).reason == "consecutive_loss_halt"
    # 连亏熔断（REDUCE）：风险减半 → 手数减半
    cfg_r = cfg.override(**{"risk.consecutive_loss_action": "reduce"})
    pf3 = Portfolio(cfg_r)
    pf3.consecutive_losses = 5
    d = RiskManager(cfg_r).size(mk_signal("long", 25 * eu.pip_size), eu, pf3)
    assert d.accepted and d.lots == pytest.approx(1.0)  # 正常 2.0 的一半


def _close_trade(pf: Portfolio, win: bool, exit_ts) -> None:
    """登记一笔多头平仓：win=True → +500 盈利；False → -500 亏损。"""
    pos = mk_open_pos("EURUSD", "long", 1.10, 1.09, 1.0, 100_000.0)
    pos.update_excursion(1.10, 1.10)
    exit_price = 1.105 if win else 1.095     # 多头 +500 / -500
    t = ClosedTrade.from_position(pos, exit_ts, exit_price, "tp" if win else "stop", 0)
    pf.register_close(t, pos)


def test_consecutive_loss_breaker_resets_on_new_day():
    """5 连亏触发停摆（保护不变）→ 跨日按日复位、解除停摆（修永久停摆 bug）。"""
    pf = Portfolio(StrategyConfig.default())
    day1 = pd.Timestamp("2024-06-03 10:00", tz="UTC")
    pf.roll_day(day1)
    for _ in range(5):
        _close_trade(pf, win=False, exit_ts=day1)
    assert pf.consecutive_losses == 5
    assert pf.consecutive_loss_halted() is True            # 触发当下仍停止开仓
    pf.roll_day(pd.Timestamp("2024-06-04 10:00", tz="UTC"))  # 跨日
    assert pf.consecutive_losses == 0
    assert pf.consecutive_loss_halted() is False           # 解除停摆


def test_consecutive_loss_breaker_resets_on_win():
    """保留原有"出现盈利交易即归零"路径。"""
    pf = Portfolio(StrategyConfig.default())
    day = pd.Timestamp("2024-06-05 10:00", tz="UTC")
    pf.roll_day(day)
    for _ in range(3):
        _close_trade(pf, win=False, exit_ts=day)
    assert pf.consecutive_losses == 3
    _close_trade(pf, win=True, exit_ts=day)
    assert pf.consecutive_losses == 0


def test_consecutive_loss_reset_daily_switch_off_keeps_halt():
    """关闭按日复位 → 跨日仍停摆（验证开关生效、且不是无条件清零）。"""
    cfg = StrategyConfig.default().override(**{"risk.consecutive_loss_reset_daily": False})
    pf = Portfolio(cfg)
    pf.roll_day(pd.Timestamp("2024-06-03 10:00", tz="UTC"))
    for _ in range(5):
        _close_trade(pf, win=False, exit_ts=pd.Timestamp("2024-06-03 11:00", tz="UTC"))
    assert pf.consecutive_loss_halted() is True
    pf.roll_day(pd.Timestamp("2024-06-04 10:00", tz="UTC"))
    assert pf.consecutive_loss_halted() is True            # 关复位 → 跨日不解除
