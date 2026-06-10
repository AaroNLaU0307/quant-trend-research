"""
端到端 *交易生命周期*：直接驱动 Backtester 的开仓→管理→平仓路径（绕过信号链的稀有性），
验证 执行/风控/出场/账本 的集成在 TP / SL / 保本 三种退出下都正确闭合。
"""
import pandas as pd
import pytest

from smc_mtf.backtester import Backtester
from smc_mtf.config import EntryMode, StrategyConfig
from smc_mtf.instrument import get_default_instrument
from smc_mtf.portfolio import Portfolio
from smc_mtf.signals import Signal
from smc_mtf.trade_manager import TradeContext

INST = get_default_instrument("XAUUSD")  # mpp=100, spread base 2pip(half=0.1 价格), comm 3.5/边
TS = pd.Timestamp("2024-06-03 13:00", tz="UTC")


def _signal(entry_ref=100.0, sl=99.0, ext_be=103.0, ext_tp=110.0) -> Signal:
    return Signal(
        direction="long", poi=None, mss=None, trigger_index=0, trigger_ts=TS,
        entry_mode=EntryMode.MARKET_ON_FVG, entry_ref_price=entry_ref, is_pending=False,
        sl_price=sl, fvg_zone=(99.0, 100.0), risk_distance=abs(entry_ref - sl),
        ext_be=ext_be, ext_tp=ext_tp, atr_at_trigger=0.5, reason="lifecycle_test",
    )


def _open(bt, pf):
    bt._open_from_signal(pf, INST, _signal(), TS, 0, 100.0, TradeContext(), {"n_risk_reject": 0})
    assert len(pf.open_positions) == 1
    return pf.open_positions[0]


def test_open_then_tp():
    cfg = StrategyConfig.default()
    bt = Backtester(cfg)
    pf = Portfolio(cfg)
    pos = _open(bt, pf)
    assert pos.lots > 0 and pos.entry_price == pytest.approx(100.1)  # +半点差
    assert pos.commission > 0 and pos.spread_cost > 0
    assert pos.tp_price == pytest.approx(110.0)  # hybrid 无流动性 → 4.236 延伸

    # 一根冲到 TP 上方的 K线 → 以 TP 平仓
    bt._manage_open(pf, INST, TS, 1, o=106.0, h=111.0, l=105.5, c=109.0, ctx=TradeContext())
    assert len(pf.open_positions) == 0 and len(pf.closed_trades) == 1
    t = pf.closed_trades[0]
    assert t.exit_reason == "tp" and t.realized_pnl > 0
    assert t.nights == 0 and t.swap == 0.0  # 同日平仓 → 无跨夜计息
    assert t.mfe_r > 1.0                     # 冲到 TP，MFE 远大于 1R
    # 账本闭合
    assert pf.balance == pytest.approx(cfg.backtest.initial_equity + t.realized_pnl)


def test_open_then_stop():
    cfg = StrategyConfig.default()
    bt, pf = Backtester(cfg), Portfolio(cfg)
    pos = _open(bt, pf)
    r0 = pos.risk_money
    bt._manage_open(pf, INST, TS, 1, o=99.5, h=99.6, l=98.0, c=98.5, ctx=TradeContext())
    t = pf.closed_trades[0]
    assert t.exit_reason == "stop" and t.realized_pnl < 0
    # 亏损约 1R（含成本略大于 1R）
    assert t.realized_r < 0 and t.realized_r == pytest.approx(t.realized_pnl / r0)
    assert pf.balance == pytest.approx(cfg.backtest.initial_equity + t.realized_pnl)


def test_open_breakeven_then_be_stop():
    cfg = StrategyConfig.default()
    bt, pf = Backtester(cfg), Portfolio(cfg)
    pos = _open(bt, pf)
    entry = pos.entry_price
    # 一根冲到 2R 以上（2R≈entry+2*risk）但收回 → 触发保本，SL 移至 entry+buffer+fee
    two_r_plus = entry + 3 * pos.risk_distance
    bt._manage_open(pf, INST, TS, 1, o=entry + 0.2, h=two_r_plus, l=entry + 0.1, c=entry + 0.3,
                    ctx=TradeContext())
    assert len(pf.open_positions) == 1  # 未触 SL/TP，仅更新到保本
    assert pos.be_done is True and pos.sl_price > entry  # 保本位高于进场
    be_sl = pos.sl_price
    # 下一根回落触及保本位 → be_stop 平仓
    bt._manage_open(pf, INST, TS, 2, o=entry + 0.05, h=entry + 0.1, l=be_sl - 0.2, c=be_sl - 0.1,
                    ctx=TradeContext())
    t = pf.closed_trades[0]
    assert t.exit_reason == "be_stop"
    # 保本退出：净盈亏接近 0（|R| 远小于 1）
    assert abs(t.realized_r) < 0.5
    assert pf.balance == pytest.approx(cfg.backtest.initial_equity + t.realized_pnl)


def test_costs_accumulated_both_sides():
    cfg = StrategyConfig.default()
    bt, pf = Backtester(cfg), Portfolio(cfg)
    pos = _open(bt, pf)
    entry_comm = pos.commission
    bt._manage_open(pf, INST, TS, 1, o=106.0, h=111.0, l=105.5, c=109.0, ctx=TradeContext())
    t = pf.closed_trades[0]
    # 进出场各计一次佣金/点差 → 平仓后约为开仓时的两倍
    assert t.commission == pytest.approx(2 * entry_comm)
    assert t.commission > 0 and t.spread_cost > 0


def test_net_charges_spread_once():
    """回归（点差双重计费缺陷）：点差只应被计一次。

    不利成交价（execution.entry_fill/exit_fill 的半点差）已把完整点差计入毛盈亏；
    净额不得在成交价之外再减一次 spread_cost。

    已知单笔（XAUUSD，TS=ny 时段乘子 1.0，slippage=0）：
      raw 100.0 → 110.0；进场不利成交 100.1、出场不利成交 109.9。
      正确净额 = 原始毛盈亏 − 一个完整点差 − 佣金 − swap（同日 → swap=0）。
    缺陷曾在成交价之外又减一次 spread_cost → 每个 round-turn 多扣一个点差（保守偏差）。
    """
    cfg = StrategyConfig.default()
    bt, pf = Backtester(cfg), Portfolio(cfg)
    pos = _open(bt, pf)                       # raw 进场 100.0 → 不利成交 100.1
    lots = pos.lots
    # 一根冲破 TP(=110) → 以 TP 原始价 110.0 触发，出场不利成交 109.9
    bt._manage_open(pf, INST, TS, 1, o=106.0, h=111.0, l=105.5, c=109.0, ctx=TradeContext())
    t = pf.closed_trades[0]
    assert t.exit_reason == "tp" and t.nights == 0 and t.swap == 0.0
    assert t.spread_cost > 0                  # 点差仍如实记录（透明披露），只是不再二次扣减

    # ① 经济口径：原始毛盈亏 − 一个完整点差 − 佣金 − swap
    raw_gross = INST.money_pnl(100.0, 110.0, lots, "long")          # (110-100)*100*lots
    expected = raw_gross - t.spread_cost - t.commission - t.swap
    assert t.realized_pnl == pytest.approx(expected)

    # ② 等价口径：毛盈亏按不利成交价已含点差 → 只再扣佣金/swap，不再扣 spread_cost
    gross_on_fills = INST.money_pnl(t.entry_price, t.exit_price, lots, "long")
    assert t.realized_pnl == pytest.approx(gross_on_fills - t.commission - t.swap)

    # ③ 防回归：旧的（错误）公式会再减一次点差，差额恰为一个完整点差
    buggy_net = gross_on_fills - t.commission - t.swap - t.spread_cost
    assert t.realized_pnl - buggy_net == pytest.approx(t.spread_cost)
