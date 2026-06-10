"""ExecutionSimulator：进出场不利成交、点差/佣金/swap 成本、跳空感知的止损/止盈解析。"""
import pandas as pd
import pytest

from smc_mtf.config import StrategyConfig
from smc_mtf.execution import ExecutionSimulator
from smc_mtf.instrument import get_default_instrument


def U(s):
    return pd.Timestamp(s, tz="UTC")


@pytest.fixture
def ex():
    return ExecutionSimulator(StrategyConfig.default())


def test_entry_exit_fill_adverse(ex):
    eu = get_default_instrument("EURUSD")
    ts = U("2024-06-03 10:00")  # london 乘子 1.0 → spread 0.6 → 半点差 0.3 pip
    adv = 0.3 * eu.pip_size
    assert ex.entry_fill(1.1000, "long", eu, ts) == pytest.approx(1.1000 + adv)
    assert ex.entry_fill(1.1000, "short", eu, ts) == pytest.approx(1.1000 - adv)
    assert ex.exit_fill(1.1050, "long", eu, ts) == pytest.approx(1.1050 - adv)
    assert ex.exit_fill(1.1050, "short", eu, ts) == pytest.approx(1.1050 + adv)


def test_costs(ex):
    eu = get_default_instrument("EURUSD")
    xau = get_default_instrument("XAUUSD")
    ts = U("2024-06-03 10:00")
    # 半点差成本（1 lot EURUSD, london）：0.3pip*0.0001*100000 = $3
    assert ex.spread_cost_money(eu, ts, 1.0) == pytest.approx(3.0)
    assert ex.commission_per_side(eu, 2.0) == pytest.approx(7.0)  # 3.5*2
    # swap：XAU 多头 2 夜 = -6 * 1 * 2 = -12
    swap, nights = ex.swap_cost(xau, 1.0, "long", U("2024-06-03 10:00"), U("2024-06-05 09:00"))
    assert nights == 2 and swap == pytest.approx(-12.0)


def test_count_nights(ex):
    assert ex.count_nights(U("2024-06-03 23:00"), U("2024-06-04 01:00")) == 1
    assert ex.count_nights(U("2024-06-03 10:00"), U("2024-06-03 20:00")) == 0


def test_resolve_stop_with_gap(ex):
    # 多头 SL=1.0980：正常触发成交在 SL
    fc = ex.resolve_stop("long", 1.0980, o=1.0990, h=1.0995, l=1.0975)
    assert fc.hit and fc.price == pytest.approx(1.0980)
    # 跳空向下穿过 SL（开盘已在 SL 下方）→ 成交在更差的开盘价
    fc2 = ex.resolve_stop("long", 1.0980, o=1.0970, h=1.0972, l=1.0960)
    assert fc2.hit and fc2.price == pytest.approx(1.0970)
    # 未触发
    fc3 = ex.resolve_stop("long", 1.0980, o=1.0990, h=1.0995, l=1.0985)
    assert not fc3.hit


def test_resolve_tp_no_gap_improvement(ex):
    # 多头 TP=1.1100：触发成交在 TP（跳空不给改善，保守）
    fc = ex.resolve_tp("long", 1.1100, o=1.1120, h=1.1130, l=1.1115)
    assert fc.hit and fc.price == pytest.approx(1.1100)
    fc2 = ex.resolve_tp("long", 1.1100, o=1.1090, h=1.1095, l=1.1085)
    assert not fc2.hit


def test_resolve_limit_entry(ex):
    fc = ex.resolve_limit_entry("long", 1.1000, o=1.1010, h=1.1012, l=1.0995)
    assert fc.hit and fc.price == pytest.approx(1.1000)
    fc2 = ex.resolve_limit_entry("long", 1.1000, o=1.1010, h=1.1012, l=1.1005)
    assert not fc2.hit
