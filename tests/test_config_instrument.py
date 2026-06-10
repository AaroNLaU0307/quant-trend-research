"""config 序列化/override 与 InstrumentSpec 货币数学的基础断言。"""
import json

import pytest

from smc_mtf.config import EntryMode, StrategyConfig
from smc_mtf.instrument import get_default_instrument


def test_config_serializable_and_structure_bridge():
    cfg = StrategyConfig.default()
    d = cfg.to_dict()
    assert {"timeframes", "indicator", "structure", "risk", "exit"} <= set(d)
    assert isinstance(json.dumps(d), str)  # JSON 安全（枚举→值）
    sc = cfg.to_structure_config()
    assert sc.swing_lookback == cfg.structure.swing_lookback
    assert sc.atr_period == cfg.indicator.atr_period  # 统一取自 IndicatorParams


def test_override_is_pure_and_enum_safe():
    cfg = StrategyConfig.default()
    cfg2 = cfg.override(**{"structure.disp_atr_mult": 2.0, "signal.entry_mode": "limit_50"})
    assert cfg.structure.disp_atr_mult == 1.5      # 原对象不变
    assert cfg2.structure.disp_atr_mult == 2.0
    assert cfg2.signal.entry_mode is EntryMode.LIMIT_50  # 字符串自动转回枚举
    with pytest.raises(AttributeError):
        cfg.override(**{"structure.nonexistent": 1})


def test_eurusd_money_and_sizing():
    eu = get_default_instrument("EURUSD")
    # 1 手, +20 pip = 20 * 0.0001 * (10/0.0001) = $200
    pnl = eu.money_pnl(1.1000, 1.1000 + 20 * eu.pip_size, lots=1.0, direction="long")
    assert pnl == pytest.approx(200.0)
    # sizing: 风险 $500, SL 25 pip -> lots = 500 / (25*0.0001*100000) = 2.0
    lots = eu.lots_for_risk(500.0, 25 * eu.pip_size)
    assert lots == pytest.approx(2.0)
    assert eu.round_lot(lots) == pytest.approx(2.0)
    # 反解核对：手数 * SL 距离 * 每点价值 == 风险金额
    assert eu.risk_money_at_stop(25 * eu.pip_size, 2.0) == pytest.approx(500.0)


def test_short_pnl_sign_and_costs():
    xau = get_default_instrument("XAUUSD")
    # 空头从 2000 跌到 1990：盈利 = 10 * (1/0.01) * 1 lot = 10 * 100 = $1000
    pnl = xau.money_pnl(2000.0, 1990.0, lots=1.0, direction="short")
    assert pnl == pytest.approx(1000.0)
    assert xau.commission_round_turn(1.0) == pytest.approx(7.0)  # 2 * 3.5
    assert xau.swap_for_nights(1.0, "long", nights=3) == pytest.approx(-18.0)
