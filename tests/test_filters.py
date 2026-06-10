"""Filters：亚洲盘禁开(+GBPJPY例外)、美股 RTH(+DST+开盘禁开)、新闻黑窗、最大点差。"""
import pandas as pd
import pytest

from smc_mtf.config import StrategyConfig
from smc_mtf.filters import (
    EconomicCalendar, Filters, NewsEvent, affected_currencies, model_spread_pips,
)
from smc_mtf.instrument import get_default_instrument


def U(s):  # UTC 时间戳简写
    return pd.Timestamp(s, tz="UTC")


def test_asia_session_block_and_gbpjpy_exception():
    """GBPJPY 时段特例：亚洲盘也放行，且伦敦/纽约照常放行；EURUSD/GBPUSD 亚洲盘被过滤。"""
    f = Filters(StrategyConfig.default())
    eu = get_default_instrument("EURUSD")
    gu = get_default_instrument("GBPUSD")
    gj = get_default_instrument("GBPJPY")
    asia, london, ny = U("2024-06-03 03:00"), U("2024-06-03 10:00"), U("2024-06-03 14:00")
    # EURUSD / GBPUSD：亚洲盘被过滤；伦敦/纽约放行
    for inst in (eu, gu):
        assert f.session_ok(inst, asia).passed is False
        assert f.session_ok(inst, london).passed is True
        assert f.session_ok(inst, ny).passed is True
    # GBPJPY：亚洲 + 伦敦 + 纽约 **全时段放行**（纽约盘必须照常放行，不得关闭）
    assert f.session_ok(gj, asia).passed is True
    assert f.session_ok(gj, london).passed is True
    assert f.session_ok(gj, ny).passed is True
    # 反证：去掉 allow_asia 标志后 GBPJPY 亚洲盘也会被过滤（确认特例确由该标志驱动）
    import dataclasses
    gj_noexc = dataclasses.replace(gj, allow_asia_session=False)
    assert f.session_ok(gj_noexc, asia).passed is False


def test_equity_rth_with_dst_and_open_blackout():
    f = Filters(StrategyConfig.default())
    tsla = get_default_instrument("TSLA")  # RTH 09:30–16:00 America/New_York
    # 夏令时(EDT, UTC-4)：09:30 NY = 13:30 UTC
    assert f.session_ok(tsla, U("2024-06-03 13:00")).passed is False  # 盘前(09:00) 非RTH
    assert f.session_ok(tsla, U("2024-06-03 13:40")).passed is False  # 09:40 开盘禁开
    assert f.session_ok(tsla, U("2024-06-03 14:00")).passed is True   # 10:00 允许
    assert f.session_ok(tsla, U("2024-06-03 20:00")).passed is False  # 16:00 收盘后
    # 冬令时(EST, UTC-5)：10:00 NY = 15:00 UTC —— 同一本地时间，DST 自动换算
    assert f.session_ok(tsla, U("2024-01-08 15:00")).passed is True
    assert f.session_ok(tsla, U("2024-01-08 14:00")).passed is False  # 09:00 EST 盘前


def test_news_blackout_currency_mapping():
    cfg = StrategyConfig.default().override(**{"filters.enable_news_filter": True})
    cal = EconomicCalendar([NewsEvent(U("2024-06-07 12:30"), "USD", "high", "NFP")])
    f = Filters(cfg, cal)
    eu = get_default_instrument("EURUSD")
    xau = get_default_instrument("XAUUSD")
    gj = get_default_instrument("GBPJPY")
    # 默认 pre=60/post=30：12:30 前 60 至后 30 分钟禁开
    assert f.news_ok(eu, U("2024-06-07 12:00")).passed is False   # USD 影响 EURUSD
    assert f.news_ok(xau, U("2024-06-07 12:20")).passed is False  # USD 影响 XAUUSD
    assert f.news_ok(eu, U("2024-06-07 14:00")).passed is True    # 黑窗外
    assert f.news_ok(gj, U("2024-06-07 12:20")).passed is True    # GBPJPY 不含 USD


def test_affected_currencies_mapping():
    assert affected_currencies(get_default_instrument("EURUSD")) == {"EUR", "USD"}
    assert affected_currencies(get_default_instrument("GBPJPY")) == {"GBP", "JPY"}
    assert affected_currencies(get_default_instrument("NAS100")) == {"USD"}
    assert "USD" in affected_currencies(get_default_instrument("XAUUSD"))


def test_spread_filter_and_model():
    cfg = StrategyConfig.default()
    f = Filters(cfg)
    eu = get_default_instrument("EURUSD")  # max_spread 2.0
    assert f.spread_ok(eu, U("2024-06-03 10:00"), spread_pips=1.0).passed is True
    assert f.spread_ok(eu, U("2024-06-03 10:00"), spread_pips=3.0).passed is False
    # 模型：base(0.6) × london 乘子(1.0) = 0.6
    assert model_spread_pips(eu, U("2024-06-03 10:00"), cfg) == pytest.approx(0.6)
    # asia 乘子(1.5) → 0.9
    assert model_spread_pips(eu, U("2024-06-03 03:00"), cfg) == pytest.approx(0.9)


def test_check_pipeline_short_circuits():
    f = Filters(StrategyConfig.default())
    eu = get_default_instrument("EURUSD")
    # 亚洲盘 → 直接 session 失败
    r = f.check(eu, U("2024-06-03 03:00"))
    assert r.passed is False and r.reason.startswith("asia_session_block")
