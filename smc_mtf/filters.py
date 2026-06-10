"""
filters.py —— §9 实战过滤器：交易时段 / 宏观新闻黑窗 / 最大点差
==================================================================
要点：
  - **时区/DST 必须正确**：所有比较都把 UTC 时间戳转换到品种 session_tz 再比较，
    夏令时由 zoneinfo（pandas tz_convert）自动处理。
  - 外汇/贵金属组：过滤亚洲盘（默认 GMT 00:00–08:00），GBPJPY 例外允许。
  - 美股/指数组：仅 RTH 运行，开盘前 equity_open_blackout_min 分钟禁开。
  - 新闻黑窗：EconomicCalendar 接口（回测同样需历史经济日历，否则回测/实盘不一致）。
    无数据时为占位（enable_news_filter 默认 False）。货币→品种映射：USD 数据影响所有
    美元相关品种。
  - 点差：普通 OHLC 不含点差 → 用 base_spread + 时段乘子建模（§7.5 占位/近似）。

session 分类（仅用于点差乘子）与亚洲盘禁开窗口是两件事，分别可配。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import List, Optional, Set

import pandas as pd

from .config import StrategyConfig
from .instrument import InstrumentSpec


# --------------------------------------------------------------------------- #
# 经济日历（接口 + 占位）
# --------------------------------------------------------------------------- #
@dataclass
class NewsEvent:
    ts_utc: pd.Timestamp
    currency: str
    importance: str = "high"   # 'high' / 'medium' / 'low'
    name: str = ""


class EconomicCalendar:
    """历史 + 实盘共用接口。Phase 1 默认空 → 过滤器为占位（接口已预留）。"""

    def __init__(self, events: Optional[List[NewsEvent]] = None) -> None:
        self._events: List[NewsEvent] = sorted(events or [], key=lambda e: e.ts_utc)

    def add(self, ev: NewsEvent) -> None:
        self._events.append(ev)
        self._events.sort(key=lambda e: e.ts_utc)

    def is_blackout(
        self,
        ts_utc: pd.Timestamp,
        currencies: Set[str],
        pre_min: int,
        post_min: int,
        min_importance: str = "high",
    ) -> Optional[NewsEvent]:
        """命中黑窗则返回对应事件，否则 None。"""
        rank = {"low": 0, "medium": 1, "high": 2}
        thresh = rank.get(min_importance, 2)
        pre = pd.Timedelta(minutes=pre_min)
        post = pd.Timedelta(minutes=post_min)
        for ev in self._events:
            if rank.get(ev.importance, 0) < thresh:
                continue
            if ev.currency not in currencies:
                continue
            if (ev.ts_utc - pre) <= ts_utc <= (ev.ts_utc + post):
                return ev
        return None


# --------------------------------------------------------------------------- #
# 货币 / 时段 / 点差 工具
# --------------------------------------------------------------------------- #
def affected_currencies(instrument: InstrumentSpec) -> Set[str]:
    """品种受哪些货币的宏观数据影响。USD 计价品种均含 'USD' → USD 数据全覆盖。"""
    sym = instrument.symbol.upper()
    if instrument.is_equity_group:
        return {"USD"}
    if len(sym) == 6:  # fx / metal：base+quote 各 3 字母
        return {sym[:3], sym[3:]}
    return {instrument.quote_currency.upper()}


def classify_session(ts_utc: pd.Timestamp) -> str:
    """按 UTC 小时粗分 asia/london/ny/off —— 仅用于点差乘子（§7.5 近似）。"""
    h = ts_utc.hour + ts_utc.minute / 60.0
    if 22 <= h or h < 7:
        return "asia"
    if 7 <= h < 12:
        return "london"
    if 12 <= h < 21:
        return "ny"
    return "off"


def model_spread_pips(instrument: InstrumentSpec, ts_utc: pd.Timestamp,
                      cfg: StrategyConfig) -> float:
    """点差建模：base_spread × 时段乘子（§7.5 占位/近似，报告须标注）。"""
    base = cfg.execution.base_spread_pips_override
    if base is None:
        base = instrument.base_spread_pips
    mult = cfg.execution.session_spread_multiplier.get(classify_session(ts_utc), 1.0)
    return base * mult


# --------------------------------------------------------------------------- #
# 过滤结果 + 主过滤器
# --------------------------------------------------------------------------- #
@dataclass
class FilterResult:
    passed: bool
    reason: str = ""


class Filters:
    def __init__(self, cfg: StrategyConfig, calendar: Optional[EconomicCalendar] = None) -> None:
        self.cfg = cfg
        self.calendar = calendar or EconomicCalendar()

    # ---- 总入口 ---- #
    def check(self, instrument: InstrumentSpec, ts_utc: pd.Timestamp,
              spread_pips: Optional[float] = None) -> FilterResult:
        r = self.session_ok(instrument, ts_utc)
        if not r.passed:
            return r
        r = self.news_ok(instrument, ts_utc)
        if not r.passed:
            return r
        return self.spread_ok(instrument, ts_utc, spread_pips)

    # ---- 时段 ---- #
    def session_ok(self, instrument: InstrumentSpec, ts_utc: pd.Timestamp) -> FilterResult:
        if not self.cfg.filters.enable_session_filter:
            return FilterResult(True)

        if instrument.is_equity_group:
            return self._equity_session_ok(instrument, ts_utc)

        # 外汇 / 贵金属：亚洲盘禁开（GBPJPY 例外）
        if instrument.allow_asia_session:
            return FilterResult(True)
        start, end = self.cfg.filters.asia_session_gmt
        h = ts_utc.hour + ts_utc.minute / 60.0
        if start <= h < end:
            return FilterResult(False, f"asia_session_block[{start:02d}-{end:02d}GMT]")
        return FilterResult(True)

    def _equity_session_ok(self, instrument: InstrumentSpec, ts_utc: pd.Timestamp) -> FilterResult:
        if instrument.rth_open is None or instrument.rth_close is None:
            return FilterResult(True)
        local = ts_utc.tz_convert(instrument.session_tz)  # DST 自动处理
        cur = local.hour * 60 + local.minute
        open_m = instrument.rth_open.hour * 60 + instrument.rth_open.minute
        close_m = instrument.rth_close.hour * 60 + instrument.rth_close.minute
        if cur < open_m or cur >= close_m:
            return FilterResult(False, "outside_RTH")
        if self.cfg.filters.enable_equity_open_blackout and \
           cur < open_m + self.cfg.filters.equity_open_blackout_min:
            return FilterResult(False, f"equity_open_blackout[{self.cfg.filters.equity_open_blackout_min}m]")
        return FilterResult(True)

    # ---- 新闻 ---- #
    def news_ok(self, instrument: InstrumentSpec, ts_utc: pd.Timestamp) -> FilterResult:
        if not self.cfg.filters.enable_news_filter:
            return FilterResult(True)  # 占位：无历史日历时不生效
        ev = self.calendar.is_blackout(
            ts_utc, affected_currencies(instrument),
            self.cfg.filters.news_pre_min, self.cfg.filters.news_post_min,
        )
        if ev is not None:
            return FilterResult(False, f"news_blackout[{ev.currency}:{ev.name or ev.importance}]")
        return FilterResult(True)

    # ---- 点差 ---- #
    def spread_ok(self, instrument: InstrumentSpec, ts_utc: pd.Timestamp,
                  spread_pips: Optional[float] = None) -> FilterResult:
        if not self.cfg.filters.enable_spread_filter:
            return FilterResult(True)
        if spread_pips is None:
            spread_pips = model_spread_pips(instrument, ts_utc, self.cfg)
        if spread_pips > instrument.max_spread_pips:
            return FilterResult(False,
                                f"max_spread_exceeded[{spread_pips:.2f}>{instrument.max_spread_pips:.2f}]")
        return FilterResult(True)
