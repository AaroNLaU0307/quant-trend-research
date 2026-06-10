"""
signals.py —— §6.4 SignalEngine：LTF (M5) 精确狙击
=====================================================
价格刺入 H1 POI 后，于 M5 调用 **smc_structure.detect_mss_events(poi_zone=POI.zone)**
（复用层）识别 "位移驱动 + 遗留 FVG 的 MSS"。命中即产出 Signal。

进场基准（§6.4 entry_mode）——三者的差别在 *是否等回撤进 FVG*：
  - market_on_fvg(默认)：MSS 确认即市价进（不等回撤，成交差、无踏空）。
  - limit_50：FVG 50% 挂限价（等回撤，R:R 更优，有踏空风险）。
  - limit_far：FVG 远端挂限价（多头=下沿 / 空头=上沿；最优 R:R，最易踏空）。

初始止损（§6.4）：SL = protective_swing ∓ atr_buffer×ATR（多头取结构低点下方）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import pandas as pd

import smc_structure  # 复用层：detect_mss_events / compute_atr
from smc_structure import MSSEvent

from .config import EntryMode, StrategyConfig
from .indicators import IndicatorEngine
from .poi import POI


@dataclass
class Signal:
    """一个待执行的进场信号（成交细节交由 ExecutionSimulator / Backtester）。"""
    direction: str
    poi: POI
    mss: MSSEvent
    trigger_index: int               # M5 突破(MSS确认)K线下标（相对所传 df）
    trigger_ts: pd.Timestamp
    entry_mode: EntryMode
    entry_ref_price: float           # market=突破收盘；limit=限价位
    is_pending: bool                 # True=限价待成交（有 TTL / 踏空风险）
    sl_price: float
    fvg_zone: Tuple[float, float]    # (lower, upper)
    risk_distance: float             # |entry_ref - sl|（参考R；实际R以成交价重算）
    ext_be: float                    # 来自 POI（1.618 延伸，保本锚点之一）
    ext_tp: float                    # 来自 POI（4.236 延伸，核心止盈）
    atr_at_trigger: float
    symbol: Optional[str] = None
    reason: str = "M5_MSS+FVG_in_POI"
    meta: dict = field(default_factory=dict)


class SignalEngine:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg
        self._ind = IndicatorEngine(cfg)

    # ------------------------------------------------------------------ #
    # 扫描某 POI 监控窗口内的所有 M5 MSS 触发
    # ------------------------------------------------------------------ #
    def scan(
        self,
        m5_df: pd.DataFrame,
        direction: str,
        poi: POI,
        atr: Optional[pd.Series] = None,
    ) -> List[Signal]:
        """对给定 M5 df、方向与 POI，返回所有满足 "位移MSS+FVG 且 保护摆动落在 POI 区"
        的 Signal。Backtester 再按 *刺入后监控窗口* 的时序挑选要执行的那个。"""
        struct_cfg = self.cfg.to_structure_config()
        events = smc_structure.detect_mss_events(
            m5_df, direction, struct_cfg, poi_zone=poi.zone
        )
        if not events:
            return []
        if atr is None:
            atr = self._ind.atr(m5_df, self.cfg.indicator.atr_period)

        signals: List[Signal] = []
        for ev in events:
            atr_val = float(atr.iat[ev.break_index]) if ev.break_index < len(atr) else float("nan")
            entry_ref, pending = self._entry_ref(m5_df, ev, direction)
            sl = self._sl_price(ev, direction, atr_val)
            risk = abs(entry_ref - sl)
            if risk <= 0 or pd.isna(atr_val):
                continue
            signals.append(Signal(
                direction=direction,
                poi=poi,
                mss=ev,
                trigger_index=ev.break_index,
                trigger_ts=ev.break_timestamp,
                entry_mode=self.cfg.signal.entry_mode,
                entry_ref_price=entry_ref,
                is_pending=pending,
                sl_price=sl,
                fvg_zone=(ev.fvg.lower, ev.fvg.upper),
                risk_distance=risk,
                ext_be=poi.ext_be,
                ext_tp=poi.ext_tp,
                atr_at_trigger=atr_val,
                # 触发周期标签取自配置的 LTF（V1=M5；V2 令 LTF=ITF=H4/H1 → 标 H4_/H1_，
                # 如实反映"进场触发发生在 ITF 层、未用 M5/M15"）。kind ∈ mss/cb/db
                reason=f"{self.cfg.timeframes.ltf}_{ev.kind.upper()}+FVG_in_POI",
            ))
        return signals

    # ------------------------------------------------------------------ #
    # 进场基准价 + 是否限价待成交
    # ------------------------------------------------------------------ #
    def _entry_ref(self, m5_df: pd.DataFrame, ev: MSSEvent, direction: str) -> Tuple[float, bool]:
        mode = self.cfg.signal.entry_mode
        if mode == EntryMode.MARKET_ON_FVG:
            return float(m5_df["close"].iat[ev.break_index]), False
        if mode == EntryMode.LIMIT_50:
            return float(ev.fvg.midpoint), True
        if mode == EntryMode.LIMIT_FAR:
            # 多头远端=FVG 下沿（更折价）；空头远端=FVG 上沿（更溢价）
            far = ev.fvg.lower if direction == "long" else ev.fvg.upper
            return float(far), True
        raise ValueError(f"未知 entry_mode: {mode!r}")

    # ------------------------------------------------------------------ #
    # 初始止损
    # ------------------------------------------------------------------ #
    def _sl_price(self, ev: MSSEvent, direction: str, atr_val: float) -> float:
        buf = self.cfg.signal.atr_buffer * atr_val
        if direction == "long":
            return ev.protective_swing - buf
        return ev.protective_swing + buf
