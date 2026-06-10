"""
structure.py —— §3 StructureAnalyzer：摆动点 / BOS（延续） / CHoCH-MSS（转折）
==============================================================================
§6.2 术语裁决（**二者不混用**）：
  - **BOS (延续)**：沿 HTF 方向，价格收盘突破同向前一摆动极值 → 确认趋势延续，
    **用于在 ITF 上锚定 impulse 腿**（→ Fib / OB / POI）。本模块负责 BOS。
  - **CHoCH/MSS (转折触发)**：回撤进 POI 后在更低级别(M5)沿 HTF 方向突破最近反向摆动
    → 进场触发。该部分 **复用 smc_structure.detect_mss_events**（见 SignalEngine）。

无前视：摆动点复用 smc_structure.detect_swings（左右各 L 根确认）；每个 BOS 事件携带
``confirm_index = 高点(低点)确认所在K线`` —— 引擎只在 bar >= confirm_index 时使用该腿。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

import smc_structure  # 复用层：detect_swings / SwingPoint
from smc_structure import SwingPoint

from .config import StrategyConfig
from .fib import FibLeg


@dataclass
class BOSEvent:
    """一次延续性结构突破及其 impulse 腿（供 POIEngine 锚定 Fib / OB）。"""
    direction: str          # 'long' / 'short'
    leg: FibLeg             # impulse 腿（0–1 锚）
    broken_level: float     # 被突破的前一同向摆动极值
    broken_index: int       # 被突破的前一摆动极值所在下标（Breaker 回扫用）
    break_index: int        # 首次收盘突破该极值的 K 线下标
    confirm_index: int      # 腿末端摆动点 *确认* 所在下标（无前视使用门槛）
    origin_index: int       # impulse 起点 K 线下标（回扫 OB 用）


class StructureAnalyzer:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg
        self.L = cfg.structure.swing_lookback

    # ------------------------------------------------------------------ #
    # 摆动点（复用 smc_structure，不重写）
    # ------------------------------------------------------------------ #
    def swings(self, df: pd.DataFrame):
        return smc_structure.detect_swings(df, self.L)

    def confirmed_levels(self, df: pd.DataFrame):
        """每根 K 线处 "最近已确认" 的摆动低/高价位（无前视，结构性追踪用）。
        某摆动点在其 index+lookback 根收盘后才可知 → 在该位置写入并向前填充。
        返回 (low_levels, high_levels) 两个与 df 等长的 numpy 数组（早期为 NaN）。"""
        sh, sl = self.swings(df)
        n = len(df)
        low = np.full(n, np.nan)
        high = np.full(n, np.nan)
        for s in sl:
            ci = s.index + self.L
            if ci < n:
                low[ci] = s.price
        for s in sh:
            ci = s.index + self.L
            if ci < n:
                high[ci] = s.price
        low = pd.Series(low, index=df.index).ffill().to_numpy()
        high = pd.Series(high, index=df.index).ffill().to_numpy()
        return low, high

    # ------------------------------------------------------------------ #
    # BOS 检测
    # ------------------------------------------------------------------ #
    def detect_bos(self, df: pd.DataFrame, direction: str) -> List[BOSEvent]:
        """沿给定 HTF 方向检测延续性 BOS。

        多头：相邻已确认摆动高出现 **更高高点(HH)** → 多头 BOS；
              腿 = (该 HH 之前最近的已确认摆动低 = 起点0, 该 HH = 末端1)。
        空头对称（更低低点 LL）。
        """
        swing_highs, swing_lows = self.swings(df)
        closes = df["close"].to_numpy()
        L = self.L

        if direction == "long":
            return self._bos_one_side(
                closes, primary=swing_highs, opposite=swing_lows,
                is_break=lambda cur, prev: cur.price > prev.price,
                direction="long", L=L,
            )
        elif direction == "short":
            return self._bos_one_side(
                closes, primary=swing_lows, opposite=swing_highs,
                is_break=lambda cur, prev: cur.price < prev.price,
                direction="short", L=L,
            )
        raise ValueError(f"direction 必须为 'long'/'short'，得到 {direction!r}")

    def _bos_one_side(
        self,
        closes: np.ndarray,
        primary: List[SwingPoint],
        opposite: List[SwingPoint],
        is_break,
        direction: str,
        L: int,
    ) -> List[BOSEvent]:
        events: List[BOSEvent] = []
        for k in range(1, len(primary)):
            prev = primary[k - 1]
            cur = primary[k]
            if not is_break(cur, prev):
                continue
            # impulse 起点 = cur 之前最近的反向已确认摆动点
            origin = self._latest_before(opposite, cur.index)
            if origin is None:
                continue
            # 首次收盘突破前一极值的下标（break_index）
            break_index = self._first_close_break(closes, prev, cur, direction)
            if break_index is None:
                continue
            if direction == "long":
                leg = FibLeg("long", low=origin.price, high=cur.price,
                             low_index=origin.index, high_index=cur.index)
            else:
                leg = FibLeg("short", low=cur.price, high=origin.price,
                             low_index=cur.index, high_index=origin.index)
            if leg.range <= 0:
                continue
            events.append(BOSEvent(
                direction=direction,
                leg=leg,
                broken_level=prev.price,
                broken_index=prev.index,
                break_index=break_index,
                confirm_index=cur.index + L,     # 腿末端摆动点确认时刻
                origin_index=origin.index,
            ))
        return events

    @staticmethod
    def _latest_before(swings: List[SwingPoint], idx: int) -> Optional[SwingPoint]:
        res: Optional[SwingPoint] = None
        for s in swings:
            if s.index < idx:
                res = s
            else:
                break
        return res

    @staticmethod
    def _first_close_break(closes: np.ndarray, prev: SwingPoint, cur: SwingPoint,
                           direction: str) -> Optional[int]:
        """在 (prev.index, cur.index] 内，首次收盘突破 prev 极值的下标。"""
        lo = prev.index + 1
        hi = min(cur.index, len(closes) - 1)
        for i in range(lo, hi + 1):
            if direction == "long" and closes[i] > prev.price:
                return i
            if direction == "short" and closes[i] < prev.price:
                return i
        return cur.index  # 兜底：以末端高/低点所在K线计（极值本身即突破）
