"""
fib.py —— Fib 腿与去歧义的回撤/延伸价位
==========================================
消除 "0.618 回撤" 的两种相反理解。本系统按 SMC 的 OTE 口径：

    多头 impulse 腿 (low=L → high=H, R=H-L):
        retracement(r) = H - r*R    # r∈[0.618,0.786] → 深度折价区（靠近 L）
        extension(e)   = L + e*R     # e>1 → 高于 H 的延续目标（1.618 / 4.236）

    空头 impulse 腿 (high=H → low=L, R=H-L):
        retracement(r) = L + r*R    # 深度溢价区（靠近 H）
        extension(e)   = H - e*R     # e>1 → 低于 L 的延续目标

§6.3.2 "延伸位(1.618/4.236)由同一条腿投影" 即此 extension。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class FibLeg:
    """制造 BOS 的 impulse 腿。low/high 为腿的低/高价（与方向无关，恒 low<=high）。"""
    direction: str   # 'long' / 'short'
    low: float
    high: float
    low_index: int
    high_index: int

    @property
    def range(self) -> float:
        return self.high - self.low

    @property
    def origin_index(self) -> int:
        """腿的起点 K 线下标（多头=低点；空头=高点）——用于回扫 OB。"""
        return self.low_index if self.direction == "long" else self.high_index

    def retracement(self, r: float) -> float:
        rng = self.range
        if self.direction == "long":
            return self.high - r * rng        # 越深越靠近 low（折价）
        return self.low + r * rng             # 越深越靠近 high（溢价）

    def extension(self, e: float) -> float:
        rng = self.range
        if self.direction == "long":
            return self.low + e * rng         # e>1 → 高于 high
        return self.high - e * rng            # e>1 → 低于 low

    def retracement_zone(self, r_lo: float, r_hi: float) -> Tuple[float, float]:
        """返回 (price_low, price_high) 的深度回撤区间（已排序）。"""
        a = self.retracement(r_lo)
        b = self.retracement(r_hi)
        return (min(a, b), max(a, b))
