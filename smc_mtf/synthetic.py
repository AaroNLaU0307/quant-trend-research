"""
synthetic.py —— 可复现的合成 OHLC 数据（测试 + 端到端冒烟用）
================================================================
不接经纪商 / 行情源（Phase 1 范围外）。这里生成确定性的合成 K 线，用于：
  - 单元测试的构造序列；
  - 单品种默认参数的端到端跑通（验证流水线无报错、账本自洽）。

固定 seed → 完全可复现（§2.5）。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def random_walk_ohlc(
    n: int = 3000,
    freq: str = "5min",
    start: str = "2024-01-02 00:00",
    seed: int = 7,
    step_vol: float = 0.4,
    drift: float = 0.0,
    base_price: float = 100.0,
    wick: float = 0.10,
    tz: Optional[str] = "UTC",
) -> pd.DataFrame:
    """带可选漂移的随机游走 OHLC。索引=K线起始时间。"""
    rng = np.random.default_rng(seed)
    increments = rng.normal(drift, step_vol, n)
    mid = base_price + np.cumsum(increments)
    o = mid + rng.normal(0, step_vol * 0.1, n)
    c = mid + rng.normal(0, step_vol * 0.1, n)
    hi = np.maximum(o, c) + np.abs(rng.normal(0, wick, n))
    lo = np.minimum(o, c) - np.abs(rng.normal(0, wick, n))
    idx = pd.date_range(start, periods=n, freq=freq, tz=tz)
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c}, index=idx)


def trending_ohlc_with_fvgs(
    n: int = 12000,
    freq: str = "5min",
    start: str = "2024-01-02 00:00",
    seed: int = 11,
    base_price: float = 100.0,
    trend_strength: float = 0.05,
    cycle_bars: int = 2500,
    step_vol: float = 0.22,
    wick: float = 0.07,
    disp_every: int = 40,
    disp_jump: float = 1.6,
    tz: Optional[str] = "UTC",
) -> pd.DataFrame:
    """趋势/回撤交替 + **定期注入位移K线(留下 FVG)** 的合成数据。

    诊断用途：原始 regime_ohlc 过于平滑、M5 上产生 0 个合格 FVG（位移定义恒不成立）。
    本生成器每 ``disp_every`` 根沿当前趋势插入一根大实体位移K线，使其后形成三根缺口
    （low[c+1] > high[c-1] / 反向对称）→ 产生真实的位移驱动 FVG。
    这是 **数据真实性** 修正（真实行情本就有位移与跳空），**非策略参数调整**。
    """
    rng = np.random.default_rng(seed)
    o = np.empty(n); h = np.empty(n); l = np.empty(n); c = np.empty(n)
    price = base_price
    for i in range(n):
        d = 1.0 if np.sin(2 * np.pi * i / cycle_bars) >= 0 else -1.0
        op = price
        if i >= 2 and i % disp_every == 0:
            # 位移K线：沿趋势的大实体（range >> ATR, body/range≈0.9）
            cl = op + d * disp_jump
            hi = max(op, cl) + wick
            lo = min(op, cl) - wick
        else:
            cl = op + trend_strength * d + rng.normal(0, step_vol)
            hi = max(op, cl) + abs(rng.normal(0, wick))
            lo = min(op, cl) - abs(rng.normal(0, wick))
        o[i] = op; c[i] = cl; h[i] = hi; l[i] = lo
        price = cl
    idx = pd.date_range(start, periods=n, freq=freq, tz=tz)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def regime_ohlc(
    n: int = 3000,
    freq: str = "5min",
    start: str = "2024-01-02 00:00",
    seed: int = 11,
    trend_strength: float = 0.06,
    cycle_bars: int = 600,
    step_vol: float = 0.35,
    base_price: float = 100.0,
    wick: float = 0.12,
    tz: Optional[str] = "UTC",
) -> pd.DataFrame:
    """交替的趋势 / 回撤 regime（正弦漂移 + 噪声）——更易触发 BOS/MSS，
    便于端到端验证信号链路（不保证盈亏，仅证明流水线工作）。"""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    drift = trend_strength * np.sign(np.sin(2 * np.pi * t / cycle_bars))
    increments = drift + rng.normal(0, step_vol, n)
    mid = base_price + np.cumsum(increments)
    o = mid + rng.normal(0, step_vol * 0.1, n)
    c = mid + rng.normal(0, step_vol * 0.1, n)
    hi = np.maximum(o, c) + np.abs(rng.normal(0, wick, n))
    lo = np.minimum(o, c) - np.abs(rng.normal(0, wick, n))
    idx = pd.date_range(start, periods=n, freq=freq, tz=tz)
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c}, index=idx)
