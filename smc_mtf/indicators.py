"""
indicators.py —— §3 IndicatorEngine：EMA55 / EMA144 (Vegas) + ATR + ADX
========================================================================
ATR 复用 smc_structure.compute_atr（与结构/位移层口径一致）。EMA 用标准
指数加权（adjust=False），warmup 内置 NaN，避免早期 Vegas 偏置失真。
ADX 用 Wilder 递归平滑（ewm alpha=1/period, adjust=False）——**纯递归于过去数据，
天然无前视且截断不变**（任意 bar i 的值只由 ≤i 的数据决定）。供 V2 改动三 regime 过滤。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

import smc_structure  # 复用层（compute_atr）

from .config import StrategyConfig


class IndicatorEngine:
    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    # ---- 基础指标 ---- #
    @staticmethod
    def ema(series: pd.Series, span: int) -> pd.Series:
        return series.ewm(span=span, adjust=False, min_periods=span).mean()

    @staticmethod
    def atr(df: pd.DataFrame, period: int) -> pd.Series:
        return smc_structure.compute_atr(df, period)  # 不重写

    @staticmethod
    def adx(df: pd.DataFrame, period: int) -> pd.Series:
        """Wilder ADX（趋势强度，0–100）。+DM/−DM/TR → Wilder 平滑 → DX → 再平滑。
        全部用 ewm(alpha=1/period, adjust=False) 递归平滑 → **严格因果、截断不变**。"""
        high, low, close = df["high"], df["low"], df["close"]
        up = high.diff()
        down = -low.diff()
        plus_dm = up.where((up > down) & (up > 0.0), 0.0)
        minus_dm = down.where((down > up) & (down > 0.0), 0.0)
        prev_close = close.shift(1)
        tr = pd.concat([(high - low), (high - prev_close).abs(),
                        (low - prev_close).abs()], axis=1).max(axis=1)
        alpha = 1.0 / period
        atr_w = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr_w
        minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr_w
        denom = (plus_di + minus_di).replace(0.0, np.nan)
        dx = 100.0 * (plus_di - minus_di).abs() / denom
        return dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    def add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """在 OHLC 表上加 ema_fast / ema_slow / atr / adx 列（返回副本）。"""
        out = df.copy()
        out["ema_fast"] = self.ema(out["close"], self.cfg.indicator.ema_fast)
        out["ema_slow"] = self.ema(out["close"], self.cfg.indicator.ema_slow)
        out["atr"] = self.atr(out, self.cfg.indicator.atr_period)
        out["adx"] = self.adx(out, self.cfg.signal.adx_period)
        return out

    # ---- §6.1 HTF Vegas 隧道方向偏置 ---- #
    @staticmethod
    def vegas_bias(close: float, ema_fast: float, ema_slow: float) -> Optional[str]:
        """close>EMA55 且 close>EMA144 → 'long'；都在下方 → 'short'；
        夹在隧道内或数据不足(NaN) → None（该品种禁止开仓，绝不逆 HTF）。"""
        if pd.isna(close) or pd.isna(ema_fast) or pd.isna(ema_slow):
            return None
        if close > ema_fast and close > ema_slow:
            return "long"
        if close < ema_fast and close < ema_slow:
            return "short"
        return None
