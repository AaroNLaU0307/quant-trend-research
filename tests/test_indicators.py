"""IndicatorEngine：EMA/ATR 列存在性 + Vegas 偏置三态。"""
import numpy as np
import pandas as pd
import pytest

from smc_mtf.config import StrategyConfig
from smc_mtf.indicators import IndicatorEngine
from smc_mtf.synthetic import random_walk_ohlc


def test_add_indicators_columns_and_warmup():
    cfg = StrategyConfig.default()
    eng = IndicatorEngine(cfg)
    df = random_walk_ohlc(n=400, seed=3)
    out = eng.add_indicators(df)
    for col in ("ema_fast", "ema_slow", "atr"):
        assert col in out.columns
    # warmup：慢线在前 ema_slow-1 根应为 NaN（min_periods）
    assert out["ema_slow"].iloc[: cfg.indicator.ema_slow - 1].isna().all()
    assert out["ema_slow"].iloc[cfg.indicator.ema_slow:].notna().all()


def test_vegas_bias_three_states():
    f = IndicatorEngine.vegas_bias
    assert f(close=110, ema_fast=105, ema_slow=100) == "long"   # 两线之上
    assert f(close=90, ema_fast=95, ema_slow=100) == "short"    # 两线之下
    assert f(close=102, ema_fast=105, ema_slow=100) is None     # 夹在隧道内 → 禁开
    assert f(close=np.nan, ema_fast=105, ema_slow=100) is None  # 数据不足
