"""StructureAnalyzer.detect_bos：构造一条 "低 → 高 → 回撤 → 更高" 的序列，
断言识别出一次多头 BOS，且 impulse 腿锚点正确。"""
import numpy as np
import pandas as pd
import pytest

from smc_mtf.config import StrategyConfig
from smc_mtf.structure import StructureAnalyzer


def _df_from_mids(mids, wick=0.02):
    n = len(mids)
    idx = pd.date_range("2024-02-01", periods=n, freq="5min", tz="UTC")
    mids = np.asarray(mids, dtype=float)
    return pd.DataFrame(
        {"open": mids, "high": mids + wick, "low": mids - wick, "close": mids},
        index=idx,
    )


def test_long_bos_leg_anchoring():
    # SH1=105@4, SL=99@8, SH2=107@12（更高高点 → 多头 BOS）
    mids = [100, 101, 102, 103, 105, 104, 103, 101, 99, 100,
            102, 104, 107, 106, 104, 102, 101, 101.5, 102, 102]
    df = _df_from_mids(mids)
    sa = StructureAnalyzer(StrategyConfig.default())

    longs = sa.detect_bos(df, "long")
    assert len(longs) == 1, f"应恰好 1 次多头 BOS，得到 {len(longs)}"
    ev = longs[0]
    assert ev.direction == "long"
    assert ev.leg.low == pytest.approx(99.0, abs=0.05)    # 腿起点(swing low)
    assert ev.leg.high == pytest.approx(107.0, abs=0.05)  # 腿末端(更高高点)
    assert ev.broken_level == pytest.approx(105.0, abs=0.05)  # 被突破的前高
    assert ev.origin_index == 8          # impulse 起点(回扫 OB 用)
    assert ev.break_index == 12          # 首次收盘突破前高
    assert ev.confirm_index == 14        # 末端高点 + lookback(2)

    # 此序列不应产生空头 BOS（swing low 抬高，非更低低点）
    assert sa.detect_bos(df, "short") == []


def test_fib_zone_is_discount_for_long():
    sa = StructureAnalyzer(StrategyConfig.default())
    mids = [100, 101, 102, 103, 105, 104, 103, 101, 99, 100,
            102, 104, 107, 106, 104, 102, 101, 101.5, 102, 102]
    ev = sa.detect_bos(_df_from_mids(mids), "long")[0]
    lo, hi = ev.leg.retracement_zone(0.618, 0.786)
    # 深度回撤区应落在腿的下半部（折价），且在 [low, high] 内
    assert ev.leg.low < lo < hi < (ev.leg.low + ev.leg.high) / 2
