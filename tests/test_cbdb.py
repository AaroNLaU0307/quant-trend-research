"""
CB/DB 检测器（问题1 修复后：IB 锚定 **已确认摆动点**，非裸 argmin）：
正确性 + IB 落在确认摆动点 + DB 距 IB>=N根才收盘触发 + CB≠IB点位 + 收盘为准(不看影线)
+ **无前视截断不变性**（含 IB 锚定）。
"""
import numpy as np
import pandas as pd
import pytest

import smc_structure
from smc_structure import (
    StructureConfig, detect_cbdb_events, detect_mss_events, detect_swings,
)
from smc_mtf.synthetic import random_walk_ohlc, regime_ohlc


def _df(rows):
    idx = pd.date_range("2024-05-01", periods=len(rows), freq="5min", tz="UTC")
    o, h, l, c = zip(*rows)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


# --------------------------- 正确性：DB（IB=确认摆动低，>=3 根后收盘突破实体顶）--------------------------- #
def test_db_detection_on_confirmed_swing_low():
    # 摆动低 @idx3(99.8, 实体顶100.4)，idx4/5 右确认；盘整至 idx8 收盘破 100.4 → DB(gap=5>=3)
    df = _df([
        (102.0, 102.1, 101.5, 101.6),  # 0
        (101.6, 101.7, 101.0, 101.1),  # 1
        (101.1, 101.2, 100.3, 100.4),  # 2
        (100.4, 100.5, 99.8, 99.9),    # 3  确认摆动低（IB，无收盘位置过滤）
        (99.9, 100.2, 99.9, 100.1),    # 4  右确认1
        (100.1, 100.3, 100.0, 100.2),  # 5  右确认2 → 摆动低确认
        (100.2, 100.4, 100.1, 100.3),  # 6
        (100.3, 100.45, 100.2, 100.35),# 7
        (100.35, 100.6, 100.3, 100.5), # 8  收盘突破 100.4 → DB
        (100.5, 100.7, 100.4, 100.6),  # 9
    ])
    evs = detect_cbdb_events(df, "long", StructureConfig())
    assert len(evs) == 1
    e = evs[0]
    assert e.kind == "db" and e.break_index == 8 and e.ib_index == 3
    assert e.broken_level == pytest.approx(100.4)   # IB 实体上沿
    assert e.protective_swing == pytest.approx(99.8) # 摆动低
    assert e.break_index - e.ib_index >= 3           # DB: >= cbdb_dominant_min


# --------------------------- 正确性：CB（IB 左侧不同点位突破口，快速收盘突破）--------------------------- #
def test_cb_detection_left_breakout_distinct_point():
    df = _df([
        (101.5, 101.6, 101.2, 101.3),  # 0
        (101.3, 101.5, 100.9, 101.0),  # 1
        (101.0, 101.1, 100.3, 100.4),  # 2  CB 左侧突破口 high=101.1
        (100.4, 100.5, 99.8, 99.9),    # 3  swing low（实体顶100.4）
        (99.9, 100.1, 99.9, 100.05),   # 4  右确认1
        (100.05, 101.6, 100.0, 101.5), # 5  右确认2 + 收盘破 101.1 → CB(gap=2<3)
        (101.5, 101.7, 101.3, 101.6),  # 6
    ])
    evs = detect_cbdb_events(df, "long", StructureConfig())
    assert len(evs) == 1
    e = evs[0]
    assert e.kind == "cb" and e.break_index == 5 and e.ib_index == 3
    assert e.broken_level == pytest.approx(101.1)        # 左侧突破口
    assert e.broken_level != pytest.approx(100.4)        # CB 点位 != IB 实体顶
    assert e.protective_swing == pytest.approx(99.8)


# --------------------------- 收盘为准，不看影线 --------------------------- #
def test_break_is_close_based_not_wick():
    # idx7 的 high 穿过 100.4 但收盘未过 → 不触发；idx8 收盘才破 → DB@8
    df = _df([
        (102.0, 102.1, 101.5, 101.6),  # 0
        (101.6, 101.7, 101.0, 101.1),  # 1
        (101.1, 101.2, 100.3, 100.4),  # 2
        (100.4, 100.5, 99.8, 99.9),    # 3  swing low（实体顶100.4）
        (99.9, 100.2, 99.9, 100.1),    # 4
        (100.1, 100.3, 100.0, 100.2),  # 5  确认
        (100.2, 100.4, 100.1, 100.3),  # 6
        (100.3, 100.6, 100.2, 100.38), # 7  high=100.6 穿过但 close=100.38 未过
        (100.38, 100.7, 100.35, 100.55),# 8  close=100.55 破 → DB
    ])
    evs = detect_cbdb_events(df, "long", StructureConfig())
    assert len(evs) == 1
    assert evs[0].break_index == 8 and evs[0].kind == "db"   # 不是 7（影线被忽略）


# --------------------------- IB 锚定：落在已确认摆动点，且右侧已确认（无前视）--------------------------- #
@pytest.mark.parametrize("direction", ["long", "short"])
def test_ib_anchored_on_confirmed_swing(direction):
    df = regime_ohlc(n=1500, seed=17)
    cfg = StructureConfig()
    sh, sl = detect_swings(df, cfg.swing_lookback)
    valid = {s.index for s in (sl if direction == "long" else sh)}
    for e in detect_cbdb_events(df, direction, cfg):
        assert e.ib_index in valid                                  # IB = 已确认摆动点
        assert e.ib_index + cfg.swing_lookback <= e.break_index     # 右侧确认后才使用（防前视）
        if e.kind == "db":
            assert e.break_index - e.ib_index >= cfg.cbdb_dominant_min


# --------------------------- 无前视：CB/DB 截断不变性 --------------------------- #
def _sig(e):
    return (e.break_index, e.kind, round(e.broken_level, 6), round(e.protective_swing, 6), e.ib_index)


@pytest.mark.parametrize("direction", ["long", "short"])
def test_cbdb_no_lookahead_truncation(direction):
    df = random_walk_ohlc(n=1500, seed=29)
    cfg = StructureConfig()
    full = detect_cbdb_events(df, direction, cfg)
    n = len(df)
    for k in (400, 700, 1100, n - 1):
        sub = detect_cbdb_events(df.iloc[:k + 1], direction, cfg)
        full_le = [_sig(e) for e in full if e.break_index <= k]
        assert [_sig(e) for e in sub] == full_le, f"CB/DB 前视泄漏 @k={k}"


# --------------------------- 无前视：统一进场检测器截断不变性（三种模式）--------------------------- #
def _sig2(e):
    return (e.break_index, e.kind, round(e.broken_level, 6), round(e.protective_swing, 6))


@pytest.mark.parametrize("mode", ["any", "mss_only", "cbdb_only"])
def test_unified_detector_no_lookahead(mode):
    df = regime_ohlc(n=1500, seed=13)
    cfg = StructureConfig()
    cfg.structure_confirm_mode = mode
    full = detect_mss_events(df, "long", cfg)
    n = len(df)
    for k in (500, 900, 1300, n - 1):
        sub = detect_mss_events(df.iloc[:k + 1], "long", cfg)
        full_le = [_sig2(e) for e in full if e.break_index <= k]
        assert [_sig2(e) for e in sub] == full_le, f"统一检测器前视泄漏 mode={mode} @k={k}"
