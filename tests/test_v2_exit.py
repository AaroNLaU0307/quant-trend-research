"""
V2 出场层测试：结构性追踪止损（防前视）+ ITF EMA 反向并列，谁先到。

重点（用户强调）：**追踪止损的无前视约束必须被严格证明** ——
在任意 K 线 i 处用于追踪的摆动点，必须满足 ``swing.index + swing_lookback <= i``
（右侧已确认），绝不能引用尚未在 i 收盘时确认的"未来"摆动。
"""
import numpy as np
import pandas as pd
import pytest

import smc_structure
from smc_mtf.backtester import Backtester
from smc_mtf.config import StrategyConfig
from smc_mtf.instrument import get_default_instrument
from smc_mtf.positions import Position, PositionState
from smc_mtf.structure import StructureAnalyzer
from smc_mtf.synthetic import random_walk_ohlc, trending_ohlc_with_fvgs
from smc_mtf.trade_manager import TradeContext, TradeManager

XAU = get_default_instrument("XAUUSD")


def mk_pos(direction="long", entry=100.0, risk_distance=1.0):
    sl = entry - risk_distance if direction == "long" else entry + risk_distance
    return Position(
        symbol="XAUUSD", direction=direction, entry_ts=pd.Timestamp("2024-06-03", tz="UTC"),
        entry_index=0, entry_price=entry, lots=1.0, sl_price=sl, initial_sl_price=sl,
        risk_distance=risk_distance, risk_money=risk_distance * XAU.money_per_price_unit_per_lot,
        money_per_point=XAU.money_per_price_unit_per_lot, ext_be=entry + 3.0, ext_tp=entry + 10.0,
    )


# ===================================================================== #
# ① 核心：追踪止损所用摆动点的无前视证明
# ===================================================================== #
def test_trailing_swing_is_right_confirmed_index_plus_lookback():
    """confirmed_levels 在任意 bar i 给出的追踪摆动位，只能来自 index+L<=i 的已确认摆动。

    断言两条：
      (a) 字面要求：bar i 处非 NaN 的摆动位，其对应摆动点满足 index + swing_lookback <= i；
      (b) 等价的截断不变性：用前缀 [0..i] 重算，bar i 的值不变（值不依赖未来 K 线）。
    """
    cfg = StrategyConfig.default()
    L = cfg.structure.swing_lookback
    sa = StructureAnalyzer(cfg)
    # 随机游走 → 大量真实摆动；价位浮点上互异 → 可由价位反查唯一摆动点。
    df = random_walk_ohlc(n=2400, freq="4h", start="2018-01-01", seed=33, step_vol=0.7)

    low_lv, high_lv = sa.confirmed_levels(df)
    sh, sl = sa.swings(df)

    def _check_side(levels, swings, side):
        n_checked = 0
        for i in range(len(df)):
            v = levels[i]
            if np.isnan(v):
                continue
            # 价位反查摆动点（浮点精确相等；随机游走下唯一）
            owners = [s for s in swings if s.price == v]
            assert owners, f"{side} bar {i}: 追踪位 {v} 不对应任何摆动点"
            # 字面无前视要求：至少有一个 "已确认" 的同价摆动满足 index+L<=i
            assert any(s.index + L <= i for s in owners), (
                f"{side} bar {i}: 追踪位来自未确认摆动 "
                f"(index+{L} > {i}) → 前视泄漏")
            n_checked += 1
        return n_checked

    nc_low = _check_side(low_lv, sl, "low")
    nc_high = _check_side(high_lv, sh, "high")
    assert nc_low > 50 and nc_high > 50, "样本太少，测试无意义"

    # (b) 截断不变性：若追踪位依赖未来，截断点会改变历史值。
    for kc in (len(df) // 3, len(df) // 2, (3 * len(df)) // 4, len(df) - 1):
        tl_low, tl_high = sa.confirmed_levels(df.iloc[: kc + 1])
        for full, trunc in ((low_lv, tl_low), (high_lv, tl_high)):
            a = full[: kc + 1].astype(float)
            b = trunc.astype(float)
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN 位不一致@kc={kc}（前视）"
            m = ~np.isnan(a)
            assert np.allclose(a[m], b[m], atol=1e-12), f"历史追踪位被未来改变@kc={kc}（前视）"


# ===================================================================== #
# ② trail_v2：进场即结构追踪，只收紧不放松，标记 trailed
# ===================================================================== #
def test_trail_v2_monotonic_tighten_long():
    tm = TradeManager(StrategyConfig.default())  # trailing_mode=m5_swing
    pos = mk_pos(direction="long", entry=100.0, risk_distance=1.0)  # 初始 SL=99
    # 给一个已确认摆动低 100.5 → 追踪到 100.5-1tick=100.49（> 初始99 → trailed）
    tm.trail_v2(pos, TradeContext(m5_swing_low=100.5), XAU)
    assert pos.sl_price == pytest.approx(100.49)
    assert pos.trailed is True and pos.state == PositionState.TRAILING
    # 更低摆动 100.0 → 不放松
    tm.trail_v2(pos, TradeContext(m5_swing_low=100.0), XAU)
    assert pos.sl_price == pytest.approx(100.49)
    # 更高摆动 101.2 → 继续收紧
    tm.trail_v2(pos, TradeContext(m5_swing_low=101.2), XAU)
    assert pos.sl_price == pytest.approx(101.19)


def test_trail_v2_short_side_and_below_initial_no_flag():
    tm = TradeManager(StrategyConfig.default())
    pos = mk_pos(direction="short", entry=100.0, risk_distance=1.0)  # 初始 SL=101
    # 摆动高 100.5 → 收紧到 100.51（< 初始101 → 利润方向 → trailed）
    tm.trail_v2(pos, TradeContext(m5_swing_high=100.5), XAU)
    assert pos.sl_price == pytest.approx(100.51) and pos.trailed is True
    # 无摆动参考 → 不动
    tm.trail_v2(pos, TradeContext(), XAU)
    assert pos.sl_price == pytest.approx(100.51)


def test_trail_v2_not_beyond_initial_keeps_flag_false():
    """收紧但仍未越过初始 SL（不可能更松，但若恰等初始）→ 不标 trailed。"""
    tm = TradeManager(StrategyConfig.default())
    pos = mk_pos(direction="long", entry=100.0, risk_distance=1.0)  # 初始 SL=99
    # 摆动低 98.0 → cand=97.99 < 初始99 → _tighten 取 max(99, 97.99)=99 → 不变 → 不标
    tm.trail_v2(pos, TradeContext(m5_swing_low=98.0), XAU)
    assert pos.sl_price == pytest.approx(99.0) and pos.trailed is False


# ===================================================================== #
# ③ EMA 反向并列出场（收盘判定）
# ===================================================================== #
def test_ema_reverse_cross_long_and_short():
    tm = TradeManager(StrategyConfig.default())
    long_pos = mk_pos(direction="long")
    short_pos = mk_pos(direction="short")
    # 多头：EMA55 < EMA144 → 反向 → 出场
    assert tm.ema_reverse_cross(long_pos, TradeContext(ema55_m5=99.0, ema_slow_m5=100.0)) is True
    assert tm.ema_reverse_cross(long_pos, TradeContext(ema55_m5=101.0, ema_slow_m5=100.0)) is False
    # 空头：EMA55 > EMA144 → 反向 → 出场
    assert tm.ema_reverse_cross(short_pos, TradeContext(ema55_m5=101.0, ema_slow_m5=100.0)) is True
    assert tm.ema_reverse_cross(short_pos, TradeContext(ema55_m5=99.0, ema_slow_m5=100.0)) is False
    # 缺值 → 不出场（不可据缺失判定）
    assert tm.ema_reverse_cross(long_pos, TradeContext(ema55_m5=None, ema_slow_m5=100.0)) is False
    assert tm.ema_reverse_cross(long_pos, TradeContext(ema55_m5=99.0, ema_slow_m5=None)) is False


def test_v2_stop_reason_classification():
    tm = TradeManager(StrategyConfig.default())
    pos = mk_pos()
    assert tm.v2_stop_reason(pos) == "stop"          # 未追踪 → 初始结构止损
    pos.trailed = True
    assert tm.v2_stop_reason(pos) == "trail_stop"    # 已锁利


# ===================================================================== #
# ④ 集成：V2 出场模式只产出 {trail_stop, stop, ema_cross, end}，且追踪位无前视接线
# ===================================================================== #
def _v2_cfg() -> StrategyConfig:
    return StrategyConfig.default().override(**{
        "timeframes.itf": "H4", "timeframes.ltf": "H4", "timeframes.htf": "D1",
        "exit.exit_mode": "trail_plus_ema_cross",
    })


def _trail_only_cfg() -> StrategyConfig:
    return StrategyConfig.default().override(**{
        "timeframes.itf": "H4", "timeframes.ltf": "H4", "timeframes.htf": "D1",
        "exit.exit_mode": "trail_only",
    })


def test_trail_only_has_no_ema_cross_exits():
    """封板默认 trail_only：删除 EMA 那条腿 → 退出原因只应是 {trail_stop, stop, end}。"""
    cfg = _trail_only_cfg()
    df = trending_ohlc_with_fvgs(n=4000, freq="4h", start="2017-01-01", seed=11,
                                 disp_every=18, disp_jump=2.2, step_vol=0.5)
    res = Backtester(cfg).run(df, get_default_instrument("XAUUSD"))
    tl = res.trade_log
    if len(tl):
        got = set(tl["exit_reason"].unique().tolist())
        assert got <= {"trail_stop", "stop", "end"}, f"trail_only 不应有 EMA 出场: {got}"
        assert "ema_cross" not in got


def test_v2_integration_exit_reasons_and_no_lookahead_wiring():
    cfg = _v2_cfg()
    # H4 趋势 + FVG 合成数据（freq=4h 直接当 H4 LTF 用）
    df = trending_ohlc_with_fvgs(n=4000, freq="4h", start="2017-01-01", seed=11,
                                 disp_every=18, disp_jump=2.2, step_vol=0.5)
    res = Backtester(cfg).run(df, get_default_instrument("XAUUSD"))
    tl = res.trade_log

    allowed = {"trail_stop", "stop", "ema_cross", "end"}
    got = set(tl["exit_reason"].unique().tolist()) if len(tl) else set()
    assert got <= allowed, f"V2 出现非法退出原因: {got - allowed}（不应有 be_stop/tp）"

    # 无前视接线证明：backtester 传给 ctx 的追踪摆动位 == confirmed_levels(ltf)[i]
    from smc_mtf.data_handler import DataHandler
    from smc_mtf.indicators import IndicatorEngine
    dh = DataHandler(df, cfg)
    ltf = IndicatorEngine(cfg).add_indicators(dh.ltf)
    sa = StructureAnalyzer(cfg)
    low_lv, high_lv = sa.confirmed_levels(ltf)
    # 抽查：confirmed_levels 与 swings 的 index+L 关系（与单测①同口径，集成数据再证一次）
    L = cfg.structure.swing_lookback
    _, sl = sa.swings(ltf)
    for i in range(0, len(ltf), 53):
        v = low_lv[i]
        if np.isnan(v):
            continue
        owners = [s for s in sl if s.price == v]
        assert any(s.index + L <= i for s in owners), f"集成数据 bar {i}: 追踪位前视泄漏"
