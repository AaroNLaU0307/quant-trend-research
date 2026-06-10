"""
SignalEngine（v2 进场逻辑）：触发 = FVG(强制) AND (MSS OR CB/DB)。

构造一段 M5 序列：SH=102.0 → 回撤至 PROT=100.0 → 位移腿在 e9 收盘突破 102.0(MSS)，
e8 位移K线遗留 FVG=[101.0,101.2]；该序列同时会在 e8(24) 触发一个 CB（左侧突破口）。

测试分工：
  - entry/SL 数学：钉在 mss_only 模式（确定单一 MSS@25），验证三种 entry_mode。
  - OR 逻辑：any 模式应同时出现 mss 与 cb/db。
  - ablation：mss_only / cbdb_only 开关生效。
  - FVG 硬门槛：FVG 不达标时即便有结构突破也 0 信号。
"""
import pandas as pd
import pytest

from smc_mtf.config import EntryMode, StrategyConfig
from smc_mtf.fib import FibLeg
from smc_mtf.indicators import IndicatorEngine
from smc_mtf.poi import POI
from smc_mtf.signals import SignalEngine
import smc_structure

_EVENT_ROWS = [
    (100.5, 100.8, 100.4, 100.7),   # e0 16
    (100.7, 101.5, 100.6, 101.3),   # e1 17
    (101.3, 102.0, 101.2, 101.8),   # e2 18  SH=102.0
    (101.8, 101.8, 101.0, 101.1),   # e3 19
    (101.1, 101.2, 100.2, 100.3),   # e4 20
    (100.3, 100.5, 100.0, 100.2),   # e5 21  PROT=100.0
    (100.2, 100.9, 100.15, 100.8),  # e6 22
    (100.8, 101.0, 100.7, 100.95),  # e7 23  high=101.0 (FVG 下沿)
    (100.95, 101.95, 100.9, 101.9), # e8 24  位移K线（close<=102，未破）→ CB 触发
    (101.9, 102.6, 101.2, 102.4),   # e9 25  low=101.2>101.0 → FVG;close>102 破→MSS
    (102.4, 102.7, 102.1, 102.3),   # e10 26
    (102.3, 102.4, 101.9, 102.0),   # e11 27
    (102.0, 102.1, 101.7, 101.8),   # e12 28
    (101.8, 101.9, 101.5, 101.6),   # e13 29
    (101.6, 101.7, 101.4, 101.5),   # e14 30
]
MSS_IDX = 25
PROT = 100.0
FVG = (101.0, 101.2)


def _build_m5() -> pd.DataFrame:
    o, h, l, c = [], [], [], []
    prev = 100.5
    for i in range(16):
        close = 100.6 + 0.2 * ((-1) ** i)
        open_ = 100.5 if i == 0 else prev
        o.append(open_); c.append(close)
        h.append(max(open_, close) + 0.08); l.append(min(open_, close) - 0.08)
        prev = close
    for row in _EVENT_ROWS:
        o.append(row[0]); h.append(row[1]); l.append(row[2]); c.append(row[3])
    idx = pd.date_range("2024-04-01 08:00", periods=len(o), freq="5min", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def _poi(zone=(99.9, 100.6)) -> POI:
    leg = FibLeg("long", low=95.0, high=105.0, low_index=0, high_index=10)
    return POI(
        direction="long", leg=leg, zone=zone, created_index=0,
        created_ts=pd.Timestamp("2024-04-01 08:00", tz="UTC"), origin_index=0,
        confluence_score=2, factors=[],
        ext_be=leg.extension(1.618), ext_tp=leg.extension(4.236),
    )


def _mss_only_cfg():
    return StrategyConfig.default().override(**{"structure.structure_confirm_mode": "mss_only"})


@pytest.fixture
def m5():
    return _build_m5()


@pytest.fixture
def atr_val(m5):
    return float(IndicatorEngine(StrategyConfig.default()).atr(m5, 14).iat[MSS_IDX])


# --------------------------- MSS 路径（mss_only，确定单一）--------------------------- #
def test_mss_only_market_entry_and_sl(m5, atr_val):
    sigs = SignalEngine(_mss_only_cfg()).scan(m5, "long", _poi())
    assert len(sigs) == 1
    s = sigs[0]
    assert s.mss.kind == "mss"
    assert s.direction == "long"
    assert s.trigger_index == MSS_IDX and s.trigger_ts == m5.index[MSS_IDX]
    assert s.entry_mode == EntryMode.MARKET_ON_FVG and s.is_pending is False
    assert s.entry_ref_price == pytest.approx(102.4)          # 突破收盘
    assert s.fvg_zone == pytest.approx(FVG)
    assert s.sl_price == pytest.approx(PROT - 0.5 * atr_val)  # 结构低点 - 0.5*ATR
    assert s.risk_distance == pytest.approx(s.entry_ref_price - s.sl_price)
    assert "MSS" in s.reason


def test_mss_only_limit_modes(m5, atr_val):
    cfg50 = _mss_only_cfg().override(**{"signal.entry_mode": "limit_50"})
    cfgfar = _mss_only_cfg().override(**{"signal.entry_mode": "limit_far"})
    s50 = SignalEngine(cfg50).scan(m5, "long", _poi())[0]
    assert s50.is_pending is True and s50.entry_ref_price == pytest.approx(sum(FVG) / 2)
    sfar = SignalEngine(cfgfar).scan(m5, "long", _poi())[0]
    assert sfar.is_pending is True and sfar.entry_ref_price == pytest.approx(FVG[0])
    assert s50.sl_price == pytest.approx(PROT - 0.5 * atr_val)


# --------------------------- OR 逻辑（any）--------------------------- #
def test_any_mode_detects_both_mss_and_cbdb(m5, atr_val):
    """修正1：方向确认 = MSS 或 CB/DB 任一即可 → any 模式两类都应出现。"""
    sigs = SignalEngine(StrategyConfig.default()).scan(m5, "long", _poi())
    kinds = {s.mss.kind for s in sigs}
    assert "mss" in kinds
    assert kinds & {"cb", "db"}, f"应有 CB/DB 触发，实际 kinds={kinds}"
    # MSS 那个仍保持正确的进场/SL
    mss = next(s for s in sigs if s.mss.kind == "mss")
    assert mss.trigger_index == MSS_IDX
    assert mss.entry_ref_price == pytest.approx(102.4)
    assert mss.sl_price == pytest.approx(PROT - 0.5 * atr_val)


def test_cbdb_only_mode_has_no_mss(m5):
    sigs = SignalEngine(
        StrategyConfig.default().override(**{"structure.structure_confirm_mode": "cbdb_only"})
    ).scan(m5, "long", _poi())
    assert len(sigs) >= 1
    assert all(s.mss.kind in ("cb", "db") for s in sigs)


# --------------------------- FVG 硬门槛 --------------------------- #
def test_fvg_is_mandatory_gate(m5):
    """FVG 不达标(阈值拉满)时，即便存在 CB/DB 结构突破也应 0 信号 → FVG 是唯一硬门槛。"""
    cfg = StrategyConfig.default().override(**{"structure.fvg_min_atr_mult": 100.0})
    # 结构突破仍存在（证明被过滤的是 FVG，而非缺结构）
    assert len(smc_structure.detect_cbdb_events(m5, "long", cfg.to_structure_config())) > 0
    assert SignalEngine(cfg).scan(m5, "long", _poi()) == []


# --------------------------- POI 区门槛 --------------------------- #
def test_poi_zone_gates_protective_swing(m5):
    """保护位(~100.0)不在 POI 区 → MSS 与 CB/DB 的保护位都被 poi_zone 过滤 → 无信号。"""
    eng = SignalEngine(StrategyConfig.default())
    assert eng.scan(m5, "long", _poi(zone=(105.0, 106.0))) == []
