"""
POIEngine：
  - 构造一段含 "前高被更高高点突破 (BOS) + 腿内 FVG 落在 OTE 区" 的 H1 序列，
    断言生成一个 confluence_score>=2 的 POI（深度Fib + FVG）。
  - zone_overlap_pct / 缓解追踪的单元断言。
"""
import numpy as np
import pandas as pd
import pytest

from smc_mtf.config import StrategyConfig
from smc_mtf.poi import POIEngine, PDArray, PDArrayKind, zone_overlap_pct

# 事件段显式 OHLC（idx16 起）：低99.9 → 高110.1 的多头 impulse，腿内 FVG=[102,103] 落在 OTE。
_EVENT_ROWS = [
    # (open,  high,   low,    close)
    (99.7, 100.6, 99.6, 100.5),   # e0  idx16
    (100.5, 101.6, 100.4, 101.5), # e1  17
    (101.5, 103.1, 101.4, 103.0), # e2  18  SH1=103.1（将被突破）
    (103.0, 103.0, 101.9, 102.0), # e3  19  阴
    (102.0, 102.0, 100.4, 100.5), # e4  20  阴
    (100.5, 100.6, 99.9, 100.0),  # e5  21  SL=99.9（腿起点/origin）
    (100.0, 101.1, 100.0, 101.0), # e6  22
    (101.0, 102.0, 100.9, 101.8), # e7  23  high=102.0（FVG 下沿）
    (101.8, 105.7, 101.7, 105.5), # e8  24  位移K线
    (105.5, 106.1, 103.0, 106.0), # e9  25  low=103.0（FVG 上沿）→ FVG=[102,103]
    (106.0, 110.1, 105.9, 110.0), # e10 26  SH2=110.1（更高高点 → BOS）
    (110.0, 110.0, 107.9, 108.0), # e11 27
    (108.0, 108.0, 105.9, 106.0), # e12 28  腿末端确认(=SH2 idx26 + L2)
    (106.0, 106.0, 105.4, 105.5), # e13 29
    (105.5, 105.6, 105.4, 105.5), # e14 30
    (105.5, 106.1, 105.4, 106.0), # e15 31
    (106.0, 106.1, 105.9, 106.0), # e16 32
]


def _build_h1() -> pd.DataFrame:
    # 16 根交替 warmup（ATR>0 但无唯一摆动点），再接事件段
    o, h, l, c = [], [], [], []
    prev_close = 100.0
    for i in range(16):
        close = 100.0 + 0.3 * ((-1) ** i)
        open_ = 100.0 if i == 0 else prev_close
        o.append(open_); c.append(close)
        h.append(max(open_, close) + 0.1); l.append(min(open_, close) - 0.1)
        prev_close = close
    for (oo, hh, ll, cc) in _EVENT_ROWS:
        o.append(oo); h.append(hh); l.append(ll); c.append(cc)
    n = len(o)
    idx = pd.date_range("2024-03-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def test_build_poi_with_fvg_confluence():
    df = _build_h1()
    eng = POIEngine(StrategyConfig.default())
    pois = eng.build_pois(df, "long")
    assert len(pois) == 1, f"应恰好 1 个多头 POI，得到 {len(pois)}"
    poi = pois[0]

    assert poi.direction == "long"
    assert poi.leg.low == pytest.approx(99.9, abs=0.05)
    assert poi.leg.high == pytest.approx(110.1, abs=0.05)
    assert poi.created_index == 28               # SH2(26) + lookback(2)
    assert poi.confluence_score >= 2             # 深度Fib + 至少一个 PD Array
    assert any(f.kind == PDArrayKind.FVG for f in poi.factors), "应含腿内 FVG 汇聚因子"

    # 修正2：进场区 = 折价区 [retr 1.0, retr min_retracement] = [腿低, midpoint]（下半部）
    lo, hi = poi.zone
    mid = (poi.leg.low + poi.leg.high) / 2
    assert lo == pytest.approx(poi.leg.low)   # 下沿 = 腿低（retracement 1.0）
    assert hi == pytest.approx(mid)           # 上沿 = midpoint（retracement 0.5）
    assert lo < hi
    # 复核：贡献因子确实与 OTE 区满足重叠阈值（或距离，此处至少重叠）
    fvg = next(f for f in poi.factors if f.kind == PDArrayKind.FVG)
    assert zone_overlap_pct(poi.zone, fvg.zone) >= 0.5

    # 延伸目标已锚定（1.618 / 4.236 在腿高之上）
    assert poi.ext_be > poi.leg.high
    assert poi.ext_tp > poi.ext_be


def test_determinism():
    df = _build_h1()
    eng = POIEngine(StrategyConfig.default())
    a = eng.build_pois(df, "long")
    b = eng.build_pois(df, "long")
    assert len(a) == len(b) == 1
    assert a[0].zone == b[0].zone and a[0].confluence_score == b[0].confluence_score


def test_overlap_pct_math():
    assert zone_overlap_pct((100, 102), (101, 103)) == pytest.approx(0.5)
    assert zone_overlap_pct((100, 102), (103, 104)) == 0.0
    assert zone_overlap_pct((100, 102), (100.5, 101.0)) == pytest.approx(1.0)  # 窄区全包含


def test_mitigation_tracking():
    idx = pd.date_range("2024-03-01", periods=6, freq="1h", tz="UTC")
    # PD Array 区间 [100,101]，形成于 idx0
    df_hit = pd.DataFrame({
        "open": [102, 103, 104, 100.5, 105, 106],
        "high": [102.5, 103.5, 104.5, 101.2, 105, 106],
        "low":  [101.5, 102.5, 100.9, 100.0, 104, 105],  # idx3 回到区内
        "close":[102, 103, 104, 101.0, 105, 106],
    }, index=idx)
    a = PDArray(PDArrayKind.OB, "long", upper=101.0, lower=100.0, formed_index=0)
    assert POIEngine._is_mitigated(df_hit, a, upto_index=5) is True

    df_clean = df_hit.copy()
    df_clean.loc[:, ["low"]] = [[101.5], [102.5], [103.0], [104.0], [104.0], [105.0]]
    assert POIEngine._is_mitigated(df_clean, a, upto_index=5) is False
