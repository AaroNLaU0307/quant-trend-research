"""
§12.4.2 无前视保证测试（构建顺序第 1 步要求"先写无前视测试"）。

核心断言：把未来数据删除/置 NaN **不改变历史对齐值**。即 LTF 第 t 根所引用的
HTF/ITF 数据，只取决于截至 t 的已收盘高周期K线。
"""
import numpy as np
import pandas as pd
import pytest

from smc_mtf.config import StrategyConfig, tf_to_minutes
from smc_mtf.data_handler import DataHandler
from smc_mtf.synthetic import random_walk_ohlc

ALIGNED_COLS = [f"{p}_{c}" for p in ("htf", "itf") for c in ("open", "high", "low", "close")]


@pytest.fixture
def cfg() -> StrategyConfig:
    return StrategyConfig.default()


@pytest.fixture
def ltf() -> pd.DataFrame:
    # 5 天 M5（含完整 D1 / H1 多根），固定种子可复现
    return random_walk_ohlc(n=5 * 288, freq="5min", start="2024-01-08 00:00", seed=21)


def _assert_frame_equal_nan(a: pd.Series, b: pd.Series) -> None:
    """逐元素相等，NaN==NaN 视为相等。"""
    am, bm = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    assert np.array_equal(np.isnan(am), np.isnan(bm)), "NaN 位置不一致（疑似前视泄漏）"
    mask = ~np.isnan(am)
    assert np.allclose(am[mask], bm[mask], atol=1e-12), "已知值不一致（疑似前视泄漏）"


def test_truncation_invariance(cfg, ltf):
    """对多个截断点：用 [0..kc] 的数据重算对齐列，必须与全量数据在 [0..kc] 完全一致。
    若历史对齐值依赖未来 K 线，截断会改变它们 → 断言失败。"""
    full = DataHandler(ltf, cfg).build_aligned_ohlc()
    n = len(ltf)
    for kc in (n // 4, n // 2, (3 * n) // 4, n - 1):
        trunc = DataHandler(ltf.iloc[: kc + 1], cfg).build_aligned_ohlc()
        assert len(trunc) == kc + 1
        for col in ALIGNED_COLS:
            _assert_frame_equal_nan(full[col].iloc[: kc + 1], trunc[col])


def test_closed_asof_returns_only_closed_bars(cfg, ltf):
    """closed_asof 返回的高周期K线，其收盘时间必须 <= 参考时刻 ts。"""
    dh = DataHandler(ltf, cfg)
    itf = dh.resample(cfg.timeframes.itf)
    dur = pd.Timedelta(minutes=tf_to_minutes(cfg.timeframes.itf))
    for ts in ltf.index[100::137]:
        sl = dh.closed_asof(itf, cfg.timeframes.itf, ts)
        if not sl.empty:
            assert bool(((sl.index + dur) <= ts).all()), "closed_asof 返回了未收盘的高周期K线"


def test_aligned_matches_closed_asof(cfg, ltf):
    """两套无前视机制互证：右对齐(shift+ffill)的 itf_close == closed_asof 最后一根的 close。"""
    dh = DataHandler(ltf, cfg)
    aligned = dh.build_aligned_ohlc()
    itf = dh.resample(cfg.timeframes.itf)
    tf = cfg.timeframes.itf
    for ts in ltf.index[200::97]:
        sl = dh.closed_asof(itf, tf, ts)
        a = aligned.loc[ts, "itf_close"]
        if sl.empty:
            assert np.isnan(a)
        else:
            assert a == pytest.approx(float(sl["close"].iloc[-1]))


def test_no_future_close_leaks_into_alignment(cfg, ltf):
    """直接对账：对随机若干 LTF 时刻，aligned 的 htf_high 不得等于任何"尚未收盘"
    高周期K线的 high（防止极端实现里把当前在形成的高周期K线泄漏进来）。"""
    dh = DataHandler(ltf, cfg)
    aligned = dh.build_aligned_ohlc()
    htf = dh.resample(cfg.timeframes.htf)
    dur = pd.Timedelta(minutes=tf_to_minutes(cfg.timeframes.htf))
    for ts in ltf.index[300::211]:
        val = aligned.loc[ts, "htf_high"]
        if np.isnan(val):
            continue
        future_or_forming = htf.loc[(htf.index + dur) > ts]
        # 允许浮点意义下不等；用 close 时间过滤后，aligned 值应来自已收盘集合
        closed = htf.loc[(htf.index + dur) <= ts]
        assert not closed.empty
        assert val == pytest.approx(float(closed["high"].iloc[-1]))
