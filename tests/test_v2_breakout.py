"""
V2 改动一/三 防前视测试：Donchian 突破水平 + ADX regime 过滤。

要点：
  - 突破水平 = rolling(N).shift(1) → 任意 bar i 只看过去 N 根**已收盘**(不含 i) → 截断不变。
  - ADX = Wilder 递归平滑 → 严格因果 → 截断不变（前缀重算历史值不变）。
  - 集成：突破回测产出 donchian_* 进场、退出原因合法、ADX 过滤确实减少成交。
"""
import numpy as np
import pandas as pd
import pytest

from smc_mtf.backtester import Backtester
from smc_mtf.config import StrategyConfig
from smc_mtf.indicators import IndicatorEngine
from smc_mtf.instrument import get_default_instrument
from smc_mtf.synthetic import random_walk_ohlc, trending_ohlc_with_fvgs


# ===================================================================== #
# ① Donchian 突破水平：防前视（只用过去 N 根已收盘）
# ===================================================================== #
def _donchian(df: pd.DataFrame, n: int):
    hi = df["high"].rolling(n).max().shift(1).to_numpy()
    lo = df["low"].rolling(n).min().shift(1).to_numpy()
    return hi, lo


def test_donchian_level_uses_only_past_n_closed_bars():
    df = random_walk_ohlc(n=1500, freq="4h", start="2018-01-01", seed=5, step_vol=0.6)
    n = 20
    hi, lo = _donchian(df, n)
    high = df["high"].to_numpy(); low = df["low"].to_numpy()
    checked = 0
    for i in range(n, len(df)):
        # 字面断言：水平 = 过去 [i-n, i-1] 的极值，**不含当前 bar i**
        assert hi[i] == pytest.approx(high[i - n:i].max())
        assert lo[i] == pytest.approx(low[i - n:i].min())
        # 当前 bar 的 high 绝不参与（除非恰等于过去极值；用严格下标证明不含 i）
        checked += 1
    assert checked > 1000


def test_donchian_truncation_invariance():
    """前缀 [0..k] 重算的突破水平，必须与全量在 [0..k] 完全一致（不依赖未来 bar）。"""
    df = random_walk_ohlc(n=1200, freq="4h", start="2019-01-01", seed=8, step_vol=0.5)
    n = 20
    full_hi, full_lo = _donchian(df, n)
    for k in (300, 600, 900, len(df) - 1):
        thi, tlo = _donchian(df.iloc[: k + 1], n)
        for full, trunc in ((full_hi, thi), (full_lo, tlo)):
            a = full[: k + 1]; b = trunc
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN 位不一致@k={k}（前视）"
            m = ~np.isnan(a)
            assert np.allclose(a[m], b[m], atol=1e-12), f"历史突破水平被未来改变@k={k}（前视）"


# ===================================================================== #
# ② ADX：Wilder 递归 → 因果 → 截断不变
# ===================================================================== #
def test_adx_truncation_invariance():
    cfg = StrategyConfig.default()
    ind = IndicatorEngine(cfg)
    df = random_walk_ohlc(n=1500, freq="4h", start="2017-06-01", seed=12, step_vol=0.6)
    full = ind.adx(df, cfg.signal.adx_period).to_numpy()
    assert np.isfinite(full[-200:]).any(), "ADX 全 NaN，测试无意义"
    for k in (200, 500, 900, len(df) - 1):
        trunc = ind.adx(df.iloc[: k + 1], cfg.signal.adx_period).to_numpy()
        a = full[: k + 1]; b = trunc
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"ADX NaN 位不一致@k={k}（前视）"
        m = ~np.isnan(a)
        assert np.allclose(a[m], b[m], atol=1e-9), f"历史 ADX 被未来改变@k={k}（前视）"


def test_adx_in_range_0_100():
    cfg = StrategyConfig.default()
    df = random_walk_ohlc(n=800, freq="4h", seed=3, step_vol=0.5)
    adx = IndicatorEngine(cfg).adx(df, cfg.signal.adx_period).to_numpy()
    fin = adx[np.isfinite(adx)]
    assert (fin >= -1e-9).all() and (fin <= 100 + 1e-9).all()


# ===================================================================== #
# ③ 集成：突破回测合法 + ADX 过滤减少成交
# ===================================================================== #
def _bcfg(itf="H4", adx=False):
    return StrategyConfig.default().override(**{
        "timeframes.htf": "D1", "timeframes.itf": itf, "timeframes.ltf": itf,
        "exit.exit_mode": "trail_plus_ema_cross",
        "signal.entry_strategy": "donchian_breakout",
        "signal.enable_adx_filter": adx,
    })


def test_breakout_integration_reasons_and_exits():
    df = trending_ohlc_with_fvgs(n=4000, freq="4h", start="2016-01-01", seed=11,
                                 disp_every=18, disp_jump=2.2, step_vol=0.5)
    res = Backtester(_bcfg()).run(df, get_default_instrument("XAUUSD"))
    tl = res.trade_log
    assert res.meta["entry_strategy"] == "donchian_breakout"
    assert res.meta["n_pois"] == 0, "突破模式不应构建 POI（结构性替换形态机制）"
    if len(tl):
        assert tl["entry_reason"].str.startswith("donchian").all(), "进场依据应全为 donchian 突破"
        assert set(tl["exit_reason"].unique()) <= {"trail_stop", "stop", "ema_cross", "end"}


def test_adx_filter_actually_blocks_signals():
    """ADX 过滤确实拦截了部分突破（n_adx_blocked>0），且开启后产出仍合法。
    注：因"一品种一持仓"的路径依赖，过滤后总成交数不保证单调减少（拦掉一笔长持仓
    可能腾出账户接更多短单），故只断言"确有拦截"而非成交数不等式。"""
    df = trending_ohlc_with_fvgs(n=6000, freq="4h", start="2016-01-01", seed=7,
                                 disp_every=16, disp_jump=2.0, step_vol=0.55)
    inst = get_default_instrument("XAUUSD")
    off = Backtester(_bcfg(adx=False)).run(df, inst)
    on = Backtester(_bcfg(adx=True)).run(df, inst)
    assert off.meta["n_adx_blocked"] == 0, "ADX 关闭时不应有拦截计数"
    assert on.meta["n_adx_blocked"] > 0, "ADX 开启时应拦截部分低趋势强度突破"
    if len(on.trade_log):
        assert set(on.trade_log["exit_reason"].unique()) <= {"trail_stop", "stop", "ema_cross", "end"}
