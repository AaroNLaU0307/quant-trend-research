"""Robustness：参数网格形状/确定性、walk-forward 折数与结构、蒙特卡洛分布与破产风险。"""
import numpy as np
import pandas as pd
import pytest

from smc_mtf.analytics import PerfReport
from smc_mtf.config import StrategyConfig
from smc_mtf.instrument import get_default_instrument
from smc_mtf.robustness import Robustness, metric_net_profit, metric_trades
from smc_mtf.synthetic import regime_ohlc


@pytest.fixture(scope="module")
def small_data():
    return regime_ohlc(n=3000, base_price=100.0, trend_strength=0.08,
                       cycle_bars=1000, step_vol=0.3, seed=5)


def _fast_cfg():
    return StrategyConfig.default().override(**{
        "indicator.ema_fast": 8, "indicator.ema_slow": 21,
        "filters.enable_session_filter": False,
    })


def test_param_grid_shape_and_determinism(small_data):
    rob = Robustness(_fast_cfg())
    inst = get_default_instrument("EURUSD")
    va = [1.0, 1.5]          # structure.disp_atr_mult (★)
    vb = [0.5, 0.75]         # signal.atr_buffer (★)
    g1 = rob.param_grid(small_data, inst, "structure.disp_atr_mult", va,
                        "signal.atr_buffer", vb, metric=metric_net_profit)
    assert g1.shape == (2, 2)
    assert g1.index.name == "structure.disp_atr_mult"
    assert g1.columns.name == "signal.atr_buffer"
    # 确定性
    g2 = rob.param_grid(small_data, inst, "structure.disp_atr_mult", va,
                        "signal.atr_buffer", vb, metric=metric_net_profit)
    assert np.allclose(g1.to_numpy(), g2.to_numpy(), equal_nan=True)


def test_walk_forward_structure(small_data):
    rob = Robustness(_fast_cfg())
    inst = get_default_instrument("EURUSD")
    folds = rob.walk_forward(small_data, inst, is_bars=1000, oos_bars=500, step_bars=500)
    assert len(folds) == 4                       # start=0,500,1000,1500
    for f in folds:
        assert isinstance(f.oos_report, PerfReport)
        # OOS 段时间在数据范围内且晚于 IS 段
        assert f.oos_span[0] > f.is_span[0]
        assert f.oos_span[1] <= small_data.index[-1]
    pooled = rob.pooled_oos(folds)
    assert isinstance(pooled, pd.DataFrame)


def _fake_trade_log(pnls):
    return pd.DataFrame({"realized_pnl": np.asarray(pnls, dtype=float)})


def test_monte_carlo_bootstrap_distributions():
    rob = Robustness(StrategyConfig.default())
    tl = _fake_trade_log([300, -100, 250, -100, -100, 400, -100, 200] * 6)  # 正期望
    mc = rob.monte_carlo(tl, initial_equity=10_000, n_sims=2000, seed=1, mode="bootstrap",
                         ruin_drawdown_frac=0.5)
    assert 0.0 <= mc.risk_of_ruin <= 1.0
    # 回撤分位单调
    assert mc.dd_pct["p5"] <= mc.dd_pct["p50"] <= mc.dd_pct["p95"] <= mc.dd_pct["worst"]
    assert mc.dd_pct["mean"] >= 0.0
    lo, hi = mc.expectancy_ci
    assert lo <= hi
    # 终值有分散（bootstrap 改变终值）
    assert mc.raw_terminal.std() > 0


def test_monte_carlo_reshuffle_preserves_total():
    rob = Robustness(StrategyConfig.default())
    pnls = [300, -100, 250, -100, -100, 400, -100, 200] * 4
    tl = _fake_trade_log(pnls)
    mc = rob.monte_carlo(tl, initial_equity=10_000, n_sims=500, seed=2, mode="reshuffle")
    # 重排不改变终值（仅改变路径/回撤）→ 终值分布退化为常数
    expected_terminal = sum(pnls) / 10_000
    assert np.allclose(mc.raw_terminal, expected_terminal)
    assert mc.terminal_return["p5"] == pytest.approx(mc.terminal_return["p95"])
    # 但回撤仍有分散（路径风险）
    assert mc.raw_max_dd_pct.std() > 0


def test_monte_carlo_determinism():
    rob = Robustness(StrategyConfig.default())
    tl = _fake_trade_log([200, -100, 150, -100] * 10)
    a = rob.monte_carlo(tl, 10_000, n_sims=500, seed=42, mode="bootstrap")
    b = rob.monte_carlo(tl, 10_000, n_sims=500, seed=42, mode="bootstrap")
    assert a.risk_of_ruin == b.risk_of_ruin
    assert np.allclose(a.raw_max_dd_pct, b.raw_max_dd_pct)
