"""蒙特卡洛风险模块（改动二）健全性测试。"""
import numpy as np
import pytest

from smc_mtf.montecarlo import _equity_paths, run_mc


def test_shuffle_terminal_is_order_invariant():
    """乘式复利下，shuffle（无放回置换）终值对顺序不变 → 终值方差≈0。
    这正是模块只用 shuffle 测回撤、用 bootstrap 测终值的理由。"""
    rng = np.random.default_rng(0)
    r = rng.normal(0.1, 1.0, 60)
    sh = rng.permuted(np.tile(r, (2000, 1)), axis=1)
    eq = _equity_paths(sh, 0.005)
    term = eq[:, -1]
    assert term.std() < 1e-9  # 所有置换终值相同


def test_mc_basic_shapes_and_ruin_monotonic():
    rng = np.random.default_rng(1)
    r = rng.normal(0.05, 1.2, 200)
    mc = run_mc(r, risk_frac=0.005, n_sims=3000, seed=3)
    assert mc["n_trades"] == 200
    # 破产阈值越高，概率越低（单调）
    for blk in ("shuffle_dd", "bootstrap_dd"):
        assert mc[blk]["ruin20"] >= mc[blk]["ruin30"] - 1e-9
        assert 0.0 <= mc[blk]["ruin30"] <= mc[blk]["ruin20"] <= 1.0
        assert mc[blk]["worst"] >= mc[blk]["p95"] >= mc[blk]["median"] >= 0.0
    # 终值 95% 区间包含中位
    tm = mc["terminal"]
    assert tm["p05"] <= tm["median"] <= tm["p95"]
    # fan chart 分位带单调：5% <= 50% <= 95%（逐点）
    fb = mc["fan_bs"]
    assert np.all(fb[5] <= fb[50] + 1e-9) and np.all(fb[50] <= fb[95] + 1e-9)


def test_mc_insufficient_sample():
    mc = run_mc(np.array([0.1, -0.2, 0.3]), n_sims=1000)
    assert mc.get("insufficient") is True


def test_positive_edge_terminal_above_one():
    """强正期望序列：bootstrap 终值中位应 >1（账户增长）。"""
    r = np.full(150, 0.5)            # 恒 +0.5R
    mc = run_mc(r, risk_frac=0.01, n_sims=2000, seed=5)
    assert mc["terminal"]["median"] > 1.0
    assert mc["real_terminal"] > 1.0
