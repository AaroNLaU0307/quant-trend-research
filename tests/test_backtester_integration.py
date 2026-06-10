"""
端到端冒烟（§12.4 "先用单一品种 + 跑通"）：
  - 引擎在合成趋势数据上无异常跑完；
  - 账本自洽：期末 balance == 初始 + Σ realized_pnl，且与权益曲线末值一致；
  - 完全确定性（同 config 同种子 → 完全相同输出）；
  - Analytics 产出报告，N 与 trade_log 一致。
（说明：为在可控数据量内让多周期偏置可用，缩短 EMA 周期；这是参数调整而非逻辑改动。）
"""
import numpy as np
import pytest

from smc_mtf.analytics import Analytics
from smc_mtf.backtester import Backtester
from smc_mtf.config import StrategyConfig
from smc_mtf.instrument import get_default_instrument
from smc_mtf.synthetic import regime_ohlc


def _smoke_cfg() -> StrategyConfig:
    # 短 EMA → D1 偏置在 ~数十根日线内可用；关时段过滤以充分演练成交链路
    return StrategyConfig.default().override(**{
        "indicator.ema_fast": 5,
        "indicator.ema_slow": 10,
        "filters.enable_session_filter": False,
    })


@pytest.fixture(scope="module")
def data():
    # ~40 天 M5 趋势/回撤交替数据
    return regime_ohlc(n=12000, freq="5min", base_price=100.0,
                       trend_strength=0.09, cycle_bars=3000, step_vol=0.30, seed=11)


def test_engine_runs_and_ledger_consistent(data):
    cfg = _smoke_cfg()
    inst = get_default_instrument("EURUSD")
    res = Backtester(cfg).run(data, inst)

    # 权益曲线覆盖每根 K 线
    assert len(res.equity_curve) == len(data)
    # 账本自洽
    pnl_sum = res.trade_log["realized_pnl"].sum() if not res.trade_log.empty else 0.0
    assert res.portfolio.balance == pytest.approx(cfg.backtest.initial_equity + pnl_sum, abs=1e-6)
    assert res.equity_curve["balance"].iloc[-1] == pytest.approx(res.portfolio.balance, abs=1e-6)
    # 无残余持仓（末尾已平）
    assert len(res.portfolio.open_positions) == 0
    # meta 计数齐全
    for k in ("n_pois", "n_signals", "n_trades"):
        assert k in res.meta
    # 该数据应至少形成若干 POI（POI 层确有参与）
    assert res.meta["n_pois"] > 0


def test_determinism(data):
    cfg = _smoke_cfg()
    inst = get_default_instrument("EURUSD")
    a = Backtester(cfg).run(data, inst)
    b = Backtester(cfg).run(data, inst)
    assert a.meta == b.meta
    assert a.portfolio.balance == pytest.approx(b.portfolio.balance, abs=1e-9)
    assert len(a.trade_log) == len(b.trade_log)
    if not a.trade_log.empty:
        assert np.allclose(a.trade_log["realized_pnl"].to_numpy(),
                           b.trade_log["realized_pnl"].to_numpy(), atol=1e-9)


def test_analytics_report(data):
    cfg = _smoke_cfg()
    inst = get_default_instrument("EURUSD")
    res = Backtester(cfg).run(data, inst)
    rep = Analytics(cfg).report(res.trade_log, res.equity_curve, n_boot=1000)
    assert rep.n_trades == len(res.trade_log)
    # 报告可格式化（不抛异常）
    assert isinstance(rep.format(), str)
    # trade_log schema 完整（§11.1 关键字段）
    for col in ("entry_ts", "exit_ts", "direction", "lots", "realized_r",
                "exit_reason", "commission", "swap", "spread_cost", "mae_r", "mfe_r"):
        assert col in res.trade_log.columns
