"""Tests for allocation walk-forward backtester."""

import numpy as np
import pandas as pd
import pytest

from backtest.backtester import AllocationPortfolio, Backtester
from backtest.data_loader import generate_synthetic_ohlcv
from backtest.performance import PerformanceAnalyzer


@pytest.fixture
def config():
    return {
        "backtest": {
            "train_window": 200,
            "test_window": 40,
            "step_size": 40,
            "initial_capital": 100_000,
            "slippage_pct": 0.0005,
            "fill_delay_bars": 1,
            "rebalance_threshold": 0.10,
        },
        "hmm": {
            "n_candidates": [3],
            "n_init": 2,
            "min_train_bars": 150,
            "stability_bars": 1,
            "flicker_threshold": 100,
            "min_confidence": 0.3,
        },
        "strategy": {
            "low_vol_allocation": 0.95,
            "high_vol_allocation": 0.60,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.10,
        },
    }


@pytest.fixture
def ohlcv():
    return generate_synthetic_ohlcv("2020-01-01", "2023-06-30", seed=7)


def test_backtest_runs(config, ohlcv):
    result = Backtester(config).run(ohlcv, "SPY")
    assert len(result.equity_curve) > 50
    assert len(result.regimes) == len(result.equity_curve)
    assert result.equity_curve.iloc[0] > 0


def test_trades_on_allocation_change(config, ohlcv):
    result = Backtester(config).run(ohlcv, "SPY")
    if result.trades:
        t = result.trades[0]
        assert t.prev_allocation != t.new_allocation or t.shares_delta != 0


def test_performance_metrics(config, ohlcv):
    result = Backtester(config).run(ohlcv, "SPY")
    metrics = PerformanceAnalyzer().analyze(result)
    assert "sharpe_ratio" in metrics
    assert "cagr_pct" in metrics
    assert "regime_table" in metrics


def test_regime_history_includes_labels(config, ohlcv):
    result = Backtester(config).run(ohlcv, "SPY")
    history = result.to_dataframes()["regime_history"]
    assert "regime" in history.columns
    assert "regime_id" in history.columns
    assert "close" in history.columns
    assert len(history) == len(result.equity_curve)


def test_regime_plot_saved(config, ohlcv, tmp_path):
    pytest.importorskip("matplotlib")
    from backtest.regime_plot import save_regime_price_plot

    result = Backtester(config).run(ohlcv, "SPY")
    out = save_regime_price_plot(result, tmp_path / "regime_plot.png")
    assert out is not None
    assert out.exists()
    assert out.stat().st_size > 0


def test_margin_leverage():
    p = AllocationPortfolio(100_000)
    p.rebalance(1.25, 50.0, 0.0)
    assert p.cash < 0 or p.shares * 50 > p.equity(50) * 0.99
