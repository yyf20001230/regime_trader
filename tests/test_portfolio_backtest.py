"""Smoke tests for multi-name portfolio backtester."""

import pytest

from backtest.data_loader import generate_synthetic_ohlcv
from backtest.portfolio_backtester import (
    MultiSymbolPortfolio,
    PortfolioBacktester,
    equal_weight_benchmark,
)


@pytest.fixture
def config():
    return {
        "backtest": {
            "train_window": 120,
            "test_window": 60,
            "step_size": 60,
            "initial_capital": 100_000,
            "slippage_pct": 0.0005,
            "fill_delay_bars": 1,
            "portfolio_walk_forward": False,
        },
        "hmm": {
            "n_candidates": [3],
            "n_init": 2,
            "min_train_bars": 100,
            "stability_bars": 1,
            "flicker_threshold": 100,
            "min_confidence": 0.3,
        },
        "selection": {
            "max_daily_names": 2,
            "min_score": 0.01,
            "exit_score": 0.02,
        },
        "portfolio": {
            "max_exposure": 0.60,
            "max_single_position": 0.30,
            "reallocation_threshold": 0.05,
        },
        "strategy": {
            "low_vol_allocation": 0.90,
            "high_vol_allocation": 0.50,
            "rebalance_threshold": 0.10,
        },
        "risk": {"max_exposure": 0.60, "max_single_position": 0.30},
    }


def test_multi_symbol_portfolio_weights():
    p = MultiSymbolPortfolio(100_000)
    p.shares["A"] = 100
    p.shares["B"] = 50
    prices = {"A": 100.0, "B": 200.0}
    w = p.weights(prices)
    assert w["A"] == pytest.approx(100 * 100 / 120_000)
    assert w["B"] == pytest.approx(50 * 200 / 120_000)


def test_portfolio_backtest_runs(config):
    syms = ["AAA", "BBB", "CCC"]
    ohlcv = {
        s: generate_synthetic_ohlcv("2021-01-01", "2023-06-30", seed=hash(s) % 1000)
        for s in syms
    }
    result = PortfolioBacktester(config).run(ohlcv, label="test", symbols=syms)
    assert len(result.equity_curve) > 50
    assert list(result.weight_history.columns)
    assert result.equity_curve.iloc[-1] > 0


def test_equal_weight_benchmark():
    syms = ["AAA", "BBB"]
    ohlcv = {
        s: generate_synthetic_ohlcv("2022-01-01", "2023-01-01", seed=i)
        for i, s in enumerate(syms)
    }
    idx = ohlcv["AAA"].index.intersection(ohlcv["BBB"].index)
    ew = equal_weight_benchmark(ohlcv, idx, syms, 100_000)
    assert len(ew) == len(idx)
    assert ew.iloc[0] == pytest.approx(100_000)
