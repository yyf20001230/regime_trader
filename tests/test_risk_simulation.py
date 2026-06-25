"""Tests for backtest risk + stop simulation."""

import numpy as np
import pandas as pd

from backtest.backtester import Backtester
from backtest.data_loader import generate_synthetic_ohlcv
from backtest.portfolio_backtester import PortfolioBacktester
from backtest.risk_simulation import BacktestRiskContext
from core.regime_strategies import Direction, Signal
from core.risk_manager import RiskManager


def test_backtest_risk_context_stop_trigger():
    ctx = BacktestRiskContext(use_stop_exits=True, active_stops={"SPY": 95.0})
    assert ctx.stop_triggered("SPY", 94.0, 96.0, 0.5)
    assert not ctx.stop_triggered("SPY", 96.0, 97.0, 0.5)


def test_single_symbol_backtest_with_stops():
    config = {
        "backtest": {
            "train_window": 200,
            "test_window": 40,
            "step_size": 40,
            "initial_capital": 100_000,
            "fill_delay_bars": 1,
            "use_stop_exits": True,
            "use_risk_manager": False,
        },
        "hmm": {
            "n_candidates": [3],
            "n_init": 2,
            "min_train_bars": 150,
            "stability_bars": 1,
            "flicker_threshold": 100,
            "min_confidence": 0.3,
        },
        "strategy": {"rebalance_threshold": 0.10},
    }
    ohlcv = generate_synthetic_ohlcv("2020-01-01", "2023-06-30", seed=11)
    result = Backtester(config).run(ohlcv, "SPY")
    assert len(result.equity_curve) > 30


def test_portfolio_backtest_with_risk_manager_smoke():
    config = {
        "backtest": {
            "train_window": 120,
            "test_window": 60,
            "step_size": 60,
            "initial_capital": 100_000,
            "portfolio_walk_forward": False,
            "use_stop_exits": True,
            "use_risk_manager": True,
        },
        "hmm": {
            "n_candidates": [3],
            "n_init": 2,
            "min_train_bars": 100,
            "stability_bars": 1,
            "flicker_threshold": 100,
            "min_confidence": 0.3,
        },
        "selection": {"max_daily_names": 2, "min_score": 0.01},
        "portfolio": {"max_exposure": 0.60, "max_single_position": 0.30},
        "risk": {
            "max_exposure": 0.60,
            "max_single_position": 0.30,
            "max_risk_per_trade": 0.02,
        },
        "strategy": {"rebalance_threshold": 0.10},
    }
    syms = ["AAA", "BBB"]
    ohlcv = {
        s: generate_synthetic_ohlcv("2021-01-01", "2023-06-30", seed=hash(s) % 1000)
        for s in syms
    }
    result = PortfolioBacktester(config).run(ohlcv, label="risk_test", symbols=syms)
    assert len(result.equity_curve) > 40


def test_risk_validate_signal_requires_stop():
    rm = RiskManager({"risk": {"max_single_position": 0.15}})
    from core.risk_manager import PortfolioState, CircuitBreakerStatus

    state = PortfolioState(
        equity=100_000,
        cash=50_000,
        buying_power=100_000,
        positions=[],
        daily_pnl_pct=0,
        weekly_pnl_pct=0,
        peak_equity=100_000,
        drawdown_from_peak_pct=0,
        circuit_breaker_status=CircuitBreakerStatus(),
        flicker_rate=0.0,
    )
    sig = Signal(
        symbol="SPY",
        direction=Direction.LONG,
        confidence=0.9,
        entry_price=100,
        stop_loss=None,
        take_profit=None,
        position_size_pct=0.1,
        leverage=1.0,
        regime_id=0,
        regime_name="BULL",
        regime_probability=0.9,
        timestamp=None,
        reasoning="test",
        strategy_name="test",
    )
    decision = rm.validate_signal(sig, state)
    assert not decision.approved
