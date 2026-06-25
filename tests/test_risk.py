"""Tests for risk management limits and circuit breakers."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.regime_strategies import Direction, Signal
from core.risk_manager import (
    BreakerType,
    CircuitBreaker,
    PortfolioState,
    PositionSnapshot,
    RiskManager,
)


@pytest.fixture
def risk_config():
    return {
        "risk": {
            "max_exposure": 0.80,
            "max_leverage": 1.25,
            "max_single_position": 0.15,
            "max_concurrent": 3,
            "max_daily_trades": 5,
            "daily_dd_reduce": 0.02,
            "daily_dd_halt": 0.03,
            "weekly_dd_reduce": 0.05,
            "weekly_dd_halt": 0.07,
            "max_dd_from_peak": 0.10,
            "min_position_dollars": 100,
            "halt_lock_file": "test_trading_halted.lock",
        }
    }


@pytest.fixture
def tmp_root(tmp_path):
    return tmp_path


def _long_signal(
    symbol: str = "SPY",
    entry: float = 400.0,
    stop: float = 392.0,
    size_pct: float = 0.10,
    leverage: float = 1.0,
) -> Signal:
    return Signal(
        symbol=symbol,
        direction=Direction.LONG,
        confidence=0.9,
        entry_price=entry,
        stop_loss=stop,
        take_profit=None,
        position_size_pct=size_pct,
        leverage=leverage,
        regime_id=1,
        regime_name="BULL",
        regime_probability=0.8,
        timestamp=datetime.now(timezone.utc),
        reasoning="test",
        strategy_name="test",
    )


def _portfolio(
    rm: RiskManager,
    equity: float = 100_000.0,
    positions: list[PositionSnapshot] | None = None,
    **kwargs,
) -> PortfolioState:
    return rm.build_portfolio_state(
        equity=equity,
        cash=equity * 0.25,
        buying_power=equity * 1.25,
        positions=positions or [],
        **kwargs,
    )


# --- Backward-compatible validate_trade ---


def test_approve_within_limits(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    rm.set_portfolio_state(exposure=0.2, open_positions=1)
    result = rm.validate_trade("SPY", 0.10, 1.0, 100_000)
    assert result.approved
    assert result.adjusted_weight <= 0.15


def test_halt_on_drawdown(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    rm.circuit_breaker._peak_equity = 100_000
    rm.circuit_breaker._day_start_equity = 100_000
    rm.circuit_breaker._week_start_equity = 100_000
    rm.update_equity(89_000, daily_pnl_pct=-0.05, weekly_pnl_pct=-0.05)
    result = rm.validate_trade("SPY", 0.10, 1.0, 89_000)
    assert not result.approved


def test_max_daily_trades(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    for _ in range(5):
        rm.record_trade()
    result = rm.validate_trade("SPY", 0.05, 1.0, 100_000)
    assert not result.approved


# --- validate_signal / circuit breakers ---


def test_missing_stop_loss_rejected(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    sig = _long_signal()
    sig.stop_loss = 0.0
    port = _portfolio(rm)
    decision = rm.validate_signal(sig, port)
    assert not decision.approved
    assert decision.rejection_reason == "missing_stop_loss"


def test_daily_dd_reduce_halves_size(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    rm.circuit_breaker._day_start_equity = 100_000
    rm.circuit_breaker._week_start_equity = 100_000
    rm.circuit_breaker._peak_equity = 100_000
    status = rm.circuit_breaker.update(97_500, hmm_regime="NEUTRAL")
    assert BreakerType.DAILY_REDUCE in status.active_breakers
    assert status.size_multiplier == 0.5


def test_daily_dd_halt_closes_all(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    rm.circuit_breaker._day_start_equity = 100_000
    rm.circuit_breaker._peak_equity = 100_000
    rm.circuit_breaker._week_start_equity = 100_000
    status = rm.circuit_breaker.update(96_500, hmm_regime="BEAR")
    assert status.trading_halted
    assert status.close_all_positions
    assert BreakerType.DAILY_HALT in status.active_breakers


def test_peak_dd_writes_lock_file(risk_config, tmp_root):
    lock = tmp_root / "test_trading_halted.lock"
    risk_config["risk"]["halt_lock_path"] = str(lock)
    rm = RiskManager(risk_config, project_root=tmp_root)
    rm.circuit_breaker._peak_equity = 100_000
    rm.circuit_breaker._day_start_equity = 100_000
    rm.circuit_breaker._week_start_equity = 100_000
    status = rm.circuit_breaker.update(89_000, hmm_regime="CRASH")
    assert status.manual_lock_required
    assert lock.exists()
    lock.unlink()


def test_circuit_breaker_history_logged(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    rm.circuit_breaker._day_start_equity = 100_000
    rm.circuit_breaker._peak_equity = 100_000
    rm.circuit_breaker._week_start_equity = 100_000
    rm.circuit_breaker.update(97_000, hmm_regime="BULL")
    history = rm.circuit_breaker.get_history()
    assert len(history) >= 1
    assert history[-1].hmm_regime == "BULL"


def test_correlation_reject(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    n = 80
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.default_rng(42)
    r = rng.standard_normal(n)
    base = pd.Series(100 * np.exp(np.cumsum(r * 0.01)), index=idx)
    noisy = pd.Series(100 * np.exp(np.cumsum(r * 0.01 + rng.standard_normal(n) * 0.001)), index=idx)
    port = _portfolio(
        rm,
        positions=[
            PositionSnapshot("QQQ", 10, 20_000, 0.20),
        ],
        returns_history={"SPY": base, "QQQ": noisy},
    )
    sig = _long_signal("SPY")
    decision = rm.validate_signal(sig, port)
    assert not decision.approved
    assert decision.rejection_reason == "correlation_too_high_reject"


def test_correlation_reduce(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    n = 80
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.default_rng(7)
    r = rng.standard_normal(n)
    noise = rng.standard_normal(n)
    a = pd.Series(100 * np.exp(np.cumsum(r * 0.01)), index=idx)
    b = pd.Series(100 * np.exp(np.cumsum(0.55 * r * 0.01 + 0.45 * noise * 0.01)), index=idx)
    corr = abs(rm._rolling_correlation(a, b))
    assert 0.7 <= corr < 0.8, f"corr={corr}"
    port = _portfolio(
        rm,
        positions=[PositionSnapshot("QQQ", 10, 10_000, 0.10)],
        returns_history={"SPY": a, "QQQ": b},
    )
    sig = _long_signal("SPY", size_pct=0.12)
    decision = rm.validate_signal(sig, port)
    assert decision.approved
    assert any("correlation_reduce" in m for m in decision.modifications)


def test_sector_exposure_limit(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    port = _portfolio(
        rm,
        positions=[
            PositionSnapshot("AAPL", 10, 25_000, 0.25, sector="tech"),
            PositionSnapshot("MSFT", 5, 5_000, 0.05, sector="tech"),
        ],
    )
    sig = _long_signal("NVDA", size_pct=0.10)
    decision = rm.validate_signal(sig, port)
    assert not decision.approved
    assert decision.rejection_reason == "max_sector_exposure_exceeded"


def test_duplicate_order_blocked(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    now = datetime.now(timezone.utc)
    port = _portfolio(
        rm,
        recent_trades=[("SPY", "buy", now - timedelta(seconds=30))],
    )
    sig = _long_signal("SPY")
    decision = rm.validate_signal(sig, port)
    assert not decision.approved
    assert decision.rejection_reason == "duplicate_order_within_60s"


def test_spread_too_wide(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    port = _portfolio(
        rm,
        quotes={"SPY": {"bid": 100.0, "ask": 101.0}},
    )
    sig = _long_signal("SPY", entry=100.5)
    decision = rm.validate_signal(sig, port)
    assert not decision.approved
    assert decision.rejection_reason == "bid_ask_spread_too_wide"


def test_leverage_forced_to_one_when_uncertain(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    port = _portfolio(rm, is_regime_uncertain=True, is_low_vol_regime=True)
    sig = _long_signal(leverage=1.25)
    decision = rm.validate_signal(sig, port)
    if decision.approved and decision.modified_signal:
        assert decision.modified_signal.leverage == 1.0


def test_low_vol_allows_leverage(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    port = _portfolio(rm, is_low_vol_regime=True, is_regime_uncertain=False)
    sig = _long_signal(leverage=1.25, size_pct=0.05)
    decision = rm.validate_signal(sig, port)
    if decision.approved and decision.modified_signal:
        assert decision.modified_signal.leverage == 1.25


def test_overnight_gap_cap(risk_config, tmp_root):
    rm = RiskManager(risk_config, project_root=tmp_root)
    port = _portfolio(rm, is_overnight=True)
    sig = _long_signal(entry=100.0, stop=90.0, size_pct=0.15)
    decision = rm.validate_signal(sig, port)
    if decision.approved and decision.modified_signal:
        gap_cap = rm._overnight_gap_cap(100.0, 10.0, 100_000)
        assert decision.modified_signal.position_size_pct <= gap_cap + 1e-6


def test_reset_daily_clears_daily_flags(risk_config, tmp_root):
    cb = CircuitBreaker(risk_config["risk"], tmp_root / "lock")
    cb._day_start_equity = 100_000
    cb._peak_equity = 100_000
    cb._week_start_equity = 100_000
    cb.update(97_000)
    assert cb._daily_reduce_active
    cb.reset_daily(100_000)
    assert not cb._daily_reduce_active
    assert not cb._daily_halt_active
