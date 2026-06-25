"""Tests for score-proportional portfolio allocation with reallocation bands."""

import pytest

from core.hmm_engine import RegimeState, VolTier
from core.portfolio_allocator import PortfolioAllocator
from core.regime_strategies import Direction, Signal
from core.symbol_selector import ScoredCandidate


def _config(**portfolio):
    return {
        "portfolio": {
            "max_exposure": 0.80,
            "max_single_position": 0.15,
            "reallocation_threshold": 0.05,
            "use_strategy_intent": True,
            **portfolio,
        },
        "risk": {"max_exposure": 0.80, "max_single_position": 0.15},
    }


def _signal(symbol: str, size: float = 0.9, lev: float = 1.0) -> Signal:
    return Signal(
        symbol=symbol,
        direction=Direction.LONG,
        confidence=0.8,
        entry_price=100.0,
        stop_loss=95.0,
        take_profit=None,
        position_size_pct=size,
        leverage=lev,
        regime_id=2,
        regime_name="BULL",
        regime_probability=0.8,
        timestamp=None,
        reasoning="test",
        strategy_name="test",
    )


def _candidate(symbol: str, score: float, size: float = 0.9) -> ScoredCandidate:
    return ScoredCandidate(
        symbol=symbol,
        score=score,
        strategy_signal=_signal(symbol, size),
    )


def test_score_proportional_split():
    alloc = PortfolioAllocator(_config(max_single_position=1.0))
    winners = [_candidate("A", 0.8), _candidate("B", 0.4)]
    plan = alloc.compute_targets(winners, current_weights={})

    assert plan.ideal_weights["A"] > plan.ideal_weights["B"]
    assert plan.ideal_weights["A"] == pytest.approx(
        0.80 * (0.8 * 0.9) / (0.8 * 0.9 + 0.4 * 0.9), rel=1e-3
    )
    assert plan.ideal_weights["B"] == pytest.approx(
        0.80 * (0.4 * 0.9) / (0.8 * 0.9 + 0.4 * 0.9), rel=1e-3
    )


def test_max_single_position_cap():
    alloc = PortfolioAllocator(_config(max_single_position=0.10))
    winners = [_candidate("A", 1.0), _candidate("B", 0.01, size=0.5)]
    plan = alloc.compute_targets(winners, current_weights={})
    assert all(w <= 0.10 + 1e-9 for w in plan.ideal_weights.values())


def test_reallocation_band_holds_current():
    alloc = PortfolioAllocator(_config(reallocation_threshold=0.05))
    winners = [_candidate("A", 0.9)]
    current = {"A": 0.12}
    plan = alloc.compute_targets(winners, current_weights=current)
    assert plan.target_weights["A"] == pytest.approx(0.12)
    assert "A" in plan.held_band_skipped


def test_reallocation_band_trades_when_delta_large():
    alloc = PortfolioAllocator(_config(reallocation_threshold=0.05))
    winners = [_candidate("A", 0.9)]
    current = {"A": 0.02}
    plan = alloc.compute_targets(winners, current_weights=current)
    assert plan.target_weights["A"] == pytest.approx(plan.ideal_weights["A"])
    assert plan.target_weights["A"] > 0.05


def test_flatten_list_zeros_target():
    alloc = PortfolioAllocator(_config())
    plan = alloc.compute_targets(
        [],
        current_weights={"OLD": 0.10},
        symbols_to_flatten=["OLD"],
    )
    assert plan.target_weights["OLD"] == 0.0


def test_flatten_respects_band_for_small_position():
    alloc = PortfolioAllocator(_config(reallocation_threshold=0.05))
    plan = alloc.compute_targets(
        [],
        current_weights={"OLD": 0.03},
        symbols_to_flatten=["OLD"],
    )
    assert plan.target_weights["OLD"] == pytest.approx(0.03)
