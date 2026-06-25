"""Tests for ETF mode in combined portfolio selection and allocation."""

import pytest

from core.hmm_engine import RegimeState, VolTier
from core.portfolio_allocator import PortfolioAllocator
from core.regime_strategies import Direction, Signal
from core.symbol_selector import ScoredCandidate, SymbolSelector


def _config():
    return {
        "portfolio": {
            "max_exposure": 0.80,
            "max_single_position": 0.15,
            "stock_max_single_position": 0.15,
            "reallocation_threshold": 0.05,
            "etf_symbols": ["SPY", "QQQ", "VOO"],
            "etf_mode": {
                "enabled": True,
                "max_etf_names": 2,
                "max_etf_exposure": 0.25,
                "max_single_position": 0.10,
                "score_multiplier": 0.85,
                "use_strategy_intent": False,
                "min_score": 0.08,
            },
        },
        "selection": {"max_daily_names": 5, "min_score": 0.05},
        "risk": {"max_exposure": 0.80, "max_single_position": 0.15},
    }


def _signal(sym: str) -> Signal:
    return Signal(
        symbol=sym,
        direction=Direction.LONG,
        confidence=0.8,
        entry_price=100.0,
        stop_loss=95.0,
        take_profit=None,
        position_size_pct=0.9,
        leverage=1.25,
        regime_id=2,
        regime_name="BULL",
        regime_probability=0.8,
        timestamp=None,
        reasoning="t",
        strategy_name="t",
    )


def _regime() -> RegimeState:
    return RegimeState(
        label="BULL",
        state_id=2,
        probability=0.8,
        state_probabilities={2: 0.8},
        timestamp=None,
        is_confirmed=True,
        consecutive_bars=3,
        vol_tier=VolTier.CALM,
    )


def _c(sym: str, score: float) -> ScoredCandidate:
    return ScoredCandidate(
        sym, score, {}, _regime(), _signal(sym), rank=0
    )


def test_balanced_selection_caps_etfs():
    sel = SymbolSelector(_config())
    candidates = [
        _c("SPY", 0.95),
        _c("QQQ", 0.94),
        _c("VOO", 0.93),
        _c("NVDA", 0.90),
        _c("MSFT", 0.85),
        _c("AAPL", 0.80),
        _c("AMD", 0.75),
        _c("META", 0.70),
    ]
    selection = sel.select_top(candidates)
    etfs = [s for s in selection.selected_symbols if s in {"SPY", "QQQ", "VOO"}]
    stocks = [s for s in selection.selected_symbols if s not in {"SPY", "QQQ", "VOO"}]
    assert len(etfs) <= 2
    assert len(stocks) >= 3
    assert "NVDA" in selection.selected_symbols


def test_etf_allocator_respects_caps():
    alloc = PortfolioAllocator(_config())
    winners = [_c("SPY", 0.9), _c("QQQ", 0.85), _c("NVDA", 0.95)]
    plan = alloc.compute_targets(winners, {})
    etf_exp = plan.ideal_weights.get("SPY", 0) + plan.ideal_weights.get("QQQ", 0)
    assert etf_exp <= 0.25 + 1e-6
    assert plan.ideal_weights.get("SPY", 0) <= 0.10 + 1e-6
    assert plan.ideal_weights.get("NVDA", 0) > plan.ideal_weights.get("SPY", 0)
