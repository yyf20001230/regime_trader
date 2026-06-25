"""Tests for cross-sectional symbol scoring and daily top-N selection."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from core.hmm_engine import RegimeState, VolTier
from core.regime_strategies import Direction, Signal
from core.symbol_selector import ScoredCandidate, SymbolSelector


def _config():
    return {
        "selection": {
            "max_daily_names": 5,
            "min_score": 0.05,
            "weights": {
                "confidence": 0.30,
                "vol_tier": 0.25,
                "trend": 0.20,
                "momentum": 0.15,
                "allocation": 0.10,
            },
        },
        "risk": {"max_concurrent": 5},
    }


def _bars(n: int = 120, trend: float = 0.001) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    close = 100 * np.exp(np.cumsum(rng.normal(trend, 0.008, n)))
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, n),
        },
        index=pd.date_range("2022-01-01", periods=n, freq="B"),
    )


def _regime(
    prob: float = 0.8,
    vol_tier: VolTier = VolTier.CALM,
    confirmed: bool = True,
) -> RegimeState:
    return RegimeState(
        label="BULL",
        state_id=2,
        probability=prob,
        state_probabilities={2: prob},
        timestamp=None,
        is_confirmed=confirmed,
        consecutive_bars=5,
        vol_tier=vol_tier,
        is_flickering=False,
    )


def _signal(symbol: str, size: float = 0.9, entry: float = 100.0) -> Signal:
    return Signal(
        symbol=symbol,
        direction=Direction.LONG,
        confidence=0.8,
        entry_price=entry,
        stop_loss=entry * 0.95,
        take_profit=None,
        position_size_pct=size,
        leverage=1.0,
        regime_id=2,
        regime_name="BULL",
        regime_probability=0.8,
        timestamp=None,
        reasoning="test",
        strategy_name="test",
    )


def test_high_quality_scores_above_low_quality():
    sel = SymbolSelector(_config())
    bars_good = _bars(trend=0.002)
    bars_weak = _bars(trend=-0.002)

    score_good, comp_good = sel.score(
        "AAA",
        bars_good,
        _regime(prob=0.9, vol_tier=VolTier.CALM),
        _signal("AAA", 0.95),
    )
    score_weak, comp_weak = sel.score(
        "ZZZ",
        bars_weak,
        _regime(prob=0.4, vol_tier=VolTier.TURBULENT, confirmed=False),
        _signal("ZZZ", 0.3),
        uncertainty=True,
    )
    assert score_good > score_weak
    assert comp_good["vol_tier"] > comp_weak["vol_tier"]


def test_flat_signal_scores_zero():
    sel = SymbolSelector(_config())
    flat = _signal("X", 0.0)
    flat.direction = Direction.FLAT
    score, _ = sel.score("X", _bars(), _regime(), flat)
    assert score == 0.0


def test_select_top_five_from_ten():
    sel = SymbolSelector(_config())
    candidates = []
    for i, sym in enumerate(
        ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    ):
        score = (i + 1) / 10.0
        candidates.append(
            ScoredCandidate(
                symbol=sym,
                score=score,
                regime_state=_regime(),
                strategy_signal=_signal(sym, size=0.8),
            )
        )

    selection = sel.select_top(candidates)
    assert len(selection.selected_symbols) == 5
    assert selection.selected_symbols == ["J", "I", "H", "G", "F"]
    assert selection.trade_date == date.today()


def test_select_top_respects_min_score():
    sel = SymbolSelector(_config())
    sel.min_score = 0.5
    candidates = [
        ScoredCandidate(
            symbol="LOW",
            score=0.1,
            regime_state=_regime(),
            strategy_signal=_signal("LOW", 0.2),
        ),
        ScoredCandidate(
            symbol="HIGH",
            score=0.8,
            regime_state=_regime(),
            strategy_signal=_signal("HIGH", 0.9),
        ),
    ]
    selection = sel.select_top(candidates)
    assert selection.selected_symbols == ["HIGH"]


def test_symbols_to_exit():
    sel = SymbolSelector(_config())
    selection = sel.select_top(
        [
            ScoredCandidate(
                symbol="A",
                score=0.9,
                regime_state=_regime(),
                strategy_signal=_signal("A"),
            ),
            ScoredCandidate(
                symbol="B",
                score=0.7,
                regime_state=_regime(),
                strategy_signal=_signal("B"),
            ),
        ],
        max_names=1,
    )
    selection.symbols_to_sell = sel.symbols_to_sell(selection, ["A", "B", "C"])
    exits = sel.symbols_to_exit(selection, ["A", "B", "C"])
    assert exits == ["B", "C"]


def test_build_daily_selection_buy_sell():
    sel = SymbolSelector(_config())
    sel.exit_score = 0.5
    candidates = [
        ScoredCandidate(
            symbol="WIN",
            score=0.9,
            regime_state=_regime(),
            strategy_signal=_signal("WIN"),
        ),
        ScoredCandidate(
            symbol="DROP",
            score=0.8,
            regime_state=_regime(),
            strategy_signal=_signal("DROP"),
        ),
        ScoredCandidate(
            symbol="WEAK",
            score=0.2,
            regime_state=_regime(),
            strategy_signal=_signal("WEAK"),
        ),
    ]
    selection = sel.build_daily_selection(
        candidates, held_symbols=["DROP", "WEAK"], max_names=1
    )
    assert "WIN" in selection.symbols_to_buy
    assert "DROP" in selection.symbols_to_sell
    assert "WEAK" in selection.symbols_to_sell


def test_sell_on_flat_signal():
    sel = SymbolSelector(_config())
    flat = _signal("HELD", 0.0)
    flat.direction = Direction.FLAT
    candidates = [
        ScoredCandidate(
            symbol="HELD",
            score=0.0,
            regime_state=_regime(),
            strategy_signal=flat,
        ),
    ]
    selection = sel.select_top(candidates, max_names=5)
    sells = sel.symbols_to_sell(selection, ["HELD"], candidates)
    assert sells == ["HELD"]


def test_deterministic_tie_break():
    sel = SymbolSelector(_config())
    candidates = []
    for sym in ["M", "A", "Z"]:
        c = sel.build_candidate(sym, _bars(), _regime(), _signal(sym))
        c.score = 0.75
        candidates.append(c)
    s1 = sel.select_top(candidates).selected_symbols
    s2 = sel.select_top(list(reversed(candidates))).selected_symbols
    assert s1 == s2 == ["A", "M", "Z"]


def test_max_daily_names_from_config():
    cfg = _config()
    cfg["selection"]["max_daily_names"] = 2
    sel = SymbolSelector(cfg)
    candidates = [
        ScoredCandidate(
            symbol=sym,
            score={"S1": 0.9, "S2": 0.7, "S3": 0.5}[sym],
            regime_state=_regime(),
            strategy_signal=_signal(sym),
        )
        for sym in ["S1", "S2", "S3"]
    ]
    selection = sel.select_top(candidates)
    assert len(selection.selected_symbols) == 2
