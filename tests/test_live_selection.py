"""Integration tests for daily selection in LiveOrchestrator (mocked)."""

from datetime import date
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from core.symbol_selector import ScoredCandidate, SymbolSelector
from main import LiveOrchestrator


@pytest.fixture
def config():
    return {
        "broker": {"paper_trading": True, "symbols": ["AAA", "BBB", "CCC"]},
        "hmm": {"min_train_bars": 100, "flicker_window": 20, "flicker_threshold": 4},
        "selection": {"max_daily_names": 2, "min_score": 0.01},
        "portfolio": {
            "max_exposure": 0.80,
            "max_single_position": 0.15,
            "reallocation_threshold": 0.05,
        },
        "risk": {"max_concurrent": 5, "flicker_rate_threshold": 0.2, "max_exposure": 0.80},
        "strategy": {},
    }


def _ohlcv(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, n)))
    return pd.DataFrame(
        {
            "open": c,
            "high": c * 1.01,
            "low": c * 0.99,
            "close": c,
            "volume": rng.integers(1e6, 5e6, n),
        },
        index=pd.date_range("2023-01-01", periods=n, freq="B"),
    )


def test_refresh_daily_selection_picks_top_two(config):
    orch = LiveOrchestrator(config, ["AAA", "BBB", "CCC"], dry_run=True)
    orch.client = MagicMock()
    orch.positions = MagicMock()
    orch.positions.positions = {}
    orch.positions.refresh = MagicMock()
    orch.positions.get_weight = MagicMock(return_value=0.0)
    orch.positions.set_regime = MagicMock()
    orch.positions.build_portfolio_state = MagicMock()
    orch.executor = MagicMock()
    orch.data = MagicMock()
    orch.alerts = MagicMock()
    orch._last_weekly_train = None

    for sym in ["AAA", "BBB", "CCC"]:
        orch._ohlcv[sym] = _ohlcv()

    scores = {"AAA": 0.9, "BBB": 0.5, "CCC": 0.2}

    def fake_evaluate(sym: str) -> ScoredCandidate:
        from core.regime_strategies import Direction, Signal
        from core.hmm_engine import RegimeState, VolTier

        sig = Signal(
            symbol=sym,
            direction=Direction.LONG,
            confidence=0.8,
            entry_price=100.0,
            stop_loss=95.0,
            take_profit=None,
            position_size_pct=0.8,
            leverage=1.0,
            regime_id=1,
            regime_name="BULL",
            regime_probability=0.8,
            timestamp=None,
            reasoning="t",
            strategy_name="t",
        )
        rs = RegimeState(
            label="BULL",
            state_id=1,
            probability=0.8,
            state_probabilities={1: 0.8},
            timestamp=None,
            is_confirmed=True,
            consecutive_bars=3,
            vol_tier=VolTier.CALM,
        )
        return ScoredCandidate(sym, scores[sym], {}, rs, sig)

    with patch.object(orch, "_evaluate_symbol", side_effect=fake_evaluate):
        orch._refresh_daily_selection(date.today())

    assert orch._allowed_symbols == {"AAA", "BBB"}
    assert len(orch._allowed_symbols) == 2


def test_on_bar_close_skips_non_selected(config):
    orch = LiveOrchestrator(config, ["AAA", "BBB"], dry_run=True)
    orch._allowed_symbols = {"AAA"}
    orch._selection_date = date(2024, 6, 3)
    orch._daily_selection = MagicMock()
    orch._daily_selection.candidates = []
    orch.positions.refresh = MagicMock()

    with patch.object(orch, "_append_bar", return_value=_ohlcv()) as mock_append:
        with patch.object(orch, "_execute_trade_for_symbol") as mock_exec:
            orch._on_bar_close(
                {
                    "symbol": "BBB",
                    "timestamp": pd.Timestamp("2024-06-03 10:00:00"),
                    "open": 1,
                    "high": 1,
                    "low": 1,
                    "close": 1,
                    "volume": 1,
                }
            )
    mock_append.assert_called_once()
    mock_exec.assert_not_called()
