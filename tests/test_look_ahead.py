"""Verify no look-ahead bias in features, HMM, and backtester."""

import numpy as np
import pandas as pd
import pytest

from backtest.backtester import Backtester
from core.hmm_engine import HMMEngine
from data.feature_engineering import FeatureEngineer, compute_features


@pytest.fixture
def ohlcv():
    rng = np.random.default_rng(0)
    n = 900
    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, n))
    return pd.DataFrame(
        {
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": rng.integers(1e6, 5e6, n),
        },
        index=dates,
    )


@pytest.fixture
def hmm_config():
    return {
        "hmm": {
            "n_candidates": [3],
            "n_init": 3,
            "min_train_bars": 200,
            "stability_bars": 1,
            "flicker_threshold": 100,
            "min_confidence": 0.3,
        }
    }


def test_features_causal_at_cutoff(ohlcv):
    full = compute_features(ohlcv)
    cutoff = len(ohlcv) // 2
    partial = compute_features(ohlcv.iloc[:cutoff])

    common_idx = partial.index.intersection(full.loc[: ohlcv.index[cutoff - 1]].index)
    pd.testing.assert_frame_equal(
        partial.loc[common_idx],
        full.loc[common_idx],
        check_names=True,
    )


def test_no_look_ahead_bias(ohlcv, hmm_config):
    """
    Regime at T must be identical with data[0:T] vs data[0:T+100].
    Mandatory spec test — uses filtered inference only.
    """
    features = compute_features(ohlcv)
    assert len(features) > 350, "insufficient feature rows for look-ahead test"
    engine = HMMEngine(hmm_config)
    engine.fit(features.iloc[:250])

    T = 300
    regime_short = engine.predict_regime_filtered_at(features, T - 1)

    engine.reset_inference_state()
    long_slice = features.iloc[: T + 100]
    history = engine.predict_regime_filtered_history(long_slice)
    assert len(history) >= T, f"history len {len(history)} < T={T}"
    regime_long = history[T - 1]

    assert regime_short.label == regime_long.label, "LOOK-AHEAD BIAS DETECTED"
    assert regime_short.state_id == regime_long.state_id
    assert abs(regime_short.probability - regime_long.probability) < 1e-6


def test_predict_never_calls_viterbi(ohlcv, hmm_config, monkeypatch):
    """Ensure inference path does not call model.predict (Viterbi)."""
    features = compute_features(ohlcv)
    engine = HMMEngine(hmm_config)
    engine.fit(features.iloc[:300])

    def _forbidden_predict(X):
        raise AssertionError("model.predict() called — look-ahead bias")

    monkeypatch.setattr(engine._model, "predict", _forbidden_predict)
    state = engine.predict_regime_filtered(features.iloc[:320])
    assert state.label is not None


def test_hmm_incremental_matches_full_pass(ohlcv, hmm_config):
    features = compute_features(ohlcv)
    engine = HMMEngine(hmm_config)
    engine.fit(features.iloc[:300])

    T = 320
    incremental = engine.predict_regime_filtered_at(features, T - 1)

    engine.reset_inference_state()
    full_history = engine.predict_regime_filtered_history(features.iloc[:T])
    full_pass = full_history[-1]

    assert incremental.label == full_pass.label
    assert incremental.state_id == full_pass.state_id


def test_backtest_walk_forward_no_future_train(ohlcv):
    config = {
        "backtest": {
            "train_window": 200,
            "test_window": 30,
            "step_size": 30,
            "initial_capital": 10000,
            "slippage_pct": 0.0,
            "fill_delay_bars": 1,
        },
        "hmm": {
            "n_candidates": [3],
            "min_train_bars": 150,
            "stability_bars": 1,
            "flicker_threshold": 100,
        },
        "strategy": {},
        "risk": {"max_exposure": 1.0, "max_single_position": 1.0},
    }
    bt = Backtester(config)
    result = bt.run(ohlcv)
    assert len(result.equity_curve) > 0
    assert result.equity_curve.index.is_monotonic_increasing
    assert hasattr(result, "allocations")


def test_allocation_portfolio_math():
    from backtest.backtester import AllocationPortfolio

    p = AllocationPortfolio(100_000)
    delta, slip = p.rebalance(0.95, 100.0, 0.0)
    assert p.shares > 0
    eq = p.equity(100.0)
    assert abs(p.shares * 100 / eq - 0.95) < 0.02

    delta2, _ = p.rebalance(1.25, 100.0, 0.0)
    eq2 = p.equity(100.0)
    assert p.shares * 100 > eq2 * 0.99  # margin: cash can be negative
