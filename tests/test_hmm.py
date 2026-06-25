"""Tests for HMM regime detection."""

import numpy as np
import pandas as pd
import pytest

from core.hmm_engine import HMMEngine, REGIME_LABELS, VolTier, resolve_hmm_model_path
from data.feature_engineering import compute_features


@pytest.fixture
def hmm_config():
    return {
        "hmm": {
            "n_candidates": [3, 4],
            "n_init": 3,
            "min_train_bars": 200,
            "stability_bars": 2,
            "flicker_window": 10,
            "flicker_threshold": 5,
            "min_confidence": 0.4,
        }
    }


@pytest.fixture
def ohlcv_features():
    rng = np.random.default_rng(42)
    n = 700
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close = 100 * np.cumprod(1 + rng.normal(0.0003, 0.012, n))
    ohlcv = pd.DataFrame(
        {
            "open": close * 0.99,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": rng.integers(1e6, 5e6, n),
        },
        index=dates,
    )
    return compute_features(ohlcv)


def test_hmm_fit_and_predict(hmm_config, ohlcv_features):
    engine = HMMEngine(hmm_config)
    engine.fit(ohlcv_features)
    assert engine.metadata is not None
    assert engine.metadata.n_regimes in hmm_config["hmm"]["n_candidates"]
    state = engine.predict_regime_filtered(ohlcv_features.iloc[-80:])
    assert state.label in REGIME_LABELS[engine.metadata.n_regimes]
    assert 0.0 <= state.probability <= 1.0
    assert isinstance(state.vol_tier, VolTier)


def test_hmm_requires_min_bars(hmm_config, ohlcv_features):
    engine = HMMEngine(hmm_config)
    with pytest.raises(ValueError):
        engine.fit(ohlcv_features.iloc[:50])


def test_hmm_not_fitted_raises(hmm_config, ohlcv_features):
    engine = HMMEngine(hmm_config)
    with pytest.raises(RuntimeError):
        engine.predict_regime_filtered(ohlcv_features)


def test_bic_logged_for_all_candidates(hmm_config, ohlcv_features):
    engine = HMMEngine(hmm_config)
    engine.fit(ohlcv_features)
    assert engine.metadata is not None
    assert len(engine.metadata.bic_scores) >= 1


def test_save_and_load_model(hmm_config, ohlcv_features, tmp_path):
    engine = HMMEngine(hmm_config)
    engine.fit(ohlcv_features)
    path = tmp_path / "hmm.pkl"
    engine.save_model(path)

    engine2 = HMMEngine(hmm_config)
    engine2.load_model(path)
    s1 = engine.predict_regime_filtered_at(ohlcv_features, 300)
    engine2.reset_inference_state()
    s2 = engine2.predict_regime_filtered_at(ohlcv_features, 300)
    assert s1.label == s2.label


def test_regime_stability_methods(hmm_config, ohlcv_features):
    engine = HMMEngine(hmm_config)
    engine.fit(ohlcv_features)
    for i in range(220, 250):
        engine.predict_regime_filtered(ohlcv_features.iloc[: i + 1])
    assert engine.get_regime_stability() >= 1
    assert engine.get_transition_matrix().shape == (
        engine.metadata.n_regimes,
        engine.metadata.n_regimes,
    )
    assert isinstance(engine.get_regime_flicker_rate(), int)


def test_resolve_hmm_model_path_per_symbol(tmp_path):
    cfg = {"hmm": {"per_symbol": True, "model_dir": "models/hmm"}}
    assert resolve_hmm_model_path("qqq", cfg, root=tmp_path) == tmp_path / "models/hmm/QQQ.pkl"


def test_resolve_hmm_model_path_shared(tmp_path):
    cfg = {"hmm": {"per_symbol": False, "shared_model_path": "models/hmm.pkl"}}
    assert resolve_hmm_model_path("SPY", cfg, root=tmp_path) == tmp_path / "models/hmm.pkl"
