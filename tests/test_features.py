"""Tests for feature engineering."""

import numpy as np
import pandas as pd

from data.feature_engineering import (
    block_rolling_zscore,
    compute_features,
    compute_raw_features,
    rolling_zscore,
    zscore_series,
)


def test_raw_feature_columns():
    rng = np.random.default_rng(1)
    n = 300
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    ohlcv = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1e5, 1e6, n),
        },
        index=pd.date_range("2021-01-01", periods=n, freq="B"),
    )
    raw = compute_raw_features(ohlcv)
    expected = {
        "log_return_1",
        "log_return_5",
        "log_return_20",
        "realized_vol_20",
        "vol_ratio_5_20",
        "volume_zscore_50",
        "volume_trend_10",
        "adx_14",
        "sma_50_slope",
        "rsi_14_zscore",
        "dist_sma_200_pct",
        "roc_10",
        "roc_20",
        "atr_norm_14",
    }
    assert expected.issubset(set(raw.columns))


def test_standardized_features_finite():
    rng = np.random.default_rng(2)
    n = 400
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    ohlcv = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1e5, 1e6, n),
        },
        index=pd.date_range("2020-06-01", periods=n, freq="B"),
    )
    features = compute_features(ohlcv)
    assert len(features) > 50
    assert features.iloc[-50:].notna().all().all()


def test_rolling_zscore_causal():
    s = pd.Series(np.arange(1, 100), index=pd.date_range("2020-01-01", periods=99))
    z = rolling_zscore(s, window=20)
    full = rolling_zscore(s, window=20)
    partial = rolling_zscore(s.iloc[:50], window=20)
    common = partial.index.intersection(full.index)
    pd.testing.assert_series_equal(partial.loc[common], full.loc[common])


def test_block_zscore_refresh_matches_rolling_when_refresh_is_one():
    s = pd.Series(np.arange(1, 100), index=pd.date_range("2020-01-01", periods=99), dtype=float)
    per_bar = rolling_zscore(s, window=20)
    block_one = block_rolling_zscore(s, window=20, refresh_bars=1)
    common = per_bar.dropna().index
    pd.testing.assert_series_equal(block_one.loc[common], per_bar.loc[common], rtol=1e-9)


def test_block_zscore_frozen_within_refresh_block():
    s = pd.Series(np.linspace(1, 100, 100), index=pd.date_range("2020-01-01", periods=100))
    z = block_rolling_zscore(s, window=20, refresh_bars=5)
    # Anchor at 20: bars 20-24 share one mean/std
    anchor = 20
    block = z.iloc[anchor : anchor + 5].dropna()
    assert len(block) == 5
    hist = s.iloc[anchor - 20 + 1 : anchor + 1]
    mean, std = float(hist.mean()), float(hist.std(ddof=0))
    expected = (s.iloc[anchor : anchor + 5] - mean) / std
    pd.testing.assert_series_equal(block, expected, rtol=1e-9)


def test_block_zscore_causal():
    s = pd.Series(np.arange(1, 100), index=pd.date_range("2020-01-01", periods=99), dtype=float)
    full = block_rolling_zscore(s, window=20, refresh_bars=5)
    partial = block_rolling_zscore(s.iloc[:50], window=20, refresh_bars=5)
    common = partial.dropna().index.intersection(full.dropna().index)
    pd.testing.assert_series_equal(partial.loc[common], full.loc[common], rtol=1e-9)


def test_zscore_series_delegates_refresh_bars():
    s = pd.Series(np.arange(1, 60), index=pd.date_range("2020-01-01", periods=59), dtype=float)
    a = zscore_series(s, window=15, refresh_bars=1)
    b = rolling_zscore(s, window=15)
    common = a.dropna().index
    pd.testing.assert_series_equal(a.loc[common], b.loc[common], rtol=1e-9)
