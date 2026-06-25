"""HMM observable features: pure functions with rolling z-score standardization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import ta

ZSCORE_LOOKBACK = 252
VOLUME_NORM_WINDOW = 50
VOLUME_TREND_WINDOW = 10
VOL_WINDOW = 20
VOL_SHORT_WINDOW = 5
TREND_SMA_WINDOW = 50
SMA_LONG_WINDOW = 200
ADX_WINDOW = 14
RSI_WINDOW = 14
ATR_WINDOW = 14
ROC_WINDOWS = (10, 20)
LOG_RETURN_WINDOWS = (1, 5, 20)

# Extra raw bars beyond min_train_bars to absorb rolling windows + z-score dropna.
FEATURE_WARMUP_BARS = max(ZSCORE_LOOKBACK, SMA_LONG_WINDOW, ADX_WINDOW) + 30

OHLCV_COLUMNS = frozenset({"open", "high", "low", "close", "volume"})


def recommended_history_calendar_days(min_feature_bars: int = 504) -> int:
    """
    Calendar days to request so that, after rolling features + z-score dropna,
    at least `min_feature_bars` rows remain.
    """
    trading_days_needed = min_feature_bars + FEATURE_WARMUP_BARS
    return int(trading_days_needed * 1.7)
from core.hmm_features import (
    FEATURE_COLUMNS,
    VIX_FEATURE_COLUMN,
    hmm_feature_columns,
    vix_regime_enabled,
)


def rolling_zscore(series: pd.Series, window: int = ZSCORE_LOOKBACK) -> pd.Series:
    """Rolling z-score using only past data (causal)."""
    mean = series.rolling(window, min_periods=window // 2).mean()
    std = series.rolling(window, min_periods=window // 2).std()
    return (series - mean) / std.replace(0, np.nan)


def block_rolling_zscore(
    series: pd.Series,
    window: int = ZSCORE_LOOKBACK,
    refresh_bars: int = 5,
) -> pd.Series:
    """
    Z-score with mean/std re-estimated every `refresh_bars` bars.

    At anchor i, stats use causal history series[max(0, i-window+1):i+1] and apply
    to bars i..i+refresh_bars-1. refresh_bars=1 delegates to per-bar rolling_zscore.
    """
    if refresh_bars <= 1:
        return rolling_zscore(series, window)

    refresh_bars = max(1, int(refresh_bars))
    values = series.to_numpy(dtype=float)
    n = len(values)
    out = np.full(n, np.nan)
    min_periods = max(1, window // 2)

    anchor = 0
    while anchor < n:
        start = max(0, anchor - window + 1)
        hist = values[start : anchor + 1]
        valid = hist[~np.isnan(hist)]
        if len(valid) >= min_periods:
            mean = float(np.mean(valid))
            std = float(np.std(valid, ddof=0))
            if std > 0:
                block_end = min(anchor + refresh_bars, n)
                out[anchor:block_end] = (values[anchor:block_end] - mean) / std
        anchor += refresh_bars

    return pd.Series(out, index=series.index)


def zscore_series(
    series: pd.Series,
    window: int = ZSCORE_LOOKBACK,
    refresh_bars: int = 1,
) -> pd.Series:
    """Apply per-bar or block-refresh z-score."""
    if refresh_bars <= 1:
        return rolling_zscore(series, window)
    return block_rolling_zscore(series, window, refresh_bars)


def log_returns(close: pd.Series, periods: int) -> pd.Series:
    return np.log(close / close.shift(periods))


def realized_volatility(returns: pd.Series, window: int = VOL_WINDOW) -> pd.Series:
    return returns.rolling(window).std()


def volume_zscore(volume: pd.Series, window: int = VOLUME_NORM_WINDOW) -> pd.Series:
    mean = volume.rolling(window).mean()
    std = volume.rolling(window).std()
    return (volume - mean) / std.replace(0, np.nan)


def volume_trend_slope(volume: pd.Series, window: int = VOLUME_TREND_WINDOW) -> pd.Series:
    vol_sma = volume.rolling(window).mean()
    return vol_sma.diff()


def adx_feature(high: pd.Series, low: pd.Series, close: pd.Series, window: int = ADX_WINDOW) -> pd.Series:
    return ta.trend.ADXIndicator(high, low, close, window=window).adx()


def sma_slope(close: pd.Series, window: int = TREND_SMA_WINDOW) -> pd.Series:
    sma = close.rolling(window).mean()
    return sma.diff()


def rsi_zscore(close: pd.Series, rsi_window: int = RSI_WINDOW, z_window: int = ZSCORE_LOOKBACK) -> pd.Series:
    rsi = ta.momentum.RSIIndicator(close, window=rsi_window).rsi()
    return rolling_zscore(rsi, z_window)


def distance_from_sma_pct(close: pd.Series, window: int = SMA_LONG_WINDOW) -> pd.Series:
    sma = close.rolling(window).mean()
    return (close - sma) / close


def rate_of_change(close: pd.Series, window: int) -> pd.Series:
    return close.pct_change(window)


def normalized_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = ATR_WINDOW
) -> pd.Series:
    atr = ta.volatility.AverageTrueRange(high, low, close, window=window).average_true_range()
    return atr / close


def compute_raw_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all HMM observable features from OHLCV (not yet z-scored).
    Each row uses only data available at that time (rolling/expanding).
    """
    df = ohlcv.copy()
    df.columns = [c.lower() for c in df.columns]
    close = df["close"]
    high, low, volume = df["high"], df["low"], df["volume"]

    for w in LOG_RETURN_WINDOWS:
        df[f"log_return_{w}"] = log_returns(close, w)

    daily_ret = close.pct_change()
    df["realized_vol_20"] = realized_volatility(daily_ret, VOL_WINDOW)
    vol_5 = realized_volatility(daily_ret, VOL_SHORT_WINDOW)
    df["vol_ratio_5_20"] = vol_5 / df["realized_vol_20"].replace(0, np.nan)

    df["volume_zscore_50"] = volume_zscore(volume, VOLUME_NORM_WINDOW)
    df["volume_trend_10"] = volume_trend_slope(volume, VOLUME_TREND_WINDOW)

    df["adx_14"] = adx_feature(high, low, close, ADX_WINDOW)
    df["sma_50_slope"] = sma_slope(close, TREND_SMA_WINDOW)

    df["rsi_14_zscore"] = rsi_zscore(close, RSI_WINDOW, ZSCORE_LOOKBACK)
    df["dist_sma_200_pct"] = distance_from_sma_pct(close, SMA_LONG_WINDOW)

    for w in ROC_WINDOWS:
        df[f"roc_{w}"] = rate_of_change(close, w)

    df["atr_norm_14"] = normalized_atr(high, low, close, ATR_WINDOW)

    # Backtest / PnL compatibility
    df["returns"] = df["log_return_1"]

    return df


def standardize_features(
    raw: pd.DataFrame,
    zscore_window: int = ZSCORE_LOOKBACK,
    zscore_refresh_bars: int = 1,
    *,
    config: dict | None = None,
    vix_zscore: pd.Series | None = None,
) -> pd.DataFrame:
    """Apply rolling z-scores to HMM feature columns only."""
    out = pd.DataFrame(index=raw.index)
    for col in hmm_feature_columns(config):
        if col == VIX_FEATURE_COLUMN:
            if vix_zscore is not None:
                out[col] = vix_zscore.reindex(raw.index)
            continue
        if col in raw.columns:
            out[col] = zscore_series(raw[col], zscore_window, zscore_refresh_bars)
    if "returns" in raw.columns:
        out["returns"] = raw["returns"]
    return out.dropna()


def compute_features(
    ohlcv: pd.DataFrame,
    zscore_window: int = ZSCORE_LOOKBACK,
    zscore_refresh_bars: int = 1,
    *,
    config: dict | None = None,
) -> pd.DataFrame:
    """Full pipeline: raw features -> rolling z-score standardization."""
    raw = compute_raw_features(ohlcv)
    vix_z: pd.Series | None = None
    if vix_regime_enabled(config):
        from data.vix_data import vix_open_zscore_for_index

        vix_z = vix_open_zscore_for_index(raw.index, config)
    return standardize_features(
        raw,
        zscore_window,
        zscore_refresh_bars,
        config=config,
        vix_zscore=vix_z,
    )


def has_trend(
    ohlcv: pd.DataFrame,
    as_of_idx: int = -1,
    trend_window: int = TREND_SMA_WINDOW,
) -> bool:
    """True if close is above SMA at the given index (causal)."""
    close = ohlcv["close"]
    sma = close.rolling(trend_window).mean()
    if len(sma) < abs(as_of_idx) or pd.isna(sma.iloc[as_of_idx]):
        return False
    return bool(close.iloc[as_of_idx] > sma.iloc[as_of_idx])


class FeatureEngineer:
    """Wrapper around pure feature functions for pipeline integration."""

    def __init__(
        self,
        zscore_window: int = ZSCORE_LOOKBACK,
        trend_window: int = TREND_SMA_WINDOW,
        zscore_refresh_bars: int = 1,
        config: dict | None = None,
    ) -> None:
        self.config = config
        feat_cfg = (config or {}).get("features", {})
        self.zscore_window = int(feat_cfg.get("zscore_lookback", zscore_window))
        self.zscore_refresh_bars = int(feat_cfg.get("zscore_refresh_bars", zscore_refresh_bars))
        strat_cfg = (config or {}).get("strategy", {})
        self.trend_window = int(strat_cfg.get("trend_ema_period", trend_window))

    def compute_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        return compute_features(
            ohlcv,
            self.zscore_window,
            self.zscore_refresh_bars,
            config=self.config,
        )

    def compute_raw_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        return compute_raw_features(ohlcv)

    def has_trend(self, ohlcv: pd.DataFrame, as_of_idx: int = -1) -> bool:
        return has_trend(ohlcv, as_of_idx, self.trend_window)
