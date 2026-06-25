"""CBOE VIX (session open) loader aligned to equity trading dates."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from data.feature_engineering import zscore_series

logger = logging.getLogger(__name__)

_VIX_OPEN_CACHE: pd.Series | None = None


def _normalize_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    out = pd.DatetimeIndex(idx)
    if out.tz is not None:
        out = out.tz_convert(None)
    return out.normalize()


def _fetch_yahoo_vix_open() -> pd.Series:
    try:
        import yfinance as yf
    except ImportError:
        logger.warning("yfinance not installed; cannot fetch ^VIX")
        return pd.Series(dtype=float)

    try:
        data = yf.download("^VIX", progress=False, auto_adjust=False)
        if data is None or data.empty:
            return pd.Series(dtype=float)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower() for c in data.columns]
        else:
            data.columns = [str(c).lower() for c in data.columns]
        col = "open" if "open" in data.columns else "close"
        series = data[col].astype(float)
        series.index = _normalize_index(pd.DatetimeIndex(series.index))
        series = series[~series.index.duplicated(keep="last")].sort_index()
        logger.info("Loaded ^VIX open: %d rows (%s → %s)", len(series), series.index[0], series.index[-1])
        return series
    except Exception as exc:
        logger.warning("Yahoo ^VIX fetch failed: %s", exc)
        return pd.Series(dtype=float)


def _fetch_alpaca_proxy(config: dict[str, Any], symbol: str) -> pd.Series:
    try:
        from data.market_data import MarketDataProvider

        provider = MarketDataProvider(config=config)
        ohlcv = provider.fetch_history(symbol, lookback_days=4000)
        if ohlcv.empty:
            return pd.Series(dtype=float)
        series = ohlcv["open"].astype(float)
        series.index = _normalize_index(pd.DatetimeIndex(series.index))
        # VIXY is not VIX level; scale to approximate VIX range for z-scoring only.
        scale = float(config.get("vix", {}).get("proxy_scale", 4.0))
        series = series * scale
        logger.info("Loaded VIX proxy %s open (×%.2f): %d rows", symbol, scale, len(series))
        return series
    except Exception as exc:
        logger.warning("Alpaca VIX proxy %s failed: %s", symbol, exc)
        return pd.Series(dtype=float)


def vix_open_series(config: dict[str, Any] | None = None, *, force_refresh: bool = False) -> pd.Series:
    """
    Daily VIX open (or proxy) indexed by normalized session date.
    Cached process-wide unless force_refresh=True.
    """
    global _VIX_OPEN_CACHE
    if _VIX_OPEN_CACHE is not None and not force_refresh:
        return _VIX_OPEN_CACHE

    cfg = (config or {}).get("vix", {})
    if not cfg.get("enabled", True):
        _VIX_OPEN_CACHE = pd.Series(dtype=float)
        return _VIX_OPEN_CACHE

    series = _fetch_yahoo_vix_open()
    if series.empty:
        proxy = str(cfg.get("alpaca_proxy_symbol", "VIXY"))
        series = _fetch_alpaca_proxy(config or {}, proxy)

    _VIX_OPEN_CACHE = series
    return series


def align_vix_open_to_index(
    trading_index: pd.DatetimeIndex,
    config: dict[str, Any] | None = None,
) -> pd.Series:
    """Map VIX opens onto equity bar dates (causal forward-fill for holidays)."""
    vix = vix_open_series(config)
    if vix.empty:
        return pd.Series(np.nan, index=trading_index, dtype=float)

    idx = _normalize_index(pd.DatetimeIndex(trading_index))
    vix = vix.copy()
    vix.index = _normalize_index(vix.index)
    combined = vix.reindex(vix.index.union(idx)).sort_index().ffill()
    return combined.reindex(idx)


def vix_open_zscore_for_index(
    trading_index: pd.DatetimeIndex,
    config: dict[str, Any] | None = None,
) -> pd.Series:
    """Rolling z-score of VIX open aligned to `trading_index` (causal)."""
    feat_cfg = (config or {}).get("features", {})
    window = int(feat_cfg.get("vix_zscore_lookback", feat_cfg.get("zscore_lookback", 252)))
    refresh = int(feat_cfg.get("zscore_refresh_bars", 5))
    aligned = align_vix_open_to_index(trading_index, config)
    return zscore_series(aligned, window=window, refresh_bars=refresh)


def clear_vix_cache() -> None:
    global _VIX_OPEN_CACHE
    _VIX_OPEN_CACHE = None
