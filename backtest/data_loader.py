"""OHLCV loading for backtests (API, CSV, or synthetic)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from broker.alpaca_client import AlpacaClient
from data.market_data import MarketDataProvider


def parse_date(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d")


def filter_date_range(
    ohlcv: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    df = ohlcv.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    # Alpaca returns tz-aware timestamps; compare on normalized dates.
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    idx = idx.normalize()
    df.index = idx
    df = df[~df.index.duplicated(keep="last")].sort_index()

    if start:
        df = df.loc[df.index >= pd.Timestamp(parse_date(start)).normalize()]
    if end:
        df = df.loc[df.index <= pd.Timestamp(parse_date(end)).normalize()]
    return df.sort_index()


def load_ohlcv(
    symbol: str,
    config: dict,
    start: str | None = None,
    end: str | None = None,
    csv_path: str | Path | None = None,
    use_synthetic_fallback: bool = True,
) -> pd.DataFrame:
    """Load OHLCV from CSV, Alpaca API, or synthetic fallback."""
    if csv_path:
        df = pd.read_csv(csv_path, parse_dates=True, index_col=0)
        df.columns = [c.lower() for c in df.columns]
        return filter_date_range(df, start, end)

    try:
        provider = MarketDataProvider(config=config)
        lookback = 3000
        if start and end:
            delta = (parse_date(end) - parse_date(start)).days + 400
            lookback = max(lookback, delta)
        ohlcv = provider.fetch_history(symbol, lookback_days=lookback)
        if not ohlcv.empty:
            return filter_date_range(ohlcv, start, end)
    except Exception as e:
        import logging

        logging.getLogger(__name__).warning(
            "Alpaca OHLCV load failed for %s (%s → %s): %s",
            symbol,
            start or "earliest",
            end or "latest",
            e,
        )

    if use_synthetic_fallback:
        import logging

        logging.getLogger(__name__).warning(
            "Using synthetic OHLCV fallback for %s (%s → %s)",
            symbol,
            start or "2019-01-01",
            end or "2024-12-31",
        )
        return generate_synthetic_ohlcv(start or "2019-01-01", end or "2024-12-31")

    raise RuntimeError(f"Unable to load data for {symbol}")


def generate_synthetic_ohlcv(
    start: str = "2019-01-01",
    end: str = "2024-12-31",
    seed: int = 42,
    initial_price: float = 100.0,
) -> pd.DataFrame:
    """Geometric Brownian motion OHLCV for offline backtests."""
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    rng = np.random.default_rng(seed)
    daily_ret = rng.normal(0.0004, 0.012, n)
    close = initial_price * np.cumprod(1 + daily_ret)
    high = close * (1 + rng.uniform(0.001, 0.015, n))
    low = close * (1 - rng.uniform(0.001, 0.015, n))
    open_ = np.roll(close, 1)
    open_[0] = initial_price
    volume = rng.integers(5_000_000, 50_000_000, n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )
