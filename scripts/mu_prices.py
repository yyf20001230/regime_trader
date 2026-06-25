from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

# Allow running as: python scripts/mu_prices.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broker.alpaca_client import AlpacaClient
from data.market_data import MarketDataProvider


def close_on_or_next(df: pd.DataFrame, date_str: str) -> tuple[pd.Timestamp, float]:
    """
    Returns (bar_timestamp, close) for the first bar whose timestamp >= date_str.
    Alpaca daily bars are timestamped on trading days only.
    """
    if df.empty:
        raise ValueError("No bars returned from Alpaca.")

    target = pd.Timestamp(date_str).tz_localize(None)
    idx = df.index
    # Ensure index is tz-naive
    if isinstance(idx, pd.DatetimeIndex) and idx.tz is not None:
        idx = idx.tz_convert(None)

    pos = idx.searchsorted(target, side="left")
    if pos >= len(df):
        raise ValueError(f"No bar on/after {date_str}. Last bar is {idx[-1].date()}")

    ts = idx[pos]
    close = float(df.iloc[pos]["close"])
    return ts, close


def main() -> None:
    symbol = "MU"

    # Use your existing .env + settings (paper + iex feed)
    client = AlpacaClient()
    md = MarketDataProvider(client=client)

    # Dates you asked for
    d1 = "2025-07-03"
    d2 = "2026-04-30"

    # Pull a wide enough window to cover both (note: d2 may be in the future)
    start = datetime(2022, 4, 1)
    end = datetime(2026, 7, 15)

    bars = md.get_historical_bars(symbol, timeframe="1Day", start=start, end=end)

    ts1, px1 = close_on_or_next(bars, d1)
    print(f"{symbol} close on/after {d1}: {ts1.date()} close={px1:.2f}")

    try:
        ts2, px2 = close_on_or_next(bars, d2)
        print(f"{symbol} close on/after {d2}: {ts2.date()} close={px2:.2f}")
    except ValueError as e:
        # Important: if d2 is after 'today' or Alpaca has no data yet, you'll hit this.
        print(f"{symbol} close on/after {d2}: unavailable ({e})")


if __name__ == "__main__":
    main()