"""Tests for market data provider (mocked)."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from data.market_data import MarketDataProvider, _quote_to_dict


@pytest.fixture
def mock_client():
    client = MagicMock()
    client.api_key = "k"
    client.secret_key = "s"
    df = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [1000, 1100],
        },
        index=pd.date_range("2024-01-01", periods=2, freq="D"),
    )
    client.get_bars.return_value = df
    client._retry = lambda fn, label="": fn()
    client._ensure_clients = MagicMock()
    client._data_client = MagicMock()
    return client


def test_get_historical_bars(mock_client):
    provider = MarketDataProvider(client=mock_client, config={"broker": {"timeframe": "1Day"}})
    df = provider.get_historical_bars("SPY")
    assert len(df) == 2
    assert "close" in df.columns
    mock_client.get_bars.assert_called_once()


def test_latest_close_from_cache(mock_client):
    provider = MarketDataProvider(client=mock_client)
    provider.get_historical_bars("SPY")
    assert provider.latest_close("SPY") == 102.0


def test_quote_to_dict():
    q = {"S": "SPY", "bp": 399.5, "ap": 400.5}
    d = _quote_to_dict(q)
    assert d["bid"] == 399.5
    assert d["ask"] == 400.5


def test_slice_to_date_no_lookahead(mock_client):
    provider = MarketDataProvider(client=mock_client)
    df = provider.get_historical_bars("SPY")
    sliced = provider.slice_to_date(df, datetime(2024, 1, 1))
    assert len(sliced) == 1
