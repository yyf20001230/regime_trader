"""Tests for Alpaca broker integration (mocked, no live API)."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from broker.alpaca_client import (
    LIVE_CONFIRM_PHRASE,
    AlpacaClient,
    AlpacaClientError,
)
from broker.order_executor import OrderExecutor
from broker.position_tracker import PositionTracker
from core.regime_strategies import Direction, Signal


@pytest.fixture
def mock_trading_client():
    tc = MagicMock()
    account = MagicMock(
        id="acc-1",
        equity="100000",
        cash="50000",
        buying_power="200000",
        portfolio_value="100000",
        last_equity="99000",
        multiplier="2",
        pattern_day_trader=False,
        trading_blocked=False,
        status="ACTIVE",
        initial_margin="0",
        maintenance_margin="0",
        regt_buying_power="200000",
        daytrading_buying_power="200000",
    )
    tc.get_account.return_value = account
    clock = MagicMock(is_open=True, next_open=None, next_close=None, timestamp=datetime.now())
    tc.get_clock.return_value = clock
    tc.get_all_positions.return_value = []
    tc.get_orders.return_value = []
    return tc


@pytest.fixture
def alpaca_client(mock_trading_client):
    with patch.dict("os.environ", {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}):
        client = AlpacaClient(paper=True, skip_health_check=True)
        client._client = mock_trading_client
        client._healthy = True
        return client


def test_health_check(alpaca_client, mock_trading_client):
    assert alpaca_client.health_check() is True
    mock_trading_client.get_clock.assert_called()


def test_get_account(alpaca_client):
    acct = alpaca_client.get_account()
    assert acct["equity"] == 100_000
    assert acct["buying_power"] == 200_000


def test_get_available_margin(alpaca_client):
    margin = alpaca_client.get_available_margin()
    assert margin["available_margin"] == 200_000
    assert margin["equity"] == 100_000


def test_live_requires_confirmation():
    with patch.dict(
        "os.environ",
        {
            "ALPACA_API_KEY": "k",
            "ALPACA_SECRET_KEY": "s",
            "ALPACA_PAPER": "false",
        },
        clear=False,
    ):
        import os

        os.environ.pop("ALPACA_LIVE_CONFIRMED", None)
        with patch("builtins.input", return_value="no"):
            with pytest.raises(AlpacaClientError):
                AlpacaClient(paper=False, skip_health_check=True)


def test_live_confirmed_with_phrase():
    with patch.dict(
        "os.environ",
        {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"},
        clear=False,
    ):
        with patch("builtins.input", return_value=LIVE_CONFIRM_PHRASE):
            client = AlpacaClient(paper=False, skip_health_check=True)
            assert client.paper is False
            assert "api.alpaca.markets" in client.base_url


def _signal() -> Signal:
    return Signal(
        symbol="SPY",
        direction=Direction.LONG,
        confidence=0.9,
        entry_price=400.0,
        stop_loss=392.0,
        take_profit=420.0,
        position_size_pct=0.1,
        leverage=1.0,
        regime_id=1,
        regime_name="BULL",
        regime_probability=0.8,
        timestamp=datetime.now(timezone.utc),
        reasoning="test",
        strategy_name="test",
    )


def test_submit_limit_order(alpaca_client, mock_trading_client):
    mock_order = MagicMock(
        id="ord-1",
        status="accepted",
        filled_qty=0,
        filled_avg_price=None,
    )
    mock_trading_client.submit_order.return_value = mock_order
    mock_trading_client.get_orders.return_value = []

    executor = OrderExecutor(client=alpaca_client)
    with patch.object(executor, "_wait_and_resolve_limit", side_effect=lambda r, *a: r):
        result = executor.submit_order(_signal(), qty=10, reference_price=400.0)
    assert result is not None
    assert result.trade_id
    assert result.order_type == "limit"
    mock_trading_client.submit_order.assert_called()


def test_modify_stop_rejects_widen(alpaca_client):
    executor = OrderExecutor(client=alpaca_client)
    assert executor.modify_stop("SPY", 390.0, 395.0, side="long") is False


def test_trade_id_in_record(alpaca_client, mock_trading_client):
    mock_order = MagicMock(id="ord-2", status="filled", filled_qty=10, filled_avg_price=400)
    mock_trading_client.submit_order.return_value = mock_order
    executor = OrderExecutor(client=alpaca_client)
    result = executor.submit_market_order("SPY", 10, "buy")
    record = executor.get_trade_record(result.trade_id)
    assert record is not None
    assert record["order_id"] == "ord-2"


def test_position_reconcile(alpaca_client, mock_trading_client):
    mock_trading_client.get_all_positions.return_value = [
        MagicMock(
            symbol="SPY",
            qty="10",
            side="long",
            market_value="4000",
            unrealized_pl="50",
            unrealized_plpc="0.01",
            current_price="400",
            avg_entry_price="395",
            cost_basis="3950",
        )
    ]
    tracker = PositionTracker(client=alpaca_client)
    report = tracker.reconcile()
    assert "SPY" in tracker.positions
    assert report["added"] == ["SPY"] or "SPY" not in report.get("removed", [])
