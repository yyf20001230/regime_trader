"""Tests for order execution logic (mocked, no live API)."""

from unittest.mock import MagicMock, patch

import pytest

from broker.order_executor import OrderExecutor


def test_target_weight_order_buy():
    executor = OrderExecutor(client=MagicMock())
    with patch.object(executor, "submit_market_order") as mock_submit:
        mock_submit.return_value = MagicMock(
            order_id="1", status="filled", trade_id="t1"
        )
        result = executor.submit_target_weight_order(
            symbol="SPY",
            target_weight=0.50,
            current_qty=0,
            price=400.0,
            portfolio_value=100_000,
        )
        assert result is not None
        mock_submit.assert_called_once()
        args = mock_submit.call_args[0]
        assert args[0] == "SPY"
        assert args[2] == "buy"


def test_target_weight_no_trade_when_close():
    executor = OrderExecutor(client=MagicMock())
    result = executor.submit_target_weight_order(
        symbol="SPY",
        target_weight=0.50,
        current_qty=125.0,
        price=400.0,
        portfolio_value=100_000,
    )
    assert result is None


def test_target_weight_rejects_micro_rebalance():
    executor = OrderExecutor(
        client=MagicMock(),
        config={"risk": {"min_trade_dollars": 100}},
    )
    # 15% target on $100k @ $500 ≈ 30 shares; 29.9 held → ~$50 delta
    with patch.object(executor, "submit_market_order") as mock_submit:
        result = executor.submit_target_weight_order(
            symbol="AMD",
            target_weight=0.15,
            current_qty=29.9,
            price=500.0,
            portfolio_value=100_000,
        )
        assert result is None
        mock_submit.assert_not_called()


def test_target_weight_allows_full_exit_below_min_trade():
    executor = OrderExecutor(
        client=MagicMock(),
        config={"risk": {"min_trade_dollars": 100}},
    )
    with patch.object(executor, "submit_market_order") as mock_submit:
        mock_submit.return_value = MagicMock(
            order_id="1", status="filled", trade_id="t1", side="sell"
        )
        result = executor.submit_target_weight_order(
            symbol="AMD",
            target_weight=0.0,
            current_qty=0.15,
            price=500.0,
            portfolio_value=100_000,
        )
        assert result is not None
        mock_submit.assert_called_once()


def test_submit_market_order_side():
    mock_client = MagicMock()
    mock_client._client = MagicMock()
    mock_client._retry = lambda fn, label="": fn()
    executor = OrderExecutor(client=mock_client)
    mock_tc = mock_client._client
    mock_order = MagicMock(id="abc", status="accepted", filled_qty=0, filled_avg_price=None)
    mock_tc.submit_order.return_value = mock_order

    result = executor.submit_market_order("AAPL", 10, "sell")
    assert result.symbol == "AAPL"
    assert result.side == "sell"
    assert result.trade_id
    mock_tc.submit_order.assert_called_once()
