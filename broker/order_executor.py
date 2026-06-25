"""Order placement, bracket orders, and execution lifecycle."""

from __future__ import annotations

import copy
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from broker.alpaca_client import AlpacaClient
from core.regime_strategies import Direction, Signal
from core.risk_manager import RiskDecision

logger = logging.getLogger(__name__)


@dataclass
class OrderResult:
    order_id: str
    symbol: str
    side: str
    qty: float
    status: str
    trade_id: str
    order_type: str = "limit"
    filled_qty: float = 0.0
    filled_avg_price: float | None = None
    signal_regime: str = ""
    risk_approved: bool = False
    rejection_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class OrderExecutor:
    """Executes limit, market, and bracket orders via Alpaca."""

    def __init__(
        self,
        client: AlpacaClient | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.client = client or AlpacaClient()
        root = config or {}
        cfg = root.get("broker", root)
        risk = root.get("risk", {})
        self.limit_offset_pct = float(cfg.get("limit_offset_pct", 0.001))
        self.limit_timeout_seconds = int(cfg.get("limit_timeout_seconds", 30))
        self.retry_market_on_timeout = bool(cfg.get("retry_market_on_timeout", True))
        self.min_trade_dollars = float(
            risk.get("min_trade_dollars", risk.get("min_position_dollars", 100))
        )
        self._trade_log: dict[str, dict[str, Any]] = {}

    def _trading_client(self) -> Any:
        self.client._ensure_clients()
        return self.client._client

    def _new_trade_id(self) -> str:
        return str(uuid.uuid4())

    def _record_trade(
        self,
        trade_id: str,
        *,
        signal: Signal | None,
        risk: RiskDecision | None,
        order_id: str,
        stage: str,
    ) -> None:
        self._trade_log[trade_id] = {
            "trade_id": trade_id,
            "order_id": order_id,
            "symbol": signal.symbol if signal else "",
            "signal_regime": signal.regime_name if signal else "",
            "risk_approved": risk.approved if risk else None,
            "risk_reason": risk.rejection_reason if risk else "",
            "risk_modifications": list(risk.modifications) if risk else [],
            "stage": stage,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def get_trade_record(self, trade_id: str) -> dict[str, Any] | None:
        return self._trade_log.get(trade_id)

    @staticmethod
    def _limit_price(side: str, reference_price: float, offset_pct: float) -> float:
        if side.lower() == "buy":
            return round(reference_price * (1 + offset_pct), 2)
        return round(reference_price * (1 - offset_pct), 2)

    def submit_order(
        self,
        signal: Signal,
        qty: float,
        *,
        reference_price: float | None = None,
        risk_decision: RiskDecision | None = None,
        use_market: bool = False,
    ) -> OrderResult | None:
        """
        Submit entry order for a signal.

        Default: LIMIT at +/- limit_offset_pct from reference price.
        Cancels after limit_timeout_seconds if unfilled; optionally retries as market.
        """
        if qty <= 0 or signal.direction == Direction.FLAT:
            return None

        trade_id = self._new_trade_id()
        side = "buy" if signal.direction == Direction.LONG else "sell"
        price = reference_price or signal.entry_price
        if price <= 0:
            logger.error("submit_order: invalid reference price for %s", signal.symbol)
            return None

        client_order_id = f"rt-{trade_id[:8]}"

        if use_market:
            result = self._submit_market(
                signal.symbol,
                qty,
                side,
                trade_id=trade_id,
                client_order_id=client_order_id,
            )
        else:
            limit_price = self._limit_price(side, price, self.limit_offset_pct)
            result = self._submit_limit(
                signal.symbol,
                qty,
                side,
                limit_price,
                trade_id=trade_id,
                client_order_id=client_order_id,
            )
            if result and result.status not in ("filled", "partially_filled"):
                result = self._wait_and_resolve_limit(result, signal.symbol, qty, side)

        if result:
            result.signal_regime = signal.regime_name
            result.risk_approved = risk_decision.approved if risk_decision else True
            result.rejection_reason = (
                risk_decision.rejection_reason if risk_decision else ""
            )
            self._record_trade(
                trade_id,
                signal=signal,
                risk=risk_decision,
                order_id=result.order_id,
                stage="submitted",
            )
        return result

    def submit_bracket_order(
        self,
        signal: Signal,
        qty: float,
        *,
        risk_decision: RiskDecision | None = None,
        reference_price: float | None = None,
    ) -> OrderResult | None:
        """Entry limit + stop loss + take profit (Alpaca bracket / OCO)."""
        if qty <= 0 or signal.stop_loss is None or signal.stop_loss <= 0:
            logger.error("bracket order requires qty and stop_loss")
            return None

        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import (
            LimitOrderRequest,
            StopLossRequest,
            TakeProfitRequest,
        )

        trade_id = self._new_trade_id()
        side = OrderSide.BUY if signal.direction == Direction.LONG else OrderSide.SELL
        entry = reference_price or signal.entry_price
        limit_price = self._limit_price(
            "buy" if signal.direction == Direction.LONG else "sell",
            entry,
            self.limit_offset_pct,
        )

        take_profit = signal.take_profit
        tp_request = None
        if take_profit is not None and take_profit > 0:
            tp_request = TakeProfitRequest(limit_price=round(take_profit, 2))

        request = LimitOrderRequest(
            symbol=signal.symbol,
            qty=qty,
            side=side,
            time_in_force=TimeInForce.DAY,
            order_class=OrderClass.BRACKET,
            limit_price=limit_price,
            stop_loss=StopLossRequest(stop_price=round(signal.stop_loss, 2)),
            take_profit=tp_request,
            client_order_id=f"rt-br-{trade_id[:8]}",
        )

        order = self.client._retry(
            lambda: self._trading_client().submit_order(request),
            label="submit_bracket_order",
        )
        result = OrderResult(
            order_id=str(order.id),
            symbol=signal.symbol,
            side=str(side.value).lower(),
            qty=qty,
            status=str(order.status),
            trade_id=trade_id,
            order_type="bracket",
            signal_regime=signal.regime_name,
            risk_approved=risk_decision.approved if risk_decision else True,
        )
        self._record_trade(
            trade_id,
            signal=signal,
            risk=risk_decision,
            order_id=result.order_id,
            stage="bracket_submitted",
        )
        logger.info(
            "Bracket order %s %s qty=%s entry=%s stop=%s",
            side,
            signal.symbol,
            qty,
            limit_price,
            signal.stop_loss,
        )
        return result

    def modify_stop(
        self,
        symbol: str,
        new_stop: float,
        current_stop: float,
        *,
        side: str = "long",
    ) -> bool:
        """Tighten stop only — never widen."""
        if new_stop <= 0 or current_stop <= 0:
            return False
        is_long = side.lower() == "long"
        if is_long and new_stop <= current_stop:
            logger.info(
                "modify_stop rejected: new_stop %.2f not tighter than %.2f (long)",
                new_stop,
                current_stop,
            )
            return False
        if not is_long and new_stop >= current_stop:
            logger.info("modify_stop rejected: would widen stop for %s", symbol)
            return False

        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest, ReplaceOrderRequest

        def _find_stop_order() -> Any:
            request = GetOrdersRequest(
                status=QueryOrderStatus.OPEN,
                symbols=[symbol],
            )
            orders = self._trading_client().get_orders(filter=request)
            for order in orders:
                if order.stop_price and str(order.type).lower() in ("stop", "stop_limit"):
                    return order
            return None

        order = self.client._retry(_find_stop_order, label="find_stop_order")
        if order is None:
            logger.warning("No open stop order found for %s", symbol)
            return False

        replace = ReplaceOrderRequest(stop_price=round(new_stop, 2))
        self.client._retry(
            lambda: self._trading_client().replace_order_by_id(order.id, replace),
            label="modify_stop",
        )
        logger.info("Tightened stop for %s to %.2f", symbol, new_stop)
        return True

    def cancel_order(self, order_id: str) -> bool:
        try:
            self.client._retry(
                lambda: self._trading_client().cancel_order_by_id(order_id),
                label="cancel_order",
            )
            logger.info("Cancelled order %s", order_id)
            return True
        except Exception as e:
            logger.error("Failed to cancel order %s: %s", order_id, e)
            return False

    def close_position(self, symbol: str) -> dict[str, Any]:
        return self.client.close_position(symbol)

    def close_all_positions(self, cancel_orders: bool = True) -> list[dict[str, Any]]:
        return self.client.close_all_positions(cancel_orders=cancel_orders)

    def submit_market_order(
        self,
        symbol: str,
        qty: float,
        side: str,
        *,
        trade_id: str | None = None,
        client_order_id: str | None = None,
    ) -> OrderResult:
        return self._submit_market(
            symbol, qty, side, trade_id=trade_id, client_order_id=client_order_id
        )

    def _submit_market(
        self,
        symbol: str,
        qty: float,
        side: str,
        *,
        trade_id: str | None = None,
        client_order_id: str | None = None,
    ) -> OrderResult:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        trade_id = trade_id or self._new_trade_id()
        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        request = MarketOrderRequest(
            symbol=symbol,
            qty=abs(qty),
            side=order_side,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_order_id or f"rt-mkt-{trade_id[:8]}",
        )
        order = self.client._retry(
            lambda: self._trading_client().submit_order(request),
            label="submit_market_order",
        )
        logger.info("Market order %s %s %s", side, qty, symbol)
        result = OrderResult(
            order_id=str(order.id),
            symbol=symbol,
            side=side,
            qty=qty,
            status=str(order.status),
            trade_id=trade_id,
            order_type="market",
            filled_qty=float(order.filled_qty or 0),
            filled_avg_price=(
                float(order.filled_avg_price) if order.filled_avg_price else None
            ),
        )
        self._record_trade(
            trade_id,
            signal=None,
            risk=None,
            order_id=result.order_id,
            stage="market_submitted",
        )
        return result

    def _submit_limit(
        self,
        symbol: str,
        qty: float,
        side: str,
        limit_price: float,
        *,
        trade_id: str,
        client_order_id: str,
    ) -> OrderResult:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest

        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        request = LimitOrderRequest(
            symbol=symbol,
            qty=abs(qty),
            side=order_side,
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price,
            client_order_id=client_order_id,
        )
        order = self.client._retry(
            lambda: self._trading_client().submit_order(request),
            label="submit_limit_order",
        )
        logger.info("Limit order %s %s %s @ %s", side, qty, symbol, limit_price)
        return OrderResult(
            order_id=str(order.id),
            symbol=symbol,
            side=side,
            qty=qty,
            status=str(order.status),
            trade_id=trade_id,
            order_type="limit",
            filled_qty=float(order.filled_qty or 0),
            metadata={"limit_price": limit_price},
        )

    def _wait_and_resolve_limit(
        self,
        result: OrderResult,
        symbol: str,
        qty: float,
        side: str,
    ) -> OrderResult:
        deadline = time.time() + self.limit_timeout_seconds
        while time.time() < deadline:
            time.sleep(1)
            orders = self.client.get_order_history(status="open", symbols=[symbol])
            open_ids = {o["id"] for o in orders}
            if result.order_id not in open_ids:
                history = self.client.get_order_history(status="closed", limit=20)
                for o in history:
                    if o["id"] == result.order_id:
                        result.status = o["status"]
                        result.filled_qty = o["filled_qty"]
                        result.filled_avg_price = o["filled_avg_price"]
                        self._record_trade(
                            result.trade_id,
                            signal=None,
                            risk=None,
                            order_id=result.order_id,
                            stage="filled",
                        )
                        return result

        logger.warning(
            "Limit order %s unfilled after %ds — cancelling",
            result.order_id,
            self.limit_timeout_seconds,
        )
        self.cancel_order(result.order_id)
        self._record_trade(
            result.trade_id,
            signal=None,
            risk=None,
            order_id=result.order_id,
            stage="limit_timeout_cancelled",
        )

        if self.retry_market_on_timeout:
            logger.info("Retrying %s as market order", symbol)
            return self._submit_market(symbol, qty, side, trade_id=result.trade_id)

        result.status = "cancelled"
        return result

    def submit_target_weight_order(
        self,
        symbol: str,
        target_weight: float,
        current_qty: float,
        price: float,
        portfolio_value: float,
        *,
        signal: Signal | None = None,
        risk_decision: RiskDecision | None = None,
    ) -> OrderResult | None:
        """Rebalance toward target portfolio weight."""
        if price <= 0 or portfolio_value <= 0:
            return None

        target_value = portfolio_value * target_weight
        target_qty = target_value / price
        delta = target_qty - current_qty

        if abs(delta) < 0.01:
            return None

        side = "buy" if delta > 0 else "sell"
        qty = abs(delta)

        trade_notional = qty * price
        is_full_exit = target_weight <= 1e-6 and current_qty > 0
        if trade_notional < self.min_trade_dollars and not is_full_exit:
            logger.debug(
                "Skipping micro rebalance %s %s notional=%.2f min=%.2f",
                symbol,
                side,
                trade_notional,
                self.min_trade_dollars,
            )
            return None

        # Backward-compatible behavior: if no signal is provided, use the simple
        # market-order rebalancer (used by tests / legacy callers).
        if signal is None:
            return self.submit_market_order(symbol, qty, side)

        # Use the richer signal/risk metadata when available, but do not force
        # Direction.FLAT for sells — exiting/reducing is a real order.
        if side == "buy" and signal is not None:
            sig = copy.deepcopy(signal)
            sig.direction = Direction.LONG
            return self.submit_order(
                sig,
                qty,
                reference_price=price,
                risk_decision=risk_decision,
            )

        trade_id = self._new_trade_id()
        client_order_id = f"rt-rebal-{trade_id[:8]}"
        if side == "sell":
            limit_price = self._limit_price("sell", price, self.limit_offset_pct)
            result = self._submit_limit(
                symbol,
                qty,
                "sell",
                limit_price,
                trade_id=trade_id,
                client_order_id=client_order_id,
            )
            if result and result.status not in ("filled", "partially_filled"):
                result = self._wait_and_resolve_limit(result, symbol, qty, "sell")
        else:
            # No signal provided: fall back to market for simplicity.
            result = self._submit_market(
                symbol,
                qty,
                "buy",
                trade_id=trade_id,
                client_order_id=client_order_id,
            )

        if result:
            result.risk_approved = risk_decision.approved if risk_decision else True
            result.rejection_reason = (
                risk_decision.rejection_reason if risk_decision else ""
            )
            self._record_trade(
                trade_id,
                signal=signal,
                risk=risk_decision,
                order_id=result.order_id,
                stage="rebalanced",
            )
        return result

    def get_open_orders(self) -> list[dict[str, Any]]:
        return self.client.get_order_history(status="open", limit=50)
