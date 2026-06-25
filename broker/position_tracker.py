"""Track positions, WebSocket fills, and portfolio/risk state."""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from broker.alpaca_client import AlpacaClient
from core.risk_manager import CircuitBreaker, PortfolioState, PositionSnapshot, RiskManager

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """Broker position with strategy metadata."""

    symbol: str
    qty: float
    avg_entry: float
    market_value: float
    unrealized_pl: float
    weight: float = 0.0
    current_price: float = 0.0
    entry_time: datetime | None = None
    stop_level: float | None = None
    holding_period_days: float = 0.0
    regime_at_entry: str = ""
    current_regime: str = ""
    trade_id: str = ""


@dataclass
class FillEvent:
    trade_id: str
    order_id: str
    symbol: str
    qty: float
    price: float
    side: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class PositionTracker:
    """
    Syncs positions from Alpaca, subscribes to trade updates via WebSocket,
    and feeds PortfolioState / CircuitBreaker on fills.
    """

    def __init__(
        self,
        client: AlpacaClient | None = None,
        risk_manager: RiskManager | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.client = client or AlpacaClient(skip_health_check=True)
        self.config = config or {}
        self.risk = risk_manager
        self.circuit_breaker = circuit_breaker or (
            self.risk.circuit_breaker if self.risk else None
        )
        self._positions: dict[str, Position] = {}
        self._portfolio_value: float = 0.0
        self._peak_equity: float = 0.0
        self._day_start_equity: float = 0.0
        self._week_start_equity: float = 0.0
        self._current_regime: str = ""
        self._fill_handlers: list[Callable[[FillEvent], None]] = []
        self._stream: Any = None
        self._stream_thread: threading.Thread | None = None
        self._running = False

    def set_regime(self, regime: str) -> None:
        self._current_regime = regime
        for pos in self._positions.values():
            pos.current_regime = regime

    def on_fill(self, handler: Callable[[FillEvent], None]) -> None:
        self._fill_handlers.append(handler)

    def start_trade_stream(self) -> None:
        """Subscribe to Alpaca trade_updates WebSocket in a background thread."""
        if self._running:
            return
        try:
            from alpaca.trading.stream import TradingStream
        except ImportError as e:
            raise ImportError("alpaca-py required for trade stream") from e

        self._stream = TradingStream(
            self.client.api_key,
            self.client.secret_key,
            paper=self.client.paper,
        )

        async def on_trade_update(data: Any) -> None:
            self._handle_trade_update(data)

        self._stream.subscribe_trade_updates(on_trade_update)
        self._running = True
        self._stream_thread = threading.Thread(
            target=self._stream.run,
            name="alpaca-trade-stream",
            daemon=True,
        )
        self._stream_thread.start()
        logger.info("Trade update WebSocket started")

    def stop_trade_stream(self) -> None:
        if self._stream and self._running:
            try:
                self._stream.stop()
            except Exception as e:
                logger.warning("Error stopping trade stream: %s", e)
        self._running = False

    def _handle_trade_update(self, update: Any) -> None:
        """Process fill events and refresh risk state."""
        try:
            event = update.event if hasattr(update, "event") else str(update.get("event", ""))
            order = update.order if hasattr(update, "order") else update.get("order")
            if event not in ("fill", "partial_fill") or order is None:
                return

            symbol = order.symbol
            qty = float(order.filled_qty or order.qty or 0)
            price = float(order.filled_avg_price or 0)
            side = str(order.side).lower()
            trade_id = str(order.client_order_id or "")

            fill = FillEvent(
                trade_id=trade_id,
                order_id=str(order.id),
                symbol=symbol,
                qty=qty,
                price=price,
                side=side,
            )
            for handler in self._fill_handlers:
                try:
                    handler(fill)
                except Exception as e:
                    logger.error("Fill handler error: %s", e)

            self._apply_fill(fill)
            self.refresh()
            self._update_risk_on_fill()
        except Exception as e:
            logger.exception("trade_update handler error: %s", e)

    def _apply_fill(self, fill: FillEvent) -> None:
        pos = self._positions.get(fill.symbol)
        if pos is None and fill.side == "buy":
            self._positions[fill.symbol] = Position(
                symbol=fill.symbol,
                qty=fill.qty,
                avg_entry=fill.price,
                market_value=fill.qty * fill.price,
                unrealized_pl=0.0,
                current_price=fill.price,
                entry_time=fill.timestamp,
                regime_at_entry=self._current_regime,
                current_regime=self._current_regime,
                trade_id=fill.trade_id,
            )
        elif pos is not None:
            if fill.side == "buy":
                total_qty = pos.qty + fill.qty
                if total_qty > 0:
                    pos.avg_entry = (
                        (pos.avg_entry * pos.qty + fill.price * fill.qty) / total_qty
                    )
                pos.qty = total_qty
            else:
                pos.qty = max(0.0, pos.qty - fill.qty)
            pos.trade_id = fill.trade_id or pos.trade_id

    def _update_risk_on_fill(self) -> None:
        if not self.circuit_breaker and not self.risk:
            return
        account = self.client.get_account()
        equity = account["equity"]
        if self._peak_equity <= 0:
            self._peak_equity = equity
        if self._day_start_equity <= 0:
            self._day_start_equity = equity
        if self._week_start_equity <= 0:
            self._week_start_equity = equity

        cb = self.circuit_breaker or self.risk.circuit_breaker
        cb.update(equity, hmm_regime=self._current_regime)

    def reconcile(self) -> dict[str, Any]:
        """Sync tracked positions with Alpaca; broker is source of truth."""
        broker_positions = self.client.get_positions()
        broker_map = {p["symbol"]: p for p in broker_positions}
        report: dict[str, Any] = {
            "added": [],
            "removed": [],
            "qty_mismatch": [],
            "reconciled": True,
        }

        for sym in list(self._positions.keys()):
            if sym not in broker_map:
                report["removed"].append(sym)
                del self._positions[sym]

        account = self.client.get_account()
        self._portfolio_value = account["portfolio_value"]
        equity = account["equity"]
        if equity > self._peak_equity:
            self._peak_equity = equity

        for p in broker_positions:
            sym = p["symbol"]
            weight = (
                p["market_value"] / self._portfolio_value
                if self._portfolio_value > 0
                else 0.0
            )
            tracked = self._positions.get(sym)
            if tracked is None:
                self._positions[sym] = Position(
                    symbol=sym,
                    qty=p["qty"],
                    avg_entry=p["avg_entry_price"],
                    market_value=p["market_value"],
                    unrealized_pl=p["unrealized_pl"],
                    weight=weight,
                    current_price=p["current_price"],
                    regime_at_entry=self._current_regime,
                    current_regime=self._current_regime,
                )
                report["added"].append(sym)
            else:
                if abs(tracked.qty - p["qty"]) > 0.01:
                    report["qty_mismatch"].append(
                        {"symbol": sym, "tracked": tracked.qty, "broker": p["qty"]}
                    )
                tracked.qty = p["qty"]
                tracked.avg_entry = p["avg_entry_price"]
                tracked.market_value = p["market_value"]
                tracked.unrealized_pl = p["unrealized_pl"]
                tracked.current_price = p["current_price"]
                tracked.weight = weight
                if tracked.entry_time:
                    delta = datetime.now(timezone.utc) - tracked.entry_time
                    tracked.holding_period_days = delta.total_seconds() / 86400

        if report["qty_mismatch"]:
            logger.warning("Position reconcile mismatches: %s", report["qty_mismatch"])
        return report

    def refresh(self) -> dict[str, Position]:
        """Pull latest positions from REST API."""
        self.reconcile()
        return self._positions.copy()

    def startup(self) -> dict[str, Any]:
        """Health check, reconcile, and optionally start WebSocket."""
        account = self.client.get_account()
        self._portfolio_value = account["portfolio_value"]
        self._peak_equity = account["equity"]
        self._day_start_equity = account["equity"]
        self._week_start_equity = account["equity"]
        report = self.reconcile()
        try:
            self.start_trade_stream()
        except Exception as e:
            logger.warning("Trade stream not started: %s", e)
        return {"account": account, "reconcile": report}

    def build_portfolio_state(
        self,
        *,
        flicker_rate: float = 0.0,
        is_regime_uncertain: bool = False,
        is_low_vol_regime: bool = False,
        quotes: dict[str, dict[str, float]] | None = None,
        returns_history: dict | None = None,
    ) -> PortfolioState:
        """Build PortfolioState for RiskManager.validate_signal()."""
        if not self.risk:
            raise ValueError("RiskManager required for build_portfolio_state")

        account = self.client.get_account()
        equity = account["equity"]
        daily_pnl_pct = 0.0
        if self._day_start_equity > 0:
            daily_pnl_pct = (equity - self._day_start_equity) / self._day_start_equity
        weekly_pnl_pct = 0.0
        if self._week_start_equity > 0:
            weekly_pnl_pct = (equity - self._week_start_equity) / self._week_start_equity

        snapshots = [
            PositionSnapshot(
                symbol=p.symbol,
                qty=p.qty,
                market_value=p.market_value,
                weight=p.weight,
                avg_entry=p.avg_entry,
            )
            for p in self._positions.values()
        ]

        return self.risk.build_portfolio_state(
            equity=equity,
            cash=account["cash"],
            buying_power=account["buying_power"],
            positions=snapshots,
            daily_pnl_pct=daily_pnl_pct,
            weekly_pnl_pct=weekly_pnl_pct,
            peak_equity=self._peak_equity,
            flicker_rate=flicker_rate,
            hmm_regime=self._current_regime,
            is_regime_uncertain=is_regime_uncertain,
            is_low_vol_regime=is_low_vol_regime,
            quotes=quotes,
            returns_history=returns_history,
        )

    @property
    def positions(self) -> dict[str, Position]:
        return self._positions.copy()

    @property
    def total_exposure(self) -> float:
        return sum(abs(p.weight) for p in self._positions.values())

    @property
    def open_count(self) -> int:
        return len(self._positions)

    def get_weight(self, symbol: str) -> float:
        pos = self._positions.get(symbol)
        return pos.weight if pos else 0.0

    def total_unrealized_pl(self) -> float:
        return sum(p.unrealized_pl for p in self._positions.values())

    def summary(self) -> dict[str, Any]:
        return {
            "portfolio_value": self._portfolio_value,
            "exposure": self.total_exposure,
            "open_positions": self.open_count,
            "unrealized_pl": self.total_unrealized_pl(),
            "symbols": list(self._positions.keys()),
            "regime": self._current_regime,
        }
