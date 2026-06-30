"""Alpaca API wrapper — credentials from .env, paper default, health check + retry."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable, TypeVar

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

T = TypeVar("T")

PAPER_BASE_URL = "https://paper-api.alpaca.markets"
LIVE_BASE_URL = "https://api.alpaca.markets"
LIVE_CONFIRM_PHRASE = "YES I UNDERSTAND THE RISKS"

# Load project .env when credentials were not injected (e.g. systemd EnvironmentFile)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not os.getenv("ALPACA_API_KEY"):
    load_dotenv(_PROJECT_ROOT / ".env")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def resolve_data_feed(name: str | None = None) -> Any:
    """Map config string to alpaca DataFeed (default IEX for free subscriptions)."""
    from alpaca.data.enums import DataFeed

    key = (name or os.getenv("ALPACA_DATA_FEED", "iex")).strip().lower()
    mapping = {
        "iex": DataFeed.IEX,
        "sip": DataFeed.SIP,
        "delayed_sip": DataFeed.DELAYED_SIP,
        "otc": DataFeed.OTC,
    }
    return mapping.get(key, DataFeed.IEX)


def resolve_price_adjustment(name: str | None = None) -> Any:
    """Map config string to alpaca Adjustment (default all for continuous OHLCV)."""
    from alpaca.data.enums import Adjustment

    key = (name or os.getenv("ALPACA_PRICE_ADJUSTMENT", "all")).strip().lower()
    mapping = {
        "raw": Adjustment.RAW,
        "split": Adjustment.SPLIT,
        "dividend": Adjustment.DIVIDEND,
        "all": Adjustment.ALL,
    }
    return mapping.get(key, Adjustment.ALL)


class AlpacaClientError(Exception):
    """Raised when Alpaca client configuration or connectivity fails."""


class AlpacaClient:
    """
    Thin wrapper around alpaca-py REST clients.

    Paper trading is the default (paper-api.alpaca.markets).
    Live trading requires explicit confirmation.
    """

    def __init__(
        self,
        api_key: str | None = None,
        secret_key: str | None = None,
        paper: bool | None = None,
        *,
        config: dict[str, Any] | None = None,
        confirm_live: bool = False,
        skip_health_check: bool = False,
        max_retries: int = 5,
        retry_base_seconds: float = 1.0,
    ) -> None:
        broker_cfg = (config or {}).get("broker", {})
        self.api_key = api_key or os.getenv("ALPACA_API_KEY", "")
        self.secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY", "")
        paper_env = _env_bool("ALPACA_PAPER", True)
        if paper is None and broker_cfg:
            paper = bool(broker_cfg.get("paper_trading", paper_env))
        self.paper = paper if paper is not None else paper_env

        if not self.paper:
            self._require_live_confirmation(confirm_live)

        if not self.api_key or not self.secret_key:
            raise AlpacaClientError(
                "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env"
            )

        self.base_url = PAPER_BASE_URL if self.paper else LIVE_BASE_URL
        self.data_feed = resolve_data_feed(broker_cfg.get("data_feed"))
        self.price_adjustment = resolve_price_adjustment(
            broker_cfg.get("price_adjustment")
        )
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self._client: Any = None
        self._data_client: Any = None
        self._healthy = False

        if not skip_health_check:
            self.health_check()

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        *,
        confirm_live: bool = False,
        skip_health_check: bool = False,
    ) -> AlpacaClient:
        broker = config.get("broker", {})
        return cls(
            paper=broker.get("paper_trading", True),
            config=config,
            confirm_live=confirm_live,
            skip_health_check=skip_health_check,
        )

    @staticmethod
    def _require_live_confirmation(confirm_live: bool) -> None:
        if confirm_live or _env_bool("ALPACA_LIVE_CONFIRMED", False):
            return
        print(
            "⚠️ LIVE TRADING MODE. Type 'YES I UNDERSTAND THE RISKS' to confirm:"
        )
        answer = input().strip()
        if answer != LIVE_CONFIRM_PHRASE:
            raise AlpacaClientError("Live trading not confirmed — aborting.")

    def _ensure_clients(self) -> None:
        if self._client is not None:
            return
        try:
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.trading.client import TradingClient
        except ImportError as e:
            raise ImportError(
                "alpaca-py is required. Install with: pip install alpaca-py"
            ) from e

        self._client = TradingClient(
            self.api_key,
            self.secret_key,
            paper=self.paper,
            url_override=self.base_url,
        )
        self._data_client = StockHistoricalDataClient(
            self.api_key,
            self.secret_key,
        )

    def _retry(self, fn: Callable[[], T], *, label: str) -> T:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                self._ensure_clients()
                return fn()
            except Exception as e:
                last_err = e
                if attempt >= self.max_retries - 1:
                    break
                delay = self.retry_base_seconds * (2**attempt)
                logger.warning(
                    "Alpaca %s failed (attempt %d/%d): %s — retry in %.1fs",
                    label,
                    attempt + 1,
                    self.max_retries,
                    e,
                    delay,
                )
                time.sleep(delay)
        raise AlpacaClientError(f"Alpaca {label} failed after retries") from last_err

    def with_retry(self, label: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Decorator for custom API calls with exponential backoff."""

        def decorator(fn: Callable[..., T]) -> Callable[..., T]:
            @wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> T:
                return self._retry(lambda: fn(*args, **kwargs), label=label)

            return wrapper

        return decorator

    def health_check(self) -> bool:
        """Verify API connectivity on startup."""
        def _check() -> bool:
            clock = self._client.get_clock()
            return clock is not None

        try:
            self._retry(_check, label="health_check")
            self._healthy = True
            logger.info(
                "Alpaca health check OK (%s, %s)",
                "paper" if self.paper else "LIVE",
                self.base_url,
            )
            return True
        except Exception as e:
            self._healthy = False
            raise AlpacaClientError(f"Health check failed: {e}") from e

    @property
    def is_healthy(self) -> bool:
        return self._healthy

    def get_account(self) -> dict[str, Any]:
        def _fetch() -> dict[str, Any]:
            account = self._client.get_account()
            return {
                "id": str(account.id),
                "equity": float(account.equity or 0),
                "cash": float(account.cash or 0),
                "buying_power": float(account.buying_power or 0),
                "portfolio_value": float(account.portfolio_value or account.equity or 0),
                "last_equity": float(account.last_equity or 0),
                "multiplier": float(account.multiplier or 1),
                "pattern_day_trader": bool(account.pattern_day_trader),
                "trading_blocked": bool(account.trading_blocked),
                "status": str(account.status),
            }

        return self._retry(_fetch, label="get_account")

    def get_positions(self) -> list[dict[str, Any]]:
        def _fetch() -> list[dict[str, Any]]:
            positions = self._client.get_all_positions()
            return [
                {
                    "symbol": p.symbol,
                    "qty": float(p.qty),
                    "side": str(p.side),
                    "market_value": float(p.market_value or 0),
                    "unrealized_pl": float(p.unrealized_pl or 0),
                    "unrealized_plpc": float(p.unrealized_plpc or 0),
                    "current_price": float(p.current_price or 0),
                    "avg_entry_price": float(p.avg_entry_price),
                    "cost_basis": float(p.cost_basis),
                }
                for p in positions
            ]

        return self._retry(_fetch, label="get_positions")

    def get_order_history(
        self,
        *,
        status: str = "all",
        limit: int = 100,
        symbols: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        def _fetch() -> list[dict[str, Any]]:
            from alpaca.trading.enums import QueryOrderStatus
            from alpaca.trading.requests import GetOrdersRequest

            status_map = {
                "open": QueryOrderStatus.OPEN,
                "closed": QueryOrderStatus.CLOSED,
                "all": QueryOrderStatus.ALL,
            }
            request = GetOrdersRequest(
                status=status_map.get(status, QueryOrderStatus.ALL),
                limit=limit,
                symbols=symbols,
            )
            orders = self._client.get_orders(filter=request)
            return [self._order_to_dict(o) for o in orders]

        return self._retry(_fetch, label="get_order_history")

    @staticmethod
    def _order_to_dict(order: Any) -> dict[str, Any]:
        return {
            "id": str(order.id),
            "client_order_id": str(order.client_order_id or ""),
            "symbol": order.symbol,
            "qty": float(order.qty or 0),
            "filled_qty": float(order.filled_qty or 0),
            "side": str(order.side),
            "type": str(order.type),
            "status": str(order.status),
            "limit_price": float(order.limit_price) if order.limit_price else None,
            "stop_price": float(order.stop_price) if order.stop_price else None,
            "filled_avg_price": (
                float(order.filled_avg_price) if order.filled_avg_price else None
            ),
            "submitted_at": order.submitted_at,
            "filled_at": order.filled_at,
        }

    def is_market_open(self) -> bool:
        return bool(self.get_clock().get("is_open"))

    def get_clock(self) -> dict[str, Any]:
        def _fetch() -> dict[str, Any]:
            clock = self._client.get_clock()
            return {
                "is_open": bool(clock.is_open),
                "next_open": clock.next_open,
                "next_close": clock.next_close,
                "timestamp": clock.timestamp,
            }

        return self._retry(_fetch, label="get_clock")

    def get_available_margin(self) -> dict[str, Any]:
        """Return buying power and margin headroom from account."""
        account = self.get_account()

        def _fetch() -> dict[str, Any]:
            raw = self._client.get_account()
            equity = float(raw.equity or 0)
            buying_power = float(raw.buying_power or 0)
            initial_margin = float(raw.initial_margin or 0)
            maintenance_margin = float(raw.maintenance_margin or 0)
            regt_bp = float(raw.regt_buying_power or buying_power)
            dt_bp = float(raw.daytrading_buying_power or 0)
            available = max(0.0, buying_power)
            return {
                "equity": equity,
                "buying_power": buying_power,
                "regt_buying_power": regt_bp,
                "daytrading_buying_power": dt_bp,
                "initial_margin": initial_margin,
                "maintenance_margin": maintenance_margin,
                "available_margin": available,
                "margin_used": max(0.0, equity - available) if equity > 0 else 0.0,
                "multiplier": float(raw.multiplier or 1),
            }

        margin = self._retry(_fetch, label="get_available_margin")
        margin["portfolio_value"] = account["portfolio_value"]
        return margin

    def get_asset(self, symbol: str) -> dict[str, Any]:
        def _fetch() -> dict[str, Any]:
            asset = self._client.get_asset(symbol)
            return {
                "symbol": asset.symbol,
                "tradable": bool(asset.tradable),
                "marginable": bool(asset.marginable),
                "fractionable": bool(asset.fractionable),
                "status": str(asset.status),
            }

        return self._retry(_fetch, label="get_asset")

    def close_position(self, symbol: str) -> dict[str, Any]:
        def _fetch() -> dict[str, Any]:
            resp = self._client.close_position(symbol)
            return {"symbol": symbol, "status": "submitted", "response": str(resp)}

        return self._retry(_fetch, label="close_position")

    def close_all_positions(self, cancel_orders: bool = True) -> list[dict[str, Any]]:
        def _fetch() -> list[dict[str, Any]]:
            responses = self._client.close_all_positions(cancel_orders=cancel_orders)
            return [
                {"symbol": getattr(r, "symbol", ""), "status": "closed"}
                for r in (responses or [])
            ]

        return self._retry(_fetch, label="close_all_positions")

    def get_bars(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        timeframe: str = "1Day",
    ) -> Any:
        """Fetch OHLCV bars (delegates to data layer; kept for backward compatibility)."""
        import pandas as pd
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        self._ensure_clients()
        tf_map = {
            "1Day": TimeFrame(1, TimeFrameUnit.Day),
            "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
            "15Min": TimeFrame(15, TimeFrameUnit.Minute),
            "5Min": TimeFrame(5, TimeFrameUnit.Minute),
            "1Min": TimeFrame(1, TimeFrameUnit.Minute),
        }
        tf = tf_map.get(timeframe, TimeFrame(1, TimeFrameUnit.Day))

        def _fetch() -> pd.DataFrame:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=tf,
                start=start,
                end=end,
                feed=self.data_feed,
                adjustment=self.price_adjustment,
            )
            bars = self._data_client.get_stock_bars(request)
            df = bars.df
            if df.empty:
                return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(symbol, level="symbol")
            df = df.rename(columns=str.lower)
            return df[["open", "high", "low", "close", "volume"]].copy()

        return self._retry(_fetch, label="get_bars")
