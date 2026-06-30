"""Real-time and historical market data via Alpaca REST + WebSocket."""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from broker.alpaca_client import AlpacaClient

logger = logging.getLogger(__name__)


def _bar_to_dict(bar: Any) -> dict[str, Any]:
    if isinstance(bar, dict):
        return {
            "symbol": bar.get("S") or bar.get("symbol"),
            "timestamp": bar.get("t") or bar.get("timestamp"),
            "open": float(bar.get("o", bar.get("open", 0))),
            "high": float(bar.get("h", bar.get("high", 0))),
            "low": float(bar.get("l", bar.get("low", 0))),
            "close": float(bar.get("c", bar.get("close", 0))),
            "volume": float(bar.get("v", bar.get("volume", 0))),
        }
    return {
        "symbol": bar.symbol,
        "timestamp": bar.timestamp,
        "open": float(bar.open),
        "high": float(bar.high),
        "low": float(bar.low),
        "close": float(bar.close),
        "volume": float(bar.volume),
    }


def _quote_to_dict(quote: Any) -> dict[str, Any]:
    if isinstance(quote, dict):
        bid = float(quote.get("bp", quote.get("bid_price", 0)))
        ask = float(quote.get("ap", quote.get("ask_price", 0)))
        sym = quote.get("S") or quote.get("symbol")
    else:
        bid = float(quote.bid_price)
        ask = float(quote.ask_price)
        sym = quote.symbol
    return {
        "symbol": sym,
        "bid": bid,
        "ask": ask,
        "bid_size": float(getattr(quote, "bid_size", 0) or 0),
        "ask_size": float(getattr(quote, "ask_size", 0) or 0),
        "timestamp": getattr(quote, "timestamp", None),
    }


class MarketDataProvider:
    """Fetches and streams OHLCV, quotes, and snapshots from Alpaca."""

    def __init__(
        self,
        client: AlpacaClient | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.client = client or AlpacaClient()
        cfg = config or {}
        broker = cfg.get("broker", cfg)
        self.symbols: list[str] = list(broker.get("symbols", ["SPY"]))
        self.timeframe: str = str(broker.get("timeframe", "1Day"))
        self.data_feed = getattr(self.client, "data_feed", None)
        self._cache: dict[str, pd.DataFrame] = {}
        self._latest_bars: dict[str, dict[str, Any]] = {}
        self._latest_quotes: dict[str, dict[str, float]] = {}
        self._data_stream: Any = None
        self._stream_thread: threading.Thread | None = None
        self._running = False
        self._last_event_at: datetime | None = None

    def _data_client(self) -> Any:
        self.client._ensure_clients()
        return self.client._data_client

    def get_historical_bars(
        self,
        symbol: str,
        timeframe: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV bars. Handles market gaps (weekends/holidays) by returning
        only bars returned by Alpaca — no synthetic fill.
        """
        end = end or datetime.now(timezone.utc).replace(tzinfo=None)
        start = start or (end - timedelta(days=504 * 1.5))
        tf = timeframe or self.timeframe
        df = self.client.get_bars(symbol, start, end, tf)
        if not df.empty:
            df = df.sort_index()
            df = df[~df.index.duplicated(keep="last")]
        self._cache[symbol] = df
        if not df.empty:
            last = df.iloc[-1]
            self._latest_bars[symbol] = {
                "symbol": symbol,
                "timestamp": df.index[-1],
                "open": float(last["open"]),
                "high": float(last["high"]),
                "low": float(last["low"]),
                "close": float(last["close"]),
                "volume": float(last["volume"]),
            }
        return df

    def get_latest_bar(self, symbol: str) -> dict[str, Any] | None:
        cached = self._latest_bars.get(symbol)
        if cached:
            return cached
        try:
            from alpaca.data.requests import StockLatestBarRequest

            req = StockLatestBarRequest(
                symbol_or_symbols=symbol,
                feed=self.data_feed,
            )
            resp = self.client._retry(
                lambda: self._data_client().get_stock_latest_bar(req),
                label="get_latest_bar",
            )
            if symbol in resp:
                bar = resp[symbol]
            else:
                bar = next(iter(resp.values()), None)
            if bar is None:
                return None
            result = _bar_to_dict(bar)
            self._latest_bars[symbol] = result
            return result
        except Exception as e:
            logger.warning("get_latest_bar(%s) failed: %s", symbol, e)
            return self._latest_from_cache(symbol)

    def get_latest_quote(self, symbol: str) -> dict[str, float] | None:
        cached = self._latest_quotes.get(symbol)
        if cached:
            return cached
        try:
            from alpaca.data.requests import StockLatestQuoteRequest

            req = StockLatestQuoteRequest(
                symbol_or_symbols=symbol,
                feed=self.data_feed,
            )
            resp = self.client._retry(
                lambda: self._data_client().get_stock_latest_quote(req),
                label="get_latest_quote",
            )
            if symbol in resp:
                quote = resp[symbol]
            else:
                quote = next(iter(resp.values()), None)
            if quote is None:
                return None
            q = _quote_to_dict(quote)
            result = {"bid": q["bid"], "ask": q["ask"]}
            self._latest_quotes[symbol] = result
            return result
        except Exception as e:
            logger.warning("get_latest_quote(%s) failed: %s", symbol, e)
            return None

    def get_snapshot(self, symbol: str) -> dict[str, Any] | None:
        try:
            from alpaca.data.requests import StockSnapshotRequest

            req = StockSnapshotRequest(
                symbol_or_symbols=symbol,
                feed=self.data_feed,
            )
            resp = self.client._retry(
                lambda: self._data_client().get_stock_snapshot(req),
                label="get_snapshot",
            )
            snap = resp.get(symbol) if isinstance(resp, dict) else None
            if snap is None and hasattr(resp, "values"):
                snap = next(iter(resp.values()), None)
            if snap is None:
                return None

            out: dict[str, Any] = {"symbol": symbol}
            if snap.latest_trade:
                out["last_price"] = float(snap.latest_trade.price)
            if snap.latest_quote:
                out["quote"] = _quote_to_dict(snap.latest_quote)
                self._latest_quotes[symbol] = {
                    "bid": out["quote"]["bid"],
                    "ask": out["quote"]["ask"],
                }
            if snap.minute_bar:
                out["minute_bar"] = _bar_to_dict(snap.minute_bar)
            if snap.daily_bar:
                out["daily_bar"] = _bar_to_dict(snap.daily_bar)
                self._latest_bars[symbol] = out["daily_bar"]
            if snap.prev_daily_bar:
                out["prev_daily_bar"] = _bar_to_dict(snap.prev_daily_bar)
            return out
        except Exception as e:
            logger.warning("get_snapshot(%s) failed: %s", symbol, e)
            return None

    def subscribe_bars(
        self,
        symbols: list[str],
        timeframe: str,
        callback: Callable[[dict[str, Any]], None],
    ) -> None:
        """Stream bar updates via WebSocket (runs in background thread)."""
        self._ensure_stream()
        tf = timeframe.lower()
        handler = self._async_bar_handler(callback)

        if tf in ("1day", "day", "daily"):
            self._data_stream.subscribe_daily_bars(handler, *symbols)
        else:
            self._data_stream.subscribe_bars(handler, *symbols)
        logger.info("Subscribed bars for %s (%s)", symbols, timeframe)

    def subscribe_quotes(
        self,
        symbols: list[str],
        callback: Callable[[dict[str, Any]], None],
    ) -> None:
        """Stream quotes for spread checks."""
        self._ensure_stream()
        handler = self._async_quote_handler(callback)
        self._data_stream.subscribe_quotes(handler, *symbols)
        logger.info("Subscribed quotes for %s", symbols)

    def record_event(self) -> None:
        """Mark the data feed as alive (bar/quote received)."""
        self._last_event_at = datetime.now(timezone.utc)

    def is_feed_healthy(self, max_stale_seconds: int = 180) -> bool:
        """Return False if no stream event arrived within max_stale_seconds."""
        if self._last_event_at is None:
            return False
        age = (datetime.now(timezone.utc) - self._last_event_at).total_seconds()
        return age <= max_stale_seconds

    def stop_stream(self) -> None:
        if self._data_stream and self._running:
            try:
                self._data_stream.stop()
            except Exception as e:
                logger.warning("Error stopping data stream: %s", e)
        self._running = False

    def _ensure_stream(self) -> None:
        if self._data_stream is not None:
            return
        try:
            from alpaca.data.live import StockDataStream
        except ImportError as e:
            raise ImportError("alpaca-py required for streaming") from e

        from alpaca.data.enums import DataFeed

        feed = self.data_feed if self.data_feed is not None else DataFeed.IEX
        self._data_stream = StockDataStream(
            self.client.api_key,
            self.client.secret_key,
            feed=feed,
        )
        if not self._running:
            self._running = True
            self._stream_thread = threading.Thread(
                target=self._data_stream.run,
                name="alpaca-data-stream",
                daemon=True,
            )
            self._stream_thread.start()

    def _async_bar_handler(
        self, callback: Callable[[dict[str, Any]], None]
    ) -> Callable:
        async def handler(bar: Any) -> None:
            data = _bar_to_dict(bar)
            sym = data.get("symbol")
            if sym:
                self._latest_bars[sym] = data
                if sym in self._cache:
                    self._append_bar(sym, data)
            self.record_event()
            callback(data)

        return handler

    def _async_quote_handler(
        self, callback: Callable[[dict[str, Any]], None]
    ) -> Callable:
        async def handler(quote: Any) -> None:
            data = _quote_to_dict(quote)
            sym = data.get("symbol")
            if sym:
                self._latest_quotes[sym] = {
                    "bid": data["bid"],
                    "ask": data["ask"],
                }
            self.record_event()
            callback(data)

        return handler

    def _append_bar(self, symbol: str, bar: dict[str, Any]) -> None:
        df = self._cache.get(symbol)
        if df is None or df.empty:
            return
        ts = pd.Timestamp(bar["timestamp"])
        row = pd.DataFrame(
            {
                "open": [bar["open"]],
                "high": [bar["high"]],
                "low": [bar["low"]],
                "close": [bar["close"]],
                "volume": [bar["volume"]],
            },
            index=[ts],
        )
        self._cache[symbol] = pd.concat([df, row]).drop_duplicates(keep="last")

    def _latest_from_cache(self, symbol: str) -> dict[str, Any] | None:
        df = self._cache.get(symbol)
        if df is None or df.empty:
            return None
        last = df.iloc[-1]
        return {
            "symbol": symbol,
            "timestamp": df.index[-1],
            "open": float(last["open"]),
            "high": float(last["high"]),
            "low": float(last["low"]),
            "close": float(last["close"]),
            "volume": float(last["volume"]),
        }

    # Backward-compatible helpers
    def fetch_history(
        self,
        symbol: str,
        lookback_days: int = 504,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        end = end or datetime.now(timezone.utc).replace(tzinfo=None)
        start = end - timedelta(days=int(lookback_days * 1.5))
        return self.get_historical_bars(symbol, self.timeframe, start, end)

    def load_csv(self, path: str | Path, symbol: str | None = None) -> pd.DataFrame:
        df = pd.read_csv(path, parse_dates=True, index_col=0)
        df.columns = [c.lower() for c in df.columns]
        required = {"open", "high", "low", "close", "volume"}
        if not required.issubset(set(df.columns)):
            raise ValueError(f"CSV must contain columns: {required}")
        sym = symbol or Path(path).stem
        self._cache[sym] = df.sort_index()
        return df

    def get_cached(self, symbol: str) -> pd.DataFrame:
        return self._cache.get(symbol, pd.DataFrame()).copy()

    def slice_to_date(self, df: pd.DataFrame, as_of: datetime) -> pd.DataFrame:
        if df.empty:
            return df
        return df.loc[df.index <= pd.Timestamp(as_of)].copy()

    def latest_close(self, symbol: str) -> float | None:
        bar = self.get_latest_bar(symbol)
        if bar:
            return float(bar["close"])
        df = self._cache.get(symbol)
        if df is None or df.empty:
            return None
        return float(df["close"].iloc[-1])
