"""Structured JSON logging with rotating files and shared context."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any


@dataclass
class LogContext:
    """Fields included on every structured log entry."""

    regime: str = ""
    probability: float = 0.0
    equity: float = 0.0
    positions: int = 0
    daily_pnl: float = 0.0


_log_context: ContextVar[LogContext] = ContextVar("log_context", default=LogContext())
_configured_loggers: set[str] = set()


def get_log_context() -> LogContext:
    return _log_context.get()


def update_log_context(**kwargs: Any) -> LogContext:
    ctx = _log_context.get()
    data = asdict(ctx)
    data.update({k: v for k, v in kwargs.items() if v is not None})
    new_ctx = LogContext(**data)
    _log_context.set(new_ctx)
    return new_ctx


class StructuredFormatter(logging.Formatter):
    """Emit one JSON object per log line."""

    def format(self, record: logging.LogRecord) -> str:
        ctx = _log_context.get()
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "regime": ctx.regime,
            "probability": ctx.probability,
            "equity": ctx.equity,
            "positions": ctx.positions,
            "daily_pnl": ctx.daily_pnl,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key in ("log_type", "symbol", "action"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, default=str)


class LogTypeFilter(logging.Filter):
    """Route records to dedicated log files by log_type extra."""

    def __init__(self, log_type: str) -> None:
        super().__init__()
        self.log_type = log_type

    def filter(self, record: logging.LogRecord) -> bool:
        return getattr(record, "log_type", "main") == self.log_type


def _add_rotating_handler(
    logger: logging.Logger,
    path: Path,
    *,
    max_bytes: int,
    backup_count: int,
    log_filter: logging.Filter | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = TimedRotatingFileHandler(
        path,
        when="midnight",
        interval=1,
        backupCount=backup_count,
        encoding="utf-8",
    )
    handler.setFormatter(StructuredFormatter())
    if log_filter is not None:
        handler.addFilter(log_filter)
    logger.addHandler(handler)


def setup_logger(
    name: str = "regime-trader",
    level: int = logging.INFO,
    log_file: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> logging.Logger:
    """Configure structured console + rotating file logging."""
    logger = logging.getLogger(name)
    if name in _configured_loggers:
        return logger

    mon = (config or {}).get("monitoring", {})
    log_dir = Path(log_file).parent if log_file else Path(mon.get("log_dir", "logs"))
    max_bytes = int(mon.get("log_max_bytes", 10 * 1024 * 1024))
    backup_days = int(mon.get("log_backup_days", 30))
    # TimedRotatingFileHandler uses backupCount as number of files, not days.
    backup_count = max(1, backup_days)

    logger.setLevel(level)
    logger.propagate = False

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(console)

    _add_rotating_handler(logger, log_dir / "main.log", max_bytes=max_bytes, backup_count=backup_count)
    _add_rotating_handler(
        logger,
        log_dir / "trades.log",
        max_bytes=max_bytes,
        backup_count=backup_count,
        log_filter=LogTypeFilter("trade"),
    )
    _add_rotating_handler(
        logger,
        log_dir / "regime.log",
        max_bytes=max_bytes,
        backup_count=backup_count,
        log_filter=LogTypeFilter("regime"),
    )
    _add_rotating_handler(
        logger,
        log_dir / "alerts.log",
        max_bytes=max_bytes,
        backup_count=backup_count,
        log_filter=LogTypeFilter("alert"),
    )

    _configured_loggers.add(name)
    return logger


def log_trade(logger: logging.Logger, message: str, **extra: Any) -> None:
    logger.info(message, extra={"log_type": "trade", **extra})


def log_regime(logger: logging.Logger, message: str, **extra: Any) -> None:
    logger.info(message, extra={"log_type": "regime", **extra})


def log_alert(logger: logging.Logger, message: str, **extra: Any) -> None:
    logger.warning(message, extra={"log_type": "alert", **extra})
