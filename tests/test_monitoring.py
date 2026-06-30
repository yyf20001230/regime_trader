"""Tests for monitoring layer."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from monitoring.alerts import AlertManager
from monitoring.dashboard import Dashboard, DashboardState
from monitoring.logger import (
    LogContext,
    setup_logger,
    update_log_context,
)


@pytest.fixture
def log_dir(tmp_path: Path) -> Path:
    return tmp_path / "logs"


def test_update_log_context():
    ctx = update_log_context(regime="BULL", equity=100_000.0, positions=3)
    assert ctx.regime == "BULL"
    assert ctx.equity == 100_000.0
    assert ctx.positions == 3


def test_setup_logger_writes_json_main_log(log_dir: Path):
    config = {"monitoring": {"log_dir": str(log_dir), "log_backup_days": 2}}
    logger = setup_logger("test-logger", config=config)
    update_log_context(regime="NEUTRAL", equity=50_000.0, daily_pnl=120.0)
    logger.info("hello structured")

    main_log = log_dir / "main.log"
    assert main_log.exists()
    line = main_log.read_text().strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["message"] == "hello structured"
    assert payload["regime"] == "NEUTRAL"
    assert payload["equity"] == 50_000.0
    assert payload["daily_pnl"] == 120.0


def test_alert_rate_limit():
    alerts = AlertManager({"monitoring": {"alert_rate_limit_minutes": 15}})
    alerts.send("warning", "first", "test_key")
    alerts.send("warning", "second", "test_key")
    assert alerts._last_sent["test_key"] > 0


def test_alert_trigger_helpers():
    alerts = AlertManager({"monitoring": {"alert_rate_limit_minutes": 15}})
    alerts.regime_change("BULL", "BEAR")
    alerts.regime_change("BULL", "BULL")
    alerts.circuit_breaker("halt")
    alerts.data_feed_down()
    assert "regime_change" in alerts._last_sent
    assert "circuit_breaker" in alerts._last_sent


def test_dashboard_save_and_load(tmp_path: Path):
    path = tmp_path / "dashboard_state.json"
    state = DashboardState(regime="EUPHORIA", equity=105_230.0, daily_pnl=340.0)
    Dashboard.save_state(path, state)
    loaded = Dashboard.load_state(path)
    assert loaded is not None
    assert loaded.regime == "EUPHORIA"
    assert loaded.equity == 105_230.0


def test_dashboard_render_smoke():
    state = DashboardState(
        regime="BULL",
        regime_probability=0.72,
        stability_bars=14,
        equity=105_230.0,
        daily_pnl=340.0,
        daily_pnl_pct=0.0032,
        allocation_pct=0.95,
        leverage=1.25,
        positions=[
            {
                "symbol": "SPY",
                "qty": 10,
                "price": 520.30,
                "pl_pct": 1.2,
                "stop": 508.0,
                "holding_hours": 3,
            }
        ],
        signals=[
            {
                "time": "14:30",
                "symbol": "SPY",
                "action": "Rebalance",
                "detail": "60%→95%",
            }
        ],
    )
    panel = Dashboard().render(state)
    assert panel is not None
