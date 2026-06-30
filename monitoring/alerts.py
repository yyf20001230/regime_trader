"""Email and webhook alerts for critical events."""

from __future__ import annotations

import json
import logging
import smtplib
import time
from email.mime.text import MIMEText
from typing import Any
from urllib.request import Request, urlopen

from monitoring.logger import log_alert

logger = logging.getLogger(__name__)


class AlertManager:
    """Rate-limited alerts via console, log file, email, or webhook."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        mon = cfg.get("monitoring", {})
        self.rate_limit_seconds = int(mon.get("alert_rate_limit_minutes", 15)) * 60
        self.large_pnl_pct = float(mon.get("large_pnl_alert_pct", 0.02))
        alerts = cfg.get("alerts", {})
        self.email_cfg = alerts.get("email", {})
        self.webhook_cfg = alerts.get("webhook", {})
        self._last_sent: dict[str, float] = {}

    def _should_send(self, alert_key: str) -> bool:
        now = time.time()
        last = self._last_sent.get(alert_key, 0)
        if now - last < self.rate_limit_seconds:
            return False
        self._last_sent[alert_key] = now
        return True

    def send(self, level: str, message: str, alert_key: str = "default") -> None:
        if not self._should_send(alert_key):
            logger.debug("Alert rate-limited: %s", alert_key)
            return

        full = f"[{level.upper()}] regime-trader: {message}"
        log_alert(
            logger,
            full,
            alert_key=alert_key,
        )
        logger.log(
            logging.CRITICAL if level == "critical" else logging.WARNING,
            full,
        )

        if self.email_cfg.get("enabled"):
            self._send_email(full)
        if self.webhook_cfg.get("enabled"):
            self._send_webhook(level, message)

    def regime_change(self, old_regime: str, new_regime: str) -> None:
        if old_regime and old_regime != new_regime:
            self.send(
                "warning",
                f"Regime change: {old_regime} -> {new_regime}",
                "regime_change",
            )

    def circuit_breaker(self, detail: str) -> None:
        self.send("critical", f"Circuit breaker: {detail}", "circuit_breaker")

    def large_pnl(self, daily_pnl_pct: float) -> None:
        if abs(daily_pnl_pct) >= self.large_pnl_pct:
            self.send(
                "warning",
                f"Large daily P&L: {daily_pnl_pct:+.2%}",
                "large_pnl",
            )

    def data_feed_down(self) -> None:
        self.send("warning", "Market data feed stale or disconnected", "data_feed_down")

    def api_lost(self, detail: str) -> None:
        self.send("critical", f"Alpaca API error: {detail}", "api_lost")

    def hmm_retrained(self, detail: str) -> None:
        self.send("info", f"HMM retrained: {detail}", "hmm_retrained")

    def flicker_exceeded(self, rate: float, threshold: float) -> None:
        self.send(
            "warning",
            f"Regime flicker exceeded: {rate:.2f} >= {threshold:.2f}",
            "flicker_exceeded",
        )

    def _send_email(self, body: str) -> None:
        try:
            msg = MIMEText(body)
            msg["Subject"] = "Regime Trader Alert"
            msg["From"] = self.email_cfg.get("username", "")
            msg["To"] = self.email_cfg.get("to", "")

            with smtplib.SMTP(
                self.email_cfg.get("smtp_host", ""),
                int(self.email_cfg.get("smtp_port", 587)),
            ) as server:
                server.starttls()
                server.login(
                    self.email_cfg.get("username", ""),
                    self.email_cfg.get("password", ""),
                )
                server.send_message(msg)
        except Exception as e:
            logger.error("Email alert failed: %s", e)

    def _send_webhook(self, level: str, message: str) -> None:
        url = self.webhook_cfg.get("url", "")
        if not url:
            return
        try:
            payload = json.dumps({"level": level, "message": message}).encode()
            req = Request(url, data=payload, headers={"Content-Type": "application/json"})
            urlopen(req, timeout=10)
        except Exception as e:
            logger.error("Webhook alert failed: %s", e)
