"""Terminal-based live dashboard using Rich."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.text import Text


@dataclass
class DashboardState:
    regime: str = "unknown"
    regime_probability: float = 0.0
    stability_bars: int = 0
    flicker_count: int = 0
    flicker_window: int = 20
    equity: float = 0.0
    daily_pnl: float = 0.0
    daily_pnl_pct: float = 0.0
    allocation_pct: float = 0.0
    leverage: float = 1.0
    positions: list[dict[str, Any]] = field(default_factory=list)
    signals: list[dict[str, Any]] = field(default_factory=list)
    daily_dd_pct: float = 0.0
    daily_dd_limit: float = 0.03
    peak_dd_pct: float = 0.0
    peak_dd_limit: float = 0.10
    data_ok: bool = True
    api_ok: bool = True
    api_latency_ms: float = 0.0
    hmm_age_days: float = 0.0
    paper: bool = True
    signals_paused: bool = False


class Dashboard:
    """Live terminal dashboard for portfolio and regime status."""

    def __init__(self, refresh_seconds: float = 5.0) -> None:
        self.refresh_seconds = refresh_seconds
        self.console = Console()

    @staticmethod
    def _risk_bar(current: float, limit: float, width: int = 16) -> Text:
        ratio = min(abs(current) / limit, 1.0) if limit > 0 else 0.0
        filled = int(ratio * width)
        if ratio < 0.7:
            color = "green"
        elif ratio < 0.9:
            color = "yellow"
        else:
            color = "red"
        bar = "█" * filled + "░" * (width - filled)
        text = Text()
        text.append(bar, style=color)
        return text

    @staticmethod
    def _status(ok: bool) -> str:
        return "✅" if ok else "❌"

    def render(self, state: DashboardState) -> Panel:
        regime_line = (
            f"{state.regime} ({state.regime_probability:.0%}) | "
            f"Stability: {state.stability_bars} bars | "
            f"Flicker: {state.flicker_count}/{state.flicker_window}"
        )
        if state.signals_paused:
            regime_line += " | [yellow]SIGNALS PAUSED[/]"

        daily_sign = "+" if state.daily_pnl >= 0 else ""
        portfolio_line = (
            f"Equity: ${state.equity:,.0f} | Daily: {daily_sign}${state.daily_pnl:,.0f} "
            f"({daily_sign}{state.daily_pnl_pct:.2%})\n"
            f"Allocation: {state.allocation_pct:.0%} | Leverage: {state.leverage:.2f}x"
        )

        if state.positions:
            pos_lines = []
            for p in state.positions[:8]:
                side = "LONG" if p.get("qty", 0) >= 0 else "SHORT"
                pl_pct = p.get("pl_pct", 0.0)
                stop = p.get("stop", 0.0)
                hours = p.get("holding_hours", 0.0)
                pos_lines.append(
                    f"{p.get('symbol', '')} | {side} | ${p.get('price', 0):,.2f} | "
                    f"{pl_pct:+.1f}% | Stop: ${stop:,.0f} | {hours:.0f}h"
                )
            positions_block = "\n".join(pos_lines)
        else:
            positions_block = "No open positions"

        if state.signals:
            sig_lines = [
                f"{s.get('time', '--:--')} | {s.get('symbol', '')} | "
                f"{s.get('action', '')} | {s.get('detail', '')}"
                for s in state.signals[:5]
            ]
            signals_block = "\n".join(sig_lines)
        else:
            signals_block = "No recent signals"

        daily_bar = self._risk_bar(state.daily_dd_pct, state.daily_dd_limit)
        peak_bar = self._risk_bar(state.peak_dd_pct, state.peak_dd_limit)
        risk_block = Text.assemble(
            ("Daily DD: ", ""),
            (f"{state.daily_dd_pct:.1%}/{state.daily_dd_limit:.0%} ", ""),
            daily_bar,
            ("  ", ""),
            (self._status(state.daily_dd_pct < state.daily_dd_limit), ""),
            ("\nFrom Peak: ", ""),
            (f"{state.peak_dd_pct:.1%}/{state.peak_dd_limit:.0%} ", ""),
            peak_bar,
            ("  ", ""),
            (self._status(state.peak_dd_pct < state.peak_dd_limit), ""),
        )

        mode = "PAPER" if state.paper else "LIVE"
        system_block = (
            f"Data: {self._status(state.data_ok)} | "
            f"API: {self._status(state.api_ok)} {state.api_latency_ms:.0f}ms | "
            f"HMM: {state.hmm_age_days:.0f}d ago | {mode}"
        )

        body = Group(
            Panel(regime_line, title="REGIME", border_style="cyan"),
            Panel(portfolio_line, title="PORTFOLIO", border_style="green"),
            Panel(positions_block, title="POSITIONS", border_style="blue"),
            Panel(signals_block, title="RECENT SIGNALS", border_style="magenta"),
            Panel(risk_block, title="RISK STATUS", border_style="yellow"),
            Panel(system_block, title="SYSTEM", border_style="white"),
        )
        return Panel(body, title="Regime Trader", border_style="bold white")

    def run_live(
        self,
        data_fn: Callable[[], DashboardState],
        stop_event: Callable[[], bool] | None = None,
    ) -> None:
        """Run dashboard loop until stop_event returns True."""
        with Live(console=self.console, refresh_per_second=4) as live:
            while True:
                if stop_event and stop_event():
                    break
                state = data_fn()
                live.update(self.render(state))
                time.sleep(self.refresh_seconds)

    @staticmethod
    def save_state(path: Path, state: DashboardState) -> None:
        payload = {
            "regime": state.regime,
            "regime_probability": state.regime_probability,
            "stability_bars": state.stability_bars,
            "flicker_count": state.flicker_count,
            "flicker_window": state.flicker_window,
            "equity": state.equity,
            "daily_pnl": state.daily_pnl,
            "daily_pnl_pct": state.daily_pnl_pct,
            "allocation_pct": state.allocation_pct,
            "leverage": state.leverage,
            "positions": state.positions,
            "signals": state.signals,
            "daily_dd_pct": state.daily_dd_pct,
            "peak_dd_pct": state.peak_dd_pct,
            "data_ok": state.data_ok,
            "api_ok": state.api_ok,
            "api_latency_ms": state.api_latency_ms,
            "hmm_age_days": state.hmm_age_days,
            "paper": state.paper,
            "signals_paused": state.signals_paused,
        }
        path.write_text(json.dumps(payload, indent=2))

    @staticmethod
    def load_state(path: Path) -> DashboardState | None:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text())
            return DashboardState(**payload)
        except Exception:
            return None
