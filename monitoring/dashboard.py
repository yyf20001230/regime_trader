"""Terminal-based live dashboard using Rich."""

from __future__ import annotations

import time
from typing import Any, Callable

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table


class Dashboard:
    """Live terminal dashboard for portfolio and regime status."""

    def __init__(self, refresh_seconds: float = 5.0) -> None:
        self.refresh_seconds = refresh_seconds
        self.console = Console()

    def _build_table(self, title: str, rows: list[tuple[str, str]]) -> Panel:
        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("Key")
        table.add_column("Value")
        for key, value in rows:
            table.add_row(key, str(value))
        return Panel(table, title=title)

    def render(
        self,
        account: dict[str, Any],
        positions: dict[str, Any],
        signals: list[dict[str, Any]],
        regime: str,
    ) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body"),
        )
        layout["header"].update(
            Panel(
                f"[bold]Regime Trader[/] | Regime: [green]{regime}[/] | "
                f"Equity: ${account.get('equity', 0):,.2f}",
                style="bold white on blue",
            )
        )

        pos_rows = [
            (sym, f"qty={p.get('qty', 0):.2f} weight={p.get('weight', 0):.1%}")
            for sym, p in positions.items()
        ] or [("—", "No open positions")]

        sig_rows = [
            (s.get("symbol", ""), f"{s.get('action')} w={s.get('target_weight', 0):.1%}")
            for s in signals
        ] or [("—", "No signals")]

        body = Layout()
        body.split_row(
            Layout(self._build_table("Positions", pos_rows)),
            Layout(self._build_table("Signals", sig_rows)),
        )
        layout["body"].update(body)
        return layout

    def run_live(
        self,
        data_fn: Callable[[], tuple[dict, dict, list, str]],
        stop_event: Callable[[], bool] | None = None,
    ) -> None:
        """Run dashboard loop until stop_event returns True."""
        with Live(self.console, refresh_per_second=4) as live:
            while True:
                if stop_event and stop_event():
                    break
                account, positions, signals, regime = data_fn()
                live.update(self.render(account, positions, signals, regime))
                time.sleep(self.refresh_seconds)
