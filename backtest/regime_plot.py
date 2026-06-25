"""Matplotlib chart: stock price with HMM regime labels over the backtest window."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from backtest.backtester import BacktestResult

# Stable colors for common regime labels (sorted by vol / return tier).
REGIME_COLORS: dict[str, str] = {
    "CRASH": "#c0392b",
    "STRONG_BEAR": "#e74c3c",
    "BEAR": "#e67e22",
    "WEAK_BEAR": "#f39c12",
    "NEUTRAL": "#95a5a6",
    "WEAK_BULL": "#3498db",
    "BULL": "#2ecc71",
    "STRONG_BULL": "#27ae60",
    "EUPHORIA": "#9b59b6",
    "UNKNOWN": "#bdc3c7",
}

_FALLBACK_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#9467bd",
    "#8c564b",
    "#17becf",
    "#bcbd22",
    "#aec7e8",
    "#ffbb78",
]


def _color_for_regime(regime: str, palette: dict[str, str]) -> str:
    key = str(regime).upper()
    if key in palette:
        return palette[key]
    idx = abs(hash(key)) % len(_FALLBACK_COLORS)
    palette[key] = _FALLBACK_COLORS[idx]
    return palette[key]


def _contiguous_segments(
    dates: list,
    labels: list[str],
) -> Iterable[tuple]:
    """Yield (start_date, end_date, regime) for each contiguous regime run."""
    if not dates:
        return
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            yield dates[start], dates[i - 1], labels[i - 1]
            start = i
    yield dates[start], dates[-1], labels[-1]


def save_regime_price_plot(
    result: BacktestResult,
    output_path: str | Path,
    *,
    figsize: tuple[float, float] = (14.0, 6.0),
    dpi: int = 150,
) -> Path | None:
    """
    Save a PNG with close price and colored regime bands for the backtest period.

    Uses bar-level price/regime from the walk-forward result (same dates as equity curve).
    """
    if not result.bars:
        return None

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    dates = pd_dates = [pd.Timestamp(b.date) for b in result.bars]
    prices = [float(b.price) for b in result.bars]
    regimes = [str(b.regime) for b in result.bars]

    palette = dict(REGIME_COLORS)
    fig, ax = plt.subplots(figsize=figsize)

    for start, end, regime in _contiguous_segments(dates, regimes):
        color = _color_for_regime(regime, palette)
        ax.axvspan(start, end, color=color, alpha=0.22, linewidth=0)

    ax.plot(dates, prices, color="#1a1a1a", linewidth=1.6, label="Close", zorder=3)

    # Mark regime changes on the price line.
    for i in range(1, len(regimes)):
        if regimes[i] != regimes[i - 1]:
            ax.axvline(dates[i], color="#555555", linestyle=":", linewidth=0.8, alpha=0.5, zorder=2)

    unique_regimes = sorted(set(regimes), key=lambda r: (r not in REGIME_COLORS, r))
    legend_handles = [
        Patch(facecolor=_color_for_regime(r, palette), alpha=0.45, label=r)
        for r in unique_regimes
    ]
    legend_handles.append(
        plt.Line2D([0], [0], color="#1a1a1a", linewidth=1.6, label="Close")
    )
    ax.legend(handles=legend_handles, loc="upper left", fontsize=9, framealpha=0.9)

    ax.set_title(
        f"{result.symbol} — Price & HMM Regime  "
        f"({pd_dates[0].date()} → {pd_dates[-1].date()})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Close")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out
