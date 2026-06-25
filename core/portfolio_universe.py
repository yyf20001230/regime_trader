"""Portfolio universe helpers: combined symbols and ETF classification."""

from __future__ import annotations

from typing import Any

DEFAULT_ETF_SYMBOLS = frozenset({"SPY", "QQQ", "VOO", "IWM", "DIA", "VTI", "IVV"})


def etf_symbols_from_config(config: dict[str, Any]) -> set[str]:
    pf = config.get("portfolio", {})
    explicit = pf.get("etf_symbols")
    if explicit:
        return {str(s).upper() for s in explicit}
    broker_syms = config.get("broker", {}).get("symbols", [])
    return {str(s).upper() for s in broker_syms if str(s).upper() in DEFAULT_ETF_SYMBOLS}


def combined_universe(config: dict[str, Any]) -> list[str]:
    """Full tradable universe (ETFs + stocks) from broker config."""
    syms = config.get("portfolio", {}).get("symbols")
    if syms:
        return [str(s).upper() for s in syms]
    broker = config.get("broker", {}).get("symbols", [])
    if broker:
        return [str(s).upper() for s in broker]
    return sorted(etf_symbols_from_config(config))


def is_etf(symbol: str, etf_set: set[str]) -> bool:
    return symbol.upper() in etf_set
