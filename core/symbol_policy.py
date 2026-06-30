"""Per-symbol HMM feature and allocation policy (from backtest ablation results)."""

from __future__ import annotations

# Baseline 14-feature HMM — beats or matches B&H on ETFs / selected mega-caps
BASELINE_HMM_SYMBOLS = frozenset({"SPY", "VOO", "MSFT", "NVDA", "GOOGL", "AMD"})

# VIX z-score as 15th HMM observable — helped vs baseline on these names
VIX_HMM_SYMBOLS = frozenset({"QQQ", "AAPL", "META", "TSLA"})

# Trend-follow floor (price > EMA200, not CRASH) — laggards vs B&H
TREND_FOLLOW_SYMBOLS = frozenset({"MU", "TSLA", "META", "AMZN", "TSM"})

# Wider rebalance band + confirmed-regime + stop simulation
HIGH_BETA_SYMBOLS = frozenset(
    {"MU", "TSLA", "META", "AMZN", "NVDA", "AMD", "AAPL"}
)


def build_symbol_override(symbol: str) -> dict:
    """Build strategy.symbol_overrides entry for improved per-symbol policy."""
    sym = symbol.upper()
    override: dict = {}

    override.setdefault("features", {})
    override["features"]["use_vix_regime"] = sym in VIX_HMM_SYMBOLS

    if sym in TREND_FOLLOW_SYMBOLS:
        override["allocation_mode"] = "trend_follow"
        override["trend_follow_min_allocation"] = 0.85
        override["trend_follow_ema_period"] = 200

    if sym in HIGH_BETA_SYMBOLS:
        override["rebalance_threshold"] = 0.45

    bt: dict = {
        "use_stop_exits": True,
        "rebalance_on_confirmed_regime": True,
    }
    if sym in HIGH_BETA_SYMBOLS:
        bt["rebalance_threshold"] = 0.45
    override["backtest"] = bt

    return override
