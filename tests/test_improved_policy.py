"""Tests for per-symbol policy helpers and trend-follow / stop backtest hooks."""

import numpy as np
import pandas as pd

from core.hmm_engine import RegimeState, VolTier
from core.regime_strategies import TrendFollowStrategy, config_for_symbol
from core.symbol_policy import (
    VIX_HMM_SYMBOLS,
    build_symbol_override,
)


def test_build_symbol_override_vix_and_trend_follow():
    qqq = build_symbol_override("QQQ")
    assert qqq["features"]["use_vix_regime"] is True
    assert qqq.get("allocation_mode") != "trend_follow"

    mu = build_symbol_override("MU")
    assert mu["features"]["use_vix_regime"] is False
    assert mu["allocation_mode"] == "trend_follow"
    assert mu["backtest"]["use_stop_exits"] is True


def test_config_for_symbol_merges_features():
    cfg = {
        "features": {"use_vix_regime": False},
        "strategy": {
            "symbol_overrides": {
                "QQQ": build_symbol_override("QQQ"),
            }
        },
    }
    merged = config_for_symbol(cfg, "QQQ")
    assert merged["features"]["use_vix_regime"] is True
    assert "QQQ" in VIX_HMM_SYMBOLS


def test_trend_follow_floor_raises_allocation():
    n = 220
    close = np.linspace(80, 120, n)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(n, 1_000_000),
        },
        index=pd.date_range("2020-01-01", periods=n, freq="B"),
    )
    cfg = {
        "strategy": {
            "allocation_mode": "trend_follow",
            "trend_follow_min_allocation": 0.85,
            "trend_follow_ema_period": 200,
            "low_vol_allocation": 0.5,
            "mid_vol_allocation_no_trend": 0.5,
            "vol_multiplier_calm": 0.5,
        },
        "hmm": {"min_confidence": 0.3},
    }
    strat = TrendFollowStrategy(cfg)
    regime = RegimeState(
        label="BULL",
        state_id=0,
        probability=0.9,
        state_probabilities={0: 0.9},
        timestamp=None,
        is_confirmed=True,
        consecutive_bars=3,
        vol_tier=VolTier.CALM,
    )
    sig = strat.generate_signal("MU", bars, regime, current_weight=0.0)
    assert sig is not None
    assert sig.position_size_pct >= 0.85
