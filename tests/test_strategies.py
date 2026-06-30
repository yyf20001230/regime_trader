"""Tests for volatility-based allocation strategies."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from core.hmm_engine import RegimeInfo, RegimeState, VolTier
from core.regime_strategies import (
    LABEL_TO_STRATEGY,
    BullTrendStrategy,
    CrashDefensiveStrategy,
    Direction,
    HighVolDefensiveStrategy,
    LowVolBullStrategy,
    MidVolCautiousStrategy,
    RegimeStrategy,
    StrategyOrchestrator,
    TrendVolHybridStrategy,
    VolRegime,
    compute_trend_vol_allocation,
    compute_vol_rank_map,
)


@pytest.fixture
def strategy_config():
    return {
        "hmm": {"min_confidence": 0.55},
        "strategy": {
            "low_vol_allocation": 0.95,
            "mid_vol_allocation_trend": 0.95,
            "mid_vol_allocation_no_trend": 0.60,
            "high_vol_allocation": 0.60,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.10,
        },
    }


@pytest.fixture
def hybrid_config():
    return {
        "hmm": {"min_confidence": 0.45},
        "strategy": {
            "allocation_mode": "trend_vol_hybrid",
            "trend_ema_period": 50,
            "vol_multiplier_calm": 1.0,
            "vol_multiplier_moderate": 0.85,
            "vol_multiplier_turbulent": 0.65,
            "low_vol_allocation": 1.0,
            "mid_vol_allocation_trend": 1.0,
            "mid_vol_allocation_no_trend": 0.60,
            "high_vol_allocation": 0.60,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.35,
        },
    }


@pytest.fixture
def ohlcv_bars():
    n = 80
    close = 100 + np.cumsum(np.random.default_rng(1).normal(0.1, 0.5, n))
    return pd.DataFrame(
        {
            "open": close * 0.99,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": np.full(n, 1_000_000),
        }
    )


@pytest.fixture
def ohlcv_uptrend():
    n = 80
    close = np.linspace(90, 120, n)
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(n, 1_000_000),
        }
    )


def _regime_infos_three_vol_tiers() -> dict[int, RegimeInfo]:
    return {
        0: RegimeInfo(0, "BEAR", -0.01, 0.02, "defensive", 1.0, 0.6, 0.55),
        1: RegimeInfo(1, "NEUTRAL", 0.0, 0.05, "balanced", 1.0, 0.75, 0.55),
        2: RegimeInfo(2, "BULL", 0.01, 0.10, "aggressive", 1.25, 0.95, 0.55),
    }


def _state(
    state_id: int = 2,
    label: str = "BULL",
    prob: float = 0.85,
    vol_tier: VolTier = VolTier.CALM,
) -> RegimeState:
    return RegimeState(
        label=label,
        state_id=state_id,
        probability=prob,
        state_probabilities={state_id: prob},
        timestamp=None,
        is_confirmed=True,
        consecutive_bars=3,
        vol_tier=vol_tier,
    )


def test_vol_rank_mapping_independent_of_labels():
    infos = _regime_infos_three_vol_tiers()
    rank_map = compute_vol_rank_map(infos)
    assert rank_map[0][1] is LowVolBullStrategy
    assert rank_map[2][1] is HighVolDefensiveStrategy
    assert rank_map[1][1] is MidVolCautiousStrategy


def test_bull_label_maps_to_high_vol_strategy_when_vol_is_high(strategy_config):
    """BULL label does not imply low-vol strategy — vol rank decides."""
    infos = {
        0: RegimeInfo(0, "CRASH", -0.02, 0.01, "x", 1.0, 0.6, 0.55),
        1: RegimeInfo(1, "BULL", 0.02, 0.15, "x", 1.25, 0.95, 0.55),
    }
    orch = StrategyOrchestrator(strategy_config, infos)
    strategy = orch.get_strategy_for_state(1)
    assert strategy.strategy_name == "HighVolDefensiveStrategy"


def test_low_vol_strategy_allocation(strategy_config, ohlcv_uptrend):
    strat = LowVolBullStrategy(strategy_config)
    sig = strat.generate_signal("SPY", ohlcv_uptrend, _state())
    assert sig is not None
    assert sig.direction == Direction.LONG
    assert sig.position_size_pct == 0.95
    assert sig.leverage == 1.25
    assert sig.stop_loss > 0


def test_mid_vol_trend_intact_vs_broken(strategy_config):
    uptrend = pd.DataFrame(
        {
            "open": np.linspace(100, 130, 80),
            "high": np.linspace(101, 131, 80),
            "low": np.linspace(99, 129, 80),
            "close": np.linspace(100, 130, 80),
            "volume": np.full(80, 1e6),
        }
    )
    downtrend = pd.DataFrame(
        {
            "open": np.linspace(130, 90, 80),
            "high": np.linspace(131, 91, 80),
            "low": np.linspace(129, 89, 80),
            "close": np.linspace(130, 90, 80),
            "volume": np.full(80, 1e6),
        }
    )
    strat = MidVolCautiousStrategy(strategy_config)
    sig_up = strat.generate_signal("SPY", uptrend, _state())
    sig_down = strat.generate_signal("SPY", downtrend, _state())
    assert sig_up.position_size_pct == 0.95
    assert sig_down.position_size_pct == 0.60


def test_high_vol_never_short(strategy_config, ohlcv_bars):
    strat = HighVolDefensiveStrategy(strategy_config)
    sig = strat.generate_signal("SPY", ohlcv_bars, _state(label="CRASH", state_id=2))
    assert sig.direction == Direction.LONG
    assert sig.position_size_pct == 0.60
    assert sig.leverage == 1.0
    assert "NOT short" in sig.reasoning


def test_uncertainty_halves_size(strategy_config, ohlcv_uptrend):
    strat = LowVolBullStrategy(strategy_config)
    normal = strat.generate_signal("SPY", ohlcv_uptrend, _state(prob=0.9), uncertainty=False)
    uncertain = strat.generate_signal("SPY", ohlcv_uptrend, _state(prob=0.4), uncertainty=True)
    assert uncertain.position_size_pct == pytest.approx(normal.position_size_pct * 0.5)
    assert uncertain.leverage == 1.0
    assert "[UNCERTAINTY" in uncertain.reasoning


def test_rebalance_band_prevents_churn(strategy_config, ohlcv_uptrend):
    strat = LowVolBullStrategy(strategy_config)
    sig = strat.generate_signal("SPY", ohlcv_uptrend, _state(), current_weight=0.92)
    assert "rebalance band" in sig.reasoning
    assert sig.position_size_pct == 0.92


def test_orchestrator_generate_signals(strategy_config, ohlcv_uptrend):
    orch = StrategyOrchestrator(strategy_config, _regime_infos_three_vol_tiers())
    signals = orch.generate_signals(
        ["SPY"],
        {"SPY": ohlcv_uptrend},
        _state(state_id=0, label="BEAR"),
    )
    assert len(signals) == 1
    assert signals[0].strategy_name == "LowVolBullStrategy"


def test_backward_compatible_aliases():
    assert CrashDefensiveStrategy is HighVolDefensiveStrategy
    assert BullTrendStrategy is LowVolBullStrategy
    assert LABEL_TO_STRATEGY["CRASH"] is HighVolDefensiveStrategy
    assert LABEL_TO_STRATEGY["BULL"] is LowVolBullStrategy


def test_regime_strategy_facade(strategy_config, ohlcv_uptrend):
    facade = RegimeStrategy(strategy_config, _regime_infos_three_vol_tiers())
    dec = facade.compute_allocation(
        "SPY",
        _state(state_id=2),
        has_trend=True,
        bars=ohlcv_uptrend,
    )
    assert dec.target_weight == 0.60
    assert dec.regime == VolRegime.HIGH


def test_trend_vol_hybrid_uptrend_calm(hybrid_config, ohlcv_uptrend):
    strat = TrendVolHybridStrategy(hybrid_config)
    sig = strat.generate_signal(
        "MU",
        ohlcv_uptrend,
        _state(vol_tier=VolTier.CALM),
    )
    assert sig is not None
    assert sig.position_size_pct == pytest.approx(1.0)
    assert sig.leverage == pytest.approx(1.25)
    assert sig.metadata["vol_multiplier"] == pytest.approx(1.0)
    assert sig.metadata["base_allocation"] == pytest.approx(1.0)


def test_trend_vol_hybrid_downtrend_turbulent(hybrid_config):
    downtrend = pd.DataFrame(
        {
            "open": np.linspace(130, 90, 80),
            "high": np.linspace(131, 91, 80),
            "low": np.linspace(129, 89, 80),
            "close": np.linspace(130, 90, 80),
            "volume": np.full(80, 1e6),
        }
    )
    alloc, lev, stop, _ = compute_trend_vol_allocation(
        hybrid_config,
        downtrend,
        _state(vol_tier=VolTier.TURBULENT),
    )
    assert alloc == pytest.approx(0.60 * 0.65)
    assert lev == 1.0
    assert stop > 0


def test_orchestrator_uses_hybrid_strategy(hybrid_config, ohlcv_uptrend):
    orch = StrategyOrchestrator(hybrid_config, _regime_infos_three_vol_tiers())
    strategy = orch._resolve_strategy(2)
    assert isinstance(strategy, TrendVolHybridStrategy)
    sig = orch.generate_signal("NVDA", ohlcv_uptrend, _state(state_id=2, vol_tier=VolTier.MODERATE))
    assert sig.strategy_name == "TrendVolHybridStrategy"
    assert sig.position_size_pct == pytest.approx(0.85)
    assert sig.leverage == 1.0


def test_config_for_symbol_overrides():
    from core.regime_strategies import config_for_symbol

    cfg = {
        "strategy": {
            "allocation_mode": "trend_vol_hybrid",
            "rebalance_threshold": 0.35,
            "symbol_overrides": {
                "SPY": {"allocation_mode": "tiered", "rebalance_threshold": 0.40},
                "QQQ": {
                    "rebalance_threshold": 0.45,
                    "hmm": {"min_confidence": 0.35, "stability_bars": 1},
                },
            },
        },
        "backtest": {"rebalance_threshold": 0.35},
        "hmm": {"min_confidence": 0.45, "stability_bars": 2},
    }
    merged = config_for_symbol(cfg, "SPY")
    assert merged["strategy"]["allocation_mode"] == "tiered"
    assert merged["backtest"]["rebalance_threshold"] == 0.40
    assert config_for_symbol(cfg, "QQQ")["strategy"]["rebalance_threshold"] == 0.45
    qqq = config_for_symbol(cfg, "QQQ")
    assert qqq["hmm"]["min_confidence"] == 0.35
    assert qqq["hmm"]["stability_bars"] == 1
    assert config_for_symbol(cfg, "QQQ")["strategy"]["allocation_mode"] == "trend_vol_hybrid"


def test_backtest_symbol_output_dir():
    from core.regime_strategies import backtest_symbol_output_dir

    cfg = {
        "backtest": {"output_dir": "results"},
        "strategy": {
            "allocation_mode": "trend_vol_hybrid",
            "symbol_overrides": {
                "TSM": {"allocation_mode": "trend_follow"},
                "INTC": {"allocation_mode": "tiered"},
            },
        },
    }
    assert backtest_symbol_output_dir(cfg, "TSM") == Path("results/trend_follow/TSM")
    assert backtest_symbol_output_dir(cfg, "INTC") == Path("results/tiered/INTC")
    assert backtest_symbol_output_dir(cfg, "SPY") == Path("results/trend_vol_hybrid/SPY")
