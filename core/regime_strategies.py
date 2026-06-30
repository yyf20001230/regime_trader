"""
Volatility-based allocation strategies.

The HMM classifies volatility environments (not direction). Allocation scales with
vol rank: fully invested in calm markets, reduced in turbulence. Always long, never short.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Optional

import numpy as np
import pandas as pd
import ta

from core.hmm_engine import REGIME_LABELS, RegimeInfo, RegimeState, VolTier

# ---------------------------------------------------------------------------
# Enums & dataclasses
# ---------------------------------------------------------------------------


class Direction(str, Enum):
    LONG = "LONG"
    FLAT = "FLAT"


class VolRegime(str, Enum):
    """Volatility bucket derived from strategy class."""

    LOW = "low"
    MID = "mid"
    HIGH = "high"


@dataclass
class Signal:
    """Allocation signal for a single symbol (always long-oriented)."""

    symbol: str
    direction: Direction
    confidence: float
    entry_price: float
    stop_loss: float
    take_profit: Optional[float]
    position_size_pct: float
    leverage: float
    regime_id: int
    regime_name: str
    regime_probability: float
    timestamp: Optional[datetime]
    reasoning: str
    strategy_name: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def target_weight(self) -> float:
        """Alias for risk / execution layer."""
        return self.position_size_pct if self.direction == Direction.LONG else 0.0


@dataclass
class AllocationDecision:
    """Backward-compatible allocation summary."""

    symbol: str
    target_weight: float
    leverage: float
    regime: VolRegime
    has_trend: bool
    reason: str
    signal: Optional[Signal] = None


# ---------------------------------------------------------------------------
# Technical helpers (causal — uses bars up to latest row)
# ---------------------------------------------------------------------------


def _latest_close(bars: pd.DataFrame) -> float:
    return float(bars["close"].iloc[-1])


def _atr(bars: pd.DataFrame, period: int = 14) -> float:
    high, low, close = bars["high"], bars["low"], bars["close"]
    atr = ta.volatility.AverageTrueRange(high, low, close, window=period).average_true_range()
    val = atr.iloc[-1]
    return float(val) if not pd.isna(val) else 0.0


def _ema(bars: pd.DataFrame, period: int = 50) -> float:
    ema = bars["close"].ewm(span=period, adjust=False).mean()
    val = ema.iloc[-1]
    return float(val) if not pd.isna(val) else _latest_close(bars)


def price_above_ema(bars: pd.DataFrame, period: int = 50) -> bool:
    return _latest_close(bars) > _ema(bars, period)


# ---------------------------------------------------------------------------
# Base strategy
# ---------------------------------------------------------------------------


class BaseStrategy(ABC):
    """Volatility-tier allocation strategy (long only)."""

    strategy_name: ClassVar[str] = "BaseStrategy"
    vol_regime: ClassVar[VolRegime] = VolRegime.MID

    def __init__(self, config: dict[str, Any]) -> None:
        strat = config.get("strategy", config)
        self.low_vol_allocation = float(strat.get("low_vol_allocation", 0.95))
        self.mid_vol_allocation_trend = float(strat.get("mid_vol_allocation_trend", 0.95))
        self.mid_vol_allocation_no_trend = float(
            strat.get("mid_vol_allocation_no_trend", 0.60)
        )
        self.high_vol_allocation = float(strat.get("high_vol_allocation", 0.60))
        self.low_vol_leverage = float(strat.get("low_vol_leverage", 1.25))
        self.rebalance_threshold = float(strat.get("rebalance_threshold", 0.10))
        self.trend_ema_period = int(strat.get("trend_ema_period", 50))
        self.allocation_mode = str(strat.get("allocation_mode", "tiered"))
        self.min_confidence = float(
            config.get("hmm", config).get("min_confidence", 0.55)
        )
        self.uncertainty_note = "[UNCERTAINTY — size halved]"
        self.use_trend_vol_blend = False
        self.vol_tier_multipliers = {
            VolTier.CALM: float(strat.get("vol_multiplier_calm", 1.0)),
            VolTier.MODERATE: float(strat.get("vol_multiplier_moderate", 0.85)),
            VolTier.TURBULENT: float(strat.get("vol_multiplier_turbulent", 0.65)),
        }

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        current_weight: float = 0.0,
        uncertainty: bool = False,
    ) -> Optional[Signal]:
        if bars.empty or len(bars) < 50:
            return None

        price = _latest_close(bars)
        atr = _atr(bars)
        ema50 = _ema(bars, self.trend_ema_period)
        ts = regime_state.timestamp

        allocation, leverage, stop, reasoning = (
            self._compute_trend_vol_allocation(
                price, atr, ema50, regime_state
            )
            if self.use_trend_vol_blend
            else self._compute_allocation(bars, price, atr, ema50, regime_state)
        )

        trend_intact = price > ema50
        base_alloc = (
            self.low_vol_allocation if trend_intact else self.mid_vol_allocation_no_trend
        )
        vol_mult = self.vol_tier_multipliers.get(regime_state.vol_tier, 0.85)

        if uncertainty:
            allocation *= 0.5
            leverage = 1.0
            reasoning = f"{reasoning} {self.uncertainty_note}"

        if regime_state.in_transition:
            allocation *= regime_state.size_multiplier
            reasoning += f" [transition ×{regime_state.size_multiplier:.2f}]"

        if abs(allocation - current_weight) <= self.rebalance_threshold:
            allocation = current_weight
            reasoning += " [within rebalance band — no trade]"

        direction = Direction.LONG if allocation > 0.01 else Direction.FLAT

        return Signal(
            symbol=symbol,
            direction=direction,
            confidence=regime_state.probability,
            entry_price=price,
            stop_loss=stop,
            take_profit=None,
            position_size_pct=allocation,
            leverage=leverage,
            regime_id=regime_state.state_id,
            regime_name=regime_state.label,
            regime_probability=regime_state.probability,
            timestamp=ts,
            reasoning=reasoning.strip(),
            strategy_name=self.strategy_name,
            metadata={
                "vol_regime": self.vol_regime.value,
                "atr": atr,
                "ema50": ema50,
                "uncertainty": uncertainty,
                "allocation_mode": self.allocation_mode,
                "base_allocation": base_alloc if self.use_trend_vol_blend else None,
                "vol_multiplier": vol_mult if self.use_trend_vol_blend else None,
            },
        )

    @abstractmethod
    def _compute_allocation(
        self,
        bars: pd.DataFrame,
        price: float,
        atr: float,
        ema50: float,
        regime_state: RegimeState,
    ) -> tuple[float, float, float, str]:
        """Return (position_size_pct, leverage, stop_loss, reasoning)."""

    def _compute_trend_vol_allocation(
        self,
        price: float,
        atr: float,
        ema50: float,
        regime_state: RegimeState,
    ) -> tuple[float, float, float, str]:
        """
        Phase 2B: EMA50 trend sets base exposure; HMM vol tier scales it down.
        allocation = base_trend × vol_multiplier (capped at 1.0).
        """
        trend_intact = price > ema50
        base = self.low_vol_allocation if trend_intact else self.mid_vol_allocation_no_trend
        vol_mult = self.vol_tier_multipliers.get(regime_state.vol_tier, 0.85)
        allocation = base * vol_mult
        leverage = (
            self.low_vol_leverage
            if regime_state.vol_tier == VolTier.CALM and trend_intact
            else 1.0
        )
        stop = ema50 - 0.5 * atr
        reasoning = (
            f"Trend×vol: base={base:.0%} ({'above' if trend_intact else 'below'} EMA{self.trend_ema_period} "
            f"{ema50:.2f}) × {regime_state.vol_tier.value} {vol_mult:.2f} "
            f"→ {allocation:.0%}, {leverage:.2f}x lev. Stop={stop:.2f}."
        )
        return allocation, leverage, stop, reasoning


def compute_trend_vol_allocation(
    config: dict[str, Any],
    bars: pd.DataFrame,
    regime_state: RegimeState,
) -> tuple[float, float, float, str]:
    """Standalone helper: trend base × vol tier multiplier."""
    helper = TrendVolHybridStrategy(config)
    price = _latest_close(bars)
    atr = _atr(bars)
    ema = _ema(bars, helper.trend_ema_period)
    return helper._compute_trend_vol_allocation(price, atr, ema, regime_state)


class TrendVolHybridStrategy(BaseStrategy):
    """Phase 2B: EMA trend base × HMM vol-tier multiplier."""

    strategy_name = "TrendVolHybridStrategy"
    vol_regime = VolRegime.MID

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.use_trend_vol_blend = True
        self.allocation_mode = "trend_vol_hybrid"

    def _compute_allocation(
        self,
        bars: pd.DataFrame,
        price: float,
        atr: float,
        ema50: float,
        regime_state: RegimeState,
    ) -> tuple[float, float, float, str]:
        return self._compute_trend_vol_allocation(price, atr, ema50, regime_state)


class TrendFollowStrategy(TrendVolHybridStrategy):
    """
    Hybrid sizing with a bull-run floor: when price > EMA200 and regime is not CRASH,
    allocation is at least trend_follow_min_allocation (default 85%).
    """

    strategy_name = "TrendFollowStrategy"
    _CRASH_LABELS = frozenset({"CRASH"})

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        strat = config.get("strategy", config)
        self.trend_follow_min_allocation = float(
            strat.get("trend_follow_min_allocation", 0.85)
        )
        self.trend_follow_ema_period = int(strat.get("trend_follow_ema_period", 200))
        self.allocation_mode = "trend_follow"

    def _trend_follow_floor_active(
        self, bars: pd.DataFrame, price: float, regime_state: RegimeState
    ) -> bool:
        if regime_state.label in self._CRASH_LABELS:
            return False
        ema_long = _ema(bars, self.trend_follow_ema_period)
        return price > ema_long

    def _compute_allocation(
        self,
        bars: pd.DataFrame,
        price: float,
        atr: float,
        ema50: float,
        regime_state: RegimeState,
    ) -> tuple[float, float, float, str]:
        return self._compute_trend_vol_allocation(price, atr, ema50, regime_state)

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        current_weight: float = 0.0,
        uncertainty: bool = False,
    ) -> Optional[Signal]:
        sig = super().generate_signal(
            symbol, bars, regime_state, current_weight=current_weight, uncertainty=uncertainty
        )
        if sig is None or sig.direction != Direction.LONG:
            return sig
        price = _latest_close(bars)
        if self._trend_follow_floor_active(bars, price, regime_state):
            floor = min(1.0, self.trend_follow_min_allocation)
            if sig.position_size_pct < floor:
                sig.position_size_pct = floor
                sig.reasoning += (
                    f" [trend_follow floor {floor:.0%}: "
                    f"price>{self.trend_follow_ema_period}d EMA, not CRASH]"
                )
        return sig


class LowVolBullStrategy(BaseStrategy):
    """
    Lowest volatility third: fully invested with modest leverage.
    Stop: max(price - 3*ATR, EMA50 - 0.5*ATR).
    """

    strategy_name = "LowVolBullStrategy"
    vol_regime = VolRegime.LOW

    def _compute_allocation(
        self,
        bars: pd.DataFrame,
        price: float,
        atr: float,
        ema50: float,
        regime_state: RegimeState,
    ) -> tuple[float, float, float, str]:
        stop = max(price - 3.0 * atr, ema50 - 0.5 * atr)
        reasoning = (
            f"Low-vol bull: {self.low_vol_allocation:.0%} allocation, "
            f"{self.low_vol_leverage}x leverage. Calm environment — stay fully invested. "
            f"Stop={stop:.2f} (3×ATR or EMA50-0.5×ATR)."
        )
        return self.low_vol_allocation, self.low_vol_leverage, stop, reasoning


class MidVolCautiousStrategy(BaseStrategy):
    """
    Middle volatility third: stay long; full size if trend intact (price > EMA50).
    """

    strategy_name = "MidVolCautiousStrategy"
    vol_regime = VolRegime.MID

    def _compute_allocation(
        self,
        bars: pd.DataFrame,
        price: float,
        atr: float,
        ema50: float,
        regime_state: RegimeState,
    ) -> tuple[float, float, float, str]:
        trend_intact = price > ema50
        if trend_intact:
            allocation = self.mid_vol_allocation_trend
            reasoning = (
                f"Mid-vol cautious: trend intact (price {price:.2f} > EMA50 {ema50:.2f}) — "
                f"{allocation:.0%} allocation, 1.0x leverage."
            )
        else:
            allocation = self.mid_vol_allocation_no_trend
            reasoning = (
                f"Mid-vol cautious: trend broken (price {price:.2f} <= EMA50 {ema50:.2f}) — "
                f"reduced to {allocation:.0%}, 1.0x leverage."
            )
        stop = ema50 - 0.5 * atr
        return allocation, 1.0, stop, reasoning


class HighVolDefensiveStrategy(BaseStrategy):
    """
    Highest volatility third: reduce but stay partially long (never short).
    Catches V-shaped rebounds; stop EMA50 - 1.0*ATR.
    """

    strategy_name = "HighVolDefensiveStrategy"
    vol_regime = VolRegime.HIGH

    def _compute_allocation(
        self,
        bars: pd.DataFrame,
        price: float,
        atr: float,
        ema50: float,
        regime_state: RegimeState,
    ) -> tuple[float, float, float, str]:
        stop = ema50 - 1.0 * atr
        reasoning = (
            f"High-vol defensive: {self.high_vol_allocation:.0%} long (NOT short). "
            f"Reduced size avoids drawdowns while staying invested for rebounds. "
            f"Stop={stop:.2f} (EMA50 - 1×ATR)."
        )
        return self.high_vol_allocation, 1.0, stop, reasoning


# Backward-compatible aliases
CrashDefensiveStrategy = HighVolDefensiveStrategy
BearTrendStrategy = HighVolDefensiveStrategy
StrongBearStrategy = HighVolDefensiveStrategy
HighVolStrategy = HighVolDefensiveStrategy

MeanReversionStrategy = MidVolCautiousStrategy
NeutralStrategy = MidVolCautiousStrategy
WeakBearStrategy = MidVolCautiousStrategy
WeakBullStrategy = MidVolCautiousStrategy
MidVolStrategy = MidVolCautiousStrategy

BullTrendStrategy = LowVolBullStrategy
EuphoriaCautiousStrategy = LowVolBullStrategy
StrongBullStrategy = LowVolBullStrategy
LowVolStrategy = LowVolBullStrategy


def _build_label_to_strategy() -> dict[str, type[BaseStrategy]]:
    """Map regime labels to strategy classes (label-based lookup; orchestrator uses vol rank)."""
    mapping: dict[str, type[BaseStrategy]] = {}
    for labels in REGIME_LABELS.values():
        n = len(labels)
        for i, name in enumerate(labels):
            position = i / max(n - 1, 1)
            if position <= 0.33:
                mapping[name] = LowVolBullStrategy
            elif position >= 0.67:
                mapping[name] = HighVolDefensiveStrategy
            else:
                mapping[name] = MidVolCautiousStrategy
    # Explicit overrides for semantic clarity
    overrides = {
        "CRASH": HighVolDefensiveStrategy,
        "STRONG_BEAR": HighVolDefensiveStrategy,
        "BEAR": HighVolDefensiveStrategy,
        "WEAK_BEAR": MidVolCautiousStrategy,
        "NEUTRAL": MidVolCautiousStrategy,
        "WEAK_BULL": MidVolCautiousStrategy,
        "BULL": LowVolBullStrategy,
        "STRONG_BULL": LowVolBullStrategy,
        "EUPHORIA": LowVolBullStrategy,
    }
    mapping.update(overrides)
    return mapping


LABEL_TO_STRATEGY: dict[str, type[BaseStrategy]] = _build_label_to_strategy()


# ---------------------------------------------------------------------------
# Vol-rank orchestrator
# ---------------------------------------------------------------------------


def compute_vol_rank_map(
    regime_infos: dict[int, RegimeInfo],
    low_threshold: float = 0.33,
    high_threshold: float = 0.67,
) -> dict[int, tuple[float, type[BaseStrategy]]]:
    """
    Sort regimes by expected_volatility (ascending) and map to strategy classes.
    Independent of return-based labels.
    """
    if not regime_infos:
        return {}

    sorted_ids = sorted(
        regime_infos.keys(),
        key=lambda sid: regime_infos[sid].expected_volatility,
    )
    n = len(sorted_ids)
    result: dict[int, tuple[float, type[BaseStrategy]]] = {}

    for rank, state_id in enumerate(sorted_ids):
        position = rank / max(n - 1, 1)
        if position <= low_threshold:
            strategy_cls = LowVolBullStrategy
        elif position >= high_threshold:
            strategy_cls = HighVolDefensiveStrategy
        else:
            strategy_cls = MidVolCautiousStrategy
        result[state_id] = (position, strategy_cls)

    return result


class StrategyOrchestrator:
    """
    Routes regime_id → vol-ranked strategy class.
    Ignores return-based labels ("BULL" does not imply low vol).
    """

    def __init__(
        self,
        config: dict[str, Any],
        regime_infos: dict[int, RegimeInfo] | None = None,
    ) -> None:
        self.config = config
        self._regime_infos: dict[int, RegimeInfo] = regime_infos or {}
        self._vol_rank_map: dict[int, tuple[float, type[BaseStrategy]]] = {}
        self._strategy_instances: dict[str, BaseStrategy] = {}
        if regime_infos:
            self.update_regime_infos(regime_infos)

    def update_regime_infos(self, regime_infos: dict[int, RegimeInfo]) -> None:
        """Rebuild vol-rank mapping after HMM retrain."""
        self._regime_infos = dict(regime_infos)
        self._vol_rank_map = compute_vol_rank_map(self._regime_infos)
        self._strategy_instances.clear()

    def _allocation_mode(self) -> str:
        return str(self.config.get("strategy", {}).get("allocation_mode", "tiered"))

    def _resolve_strategy(self, state_id: int) -> BaseStrategy:
        mode = self._allocation_mode()
        if mode == "trend_follow":
            return self._get_instance(TrendFollowStrategy)
        if mode == "trend_vol_hybrid":
            return self._get_instance(TrendVolHybridStrategy)
        return self.get_strategy_for_state(state_id)

    def get_strategy_for_state(self, state_id: int) -> BaseStrategy:
        if state_id not in self._vol_rank_map:
            return self._get_instance(MidVolCautiousStrategy)
        _, strategy_cls = self._vol_rank_map[state_id]
        return self._get_instance(strategy_cls)

    def _get_instance(self, strategy_cls: type[BaseStrategy]) -> BaseStrategy:
        key = strategy_cls.strategy_name
        if key not in self._strategy_instances:
            self._strategy_instances[key] = strategy_cls(self.config)
        return self._strategy_instances[key]

    def _in_uncertainty_mode(
        self,
        regime_state: RegimeState,
        is_flickering: bool,
    ) -> bool:
        return (
            is_flickering
            or regime_state.is_flickering
            or regime_state.probability < self.config.get("hmm", self.config).get(
                "min_confidence", 0.55
            )
            or not regime_state.is_confirmed
        )

    def generate_signals(
        self,
        symbols: list[str],
        bars: dict[str, pd.DataFrame],
        regime_state: RegimeState,
        is_flickering: bool = False,
        current_weights: dict[str, float] | None = None,
    ) -> list[Signal]:
        """Generate allocation signals for each symbol."""
        current_weights = current_weights or {}
        uncertainty = self._in_uncertainty_mode(regime_state, is_flickering)
        strategy = self._resolve_strategy(regime_state.state_id)
        signals: list[Signal] = []

        for symbol in symbols:
            symbol_bars = bars.get(symbol)
            if symbol_bars is None or symbol_bars.empty:
                continue
            sig = strategy.generate_signal(
                symbol,
                symbol_bars,
                regime_state,
                current_weight=current_weights.get(symbol, 0.0),
                uncertainty=uncertainty,
            )
            if sig is not None:
                vol_pos = self._vol_rank_map.get(regime_state.state_id, (0.5, MidVolCautiousStrategy))[0]
                sig.metadata["vol_rank_position"] = vol_pos
                sig.metadata["uncertainty_mode"] = uncertainty
                signals.append(sig)

        return signals

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        is_flickering: bool = False,
        current_weight: float = 0.0,
    ) -> Optional[Signal]:
        """Single-symbol convenience wrapper."""
        results = self.generate_signals(
            [symbol],
            {symbol: bars},
            regime_state,
            is_flickering=is_flickering,
            current_weights={symbol: current_weight},
        )
        return results[0] if results else None


class RegimeStrategy:
    """
    Backward-compatible facade over StrategyOrchestrator.
    """

    def __init__(
        self,
        config: dict[str, Any],
        regime_infos: dict[int, RegimeInfo] | None = None,
    ) -> None:
        self.config = config
        self.orchestrator = StrategyOrchestrator(config, regime_infos)

    def update_regime_infos(self, regime_infos: dict[int, RegimeInfo]) -> None:
        self.orchestrator.update_regime_infos(regime_infos)

    def compute_allocation(
        self,
        symbol: str,
        regime_state: RegimeState,
        has_trend: bool,
        current_weight: float = 0.0,
        bars: pd.DataFrame | None = None,
    ) -> AllocationDecision:
        """Legacy API — prefers `bars` when provided."""
        if bars is not None and not bars.empty:
            sig = self.orchestrator.generate_signal(
                symbol,
                bars,
                regime_state,
                is_flickering=regime_state.is_flickering,
                current_weight=current_weight,
            )
        else:
            # Minimal synthetic bars from trend flag when OHLCV unavailable
            bars = _synthetic_bars_from_trend(has_trend)
            sig = self.orchestrator.generate_signal(
                symbol,
                bars,
                regime_state,
                is_flickering=regime_state.is_flickering,
                current_weight=current_weight,
            )

        if sig is None:
            return AllocationDecision(
                symbol=symbol,
                target_weight=current_weight,
                leverage=1.0,
                regime=VolRegime.MID,
                has_trend=has_trend,
                reason="insufficient bars",
            )

        vol = VolRegime(sig.metadata.get("vol_regime", VolRegime.MID.value))
        return AllocationDecision(
            symbol=symbol,
            target_weight=sig.target_weight,
            leverage=sig.leverage,
            regime=vol,
            has_trend=has_trend,
            reason=sig.reasoning,
            signal=sig,
        )


def _synthetic_bars_from_trend(has_trend: bool, n: int = 60) -> pd.DataFrame:
    """Fallback OHLCV when only trend flag is available (tests / legacy callers)."""
    price = 100.0
    ema = 99.0 if has_trend else 101.0
    close = np.linspace(ema, price, n)
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(n, 1_000_000),
        }
    )


def config_for_symbol(config: dict[str, Any], symbol: str) -> dict[str, Any]:
    """Return a copy of config with strategy.symbol_overrides merged for `symbol`."""
    import copy

    sym = symbol.upper()
    overrides = (config.get("strategy") or {}).get("symbol_overrides", {}).get(sym, {})
    if not overrides:
        return config

    merged = copy.deepcopy(config)
    strategy_overrides = dict(overrides)
    hmm_override = strategy_overrides.pop("hmm", None)
    features_override = strategy_overrides.pop("features", None)
    backtest_override = strategy_overrides.pop("backtest", None)
    merged.setdefault("strategy", {}).update(strategy_overrides)
    if hmm_override:
        merged.setdefault("hmm", {}).update(hmm_override)
    if features_override:
        merged.setdefault("features", {}).update(features_override)
    if backtest_override:
        merged.setdefault("backtest", {}).update(backtest_override)
    if "rebalance_threshold" in strategy_overrides:
        merged.setdefault("backtest", {})["rebalance_threshold"] = strategy_overrides[
            "rebalance_threshold"
        ]
    return merged


def allocation_mode_for_symbol(config: dict[str, Any], symbol: str) -> str:
    """Effective strategy.allocation_mode for a symbol (after symbol_overrides)."""
    sym_cfg = config_for_symbol(config, symbol)
    return str(sym_cfg.get("strategy", {}).get("allocation_mode", "tiered"))


def backtest_symbol_output_dir(
    config: dict[str, Any],
    symbol: str,
    output_base: Path | str | None = None,
) -> Path:
    """Path for single-symbol backtest artifacts: results/<mode>/<SYMBOL>/.

    When hmm.experiment or backtest.experiment is set, inserts experiment first:
    results/<experiment>/<mode>/<SYMBOL>/.
    """
    base = Path(output_base or config.get("backtest", {}).get("output_dir", "results"))
    experiment = config.get("backtest", {}).get("experiment") or config.get("hmm", {}).get(
        "experiment"
    )
    if experiment:
        base = base / str(experiment)
    mode = allocation_mode_for_symbol(config, symbol)
    return base / mode / symbol.upper()
