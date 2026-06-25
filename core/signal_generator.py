"""Combines HMM regime detection with allocation strategy into trade signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from core.hmm_engine import HMMEngine, RegimeInfo, RegimeState
from core.regime_strategies import (
    AllocationDecision,
    RegimeStrategy,
    Signal,
    StrategyOrchestrator,
)
from core.risk_manager import RiskManager, RiskCheckResult


@dataclass
class TradeSignal:
    symbol: str
    action: str  # "buy", "sell", "hold"
    target_weight: float
    leverage: float
    regime: str
    confidence: float
    reason: str
    approved: bool
    strategy_signal: Signal | None = None


class SignalGenerator:
    """End-to-end signal pipeline: features -> HMM -> strategy -> risk."""

    def __init__(
        self,
        config: dict[str, Any],
        hmm_engine: HMMEngine | None = None,
        strategy: RegimeStrategy | StrategyOrchestrator | None = None,
        risk_manager: RiskManager | None = None,
    ) -> None:
        self.config = config
        self.hmm = hmm_engine or HMMEngine(config)
        if isinstance(strategy, StrategyOrchestrator):
            self.orchestrator = strategy
            self.strategy = RegimeStrategy(config)
            self.strategy.orchestrator = strategy
        else:
            self.strategy = strategy or RegimeStrategy(config)
            self.orchestrator = self.strategy.orchestrator
        self.risk = risk_manager or RiskManager(config)

    def fit_hmm(self, feature_history: pd.DataFrame) -> None:
        """Train HMM on in-sample features only; refresh vol-rank strategy map."""
        self.hmm.fit(feature_history)
        infos = self.hmm.get_regime_info()
        if isinstance(infos, dict):
            self.orchestrator.update_regime_infos(infos)

    def generate(
        self,
        symbol: str,
        features: pd.DataFrame,
        bars: pd.DataFrame,
        current_weight: float = 0.0,
        portfolio_value: float = 100_000.0,
        *,
        has_trend: bool | None = None,
    ) -> TradeSignal:
        """
        Generate a trade signal for the latest bar.
        `features` must end at current time (no future data).
        `bars` provides OHLCV for ATR/EMA trend checks in the strategy layer.
        """
        regime_state: RegimeState = self.hmm.predict_regime_filtered(features)

        strategy_signal = self.orchestrator.generate_signal(
            symbol,
            bars,
            regime_state,
            is_flickering=regime_state.is_flickering,
            current_weight=current_weight,
        )

        if strategy_signal is None:
            return TradeSignal(
                symbol=symbol,
                action="hold",
                target_weight=current_weight,
                leverage=1.0,
                regime=regime_state.label,
                confidence=regime_state.probability,
                reason="insufficient bars for strategy",
                approved=False,
            )

        risk_result: RiskCheckResult = self.risk.validate_trade(
            symbol,
            strategy_signal.target_weight,
            strategy_signal.leverage,
            portfolio_value,
        )

        target = risk_result.adjusted_weight if risk_result.approved else 0.0
        action = self._action_from_weights(current_weight, target)

        return TradeSignal(
            symbol=symbol,
            action=action,
            target_weight=target,
            leverage=risk_result.adjusted_leverage,
            regime=regime_state.label,
            confidence=regime_state.probability,
            reason=f"{strategy_signal.reasoning}|{risk_result.reason}",
            approved=risk_result.approved,
            strategy_signal=strategy_signal,
        )

    def generate_from_allocation(
        self,
        symbol: str,
        features: pd.DataFrame,
        bars: pd.DataFrame,
        current_weight: float = 0.0,
        portfolio_value: float = 100_000.0,
        has_trend: bool | None = None,
    ) -> TradeSignal:
        """Alias for generate(); has_trend kept for backward compatibility."""
        return self.generate(
            symbol, features, bars, current_weight, portfolio_value, has_trend=has_trend
        )

    @staticmethod
    def _action_from_weights(current: float, target: float) -> str:
        diff = target - current
        if abs(diff) < 0.01:
            return "hold"
        return "buy" if diff > 0 else "sell"
