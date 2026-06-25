"""
Cross-sectional scoring and daily top-N symbol selection.

Ranks the watchlist each trading day and returns at most `max_daily_names`
highest-scoring long candidates for new risk checks and orders.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from core.hmm_engine import RegimeState, VolTier
from core.regime_strategies import Direction, Signal, _ema, _latest_close
from core.vix_overlay import VixOverlay
from core.portfolio_universe import etf_symbols_from_config, is_etf
from data.feature_engineering import rate_of_change
from core.risk_manager import RiskDecision

logger = logging.getLogger(__name__)

_VOL_TIER_SCORE = {
    VolTier.CALM: 1.0,
    VolTier.MODERATE: 0.55,
    VolTier.TURBULENT: 0.15,
}


@dataclass
class ScoredCandidate:
    """One symbol's score and pipeline artifacts for a selection pass."""

    symbol: str
    score: float
    components: dict[str, float] = field(default_factory=dict)
    regime_state: RegimeState | None = None
    strategy_signal: Signal | None = None
    risk_decision: RiskDecision | None = None
    rank: int = 0

    @property
    def is_actionable_long(self) -> bool:
        if self.strategy_signal is None:
            return False
        return (
            self.strategy_signal.direction == Direction.LONG
            and self.strategy_signal.position_size_pct > 0.01
            and self.score > 0
        )


@dataclass
class DailySelection:
    """Result of a daily universe scan."""

    trade_date: date
    selected_symbols: list[str]
    candidates: list[ScoredCandidate]
    scores_by_symbol: dict[str, float] = field(default_factory=dict)
    symbols_to_buy: list[str] = field(default_factory=list)
    symbols_to_sell: list[str] = field(default_factory=list)
    target_weights: dict[str, float] = field(default_factory=dict)

    @property
    def rejected_symbols(self) -> list[str]:
        selected = set(self.selected_symbols)
        return [c.symbol for c in self.candidates if c.symbol not in selected]


class SymbolSelector:
    """
    Score symbols for cross-sectional ranking.

    Higher score = more attractive long setup under the current regime framework.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        sel = config.get("selection", {})
        risk = config.get("risk", {})
        self.max_daily_names = int(
            sel.get("max_daily_names", risk.get("max_concurrent", 5))
        )
        self.min_score = float(sel.get("min_score", 0.05))
        weights = sel.get(
            "weights",
            {
                "confidence": 0.30,
                "vol_tier": 0.25,
                "trend": 0.20,
                "momentum": 0.15,
                "allocation": 0.10,
            },
        )
        self.weights = {k: float(v) for k, v in weights.items()}
        self.uncertainty_penalty = float(sel.get("uncertainty_penalty", 0.50))
        self.exit_score = float(sel.get("exit_score", self.min_score * 0.6))
        self.sell_on_flat_signal = bool(sel.get("sell_on_flat_signal", True))
        self.vix_overlay = VixOverlay(config)
        self.vix_affects_selection = bool(
            config.get("vix", {}).get("affects_selection", True)
        )

        etf_mode = config.get("portfolio", {}).get("etf_mode", {})
        self.etf_mode_enabled = bool(etf_mode.get("enabled", True))
        self.etf_symbols = etf_symbols_from_config(config)
        self.max_etf_names = int(etf_mode.get("max_etf_names", 2))
        self.etf_min_score = float(etf_mode.get("min_score", self.min_score))
        self.etf_exit_score = float(
            etf_mode.get("exit_score", sel.get("exit_score", self.min_score * 0.6))
        )

    def _candidate_map(
        self, candidates: list[ScoredCandidate]
    ) -> dict[str, ScoredCandidate]:
        return {c.symbol: c for c in candidates}

    def score(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        strategy_signal: Signal | None,
        *,
        uncertainty: bool = False,
    ) -> tuple[float, dict[str, float]]:
        """
        Compute composite score in [0, ~1] from regime + strategy + price action.

        Returns (score, component_breakdown).
        """
        components: dict[str, float] = {
            "confidence": float(regime_state.probability),
            "vol_tier": _VOL_TIER_SCORE.get(regime_state.vol_tier, 0.55),
            "trend": 0.0,
            "momentum": 0.0,
            "allocation": 0.0,
            "vix": 0.5,
        }

        if strategy_signal is None or strategy_signal.direction != Direction.LONG:
            return 0.0, components

        if bars is None or bars.empty or len(bars) < 50:
            return 0.0, components

        price = _latest_close(bars)
        ema50 = _ema(bars, 50)
        if ema50 > 0:
            trend_raw = (price - ema50) / ema50
            components["trend"] = float(max(0.0, min(1.0, 0.5 + trend_raw * 5.0)))
            if price > ema50:
                components["trend"] = max(components["trend"], 0.75)

        roc = rate_of_change(bars["close"], 10)
        roc_val = float(roc.iloc[-1]) if not pd.isna(roc.iloc[-1]) else 0.0
        components["momentum"] = float(max(0.0, min(1.0, 0.5 + roc_val * 8.0)))

        components["allocation"] = float(
            max(0.0, min(1.0, strategy_signal.position_size_pct))
        )

        as_of = regime_state.timestamp
        if as_of is None:
            as_of = bars.index[-1]
        if self.vix_overlay.enabled and self.vix_affects_selection:
            vix_level = self.vix_overlay.vix_at(as_of)
            if vix_level is not None:
                tier = self.vix_overlay.tier_for_vix(vix_level)
                components["vix"] = float(max(0.0, min(1.0, tier.multiplier)))

        total_weight = sum(self.weights.values()) or 1.0
        score = sum(
            self.weights.get(k, 0.0) * components.get(k, 0.0) for k in components
        ) / total_weight

        if uncertainty:
            score *= self.uncertainty_penalty
            components["uncertainty_penalty"] = self.uncertainty_penalty

        if strategy_signal.stop_loss is None or strategy_signal.stop_loss <= 0:
            score = 0.0
            components["no_stop"] = 0.0

        score = float(max(0.0, min(1.0, score)))
        return score, components

    def build_candidate(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        strategy_signal: Signal | None,
        *,
        uncertainty: bool = False,
    ) -> ScoredCandidate:
        score, components = self.score(
            symbol, bars, regime_state, strategy_signal, uncertainty=uncertainty
        )
        return ScoredCandidate(
            symbol=symbol,
            score=score,
            components=components,
            regime_state=regime_state,
            strategy_signal=strategy_signal,
        )

    def _exit_score_for(self, symbol: str) -> float:
        if self.etf_mode_enabled and is_etf(symbol, self.etf_symbols):
            return self.etf_exit_score
        return self.exit_score

    def select_top(
        self,
        candidates: list[ScoredCandidate],
        *,
        max_names: int | None = None,
    ) -> DailySelection:
        """
        Pick up to `max_names` actionable long candidates by score (descending).

        With ETF mode: cap ETF slots and reserve remaining slots for stocks.
        """
        limit = max_names if max_names is not None else self.max_daily_names
        trade_date = date.today()

        eligible = [
            c
            for c in candidates
            if c.is_actionable_long and c.score >= self.min_score
        ]
        if self.etf_mode_enabled:
            selected = self._select_balanced(eligible, limit)
        else:
            eligible.sort(key=lambda c: (-c.score, c.symbol))
            selected = eligible[:limit]

        for i, c in enumerate(selected, start=1):
            c.rank = i

        symbols = [c.symbol for c in selected]
        scores = {c.symbol: c.score for c in candidates}

        logger.info(
            "Daily selection | date=%s selected=%s scores_top=%s",
            trade_date,
            symbols,
            [(c.symbol, round(c.score, 4)) for c in selected],
        )

        return DailySelection(
            trade_date=trade_date,
            selected_symbols=symbols,
            candidates=sorted(candidates, key=lambda c: (-c.score, c.symbol)),
            scores_by_symbol=scores,
        )

    def _select_balanced(
        self, eligible: list[ScoredCandidate], limit: int
    ) -> list[ScoredCandidate]:
        """Winners: mostly stocks; ETFs capped as defensive ballast."""
        etf_cap = min(self.max_etf_names, limit)
        stock_cap = max(0, limit - etf_cap)

        etfs = sorted(
            [
                c
                for c in eligible
                if is_etf(c.symbol, self.etf_symbols)
                and c.score >= self.etf_min_score
            ],
            key=lambda c: (-c.score, c.symbol),
        )
        stocks = sorted(
            [c for c in eligible if not is_etf(c.symbol, self.etf_symbols)],
            key=lambda c: (-c.score, c.symbol),
        )

        picked: list[ScoredCandidate] = []
        picked.extend(stocks[:stock_cap])
        picked.extend(etfs[:etf_cap])

        if len(picked) < limit:
            remaining = [
                c
                for c in sorted(eligible, key=lambda c: (-c.score, c.symbol))
                if c.symbol not in {p.symbol for p in picked}
            ]
            for c in remaining:
                if len(picked) >= limit:
                    break
                if is_etf(c.symbol, self.etf_symbols):
                    if sum(1 for p in picked if is_etf(p.symbol, self.etf_symbols)) >= etf_cap:
                        continue
                    if c.score < self.etf_min_score:
                        continue
                picked.append(c)

        picked.sort(key=lambda c: (-c.score, c.symbol))
        return picked[:limit]

    def symbols_to_sell(
        self,
        selection: DailySelection,
        held_symbols: list[str],
        candidates: list[ScoredCandidate] | None = None,
    ) -> list[str]:
        """
        Losers to exit: dropped from top-N, score too low, or strategy no longer long.
        """
        cand_map = self._candidate_map(candidates or selection.candidates)
        winners = set(selection.selected_symbols)
        sells: list[str] = []

        for sym in held_symbols:
            c = cand_map.get(sym)
            if sym not in winners:
                sells.append(sym)
                continue
            if c is None or c.score < self._exit_score_for(sym):
                sells.append(sym)
                continue
            if self.sell_on_flat_signal and not c.is_actionable_long:
                sells.append(sym)

        return sorted(set(sells))

    def symbols_to_buy(self, selection: DailySelection) -> list[str]:
        """Winners selected for new/add exposure (excludes explicit sell list)."""
        sell_set = set(selection.symbols_to_sell)
        return [s for s in selection.selected_symbols if s not in sell_set]

    def build_daily_selection(
        self,
        candidates: list[ScoredCandidate],
        held_symbols: list[str],
        *,
        max_names: int | None = None,
    ) -> DailySelection:
        """
        Rank universe → pick winners to buy → flag held losers to sell.
        """
        selection = self.select_top(candidates, max_names=max_names)
        selection.symbols_to_sell = self.symbols_to_sell(
            selection, held_symbols, candidates
        )
        selection.symbols_to_buy = self.symbols_to_buy(selection)

        logger.info(
            "Selection actions | buy=%s sell=%s",
            selection.symbols_to_buy,
            selection.symbols_to_sell,
        )
        return selection

    def symbols_to_exit(
        self,
        selection: DailySelection,
        held_symbols: list[str],
    ) -> list[str]:
        """Backward-compatible alias for symbols_to_sell."""
        if selection.symbols_to_sell:
            return list(selection.symbols_to_sell)
        return self.symbols_to_sell(selection, held_symbols)
