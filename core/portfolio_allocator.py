"""
Score-proportional portfolio weights with per-name caps and reallocation bands.

Allocation derivation (for N selected winners):

1. raw_i = score_i × intent_i
   - score_i ∈ [0, 1] from SymbolSelector
   - intent_i = strategy position_size_pct × leverage (optional; default on)

2. share_i = raw_i / sum(raw)          (score-proportional budget split)

3. ideal_i = share_i × max_exposure     (default 80% of equity investable)

4. ideal_i = min(ideal_i, max_single_position)   (per-name cap, default 15%)

5. If sum(ideal) > max_exposure, scale all ideals down proportionally.

6. Reallocation band (per stock, like rebalance_threshold):
   if |ideal_i − current_i| ≤ reallocation_threshold → target_i = current_i
   else → target_i = ideal_i

Non-selected / sell-list names get target 0 (subject to band: full exit if
current_i > reallocation_threshold).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from core.symbol_selector import ScoredCandidate
from core.portfolio_universe import etf_symbols_from_config, is_etf

logger = logging.getLogger(__name__)


@dataclass
class AllocationPlan:
    """Portfolio target weights after score weighting and reallocation bands."""

    target_weights: dict[str, float]
    ideal_weights: dict[str, float]
    raw_weights: dict[str, float]
    held_band_skipped: list[str] = field(default_factory=list)


class PortfolioAllocator:
    """Turn ranked winners into portfolio target weights."""

    def __init__(self, config: dict[str, Any]) -> None:
        risk = config.get("risk", {})
        pf = config.get("portfolio", {})
        self.max_exposure = float(
            pf.get("max_exposure", risk.get("max_exposure", 0.80))
        )
        self.max_single_position = float(
            pf.get(
                "max_single_position",
                risk.get("max_single_position", 0.15),
            )
        )
        self.reallocation_threshold = float(
            pf.get(
                "reallocation_threshold",
                pf.get("rebalance_threshold", 0.05),
            )
        )
        self.min_weight = float(pf.get("min_weight", 0.01))
        self.use_strategy_intent = bool(pf.get("use_strategy_intent", True))

        etf_mode = pf.get("etf_mode", {})
        self.etf_mode_enabled = bool(etf_mode.get("enabled", True))
        self.etf_symbols = etf_symbols_from_config(config)
        self.etf_max_exposure = float(etf_mode.get("max_etf_exposure", 0.25))
        self.etf_max_single = float(
            etf_mode.get(
                "max_single_position",
                min(0.10, self.max_single_position),
            )
        )
        self.etf_score_multiplier = float(etf_mode.get("score_multiplier", 0.85))
        self.etf_use_strategy_intent = bool(
            etf_mode.get("use_strategy_intent", False)
        )
        self.stock_max_single = float(
            pf.get("stock_max_single_position", self.max_single_position)
        )

    def _is_etf(self, symbol: str) -> bool:
        return is_etf(symbol, self.etf_symbols)

    def _single_cap(self, symbol: str) -> float:
        if self.etf_mode_enabled and self._is_etf(symbol):
            return self.etf_max_single
        return self.stock_max_single

    def _raw_weight(self, candidate: ScoredCandidate) -> float:
        if candidate.score <= 0:
            return 0.0
        raw = float(candidate.score)
        sym = candidate.symbol
        use_intent = self.use_strategy_intent
        if self.etf_mode_enabled and self._is_etf(sym):
            raw *= self.etf_score_multiplier
            use_intent = self.etf_use_strategy_intent
        if use_intent and candidate.strategy_signal is not None:
            sig = candidate.strategy_signal
            intent = float(sig.position_size_pct) * float(sig.leverage)
            raw *= max(0.0, intent)
        return raw

    def compute_targets(
        self,
        winners: list[ScoredCandidate],
        current_weights: dict[str, float],
        *,
        symbols_to_flatten: list[str] | None = None,
    ) -> AllocationPlan:
        """
        Compute target portfolio weights for winners; zero targets for flatten list.

        `current_weights`: symbol -> current portfolio weight (0–1).
        """
        flatten = set(symbols_to_flatten or [])
        raw_map: dict[str, float] = {}
        for c in winners:
            if c.symbol in flatten:
                continue
            raw_map[c.symbol] = self._raw_weight(c)

        total_raw = sum(raw_map.values())
        ideal: dict[str, float] = {}

        if total_raw > 0 and winners:
            for sym, raw in raw_map.items():
                share = raw / total_raw
                w = share * self.max_exposure
                w = min(w, self._single_cap(sym))
                if w >= self.min_weight:
                    ideal[sym] = w

            if self.etf_mode_enabled:
                etf_total = sum(w for s, w in ideal.items() if self._is_etf(s))
                if etf_total > self.etf_max_exposure and etf_total > 0:
                    scale = self.etf_max_exposure / etf_total
                    for sym in list(ideal):
                        if self._is_etf(sym):
                            ideal[sym] *= scale

            exposure = sum(ideal.values())
            if exposure > self.max_exposure and exposure > 0:
                scale = self.max_exposure / exposure
                ideal = {s: w * scale for s, w in ideal.items()}

        for sym in flatten:
            ideal[sym] = 0.0

        targets: dict[str, float] = {}
        skipped: list[str] = []

        all_symbols = set(current_weights) | set(ideal) | flatten
        for sym in sorted(all_symbols):
            cur = float(current_weights.get(sym, 0.0))
            want = float(ideal.get(sym, 0.0))
            delta = abs(want - cur)

            if sym in flatten:
                targets[sym] = 0.0 if delta > self.reallocation_threshold else cur
                if targets[sym] == cur and cur > 1e-6:
                    skipped.append(sym)
                continue

            if delta <= self.reallocation_threshold:
                targets[sym] = cur
                if sym in ideal:
                    skipped.append(sym)
            else:
                targets[sym] = want

        logger.info(
            "Portfolio allocation | winners=%d exposure_ideal=%.2f targets=%s skipped_band=%s",
            len(raw_map),
            sum(ideal.values()),
            {k: round(v, 4) for k, v in targets.items() if v > 0},
            skipped,
        )

        return AllocationPlan(
            target_weights=targets,
            ideal_weights=ideal,
            raw_weights=raw_map,
            held_band_skipped=skipped,
        )
