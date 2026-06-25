"""
Portfolio risk management — independent of HMM regime detection.

Circuit breakers operate on actual P&L; the risk manager has absolute veto power
over any signal. Defense in depth when regime models fail.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.regime_strategies import Direction, Signal

logger = logging.getLogger(__name__)

# Default sector buckets for correlation / sector exposure limits
_DEFAULT_SECTOR_MAP: dict[str, str] = {
    "SPY": "broad_market",
    "QQQ": "broad_market",
    "AAPL": "tech",
    "MSFT": "tech",
    "AMZN": "consumer",
    "GOOGL": "tech",
    "NVDA": "tech",
    "META": "tech",
    "TSLA": "auto",
    "AMD": "tech",
}


class BreakerType(str, Enum):
    DAILY_REDUCE = "daily_dd_reduce"
    DAILY_HALT = "daily_dd_halt"
    WEEKLY_REDUCE = "weekly_dd_reduce"
    WEEKLY_HALT = "weekly_dd_halt"
    PEAK_HALT = "peak_dd_halt"


@dataclass
class PositionSnapshot:
    """Lightweight position for risk checks."""

    symbol: str
    qty: float
    market_value: float
    weight: float
    avg_entry: float = 0.0
    sector: str | None = None


@dataclass
class CircuitBreakerStatus:
    """Active circuit breaker state (P&L-driven, not HMM)."""

    size_multiplier: float = 1.0
    trading_halted: bool = False
    close_all_positions: bool = False
    manual_lock_required: bool = False
    active_breakers: list[BreakerType] = field(default_factory=list)
    daily_drawdown_pct: float = 0.0
    weekly_drawdown_pct: float = 0.0
    peak_drawdown_pct: float = 0.0


@dataclass
class BreakerEvent:
    """Logged circuit breaker trigger."""

    breaker_type: BreakerType
    actual_dd: float
    equity: float
    positions_closed: bool
    hmm_regime: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class PortfolioState:
    """Snapshot passed into risk validation."""

    equity: float
    cash: float
    buying_power: float
    positions: list[PositionSnapshot]
    daily_pnl_pct: float
    weekly_pnl_pct: float
    peak_equity: float
    drawdown_from_peak_pct: float
    circuit_breaker_status: CircuitBreakerStatus
    flicker_rate: float
    daily_trade_count: int = 0
    hmm_regime: str = ""
    is_regime_uncertain: bool = False
    is_low_vol_regime: bool = False
    is_overnight: bool = False
    regime_max_position_pct: float = 1.0
    tradeable_symbols: set[str] = field(default_factory=set)
    quotes: dict[str, dict[str, float]] = field(default_factory=dict)
    recent_trades: list[tuple[str, str, datetime]] = field(default_factory=list)
    returns_history: dict[str, pd.Series] = field(default_factory=dict)


@dataclass
class RiskDecision:
    approved: bool
    modified_signal: Signal | None
    rejection_reason: str
    modifications: list[str] = field(default_factory=list)
    close_all_positions: bool = False


@dataclass
class RiskCheckResult:
    """Backward-compatible result for validate_trade()."""

    approved: bool
    adjusted_weight: float
    adjusted_leverage: float
    reason: str


class CircuitBreaker:
    """P&L-based circuit breakers — independent of HMM."""

    def __init__(self, config: dict[str, Any], halt_lock_path: Path) -> None:
        self.daily_dd_reduce = float(config.get("daily_dd_reduce", 0.02))
        self.daily_dd_halt = float(config.get("daily_dd_halt", 0.03))
        self.weekly_dd_reduce = float(config.get("weekly_dd_reduce", 0.05))
        self.weekly_dd_halt = float(config.get("weekly_dd_halt", 0.07))
        self.max_dd_from_peak = float(config.get("max_dd_from_peak", 0.10))
        self.halt_lock_path = halt_lock_path

        self._day_start_equity: float = 0.0
        self._week_start_equity: float = 0.0
        self._peak_equity: float = 0.0
        self._current_equity: float = 0.0

        self._daily_reduce_active = False
        self._daily_halt_active = False
        self._weekly_reduce_active = False
        self._weekly_halt_active = False
        self._peak_halt_active = False

        self._history: list[BreakerEvent] = []
        self._last_hmm_regime: str = ""

    def reset_daily(self, equity: float | None = None) -> None:
        eq = equity if equity is not None else self._current_equity
        if eq > 0:
            self._day_start_equity = eq
        self._daily_reduce_active = False
        self._daily_halt_active = False

    def reset_weekly(self, equity: float | None = None) -> None:
        eq = equity if equity is not None else self._current_equity
        if eq > 0:
            self._week_start_equity = eq
        self._weekly_reduce_active = False
        self._weekly_halt_active = False

    def update(
        self,
        equity: float,
        *,
        hmm_regime: str = "",
        positions_closed: bool = False,
    ) -> CircuitBreakerStatus:
        """Update breaker state from current equity (actual P&L)."""
        self._current_equity = equity
        if hmm_regime:
            self._last_hmm_regime = hmm_regime

        if self._day_start_equity <= 0:
            self._day_start_equity = equity
        if self._week_start_equity <= 0:
            self._week_start_equity = equity
        if self._peak_equity <= 0:
            self._peak_equity = equity

        if equity > self._peak_equity:
            self._peak_equity = equity

        daily_dd = self._drawdown(equity, self._day_start_equity)
        weekly_dd = self._drawdown(equity, self._week_start_equity)
        peak_dd = self._drawdown(equity, self._peak_equity)

        if daily_dd >= self.daily_dd_reduce and not self._daily_halt_active:
            self._activate(BreakerType.DAILY_REDUCE, daily_dd, equity, positions_closed)
            self._daily_reduce_active = True

        if daily_dd >= self.daily_dd_halt:
            self._activate(BreakerType.DAILY_HALT, daily_dd, equity, True)
            self._daily_halt_active = True
            self._daily_reduce_active = True

        if weekly_dd >= self.weekly_dd_reduce and not self._weekly_halt_active:
            self._activate(BreakerType.WEEKLY_REDUCE, weekly_dd, equity, positions_closed)
            self._weekly_reduce_active = True

        if weekly_dd >= self.weekly_dd_halt:
            self._activate(BreakerType.WEEKLY_HALT, weekly_dd, equity, True)
            self._weekly_halt_active = True
            self._weekly_reduce_active = True

        if peak_dd >= self.max_dd_from_peak:
            self._activate(BreakerType.PEAK_HALT, peak_dd, equity, True)
            self._peak_halt_active = True
            self._write_halt_lock()

        return self.check()

    def check(self) -> CircuitBreakerStatus:
        """Return current breaker status without updating equity."""
        if self.halt_lock_path.exists():
            self._peak_halt_active = True

        active: list[BreakerType] = []
        mult = 1.0
        close_all = False
        halted = False
        manual_lock = False

        if self._peak_halt_active or self.halt_lock_path.exists():
            active.append(BreakerType.PEAK_HALT)
            mult = 0.0
            close_all = True
            halted = True
            manual_lock = True
        elif self._daily_halt_active:
            active.append(BreakerType.DAILY_HALT)
            mult = 0.0
            close_all = True
            halted = True
        elif self._weekly_halt_active:
            active.append(BreakerType.WEEKLY_HALT)
            mult = 0.0
            close_all = True
            halted = True
        else:
            if self._daily_reduce_active:
                active.append(BreakerType.DAILY_REDUCE)
                mult = min(mult, 0.5)
            if self._weekly_reduce_active:
                active.append(BreakerType.WEEKLY_REDUCE)
                mult = min(mult, 0.5)

        daily_dd = self._drawdown(self._current_equity, self._day_start_equity)
        weekly_dd = self._drawdown(self._current_equity, self._week_start_equity)
        peak_dd = self._drawdown(self._current_equity, self._peak_equity)

        return CircuitBreakerStatus(
            size_multiplier=mult,
            trading_halted=halted,
            close_all_positions=close_all,
            manual_lock_required=manual_lock,
            active_breakers=active,
            daily_drawdown_pct=daily_dd,
            weekly_drawdown_pct=weekly_dd,
            peak_drawdown_pct=peak_dd,
        )

    def get_history(self) -> list[BreakerEvent]:
        return list(self._history)

    def clear_peak_halt(self) -> None:
        """Remove manual peak halt (requires deleting lock file)."""
        self._peak_halt_active = False
        if self.halt_lock_path.exists():
            self.halt_lock_path.unlink()

    @staticmethod
    def _drawdown(current: float, reference: float) -> float:
        if reference <= 0:
            return 0.0
        return max(0.0, (reference - current) / reference)

    def _activate(
        self,
        breaker_type: BreakerType,
        actual_dd: float,
        equity: float,
        positions_closed: bool,
    ) -> None:
        already = any(e.breaker_type == breaker_type for e in self._history[-5:])
        if already and breaker_type not in (
            BreakerType.DAILY_HALT,
            BreakerType.WEEKLY_HALT,
            BreakerType.PEAK_HALT,
        ):
            return

        event = BreakerEvent(
            breaker_type=breaker_type,
            actual_dd=actual_dd,
            equity=equity,
            positions_closed=positions_closed,
            hmm_regime=self._last_hmm_regime,
        )
        self._history.append(event)
        logger.warning(
            "circuit_breaker_triggered type=%s actual_dd=%.4f equity=%.2f "
            "positions_closed=%s hmm_regime=%s",
            breaker_type.value,
            actual_dd,
            equity,
            positions_closed,
            self._last_hmm_regime,
        )

    def _write_halt_lock(self) -> None:
        self.halt_lock_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.halt_lock_path.exists():
            self.halt_lock_path.write_text(
                f"Trading halted at {datetime.now(timezone.utc).isoformat()}\n"
                "Delete this file manually to resume trading.\n"
            )


class RiskManager:
    """Enforces portfolio limits, circuit breakers, and order validation."""

    def __init__(self, config: dict[str, Any], project_root: Path | None = None) -> None:
        risk = config.get("risk", config)
        hmm = config.get("hmm", {})

        self.max_risk_per_trade = float(risk.get("max_risk_per_trade", 0.01))
        self.max_exposure = float(risk.get("max_exposure", 0.80))
        self.min_cash_pct = float(risk.get("min_cash_pct", 0.20))
        self.max_leverage = float(risk.get("max_leverage", 1.25))
        self.default_leverage = float(risk.get("default_leverage", 1.0))
        self.max_single_position = float(risk.get("max_single_position", 0.15))
        self.max_sector_exposure = float(risk.get("max_sector_exposure", 0.30))
        self.max_concurrent = int(risk.get("max_concurrent", 5))
        self.max_daily_trades = int(risk.get("max_daily_trades", 20))
        self.min_position_dollars = float(risk.get("min_position_dollars", 100))
        self.max_spread_pct = float(risk.get("max_spread_pct", 0.005))
        self.duplicate_window_seconds = int(risk.get("duplicate_window_seconds", 60))
        self.correlation_window_days = int(risk.get("correlation_window_days", 60))
        self.correlation_reduce_threshold = float(
            risk.get("correlation_reduce_threshold", 0.70)
        )
        self.correlation_reject_threshold = float(
            risk.get("correlation_reject_threshold", 0.80)
        )
        self.gap_multiple = float(risk.get("gap_multiple", 3))
        self.gap_portfolio_risk_pct = float(risk.get("gap_portfolio_risk_pct", 0.02))
        self.leverage_position_cap = int(risk.get("leverage_position_cap", 3))
        self.flicker_rate_threshold = float(
            risk.get("flicker_rate_threshold", hmm.get("flicker_threshold", 4) / 20.0)
        )

        root = project_root or Path(__file__).resolve().parent.parent
        lock_name = risk.get("halt_lock_file", "trading_halted.lock")
        self.halt_lock_path = Path(risk.get("halt_lock_path", root / lock_name))

        self.sector_map: dict[str, str] = {
            **_DEFAULT_SECTOR_MAP,
            **(risk.get("sector_map") or {}),
        }

        self.circuit_breaker = CircuitBreaker(risk, self.halt_lock_path)

        self._daily_trades = 0
        self._recent_trades: list[tuple[str, str, datetime]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate_signal(
        self,
        signal: Signal,
        portfolio: PortfolioState,
    ) -> RiskDecision:
        """Full risk validation with veto power over any signal."""
        modifications: list[str] = []
        reject_reason = ""

        cb_status = portfolio.circuit_breaker_status
        if portfolio.equity > 0:
            cb_status = self.circuit_breaker.update(
                portfolio.equity,
                hmm_regime=portfolio.hmm_regime,
            )

        if cb_status.trading_halted or self.halt_lock_path.exists():
            return self._reject(
                signal,
                "trading_halted_circuit_breaker",
                modifications,
                close_all=cb_status.close_all_positions,
            )

        if signal.direction == Direction.FLAT:
            return RiskDecision(True, signal, "", modifications)

        if signal.stop_loss is None or signal.stop_loss <= 0:
            return self._reject(signal, "missing_stop_loss", modifications)

        if signal.entry_price <= 0:
            return self._reject(signal, "invalid_entry_price", modifications)

        stop_distance = abs(signal.entry_price - signal.stop_loss)
        if stop_distance < 1e-9:
            return self._reject(signal, "stop_loss_equals_entry", modifications)

        if portfolio.daily_trade_count >= self.max_daily_trades:
            return self._reject(signal, "max_daily_trades_reached", modifications)

        open_symbols = {p.symbol for p in portfolio.positions if abs(p.weight) > 1e-6}
        is_new_position = signal.symbol not in open_symbols
        if is_new_position and len(open_symbols) >= self.max_concurrent:
            return self._reject(signal, "max_concurrent_positions", modifications)

        order_reject = self._validate_order(signal, portfolio)
        if order_reject:
            return self._reject(signal, order_reject, modifications)

        modified = copy.deepcopy(signal)
        equity = portfolio.equity

        risk_dollars = equity * self.max_risk_per_trade
        shares_from_risk = risk_dollars / stop_distance
        position_dollars = shares_from_risk * signal.entry_price
        weight = position_dollars / equity if equity > 0 else 0.0

        regime_cap = min(
            portfolio.regime_max_position_pct,
            modified.position_size_pct,
        )
        weight = min(weight, regime_cap, self.max_single_position)
        modifications.append(f"risk_sized_weight={weight:.4f}")

        if portfolio.is_overnight:
            gap_cap = self._overnight_gap_cap(signal.entry_price, stop_distance, equity)
            if weight > gap_cap:
                weight = gap_cap
                modifications.append(f"overnight_gap_cap={gap_cap:.4f}")

        corr_mult, corr_reject = self._correlation_check(
            signal.symbol, weight, portfolio
        )
        if corr_reject:
            return self._reject(signal, corr_reject, modifications)
        if corr_mult < 1.0:
            weight *= corr_mult
            modifications.append(f"correlation_reduce_mult={corr_mult}")

        sector_reject = self._sector_exposure_check(signal.symbol, weight, portfolio)
        if sector_reject:
            return self._reject(signal, sector_reject, modifications)

        weight *= cb_status.size_multiplier
        if cb_status.size_multiplier < 1.0:
            modifications.append(f"circuit_breaker_mult={cb_status.size_multiplier}")

        leverage = self._resolve_leverage(modified, portfolio, cb_status)
        modified.leverage = leverage

        exposure = self._total_exposure(portfolio)
        new_exposure = exposure + weight * leverage
        if new_exposure > self.max_exposure:
            room = max(0.0, self.max_exposure - exposure)
            if leverage > 0:
                weight = room / leverage
            modifications.append(f"exposure_scaled_to={weight:.4f}")

        if weight * equity < self.min_position_dollars:
            return self._reject(signal, "below_min_position_dollars", modifications)

        buying_power_needed = weight * equity * leverage
        if buying_power_needed > portfolio.buying_power + 1e-6:
            return self._reject(signal, "insufficient_buying_power", modifications)

        modified.position_size_pct = weight
        modified.metadata["risk_approved"] = True
        modified.metadata["risk_modifications"] = modifications

        return RiskDecision(True, modified, "", modifications)

    def validate_trade(
        self,
        symbol: str,
        target_weight: float,
        leverage: float,
        portfolio_value: float,
    ) -> RiskCheckResult:
        """Backward-compatible trade validation using internal portfolio counters."""
        portfolio = PortfolioState(
            equity=portfolio_value,
            cash=portfolio_value * self.min_cash_pct,
            buying_power=portfolio_value * self.max_leverage,
            positions=[
                PositionSnapshot(
                    symbol=s,
                    qty=0,
                    market_value=0,
                    weight=w,
                )
                for s, w in getattr(self, "_position_weights", {}).items()
            ],
            daily_pnl_pct=0.0,
            weekly_pnl_pct=0.0,
            peak_equity=self.circuit_breaker._peak_equity or portfolio_value,
            drawdown_from_peak_pct=0.0,
            circuit_breaker_status=self.circuit_breaker.check(),
            flicker_rate=getattr(self, "_flicker_rate", 0.0),
            daily_trade_count=self._daily_trades,
            is_low_vol_regime=getattr(self, "_is_low_vol", False),
            is_regime_uncertain=getattr(self, "_is_uncertain", False),
            regime_max_position_pct=self.max_single_position,
        )
        portfolio.circuit_breaker_status = self.circuit_breaker.update(
            portfolio_value,
            hmm_regime=getattr(self, "_last_regime", ""),
        )

        entry = float(getattr(self, "_last_entry_price", {}).get(symbol, 100.0))
        stop = entry * 0.97

        signal = Signal(
            symbol=symbol,
            direction=Direction.LONG if target_weight > 0 else Direction.FLAT,
            confidence=1.0,
            entry_price=entry,
            stop_loss=stop,
            take_profit=None,
            position_size_pct=target_weight,
            leverage=leverage,
            regime_id=0,
            regime_name=getattr(self, "_last_regime", ""),
            regime_probability=1.0,
            timestamp=None,
            reasoning="validate_trade_compat",
            strategy_name="compat",
        )

        decision = self.validate_signal(signal, portfolio)
        weight = 0.0
        lev = self.default_leverage
        if decision.approved and decision.modified_signal:
            weight = decision.modified_signal.position_size_pct
            lev = decision.modified_signal.leverage

        reason = decision.rejection_reason or (
            "|".join(decision.modifications) if decision.modifications else "approved"
        )
        return RiskCheckResult(decision.approved, weight, lev, reason)

    def update_equity(
        self,
        equity: float,
        daily_pnl_pct: float = 0.0,
        weekly_pnl_pct: float = 0.0,
        *,
        hmm_regime: str = "",
    ) -> CircuitBreakerStatus:
        """Update circuit breakers from account metrics (P&L independent of HMM)."""
        if hmm_regime:
            self._last_regime = hmm_regime
        if daily_pnl_pct <= -self.circuit_breaker.daily_dd_halt:
            self.circuit_breaker._daily_halt_active = True
        elif daily_pnl_pct <= -self.circuit_breaker.daily_dd_reduce:
            self.circuit_breaker._daily_reduce_active = True
        if weekly_pnl_pct <= -self.circuit_breaker.weekly_dd_halt:
            self.circuit_breaker._weekly_halt_active = True
        elif weekly_pnl_pct <= -self.circuit_breaker.weekly_dd_reduce:
            self.circuit_breaker._weekly_reduce_active = True
        return self.circuit_breaker.update(equity, hmm_regime=hmm_regime)

    def reset_daily_counters(self) -> None:
        self._daily_trades = 0
        self.circuit_breaker.reset_daily()

    def reset_weekly_counters(self) -> None:
        self.circuit_breaker.reset_weekly()

    def set_portfolio_state(
        self,
        exposure: float,
        open_positions: int,
        position_weights: dict[str, float] | None = None,
    ) -> None:
        """Backward-compatible portfolio snapshot for validate_trade()."""
        self._exposure = exposure
        self._open_positions = open_positions
        self._position_weights = position_weights or {}

    def set_regime_context(
        self,
        *,
        regime: str = "",
        is_low_vol: bool = False,
        is_uncertain: bool = False,
        flicker_rate: float = 0.0,
        regime_max_position_pct: float | None = None,
    ) -> None:
        self._last_regime = regime
        self._is_low_vol = is_low_vol
        self._is_uncertain = is_uncertain
        self._flicker_rate = flicker_rate
        if regime_max_position_pct is not None:
            self._regime_max_position = regime_max_position_pct

    def record_trade(self, symbol: str = "", direction: str = "buy") -> None:
        self._daily_trades += 1
        if symbol:
            self._recent_trades.append(
                (symbol, direction, datetime.now(timezone.utc))
            )

    def build_portfolio_state(
        self,
        *,
        equity: float,
        cash: float,
        buying_power: float,
        positions: list[PositionSnapshot],
        daily_pnl_pct: float = 0.0,
        weekly_pnl_pct: float = 0.0,
        peak_equity: float | None = None,
        flicker_rate: float = 0.0,
        daily_trade_count: int | None = None,
        hmm_regime: str = "",
        is_regime_uncertain: bool = False,
        is_low_vol_regime: bool = False,
        is_overnight: bool = False,
        regime_max_position_pct: float = 1.0,
        returns_history: dict[str, pd.Series] | None = None,
        quotes: dict[str, dict[str, float]] | None = None,
        tradeable_symbols: set[str] | None = None,
        recent_trades: list[tuple[str, str, datetime]] | None = None,
    ) -> PortfolioState:
        peak = peak_equity or self.circuit_breaker._peak_equity or equity
        dd = CircuitBreaker._drawdown(equity, peak) if peak > 0 else 0.0
        cb = self.circuit_breaker.update(equity, hmm_regime=hmm_regime)
        return PortfolioState(
            equity=equity,
            cash=cash,
            buying_power=buying_power,
            positions=positions,
            daily_pnl_pct=daily_pnl_pct,
            weekly_pnl_pct=weekly_pnl_pct,
            peak_equity=peak,
            drawdown_from_peak_pct=dd,
            circuit_breaker_status=cb,
            flicker_rate=flicker_rate,
            daily_trade_count=daily_trade_count if daily_trade_count is not None else self._daily_trades,
            hmm_regime=hmm_regime,
            is_regime_uncertain=is_regime_uncertain,
            is_low_vol_regime=is_low_vol_regime,
            is_overnight=is_overnight,
            regime_max_position_pct=regime_max_position_pct,
            tradeable_symbols=tradeable_symbols or set(),
            quotes=quotes or {},
            recent_trades=recent_trades if recent_trades is not None else list(self._recent_trades),
            returns_history=returns_history or {},
        )

    # ------------------------------------------------------------------
    # Internal checks
    # ------------------------------------------------------------------

    def _reject(
        self,
        signal: Signal,
        reason: str,
        modifications: list[str],
        *,
        close_all: bool = False,
    ) -> RiskDecision:
        logger.info(
            "risk_rejection symbol=%s reason=%s regime=%s",
            signal.symbol,
            reason,
            signal.regime_name,
        )
        return RiskDecision(
            approved=False,
            modified_signal=None,
            rejection_reason=reason,
            modifications=modifications,
            close_all_positions=close_all,
        )

    def _validate_order(self, signal: Signal, portfolio: PortfolioState) -> str:
        sym = signal.symbol
        if portfolio.tradeable_symbols and sym not in portfolio.tradeable_symbols:
            logger.info("risk_rejection symbol=%s reason=not_tradeable", sym)
            return "symbol_not_tradeable"

        quote = portfolio.quotes.get(sym)
        if quote and "bid" in quote and "ask" in quote:
            bid, ask = quote["bid"], quote["ask"]
            if bid > 0 and ask > 0:
                mid = (bid + ask) / 2
                spread_pct = (ask - bid) / mid
                if spread_pct >= self.max_spread_pct:
                    logger.info(
                        "risk_rejection symbol=%s reason=spread_too_wide spread=%.4f",
                        sym,
                        spread_pct,
                    )
                    return "bid_ask_spread_too_wide"

        direction = "buy" if signal.direction == Direction.LONG else "sell"
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=self.duplicate_window_seconds)
        for tsym, tdir, ts in portfolio.recent_trades:
            if tsym == sym and tdir == direction and ts >= cutoff:
                logger.info(
                    "risk_rejection symbol=%s reason=duplicate_order_within_window",
                    sym,
                )
                return "duplicate_order_within_60s"

        return ""

    def _overnight_gap_cap(
        self,
        entry: float,
        stop_distance: float,
        equity: float,
    ) -> float:
        """Cap size so 3x overnight gap-through risks at most 2% of portfolio."""
        if entry <= 0 or stop_distance <= 0 or equity <= 0:
            return 0.0
        max_weight = (
            self.gap_portfolio_risk_pct * entry / (self.gap_multiple * stop_distance)
        )
        return min(max_weight, self.max_single_position)

    def _correlation_check(
        self,
        symbol: str,
        weight: float,
        portfolio: PortfolioState,
    ) -> tuple[float, str]:
        if not portfolio.returns_history or not portfolio.positions:
            return 1.0, ""

        candidate = portfolio.returns_history.get(symbol)
        if candidate is None or len(candidate) < 10:
            return 1.0, ""

        max_corr = 0.0
        for pos in portfolio.positions:
            if pos.symbol == symbol:
                continue
            other = portfolio.returns_history.get(pos.symbol)
            if other is None:
                continue
            corr = self._rolling_correlation(candidate, other)
            max_corr = max(max_corr, abs(corr))

        if max_corr >= self.correlation_reject_threshold:
            return 1.0, "correlation_too_high_reject"
        if max_corr >= self.correlation_reduce_threshold:
            return 0.5, ""
        return 1.0, ""

    @staticmethod
    def _rolling_correlation(a: pd.Series, b: pd.Series) -> float:
        ra = a.pct_change().dropna()
        rb = b.pct_change().dropna()
        aligned = pd.concat([ra, rb], axis=1).dropna()
        if len(aligned) < 10:
            return 0.0
        return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))

    def _sector_exposure_check(
        self,
        symbol: str,
        weight: float,
        portfolio: PortfolioState,
    ) -> str:
        sector = self.sector_map.get(symbol, symbol)
        current_sector_exp = 0.0
        for pos in portfolio.positions:
            pos_sector = pos.sector or self.sector_map.get(pos.symbol, pos.symbol)
            if pos_sector == sector:
                current_sector_exp += abs(pos.weight)

        if current_sector_exp + weight > self.max_sector_exposure:
            return "max_sector_exposure_exceeded"
        return ""

    def _resolve_leverage(
        self,
        signal: Signal,
        portfolio: PortfolioState,
        cb_status: CircuitBreakerStatus,
    ) -> float:
        force_flat_lev = (
            portfolio.is_regime_uncertain
            or bool(cb_status.active_breakers)
            or len(portfolio.positions) >= self.leverage_position_cap
            or portfolio.flicker_rate >= self.flicker_rate_threshold
        )

        if force_flat_lev:
            return self.default_leverage

        if portfolio.is_low_vol_regime:
            return min(signal.leverage, self.max_leverage)

        return self.default_leverage

    @staticmethod
    def _total_exposure(portfolio: PortfolioState) -> float:
        return sum(abs(p.weight) for p in portfolio.positions)
