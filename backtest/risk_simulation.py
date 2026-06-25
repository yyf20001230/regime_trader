"""RiskManager + stop-loss simulation helpers for backtests."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from core.regime_strategies import Direction, Signal
from core.hmm_engine import VolTier
from core.risk_manager import CircuitBreaker, PortfolioState, PositionSnapshot, RiskManager, RiskDecision


@dataclass
class BacktestRiskContext:
    """Tracks portfolio-level risk state across simulated bars."""

    risk: RiskManager | None = None
    use_risk_manager: bool = False
    use_stop_exits: bool = True
    active_stops: dict[str, float] = field(default_factory=dict)
    peak_equity: float = 0.0
    day_start_equity: float = 0.0
    week_start_equity: float = 0.0
    last_date: date | None = None
    returns_history: dict[str, pd.Series] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: dict[str, Any], *, root: Path | None = None) -> BacktestRiskContext:
        import tempfile
        import uuid

        bt = config.get("backtest", {})
        use_rm = bool(bt.get("use_risk_manager", False))
        risk = None
        if use_rm:
            cfg = apply_portfolio_risk_tune(copy.deepcopy(config))
            risk_cfg = cfg.setdefault("risk", {})
            risk_cfg["halt_lock_path"] = str(
                Path(tempfile.gettempdir()) / f"regime_bt_{uuid.uuid4().hex}.lock"
            )
            risk = RiskManager(cfg, project_root=root)
            risk.circuit_breaker.reset_daily()
            risk.circuit_breaker.reset_weekly()
            risk.circuit_breaker._peak_equity = 0.0
            risk.circuit_breaker._peak_halt_active = False
            risk.circuit_breaker._daily_halt_active = False
            risk.circuit_breaker._weekly_halt_active = False
        return cls(
            risk=risk,
            use_risk_manager=use_rm,
            use_stop_exits=bool(bt.get("use_stop_exits", True)),
        )

    def on_equity_bar(self, equity: float, ts: pd.Timestamp) -> None:
        if equity <= 0:
            return
        if self.peak_equity <= 0:
            self.peak_equity = equity
            self.day_start_equity = equity
            self.week_start_equity = equity
        if equity > self.peak_equity:
            self.peak_equity = equity

        bar_date = ts.date() if hasattr(ts, "date") else ts
        if self.last_date is not None and bar_date != self.last_date:
            if self.risk:
                self.risk.reset_daily_counters()
            self.day_start_equity = equity
            if bar_date.isocalendar()[:2] != self.last_date.isocalendar()[:2]:
                if self.risk:
                    self.risk.reset_weekly_counters()
                self.week_start_equity = equity
        self.last_date = bar_date

        if self.risk:
            daily = (
                (equity - self.day_start_equity) / self.day_start_equity
                if self.day_start_equity > 0
                else 0.0
            )
            weekly = (
                (equity - self.week_start_equity) / self.week_start_equity
                if self.week_start_equity > 0
                else 0.0
            )
            self.risk.update_equity(equity, daily_pnl_pct=daily, weekly_pnl_pct=weekly)

    def stop_triggered(
        self,
        symbol: str,
        low_px: float,
        close_px: float,
        current_weight: float,
    ) -> bool:
        if not self.use_stop_exits or current_weight <= 0.01:
            return False
        stop = self.active_stops.get(symbol)
        if stop is None or stop <= 0:
            return False
        return low_px <= stop or close_px < stop

    def clear_stop(self, symbol: str) -> None:
        self.active_stops.pop(symbol, None)

    def set_stop(self, symbol: str, stop: float | None) -> None:
        if stop is not None and stop > 0:
            self.active_stops[symbol] = float(stop)
        else:
            self.active_stops.pop(symbol, None)


def portfolio_tune_cfg(config: dict[str, Any]) -> dict[str, Any]:
    return (config.get("risk") or {}).get("portfolio_tune") or {}


def apply_portfolio_risk_tune(config: dict[str, Any]) -> dict[str, Any]:
    """Merge portfolio_tune overrides into risk config for backtests."""
    tune = portfolio_tune_cfg(config)
    if not tune.get("enabled", False):
        return config
    cfg = copy.deepcopy(config)
    risk = cfg.setdefault("risk", {})
    cb_ov = tune.get("circuit_breaker") or {}
    for key in (
        "daily_dd_reduce",
        "daily_dd_halt",
        "weekly_dd_reduce",
        "weekly_dd_halt",
        "max_dd_from_peak",
    ):
        if key in cb_ov:
            risk[key] = cb_ov[key]
    if "correlation_reduce_threshold" in tune:
        risk["correlation_reduce_threshold"] = tune["correlation_reduce_threshold"]
    if "correlation_reject_threshold" in tune:
        risk["correlation_reject_threshold"] = tune.get(
            "correlation_reject_threshold", 0.88
        )
    return cfg


def update_returns_history(
    ctx: BacktestRiskContext,
    close_prices: dict[str, float],
    ts: pd.Timestamp,
    prev_closes: dict[str, float],
) -> None:
    """Append one bar of per-symbol returns for correlation checks."""
    for sym, px in close_prices.items():
        prev = prev_closes.get(sym)
        if prev is None or prev <= 0 or px <= 0:
            prev_closes[sym] = px
            continue
        ret = px / prev - 1.0
        prev_closes[sym] = px
        if sym not in ctx.returns_history:
            ctx.returns_history[sym] = pd.Series(dtype=float)
        ctx.returns_history[sym].loc[ts] = ret
        if len(ctx.returns_history[sym]) > 120:
            ctx.returns_history[sym] = ctx.returns_history[sym].iloc[-120:]


def apply_risk_to_signal(
    risk: RiskManager,
    signal: Signal,
    portfolio: PortfolioState,
) -> RiskDecision:
    """Single-symbol backtest wrapper around RiskManager.validate_signal."""
    return risk.validate_signal(signal, portfolio)


def build_portfolio_state_from_weights(
    risk: RiskManager,
    *,
    equity: float,
    cash: float,
    weights: dict[str, float],
    close_prices: dict[str, float],
    ctx: BacktestRiskContext,
    hmm_regime: str = "",
    is_regime_uncertain: bool = False,
    flicker_rate: float = 0.0,
) -> PortfolioState:
    max_lev = float(risk.max_leverage)
    positions: list[PositionSnapshot] = []
    for sym, w in weights.items():
        if w <= 1e-6:
            continue
        px = close_prices.get(sym, 0.0)
        mv = equity * w
        qty = mv / px if px > 0 else 0.0
        positions.append(
            PositionSnapshot(
                symbol=sym,
                qty=qty,
                market_value=mv,
                weight=w,
                avg_entry=px,
                sector=risk.sector_map.get(sym),
            )
        )
    daily = (
        (equity - ctx.day_start_equity) / ctx.day_start_equity
        if ctx.day_start_equity > 0
        else 0.0
    )
    weekly = (
        (equity - ctx.week_start_equity) / ctx.week_start_equity
        if ctx.week_start_equity > 0
        else 0.0
    )
    cb = risk.circuit_breaker.check()
    return PortfolioState(
        equity=equity,
        cash=cash,
        buying_power=equity * max_lev,
        positions=positions,
        daily_pnl_pct=daily,
        weekly_pnl_pct=weekly,
        peak_equity=ctx.peak_equity,
        drawdown_from_peak_pct=CircuitBreaker._drawdown(equity, ctx.peak_equity)
        if ctx.peak_equity > 0
        else 0.0,
        circuit_breaker_status=cb,
        flicker_rate=flicker_rate,
        hmm_regime=hmm_regime,
        is_regime_uncertain=is_regime_uncertain,
        returns_history=ctx.returns_history,
    )


def _per_symbol_risk_multiplier(
    cand: Any,
    tune: dict[str, Any],
    *,
    portfolio_stressed: bool,
) -> float:
    mult = 1.0
    rs = getattr(cand, "regime_state", None)
    if rs is None:
        return mult

    vol_map = tune.get("vol_tier_multipliers") or {}
    tier_key = getattr(rs.vol_tier, "value", str(rs.vol_tier))
    mult *= float(vol_map.get(tier_key, vol_map.get("moderate", 0.90)))

    if tune.get("confidence_scaling", True):
        floor = float(tune.get("confidence_floor", 0.42))
        mult *= max(floor, float(rs.probability))

    meta = getattr(getattr(cand, "strategy_signal", None), "metadata", None) or {}
    if meta.get("uncertainty_mode") or (
        not rs.is_confirmed or rs.is_flickering
    ):
        mult *= float(tune.get("uncertainty_multiplier", 0.55))

    if rs.is_flickering:
        mult *= float(tune.get("flicker_multiplier", 0.72))

    if portfolio_stressed:
        mult *= float(tune.get("stressed_multiplier", 0.85))

    return max(0.0, min(1.0, mult))


def _correlation_multiplier(
    risk: RiskManager,
    symbol: str,
    state: PortfolioState,
    tune: dict[str, Any],
) -> tuple[float, bool]:
    """Return (multiplier, reject)."""
    if not state.returns_history or not state.positions:
        return 1.0, False
    candidate = state.returns_history.get(symbol)
    if candidate is None or len(candidate) < 15:
        return 1.0, False

    max_corr = 0.0
    for pos in state.positions:
        if pos.symbol == symbol:
            continue
        other = state.returns_history.get(pos.symbol)
        if other is None:
            continue
        max_corr = max(max_corr, abs(risk._rolling_correlation(candidate, other)))

    reject_thr = float(tune.get("correlation_reject_threshold", risk.correlation_reject_threshold))
    reduce_thr = float(
        tune.get("correlation_reduce_threshold", risk.correlation_reduce_threshold)
    )
    reduce_mult = float(tune.get("correlation_reduce_multiplier", 0.78))

    if max_corr >= reject_thr:
        return 0.0, True
    if max_corr >= reduce_thr:
        return reduce_mult, False
    return 1.0, False


def risk_adjust_portfolio_targets(
    ctx: BacktestRiskContext,
    targets: dict[str, float],
    candidates_by_symbol: dict[str, Any],
    *,
    equity: float,
    cash: float,
    close_prices: dict[str, float],
    current_weights: dict[str, float],
    primary_regime: str = "",
    flicker_rate: float = 0.0,
    uncertain: bool = False,
    config: dict[str, Any] | None = None,
) -> dict[str, float]:
    if not ctx.use_risk_manager or ctx.risk is None:
        for sym, tgt in targets.items():
            if tgt > 0.01:
                cand = candidates_by_symbol.get(sym)
                if cand and cand.strategy_signal and cand.strategy_signal.stop_loss:
                    ctx.set_stop(sym, cand.strategy_signal.stop_loss)
            elif tgt <= 0.01:
                ctx.clear_stop(sym)
        return targets

    risk = ctx.risk
    tune = portfolio_tune_cfg(config or {})
    cb = risk.circuit_breaker.check()
    stressed = uncertain or flicker_rate >= risk.flicker_rate_threshold or bool(
        cb.active_breakers
    )
    max_exposure = float(
        tune.get("max_exposure_stressed" if stressed else "max_exposure_calm", risk.max_exposure)
    )

    state = build_portfolio_state_from_weights(
        risk,
        equity=equity,
        cash=cash,
        weights=current_weights,
        close_prices=close_prices,
        ctx=ctx,
        hmm_regime=primary_regime,
        flicker_rate=flicker_rate,
        is_regime_uncertain=uncertain,
    )

    drawdown_mult = float(
        tune.get("circuit_breaker", {}).get("drawdown_reduce_multiplier", 0.72)
    )
    cb_mult = cb.size_multiplier
    if cb_mult < 1.0 and not cb.close_all_positions:
        cb_mult = max(cb_mult, drawdown_mult)

    light_touch = bool(tune.get("light_touch_calm", True))
    flicker_stress = flicker_rate >= risk.flicker_rate_threshold
    apply_scaling = (
        bool(cb.active_breakers)
        or (stressed and flicker_stress)
        or (not light_touch)
    )

    if cb.close_all_positions:
        for sym in targets:
            ctx.clear_stop(sym)
        return {sym: 0.0 for sym in targets}

    adjusted: dict[str, float] = {}
    open_symbols = {s for s, w in current_weights.items() if w > 0.01}
    total_exposure = sum(current_weights.values())

    for sym, tgt in targets.items():
        cand = candidates_by_symbol.get(sym)
        if tgt <= 0.01 or cand is None or cand.strategy_signal is None:
            adjusted[sym] = 0.0
            ctx.clear_stop(sym)
            if tgt <= 0.01:
                open_symbols.discard(sym)
            continue
        sig = cand.strategy_signal
        if sig.direction != Direction.LONG:
            adjusted[sym] = 0.0
            ctx.clear_stop(sym)
            continue
        if sig.stop_loss is None or sig.stop_loss <= 0 or sig.entry_price <= 0:
            adjusted[sym] = 0.0
            ctx.clear_stop(sym)
            continue

        is_new = sym not in open_symbols
        if is_new and len(open_symbols) >= risk.max_concurrent:
            adjusted[sym] = 0.0
            ctx.clear_stop(sym)
            continue

        sym_mult = (
            _per_symbol_risk_multiplier(cand, tune, portfolio_stressed=stressed)
            if apply_scaling
            else 1.0
        )
        corr_mult, reject = _correlation_multiplier(risk, sym, state, tune)
        if reject and apply_scaling:
            adjusted[sym] = 0.0
            ctx.clear_stop(sym)
            continue
        if not apply_scaling:
            corr_mult = 1.0

        weight = tgt * sym_mult * corr_mult * cb_mult
        weight = min(weight, risk.max_single_position)
        lev = min(float(sig.leverage), risk.max_leverage)

        sector_reject = risk._sector_exposure_check(sym, weight, state)
        if sector_reject:
            adjusted[sym] = 0.0
            ctx.clear_stop(sym)
            continue

        new_exposure = total_exposure + weight * lev
        if new_exposure > max_exposure:
            room = max(0.0, max_exposure - total_exposure)
            weight = room / lev if lev > 0 else 0.0

        if weight * equity < risk.min_position_dollars:
            adjusted[sym] = 0.0
            ctx.clear_stop(sym)
            continue

        cur = current_weights.get(sym, 0.0)
        if cur > 0.01 and not apply_scaling:
            weight = tgt
        elif cur > 0.01 and weight < cur and not stressed:
            weight = cur
        min_delta = float(tune.get("min_weight_change", 0.04))
        if (
            cur > 0.01
            and weight > 0.01
            and abs(weight - cur) / max(cur, 1e-6) < min_delta
        ):
            weight = cur

        adjusted[sym] = weight
        total_exposure += weight * lev
        if weight > 0.01:
            open_symbols.add(sym)
            ctx.set_stop(sym, sig.stop_loss)
        else:
            ctx.clear_stop(sym)

    return adjusted
