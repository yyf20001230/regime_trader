"""
Multi-name portfolio backtest: daily cross-sectional selection + score-weighted allocation.

Uses SymbolSelector (winners/losers) and PortfolioAllocator (caps + reallocation band).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from backtest.risk_simulation import (
    BacktestRiskContext,
    risk_adjust_portfolio_targets,
    update_returns_history,
)
from core.portfolio_allocator import PortfolioAllocator
from core.regime_strategies import config_for_symbol
from core.signal_generator import SignalGenerator
from core.symbol_selector import ScoredCandidate, SymbolSelector
from data.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)


@dataclass
class PortfolioTradeRecord:
    date: pd.Timestamp
    symbol: str
    prev_weight: float
    new_weight: float
    shares_delta: int
    fill_price: float
    slippage_cost: float
    equity_after: float
    action: str
    exit_reason: str = ""


@dataclass
class PortfolioBarRecord:
    date: pd.Timestamp
    equity: float
    cash: float
    gross_exposure: float
    weights: dict[str, float]
    n_held: int
    n_selected: int


@dataclass
class PortfolioBacktestResult:
    label: str
    symbols: list[str]
    equity_curve: pd.Series
    returns: pd.Series
    gross_exposure: pd.Series
    weight_history: pd.DataFrame
    bars: list[PortfolioBarRecord] = field(default_factory=list)
    trades: list[PortfolioTradeRecord] = field(default_factory=list)

    def to_backtest_result(self):
        """Adapter for PerformanceAnalyzer (single-symbol BacktestResult shape)."""
        from backtest.backtester import BacktestResult

        idx = self.equity_curve.index
        return BacktestResult(
            symbol=self.label,
            equity_curve=self.equity_curve,
            returns=self.returns,
            allocations=self.gross_exposure,
            regimes=pd.Series("PORTFOLIO", index=idx),
            confidence=pd.Series(0.5, index=idx),
            trades=[],
        )


@dataclass
class AlignedUniverse:
    index: pd.DatetimeIndex
    ohlcv: dict[str, pd.DataFrame]


@dataclass
class PortfolioSimulationContext:
    """Pre-trained HMM signals for fast parameter sweeps."""

    aligned: AlignedUniverse
    symbols: list[str]
    start_bar: int
    daily_candidates: dict[object, list[ScoredCandidate]]


class MultiSymbolPortfolio:
    """Cash + per-symbol integer shares."""

    def __init__(self, initial_capital: float) -> None:
        self.cash = float(initial_capital)
        self.shares: dict[str, int] = {}

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(
            self.shares.get(sym, 0) * prices.get(sym, 0.0) for sym in self.shares
        )

    def weights(self, prices: dict[str, float]) -> dict[str, float]:
        eq = self.equity(prices)
        if eq <= 0:
            return {sym: 0.0 for sym in prices}
        out: dict[str, float] = {}
        for sym, px in prices.items():
            out[sym] = (self.shares.get(sym, 0) * px) / eq if px > 0 else 0.0
        return out

    def held_symbols(self, prices: dict[str, float], min_weight: float = 1e-4) -> list[str]:
        return sorted(
            sym for sym, w in self.weights(prices).items() if w >= min_weight
        )

    def rebalance_to_weight(
        self,
        symbol: str,
        target_weight: float,
        price: float,
        all_prices: dict[str, float],
        slippage_pct: float,
    ) -> tuple[int, float, float, float]:
        if price <= 0:
            return 0, 0.0, 0.0, 0.0

        eq = self.equity(all_prices)
        prev_w = self.weights(all_prices).get(symbol, 0.0)
        target_value = eq * max(0.0, target_weight)
        target_shares = int(target_value / price)
        current = self.shares.get(symbol, 0)
        delta = target_shares - current
        trade_value = abs(delta) * price
        slippage = trade_value * slippage_pct

        if delta > 0:
            self.cash -= delta * price + slippage
        elif delta < 0:
            self.cash -= delta * price - slippage

        if target_shares <= 0:
            self.shares.pop(symbol, None)
        else:
            self.shares[symbol] = target_shares

        new_w = self.weights(all_prices).get(symbol, 0.0)
        return delta, slippage, prev_w, new_w


class PortfolioBacktester:
    """Walk-forward (or single-train) multi-symbol portfolio simulation."""

    def __init__(self, config: dict[str, Any]) -> None:
        bt = config.get("backtest", config)
        self.config = config
        self.slippage_pct = float(bt.get("slippage_pct", 0.0005))
        self.initial_capital = float(bt.get("initial_capital", 100_000))
        self.commission = float(bt.get("commission", 0.0))
        self.train_window = int(bt.get("train_window", 252))
        self.test_window = int(bt.get("test_window", 126))
        self.step_size = int(bt.get("step_size", 126))
        self.fill_delay_bars = int(bt.get("fill_delay_bars", 1))
        self.walk_forward = bool(bt.get("portfolio_walk_forward", True))
        self.use_risk_manager = bool(bt.get("use_risk_manager", False))
        self.use_stop_exits = bool(bt.get("use_stop_exits", True))
        self.selector = SymbolSelector(config)
        self.allocator = PortfolioAllocator(config)
        from pathlib import Path as _Path

        self._risk_ctx = BacktestRiskContext.from_config(
            config, root=_Path(__file__).resolve().parent.parent
        )
        self._risk_ctx.use_stop_exits = self.use_stop_exits
        self._risk_ctx.use_risk_manager = self.use_risk_manager

    def prepare_context(
        self,
        ohlcv_map: dict[str, pd.DataFrame],
        *,
        symbols: list[str] | None = None,
    ) -> PortfolioSimulationContext:
        """Train HMM once and precompute daily cross-sectional candidates (fast tuning)."""
        syms = symbols or sorted(ohlcv_map.keys())
        aligned = self._align_universe(ohlcv_map, syms)
        if len(aligned.index) < self.train_window + 10:
            raise ValueError(
                f"Need at least {self.train_window + 10} aligned bars, got {len(aligned.index)}"
            )

        features_map: dict[str, pd.DataFrame] = {}
        signal_gens: dict[str, SignalGenerator] = {}
        for sym in syms:
            sym_cfg = config_for_symbol(self.config, sym)
            features_map[sym] = FeatureEngineer(config=sym_cfg).compute_features(
                aligned.ohlcv[sym]
            )
            signal_gens[sym] = SignalGenerator(sym_cfg)
            train_features = features_map[sym].iloc[: self.train_window]
            signal_gens[sym].hmm.min_train_bars = min(
                self.train_window, len(train_features)
            )
            signal_gens[sym].fit_hmm(train_features)
            signal_gens[sym].hmm.reset_inference_state()

        daily: dict[object, list[ScoredCandidate]] = {}
        index = aligned.index
        prev_date = None
        for i in range(self.train_window, len(index)):
            ts = index[i]
            if prev_date is not None and ts.date() == prev_date:
                continue
            daily[ts.date()] = [
                self._evaluate_at_bar(
                    sym,
                    i,
                    signal_gens[sym],
                    features_map[sym],
                    aligned.ohlcv[sym],
                    current_weight=0.0,
                )
                for sym in syms
            ]
            prev_date = ts.date()

        return PortfolioSimulationContext(
            aligned=aligned,
            symbols=syms,
            start_bar=self.train_window,
            daily_candidates=daily,
        )

    def simulate(
        self,
        ctx: PortfolioSimulationContext,
        *,
        label: str = "PORTFOLIO",
    ) -> PortfolioBacktestResult:
        """Run portfolio simulation from precomputed daily candidates."""
        return self._simulate_loop(
            ctx.aligned,
            ctx.symbols,
            ctx.start_bar,
            ctx.daily_candidates,
            label=label,
        )

    def run(
        self,
        ohlcv_map: dict[str, pd.DataFrame],
        *,
        label: str = "PORTFOLIO",
        symbols: list[str] | None = None,
    ) -> PortfolioBacktestResult:
        syms = symbols or sorted(ohlcv_map.keys())
        aligned = self._align_universe(ohlcv_map, syms)
        if len(aligned.index) < self.train_window + 10:
            raise ValueError(
                f"Need at least {self.train_window + 10} aligned bars, got {len(aligned.index)}"
            )

        features_map: dict[str, pd.DataFrame] = {}
        signal_gens: dict[str, SignalGenerator] = {}
        for sym in syms:
            sym_cfg = config_for_symbol(self.config, sym)
            ohlcv = aligned.ohlcv[sym]
            features_map[sym] = FeatureEngineer(config=sym_cfg).compute_features(ohlcv)
            signal_gens[sym] = SignalGenerator(sym_cfg)

        index = aligned.index
        windows = self._window_starts(len(index)) if self.walk_forward else [self.train_window]

        if not self.walk_forward:
            ctx = self.prepare_context(ohlcv_map, symbols=syms)
            return self.simulate(ctx, label=label)

        portfolio = MultiSymbolPortfolio(self.initial_capital)
        bars: list[PortfolioBarRecord] = []
        trades: list[PortfolioTradeRecord] = []
        pending: dict[str, float] = {}
        pending_exit: dict[str, str] = {}
        selection_date: pd.Timestamp | None = None
        portfolio_targets: dict[str, float] = {}
        from pathlib import Path as _Path

        risk_ctx = BacktestRiskContext.from_config(
            self.config, root=_Path(__file__).resolve().parent.parent
        )
        risk_ctx.use_stop_exits = self.use_stop_exits
        risk_ctx.use_risk_manager = self.use_risk_manager
        prev_closes: dict[str, float] = {}

        for win_start in windows:
            train_end = win_start
            test_end = (
                min(win_start + self.test_window, len(index))
                if self.walk_forward
                else len(index)
            )

            for sym in syms:
                train_features = features_map[sym].iloc[:train_end]
                if len(train_features) < min(
                    self.train_window, signal_gens[sym].hmm.min_train_bars
                ):
                    continue
                signal_gens[sym].hmm.min_train_bars = min(
                    self.train_window, len(train_features)
                )
                signal_gens[sym].fit_hmm(train_features)
                signal_gens[sym].hmm.reset_inference_state()

            for i in range(win_start, test_end):
                ts = index[i]
                open_prices = {
                    sym: float(aligned.ohlcv[sym].loc[ts, "open"]) for sym in syms
                }
                close_prices = {
                    sym: float(aligned.ohlcv[sym].loc[ts, "close"]) for sym in syms
                }

                if pending and self.fill_delay_bars > 0:
                    for sym, tgt in list(pending.items()):
                        if sym not in close_prices:
                            continue
                        delta, slip, prev_w, new_w = portfolio.rebalance_to_weight(
                            sym,
                            tgt,
                            open_prices[sym],
                            open_prices,
                            self.slippage_pct,
                        )
                        portfolio.cash -= self.commission
                        if abs(new_w - prev_w) > 1e-6 or delta != 0:
                            reason = pending_exit.pop(sym, "")
                            action = "stop_loss" if reason == "stop_loss" else "rebalance"
                            trades.append(
                                PortfolioTradeRecord(
                                    date=ts,
                                    symbol=sym,
                                    prev_weight=prev_w,
                                    new_weight=new_w,
                                    shares_delta=delta,
                                    fill_price=open_prices[sym],
                                    slippage_cost=slip,
                                    equity_after=portfolio.equity(close_prices),
                                    action=action,
                                    exit_reason=reason,
                                )
                            )
                            if risk_ctx.risk and tgt > prev_w:
                                risk_ctx.risk.record_trade(sym, "buy")
                            elif risk_ctx.risk and tgt < prev_w:
                                risk_ctx.risk.record_trade(sym, "sell")
                    pending.clear()

                equity = portfolio.equity(close_prices)
                risk_ctx.on_equity_bar(equity, ts)
                update_returns_history(risk_ctx, close_prices, ts, prev_closes)
                self._check_stop_exits(
                    risk_ctx,
                    portfolio,
                    aligned,
                    syms,
                    ts,
                    close_prices,
                    pending,
                    pending_exit,
                )

                if selection_date is None or ts.date() != selection_date.date():
                    current_weights = portfolio.weights(close_prices)
                    candidates = [
                        self._evaluate_at_bar(
                            sym,
                            i,
                            signal_gens[sym],
                            features_map[sym],
                            aligned.ohlcv[sym],
                            current_weights.get(sym, 0.0),
                        )
                        for sym in syms
                    ]
                    held = portfolio.held_symbols(close_prices)
                    selection = self.selector.build_daily_selection(candidates, held)
                    winner_candidates = [
                        c
                        for c in selection.candidates
                        if c.symbol in selection.selected_symbols
                    ]
                    plan = self.allocator.compute_targets(
                        winner_candidates,
                        current_weights,
                        symbols_to_flatten=selection.symbols_to_sell,
                    )
                    selection_date = ts
                    portfolio_targets = self._apply_selection_targets(
                        risk_ctx,
                        portfolio,
                        selection.candidates,
                        plan,
                        close_prices,
                        current_weights,
                        pending,
                        selection.symbols_to_sell,
                    )

                equity = portfolio.equity(close_prices)
                weights = portfolio.weights(close_prices)
                gross = sum(weights.values())
                bars.append(
                    PortfolioBarRecord(
                        date=ts,
                        equity=equity,
                        cash=portfolio.cash,
                        gross_exposure=gross,
                        weights=weights,
                        n_held=len(portfolio.held_symbols(close_prices)),
                        n_selected=sum(
                            1 for w in portfolio_targets.values() if w > 0
                        ),
                    )
                )

            if not self.walk_forward:
                break

        if not bars:
            raise RuntimeError("Portfolio backtest produced no bars")

        return self._build_result(label, syms, bars, trades)

    def _simulate_loop(
        self,
        aligned: AlignedUniverse,
        syms: list[str],
        start_bar: int,
        daily_candidates: dict[object, list[ScoredCandidate]] | None,
        *,
        label: str,
        signal_gens: dict[str, SignalGenerator] | None = None,
        features_map: dict[str, pd.DataFrame] | None = None,
    ) -> PortfolioBacktestResult:
        index = aligned.index
        portfolio = MultiSymbolPortfolio(self.initial_capital)
        bars: list[PortfolioBarRecord] = []
        trades: list[PortfolioTradeRecord] = []
        pending: dict[str, float] = {}
        pending_exit: dict[str, str] = {}
        selection_date: pd.Timestamp | None = None
        portfolio_targets: dict[str, float] = {}
        risk_ctx = self._risk_ctx
        prev_closes: dict[str, float] = {}

        for i in range(start_bar, len(index)):
            ts = index[i]
            open_prices = {
                sym: float(aligned.ohlcv[sym].loc[ts, "open"]) for sym in syms
            }
            close_prices = {
                sym: float(aligned.ohlcv[sym].loc[ts, "close"]) for sym in syms
            }

            if pending and self.fill_delay_bars > 0:
                for sym, tgt in list(pending.items()):
                    delta, slip, prev_w, new_w = portfolio.rebalance_to_weight(
                        sym, tgt, open_prices[sym], open_prices, self.slippage_pct
                    )
                    portfolio.cash -= self.commission
                    if abs(new_w - prev_w) > 1e-6 or delta != 0:
                        reason = pending_exit.pop(sym, "")
                        action = "stop_loss" if reason == "stop_loss" else "rebalance"
                        trades.append(
                            PortfolioTradeRecord(
                                date=ts,
                                symbol=sym,
                                prev_weight=prev_w,
                                new_weight=new_w,
                                shares_delta=delta,
                                fill_price=open_prices[sym],
                                slippage_cost=slip,
                                equity_after=portfolio.equity(close_prices),
                                action=action,
                                exit_reason=reason,
                            )
                        )
                        if risk_ctx.risk and tgt > prev_w:
                            risk_ctx.risk.record_trade(sym, "buy")
                        elif risk_ctx.risk and tgt < prev_w:
                            risk_ctx.risk.record_trade(sym, "sell")
                pending.clear()

            equity = portfolio.equity(close_prices)
            risk_ctx.on_equity_bar(equity, ts)
            update_returns_history(risk_ctx, close_prices, ts, prev_closes)
            self._check_stop_exits(
                risk_ctx,
                portfolio,
                aligned,
                syms,
                ts,
                close_prices,
                pending,
                pending_exit,
            )

            if selection_date is None or ts.date() != selection_date.date():
                current_weights = portfolio.weights(close_prices)
                if daily_candidates is not None:
                    candidates = daily_candidates.get(ts.date())
                    if candidates is None:
                        candidates = [
                            ScoredCandidate(symbol=s, score=0.0) for s in syms
                        ]
                else:
                    assert signal_gens is not None and features_map is not None
                    candidates = [
                        self._evaluate_at_bar(
                            sym,
                            i,
                            signal_gens[sym],
                            features_map[sym],
                            aligned.ohlcv[sym],
                            current_weights.get(sym, 0.0),
                        )
                        for sym in syms
                    ]
                held = portfolio.held_symbols(close_prices)
                selection = self.selector.build_daily_selection(candidates, held)
                winner_candidates = [
                    c
                    for c in selection.candidates
                    if c.symbol in selection.selected_symbols
                ]
                plan = self.allocator.compute_targets(
                    winner_candidates,
                    current_weights,
                    symbols_to_flatten=selection.symbols_to_sell,
                )
                selection_date = ts
                portfolio_targets = self._apply_selection_targets(
                    risk_ctx,
                    portfolio,
                    selection.candidates,
                    plan,
                    close_prices,
                    current_weights,
                    pending,
                    selection.symbols_to_sell,
                )

            equity = portfolio.equity(close_prices)
            weights = portfolio.weights(close_prices)
            gross = sum(weights.values())
            bars.append(
                PortfolioBarRecord(
                    date=ts,
                    equity=equity,
                    cash=portfolio.cash,
                    gross_exposure=gross,
                    weights=weights,
                    n_held=len(portfolio.held_symbols(close_prices)),
                    n_selected=sum(1 for w in portfolio_targets.values() if w > 0),
                )
            )

        if not bars:
            raise RuntimeError("Portfolio backtest produced no bars")
        return self._build_result(label, syms, bars, trades)

    @staticmethod
    def _build_result(
        label: str,
        syms: list[str],
        bars: list[PortfolioBarRecord],
        trades: list[PortfolioTradeRecord],
    ) -> PortfolioBacktestResult:
        idx = pd.DatetimeIndex([b.date for b in bars])
        equity_series = pd.Series([b.equity for b in bars], index=idx)
        exposure_series = pd.Series([b.gross_exposure for b in bars], index=idx)
        weight_rows = [{**b.weights, "cash": 1.0 - b.gross_exposure} for b in bars]
        weight_df = pd.DataFrame(weight_rows, index=idx).fillna(0.0)
        return PortfolioBacktestResult(
            label=label,
            symbols=syms,
            equity_curve=equity_series,
            returns=equity_series.pct_change().fillna(0),
            gross_exposure=exposure_series,
            weight_history=weight_df,
            bars=bars,
            trades=trades,
        )

    def _low_prices(
        self,
        aligned: AlignedUniverse,
        syms: list[str],
        ts: pd.Timestamp,
    ) -> dict[str, float]:
        return {
            sym: float(aligned.ohlcv[sym].loc[ts, "low"]) for sym in syms
        }

    def _check_stop_exits(
        self,
        ctx: BacktestRiskContext,
        portfolio: MultiSymbolPortfolio,
        aligned: AlignedUniverse,
        syms: list[str],
        ts: pd.Timestamp,
        close_prices: dict[str, float],
        pending: dict[str, float],
        pending_exit: dict[str, str] | None = None,
    ) -> None:
        if not ctx.use_stop_exits:
            return
        weights = portfolio.weights(close_prices)
        lows = self._low_prices(aligned, syms, ts)
        for sym, w in weights.items():
            if sym not in lows:
                continue
            if ctx.stop_triggered(sym, lows[sym], close_prices[sym], w):
                pending[sym] = 0.0
                if pending_exit is not None:
                    pending_exit[sym] = "stop_loss"
                ctx.clear_stop(sym)

    def _apply_selection_targets(
        self,
        ctx: BacktestRiskContext,
        portfolio: MultiSymbolPortfolio,
        candidates: list[ScoredCandidate],
        plan: Any,
        close_prices: dict[str, float],
        current_weights: dict[str, float],
        pending: dict[str, float],
        symbols_to_sell: list[str],
        *,
        flicker_rate: float | None = None,
        uncertain: bool | None = None,
    ) -> dict[str, float]:
        portfolio_targets = dict(plan.target_weights)
        by_sym = {c.symbol: c for c in candidates}
        primary_regime = ""
        n_flicker = 0
        n_targets = 0
        n_uncertain = 0
        for c in candidates:
            tgt = portfolio_targets.get(c.symbol, 0.0)
            if tgt <= 0.01 or c.regime_state is None:
                continue
            n_targets += 1
            if not primary_regime:
                primary_regime = c.regime_state.label
            if not c.regime_state.is_confirmed or c.regime_state.is_flickering:
                n_uncertain += 1
            if c.regime_state.is_flickering:
                n_flicker += 1
        if uncertain is None:
            uncertain = n_uncertain > max(1, n_targets) // 2
        if flicker_rate is None:
            flicker_rate = n_flicker / max(1, n_targets) if n_targets else 0.0

        equity = portfolio.equity(close_prices)
        portfolio_targets = risk_adjust_portfolio_targets(
            ctx,
            portfolio_targets,
            by_sym,
            equity=equity,
            cash=portfolio.cash,
            close_prices=close_prices,
            current_weights=current_weights,
            primary_regime=primary_regime,
            flicker_rate=flicker_rate,
            uncertain=uncertain,
            config=self.config,
        )

        for sym, tgt in portfolio_targets.items():
            cur = current_weights.get(sym, 0.0)
            if abs(tgt - cur) > 1e-6:
                pending[sym] = tgt
        for sym in symbols_to_sell:
            pending[sym] = portfolio_targets.get(sym, 0.0)
        return portfolio_targets

    def _evaluate_at_bar(
        self,
        sym: str,
        bar_idx: int,
        signal_gen: SignalGenerator,
        features: pd.DataFrame,
        ohlcv: pd.DataFrame,
        current_weight: float,
    ) -> ScoredCandidate:
        window_features = features.iloc[: bar_idx + 1]
        ohlcv_slice = ohlcv.iloc[: bar_idx + 1]
        if len(window_features) < 50:
            return ScoredCandidate(symbol=sym, score=0.0)

        try:
            regime_state = signal_gen.hmm.predict_regime_filtered(window_features)
        except (ValueError, Exception):
            return ScoredCandidate(symbol=sym, score=0.0)

        strategy_signal = signal_gen.orchestrator.generate_signal(
            sym,
            ohlcv_slice,
            regime_state,
            is_flickering=regime_state.is_flickering,
            current_weight=current_weight,
        )
        uncertainty = (not regime_state.is_confirmed) or regime_state.is_flickering
        return self.selector.build_candidate(
            sym,
            ohlcv_slice,
            regime_state,
            strategy_signal,
            uncertainty=uncertainty,
        )

    def _window_starts(self, n: int) -> list[int]:
        starts: list[int] = []
        start = self.train_window
        while start < n:
            starts.append(start)
            start += self.step_size
        return starts or [self.train_window]

    @staticmethod
    def _align_universe(
        ohlcv_map: dict[str, pd.DataFrame],
        symbols: list[str],
    ) -> AlignedUniverse:
        normalized: dict[str, pd.DataFrame] = {}
        idx: pd.DatetimeIndex | None = None
        for sym in symbols:
            df = ohlcv_map[sym].copy()
            df.columns = [c.lower() for c in df.columns]
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            ts_idx = pd.DatetimeIndex(df.index)
            if ts_idx.tz is not None:
                ts_idx = ts_idx.tz_convert(None)
            df.index = ts_idx.normalize()
            df = df[~df.index.duplicated(keep="last")].sort_index()
            normalized[sym] = df
            idx = df.index if idx is None else idx.intersection(df.index)

        if idx is None or len(idx) == 0:
            raise ValueError("No overlapping dates across symbols")

        idx = idx.sort_values()
        aligned = {sym: normalized[sym].reindex(idx).dropna() for sym in symbols}
        common = idx
        for sym in symbols:
            common = common.intersection(aligned[sym].index)
        common = common.sort_values()
        return AlignedUniverse(
            index=common,
            ohlcv={sym: aligned[sym].loc[common] for sym in symbols},
        )


def equal_weight_benchmark(
    ohlcv_map: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    symbols: list[str],
    initial_capital: float,
) -> pd.Series:
    """Equal-weight buy-and-hold of the universe (rebalanced at start only)."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    idx = idx.normalize()

    closes: list[pd.Series] = []
    for sym in symbols:
        df = ohlcv_map[sym].copy()
        df.columns = [c.lower() for c in df.columns]
        bidx = pd.DatetimeIndex(df.index)
        if bidx.tz is not None:
            bidx = bidx.tz_convert(None)
        df.index = bidx.normalize()
        closes.append(df["close"].reindex(idx, method="ffill").bfill())

    if not closes:
        return pd.Series(initial_capital, index=idx)

    px = pd.concat(closes, axis=1)
    px.columns = symbols
    rets = px.pct_change().fillna(0).mean(axis=1)
    return (1 + rets).cumprod() * initial_capital
