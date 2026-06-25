"""
Allocation-based walk-forward backtester.

Sets target portfolio allocation each bar from HMM vol regime + strategy layer.
Rebalances when allocation changes meaningfully; no individual trade stop simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from backtest.risk_simulation import (
    BacktestRiskContext,
    apply_risk_to_signal,
    build_portfolio_state_from_weights,
)
from core.signal_generator import SignalGenerator
from data.feature_engineering import FeatureEngineer


@dataclass
class BarRecord:
    date: pd.Timestamp
    equity: float
    cash: float
    shares: int
    price: float
    allocation: float
    target_allocation: float
    regime: str
    regime_id: int
    confidence: float
    strategy_name: str
    window_id: int


@dataclass
class TradeRecord:
    date: pd.Timestamp
    symbol: str
    prev_allocation: float
    new_allocation: float
    shares_delta: int
    fill_price: float
    slippage_cost: float
    equity_after: float
    regime: str
    confidence: float
    strategy_name: str
    window_id: int
    exit_reason: str = ""


@dataclass
class BacktestResult:
    symbol: str
    equity_curve: pd.Series
    returns: pd.Series
    allocations: pd.Series
    regimes: pd.Series
    confidence: pd.Series
    bars: list[BarRecord] = field(default_factory=list)
    trades: list[TradeRecord] = field(default_factory=list)
    windows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def weights(self) -> pd.DataFrame:
        return pd.DataFrame({"allocation": self.allocations}, index=self.equity_curve.index)

    def to_dataframes(self) -> dict[str, pd.DataFrame]:
        return {
            "equity_curve": self.equity_curve.to_frame("equity"),
            "allocations": self.allocations.to_frame("allocation"),
            "regime_history": pd.DataFrame(
                {
                    "regime": self.regimes,
                    "regime_id": pd.Series(
                        [b.regime_id for b in self.bars],
                        index=self.equity_curve.index,
                    ),
                    "confidence": self.confidence,
                    "allocation": self.allocations,
                    "close": pd.Series(
                        [b.price for b in self.bars],
                        index=self.equity_curve.index,
                    ),
                }
            ),
            "trade_log": pd.DataFrame([vars(t) for t in self.trades]) if self.trades else pd.DataFrame(),
        }


class AllocationPortfolio:
    """Cash + shares account with margin via negative cash."""

    def __init__(self, initial_capital: float) -> None:
        self.cash = float(initial_capital)
        self.shares = 0

    def equity(self, price: float) -> float:
        return self.cash + self.shares * price

    def current_allocation(self, price: float) -> float:
        eq = self.equity(price)
        if eq <= 0:
            return 0.0
        return (self.shares * price) / eq

    def rebalance(
        self,
        target_allocation: float,
        price: float,
        slippage_pct: float,
    ) -> tuple[int, float]:
        """
        Rebalance to target notional allocation at `price`.
        equity = cash + shares * price
        target_shares = int(equity * target_allocation / price)
        """
        if price <= 0:
            return 0, 0.0

        eq = self.equity(price)
        target_shares = int(eq * target_allocation / price)
        delta = target_shares - self.shares
        trade_value = abs(delta) * price
        slippage_cost = trade_value * slippage_pct

        self.cash -= delta * price + (slippage_cost if delta > 0 else -slippage_cost)
        self.shares = target_shares
        return delta, slippage_cost


class Backtester:
    """
    Walk-forward allocation backtester.
    IS: train_window (252) | OOS: test_window (126) | step: step_size (126)
    """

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
        self.rebalance_threshold = float(
            bt.get("rebalance_threshold", config.get("strategy", {}).get("rebalance_threshold", 0.10))
        )
        self.feature_engineer = FeatureEngineer(config=config)
        self.use_risk_manager = bool(bt.get("use_risk_manager", False))
        self.use_stop_exits = bool(bt.get("use_stop_exits", True))

    def run(
        self,
        ohlcv: pd.DataFrame,
        symbol: str = "SPY",
    ) -> BacktestResult:
        from core.regime_strategies import config_for_symbol

        symbol_config = config_for_symbol(self.config, symbol)
        needs_vix = (
            symbol_config.get("vix", {}).get("enabled", False)
            or symbol_config.get("features", {}).get("use_vix_regime", False)
        )
        if needs_vix:
            from data.vix_data import vix_open_series

            vix_open_series(symbol_config)
        rebalance_threshold = float(
            symbol_config.get("backtest", {}).get(
                "rebalance_threshold",
                symbol_config.get("strategy", {}).get("rebalance_threshold", self.rebalance_threshold),
            )
        )
        ohlcv = self._normalize_ohlcv(ohlcv)
        features = FeatureEngineer(config=symbol_config).compute_features(ohlcv)
        price_idx = self._align_prices(ohlcv, features)

        n = len(features)
        min_start = self.train_window
        if n < min_start + 1:
            raise ValueError(
                f"Need at least {min_start + 1} feature rows, got {n}"
            )

        portfolio = AllocationPortfolio(self.initial_capital)
        bars: list[BarRecord] = []
        trades: list[TradeRecord] = []
        windows: list[dict[str, Any]] = []

        pending_target: float | None = None
        pending_meta: dict[str, Any] = {}
        active_stop: float | None = None
        bt_sym = symbol_config.get("backtest", {})
        use_stop_exits = bool(bt_sym.get("use_stop_exits", self.use_stop_exits))
        use_risk_manager = bool(bt_sym.get("use_risk_manager", self.use_risk_manager))
        rebalance_on_confirmed = bool(bt_sym.get("rebalance_on_confirmed_regime", False))
        risk_ctx = BacktestRiskContext(
            risk=None,
            use_risk_manager=use_risk_manager,
            use_stop_exits=use_stop_exits,
        )
        window_id = 0
        start = min_start

        while start < n:
            train_end = start
            test_end = min(start + self.test_window, n)
            train_features = features.iloc[:train_end]

            if len(train_features) < self.train_window:
                start += self.step_size
                continue

            signal_gen = SignalGenerator(symbol_config)
            if use_risk_manager:
                risk_ctx.risk = signal_gen.risk
            # Walk-forward IS window (252d) may be shorter than global min_train_bars (504d)
            signal_gen.hmm.min_train_bars = min(self.train_window, len(train_features))
            signal_gen.fit_hmm(train_features)
            signal_gen.hmm.reset_inference_state()

            windows.append(
                {
                    "window_id": window_id,
                    "is_start": features.index[0],
                    "is_end": features.index[train_end - 1],
                    "oos_start": features.index[start],
                    "oos_end": features.index[test_end - 1],
                    "n_regimes": signal_gen.hmm.metadata.n_regimes if signal_gen.hmm.metadata else None,
                }
            )

            for i in range(start, test_end):
                ts = features.index[i]
                row = price_idx.loc[ts]
                open_px = float(row["open"])
                close_px = float(row["close"])

                # 1) Execute pending rebalance at today's OPEN (signal from prior bar)
                if pending_target is not None and self.fill_delay_bars > 0:
                    prev_alloc = portfolio.current_allocation(open_px)
                    delta, slip = portfolio.rebalance(
                        pending_target, open_px, self.slippage_pct
                    )
                    portfolio.cash -= self.commission
                    if abs(pending_target - prev_alloc) > 1e-6:
                        trades.append(
                            TradeRecord(
                                date=ts,
                                symbol=symbol,
                                prev_allocation=prev_alloc,
                                new_allocation=pending_target,
                                shares_delta=delta,
                                fill_price=open_px,
                                slippage_cost=slip,
                                equity_after=portfolio.equity(close_px),
                                regime=pending_meta.get("regime", ""),
                                confidence=pending_meta.get("confidence", 0.0),
                                strategy_name=pending_meta.get("strategy_name", ""),
                                window_id=window_id,
                                exit_reason=pending_meta.get("exit_reason", ""),
                            )
                        )
                    pending_target = None
                    pending_meta = {}

                # 2) Mark to market at close
                equity = portfolio.equity(close_px)
                risk_ctx.on_equity_bar(equity, ts)
                current_alloc = portfolio.current_allocation(close_px)
                low_px = float(row["low"])

                # 2b) Stop-loss exit (causal: today's low/close vs prior bar's stop)
                if (
                    use_stop_exits
                    and active_stop is not None
                    and current_alloc > 0.01
                    and (low_px <= active_stop or close_px < active_stop)
                ):
                    pending_target = 0.0
                    pending_meta = {
                        "regime": pending_meta.get("regime", ""),
                        "regime_id": pending_meta.get("regime_id", -1),
                        "confidence": pending_meta.get("confidence", 0.0),
                        "strategy_name": pending_meta.get("strategy_name", "stop_exit"),
                        "exit_reason": "stop_loss",
                    }
                    active_stop = None

                # 3) Signal using data up to bar i only
                window_features = features.iloc[: i + 1]
                ohlcv_slice = ohlcv.loc[ohlcv.index <= ts]

                target_alloc, strategy_target, meta, regime_state = self._target_allocation(
                    signal_gen,
                    symbol,
                    window_features,
                    ohlcv_slice,
                    current_alloc,
                    equity,
                    risk_ctx=risk_ctx,
                    use_risk_manager=use_risk_manager,
                )
                pending_meta.setdefault("regime", meta.get("regime", ""))
                pending_meta.setdefault("regime_id", meta.get("regime_id", -1))
                pending_meta.setdefault("confidence", meta.get("confidence", 0.0))
                pending_meta.setdefault("strategy_name", meta.get("strategy_name", ""))

                stop_px = meta.get("stop_loss")
                if use_stop_exits and target_alloc > 0.01 and stop_px is not None and stop_px > 0:
                    active_stop = float(stop_px)
                elif target_alloc <= 0.01:
                    active_stop = None

                # 4) Schedule rebalance if allocation change > threshold (fill next bar)
                allow_rebalance = True
                if rebalance_on_confirmed:
                    allow_rebalance = regime_state.is_confirmed and not regime_state.in_transition

                if allow_rebalance and self._should_rebalance(
                    strategy_target, target_alloc, current_alloc, rebalance_threshold
                ):
                    if pending_target is None or pending_meta.get("exit_reason") != "stop_loss":
                        pending_target = target_alloc
                        pending_meta = {**meta, "exit_reason": meta.get("exit_reason", "")}

                bars.append(
                    BarRecord(
                        date=ts,
                        equity=equity,
                        cash=portfolio.cash,
                        shares=portfolio.shares,
                        price=close_px,
                        allocation=current_alloc,
                        target_allocation=target_alloc,
                        regime=meta.get("regime", ""),
                        regime_id=meta.get("regime_id", -1),
                        confidence=meta.get("confidence", 0.0),
                        strategy_name=meta.get("strategy_name", ""),
                        window_id=window_id,
                    )
                )

            window_id += 1
            start += self.step_size

        if not bars:
            raise RuntimeError("Backtest produced no bars")

        idx = pd.DatetimeIndex([b.date for b in bars])
        equity_series = pd.Series([b.equity for b in bars], index=idx)
        alloc_series = pd.Series([b.allocation for b in bars], index=idx)
        regime_series = pd.Series([b.regime for b in bars], index=idx)
        conf_series = pd.Series([b.confidence for b in bars], index=idx)
        returns = equity_series.pct_change().fillna(0)

        return BacktestResult(
            symbol=symbol,
            equity_curve=equity_series,
            returns=returns,
            allocations=alloc_series,
            regimes=regime_series,
            confidence=conf_series,
            bars=bars,
            trades=trades,
            windows=windows,
        )

    def _should_rebalance(
        self,
        strategy_target: float,
        executable_target: float,
        current_alloc: float,
        rebalance_threshold: float | None = None,
    ) -> bool:
        """Strategy intent vs risk-sized target; risk caps can sit below rebalance_threshold."""
        threshold = rebalance_threshold if rebalance_threshold is not None else self.rebalance_threshold
        if abs(strategy_target - current_alloc) > threshold:
            return True
        min_exec_delta = min(0.05, threshold / 2)
        return abs(executable_target - current_alloc) > min_exec_delta

    def _target_allocation(
        self,
        signal_gen: SignalGenerator,
        symbol: str,
        features: pd.DataFrame,
        bars: pd.DataFrame,
        current_alloc: float,
        equity: float,
        *,
        risk_ctx: BacktestRiskContext | None = None,
        use_risk_manager: bool = False,
    ) -> tuple[float, float, dict[str, Any], Any]:
        """Return (executable_target, strategy_target, meta, regime_state)."""
        regime_state = signal_gen.hmm.predict_regime_filtered(features)
        strategy_signal = signal_gen.orchestrator.generate_signal(
            symbol,
            bars,
            regime_state,
            is_flickering=regime_state.is_flickering,
            current_weight=current_alloc,
        )

        if strategy_signal is None:
            return current_alloc, current_alloc, {
                "regime": regime_state.label,
                "regime_id": regime_state.state_id,
                "confidence": regime_state.probability,
                "strategy_name": "none",
                "stop_loss": None,
            }, regime_state

        strategy_target = strategy_signal.position_size_pct * strategy_signal.leverage
        executable_target = strategy_target

        if use_risk_manager and risk_ctx and risk_ctx.risk:
            close_px = float(bars["close"].iloc[-1])
            flicker = signal_gen.hmm.get_regime_flicker_rate() / max(
                1, signal_gen.hmm.flicker_window
            )
            state = build_portfolio_state_from_weights(
                risk_ctx.risk,
                equity=equity,
                cash=max(0.0, equity * (1.0 - current_alloc)),
                weights={symbol: current_alloc},
                close_prices={symbol: close_px},
                ctx=risk_ctx,
                hmm_regime=regime_state.label,
                flicker_rate=flicker,
                is_regime_uncertain=not regime_state.is_confirmed
                or regime_state.is_flickering,
            )
            decision = apply_risk_to_signal(risk_ctx.risk, strategy_signal, state)
            if decision.approved and decision.modified_signal:
                ms = decision.modified_signal
                executable_target = float(ms.position_size_pct) * float(ms.leverage)
                strategy_signal.stop_loss = ms.stop_loss
            else:
                executable_target = 0.0

        return executable_target, strategy_target, {
            "regime": regime_state.label,
            "regime_id": regime_state.state_id,
            "confidence": regime_state.probability,
            "strategy_name": strategy_signal.strategy_name,
            "stop_loss": strategy_signal.stop_loss,
        }, regime_state

    @staticmethod
    def _normalize_ohlcv(ohlcv: pd.DataFrame) -> pd.DataFrame:
        df = ohlcv.copy()
        df.columns = [c.lower() for c in df.columns]
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        return df.sort_index()

    @staticmethod
    def _align_prices(ohlcv: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        return ohlcv.reindex(features.index)[["open", "close", "high", "low", "volume"]].dropna(how="any")
