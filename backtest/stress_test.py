"""Stress testing: crash injection, gap risk, regime misclassification."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from backtest.backtester import Backtester, BacktestResult
from core.hmm_engine import HMMEngine
from core.signal_generator import SignalGenerator


class StressTester:
    """Monte Carlo and adversarial stress tests on allocation backtester."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.backtester = Backtester(config)
        bt = config.get("backtest", {})
        self.n_crash_sims = int(bt.get("stress_crash_sims", 100))
        self.circuit_breaker_dd = float(
            config.get("risk", {}).get("max_dd_from_peak", 0.10)
        )

    def inject_crash(
        self,
        ohlcv: pd.DataFrame,
        crash_pct: float = -0.10,
        at_idx: int | None = None,
    ) -> pd.DataFrame:
        df = ohlcv.copy()
        df.columns = [c.lower() for c in df.columns]
        idx = at_idx if at_idx is not None else len(df) // 2
        if idx <= 0 or idx >= len(df):
            return df
        scale = 1.0 + crash_pct
        for col in ("open", "high", "low", "close"):
            if col in df.columns:
                df.iloc[idx, df.columns.get_loc(col)] *= scale
        return df

    def inject_overnight_gap(
        self,
        ohlcv: pd.DataFrame,
        gap_atr_mult: float = 3.0,
        at_idx: int | None = None,
        atr_period: int = 14,
    ) -> pd.DataFrame:
        """Overnight gap of gap_atr_mult × ATR at random bar."""
        df = ohlcv.copy()
        df.columns = [c.lower() for c in df.columns]
        idx = at_idx if at_idx is not None else len(df) // 2
        if idx <= 0 or idx >= len(df):
            return df

        high, low, close = df["high"], df["low"], df["close"]
        tr = pd.concat(
            [
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(atr_period).mean().iloc[idx]
        if pd.isna(atr) or atr <= 0:
            atr = close.iloc[idx] * 0.02

        prev_close = float(close.iloc[idx - 1])
        direction = -1 if gap_atr_mult > 0 else 1
        new_open = prev_close - direction * abs(gap_atr_mult) * float(atr)
        df.iloc[idx, df.columns.get_loc("open")] = new_open
        df.iloc[idx, df.columns.get_loc("low")] = min(float(df["low"].iloc[idx]), new_open)
        return df

    def run_crash_monte_carlo(
        self,
        ohlcv: pd.DataFrame,
        symbol: str = "SPY",
        crash_range: tuple[float, float] = (-0.15, -0.05),
        n_sims: int | None = None,
        n_injection_points: int = 10,
    ) -> dict[str, Any]:
        """
        Insert -5% to -15% single-day crashes at random points.
        100 Monte Carlo simulations by default.
        """
        n_sims = n_sims or self.n_crash_sims
        ohlcv = ohlcv.copy()
        ohlcv.columns = [c.lower() for c in ohlcv.columns]
        n = len(ohlcv)
        min_idx, max_idx = 50, n - 10

        max_losses: list[float] = []
        circuit_fired = 0
        final_equities: list[float] = []

        for seed in range(n_sims):
            rng = np.random.default_rng(seed)
            stressed = ohlcv.copy()
            crash_pct = float(rng.uniform(crash_range[0], crash_range[1]))
            points = rng.choice(
                range(min_idx, max_idx),
                size=min(n_injection_points, max_idx - min_idx),
                replace=False,
            )
            for pt in sorted(points):
                stressed = self.inject_crash(stressed, crash_pct=crash_pct, at_idx=int(pt))

            try:
                result = self.backtester.run(stressed, symbol)
                eq = result.equity_curve
                peak_dd = float((eq / eq.cummax() - 1).min())
                day_loss = float(result.returns.min()) * 100
                max_losses.append(day_loss)
                final_equities.append(float(eq.iloc[-1]))
                if abs(peak_dd) >= self.circuit_breaker_dd:
                    circuit_fired += 1
            except Exception:
                max_losses.append(-100.0)
                final_equities.append(0.0)
                circuit_fired += 1

        return {
            "n_simulations": n_sims,
            "mean_max_single_day_loss_pct": float(np.mean(max_losses)),
            "worst_single_day_loss_pct": float(np.min(max_losses)),
            "mean_final_equity": float(np.mean(final_equities)),
            "worst_final_equity": float(np.min(final_equities)),
            "circuit_breaker_fired_pct": circuit_fired / n_sims * 100,
            "circuit_breaker_threshold_dd_pct": self.circuit_breaker_dd * 100,
        }

    def run_gap_risk_analysis(
        self,
        ohlcv: pd.DataFrame,
        symbol: str = "SPY",
        atr_mults: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0),
        n_sims: int = 50,
    ) -> pd.DataFrame:
        """Overnight gaps of 2-5× ATR at random points."""
        rows = []
        ohlcv = ohlcv.copy()
        ohlcv.columns = [c.lower() for c in ohlcv.columns]
        n = len(ohlcv)

        for mult in atr_mults:
            expected_loss_pct = mult * 100 * 0.01  # rough proxy
            actual_losses = []
            for seed in range(n_sims):
                rng = np.random.default_rng(seed + int(mult * 10))
                stressed = ohlcv.copy()
                idx = int(rng.integers(50, n - 10))
                stressed = self.inject_overnight_gap(stressed, gap_atr_mult=mult, at_idx=idx)
                try:
                    result = self.backtester.run(stressed, symbol)
                    actual_losses.append(float(result.returns.min()) * 100)
                except Exception:
                    actual_losses.append(-99.0)

            rows.append(
                {
                    "ATR Multiple": mult,
                    "Expected Loss Proxy %": expected_loss_pct,
                    "Actual Mean Loss %": float(np.mean(actual_losses)),
                    "Actual Worst %": float(np.min(actual_losses)),
                    "Std %": float(np.std(actual_losses)),
                }
            )
        return pd.DataFrame(rows)

    def run_misclassification_test(
        self,
        ohlcv: pd.DataFrame,
        symbol: str = "SPY",
        n_shuffles: int = 5,
    ) -> dict[str, Any]:
        """
        Shuffle regime→strategy mapping to simulate HMM misclassification.
        Risk management / vol-tier sizing should limit damage.
        """
        baseline = self.backtester.run(ohlcv, symbol)
        baseline_dd = float(
            (baseline.equity_curve / baseline.equity_curve.cummax() - 1).min()
        )
        baseline_final = float(baseline.equity_curve.iloc[-1])

        shuffled_dds = []
        shuffled_finals = []
        blown_up = 0

        for seed in range(n_shuffles):
            result = self._backtest_with_shuffled_labels(ohlcv, symbol, seed)
            dd = float((result.equity_curve / result.equity_curve.cummax() - 1).min())
            final = float(result.equity_curve.iloc[-1])
            shuffled_dds.append(dd)
            shuffled_finals.append(final)
            if final < baseline_final * 0.25 or dd < -0.50:
                blown_up += 1

        return {
            "baseline_max_dd_pct": baseline_dd * 100,
            "baseline_final_equity": baseline_final,
            "shuffled_mean_max_dd_pct": float(np.mean(shuffled_dds)) * 100,
            "shuffled_worst_dd_pct": float(np.min(shuffled_dds)) * 100,
            "shuffled_mean_final_equity": float(np.mean(shuffled_finals)),
            "pct_runs_blown_up": blown_up / n_shuffles * 100,
            "risk_containment_ok": blown_up < n_shuffles * 0.5,
        }

    def _backtest_with_shuffled_labels(
        self, ohlcv: pd.DataFrame, symbol: str, seed: int
    ) -> BacktestResult:
        """Run backtest with randomly permuted state→label mapping."""
        from data.feature_engineering import FeatureEngineer

        fe = FeatureEngineer(config=config)
        features = fe.compute_features(ohlcv)
        config = copy.deepcopy(self.config)
        bt = Backtester(config)

        n = len(features)
        start = bt.train_window
        portfolio_cash = bt.initial_capital
        portfolio_shares = 0
        bars = []
        trades = []
        pending_target = None
        pending_meta: dict[str, Any] = {}

        while start < n:
            train_end = start
            test_end = min(start + bt.test_window, n)
            train_features = features.iloc[:train_end]
            if len(train_features) < bt.train_window:
                start += bt.step_size
                continue

            signal_gen = SignalGenerator(config)
            signal_gen.fit_hmm(train_features)

            # Permute expected_volatility → wrong vol-rank / strategy mapping
            rng = np.random.default_rng(seed)
            infos = signal_gen.hmm.get_regime_info()
            if isinstance(infos, dict) and len(infos) > 1:
                vols = [infos[s].expected_volatility for s in infos]
                rng.shuffle(vols)
                for sid, v in zip(sorted(infos.keys()), vols):
                    infos[sid].expected_volatility = v
                signal_gen.orchestrator.update_regime_infos(infos)

            signal_gen.hmm.reset_inference_state()
            price_idx = bt._align_prices(bt._normalize_ohlcv(ohlcv), features)

            for i in range(start, test_end):
                ts = features.index[i]
                row = price_idx.loc[ts]
                open_px, close_px = float(row["open"]), float(row["close"])

                if pending_target is not None:
                    eq = portfolio_cash + portfolio_shares * open_px
                    target_shares = int(eq * pending_target / open_px) if open_px > 0 else 0
                    delta = target_shares - portfolio_shares
                    portfolio_cash -= delta * open_px
                    portfolio_shares = target_shares
                    pending_target = None

                equity = portfolio_cash + portfolio_shares * close_px
                current_alloc = (portfolio_shares * close_px) / equity if equity > 0 else 0

                window_features = features.iloc[: i + 1]
                ohlcv_slice = ohlcv.loc[ohlcv.index <= ts]
                target, _strategy_target, meta, _regime_state = bt._target_allocation(
                    signal_gen, symbol, window_features, ohlcv_slice, current_alloc, equity
                )
                if abs(target - current_alloc) > bt.rebalance_threshold:
                    pending_target = target
                    pending_meta = meta

                bars.append(equity)

            start += bt.step_size

        idx = features.index[-len(bars) :][: len(bars)]
        equity_series = pd.Series(bars, index=idx[: len(bars)])
        return BacktestResult(
            symbol=symbol,
            equity_curve=equity_series,
            returns=equity_series.pct_change().fillna(0),
            allocations=pd.Series(0.0, index=equity_series.index),
            regimes=pd.Series("SHUFFLED", index=equity_series.index),
            confidence=pd.Series(0.5, index=equity_series.index),
            trades=trades,
        )

    def run_all(
        self,
        ohlcv: pd.DataFrame,
        symbol: str = "SPY",
        crash_sims: int = 20,
    ) -> dict[str, Any]:
        """Run full stress suite (reduced sims for speed)."""
        return {
            "crash_monte_carlo": self.run_crash_monte_carlo(
                ohlcv, symbol, n_sims=crash_sims
            ),
            "gap_risk": self.run_gap_risk_analysis(ohlcv, symbol, n_sims=10).to_dict(
                orient="records"
            ),
            "misclassification": self.run_misclassification_test(ohlcv, symbol),
        }
