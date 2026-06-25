"""Performance metrics, benchmarks, and Rich terminal reporting."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from backtest.backtester import BacktestResult, Backtester
from data.feature_engineering import FeatureEngineer


class PerformanceAnalyzer:
    """Computes allocation backtest metrics and benchmark comparisons."""

    def __init__(
        self,
        risk_free_rate: float = 0.045,
        periods_per_year: int = 252,
    ) -> None:
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year
        self.console = Console()

    def analyze(self, result: BacktestResult) -> dict[str, Any]:
        """Full metric suite for a backtest result."""
        equity = result.equity_curve
        returns = result.returns.dropna()
        if len(returns) < 2:
            return {"error": "insufficient data"}

        n_years = len(returns) / self.periods_per_year
        total_return = equity.iloc[-1] / equity.iloc[0] - 1
        cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / max(n_years, 1e-9)) - 1

        ann_vol = returns.std() * math.sqrt(self.periods_per_year)
        sharpe = self._sharpe(returns)
        sortino = self._sortino(returns)
        max_dd, max_dd_days = self._max_drawdown(equity)
        calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

        trade_metrics = self._trade_metrics(result)
        regime_table = self.regime_table(result)
        confidence_table = self.confidence_table(result)
        worst_case = self.worst_case_metrics(returns, equity)

        return {
            "total_return_pct": total_return * 100,
            "cagr_pct": cagr * 100,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "max_drawdown_pct": max_dd * 100,
            "max_drawdown_days": max_dd_days,
            "annualized_volatility_pct": ann_vol * 100,
            **trade_metrics,
            "regime_table": regime_table,
            "confidence_table": confidence_table,
            "worst_case": worst_case,
            "num_bars": len(returns),
            "final_equity": float(equity.iloc[-1]),
        }

    def regime_table(self, result: BacktestResult) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "return": result.returns,
                "regime": result.regimes,
                "allocation": result.allocations,
            }
        )
        rows = []
        for regime, grp in df.groupby("regime"):
            r = grp["return"]
            trades = self._regime_trades(result, str(regime))
            trade_pnls = [t.equity_after for t in trades] if trades else []
            win_rate = 0.0
            avg_pnl = 0.0
            if len(trades) >= 2:
                pnls = []
                for i in range(1, len(trades)):
                    pnls.append(trades[i].equity_after - trades[i - 1].equity_after)
                if pnls:
                    wins = sum(1 for p in pnls if p > 0)
                    win_rate = wins / len(pnls)
                    avg_pnl = float(np.mean(pnls))

            contrib = float(r.sum())
            rows.append(
                {
                    "Regime": regime,
                    "% Time In": len(grp) / len(df) * 100,
                    "Return Contribution": contrib,
                    "Avg Trade P&L": avg_pnl,
                    "Win Rate": win_rate * 100,
                    "Sharpe": self._sharpe(r) if r.std() > 0 else 0.0,
                }
            )
        return pd.DataFrame(rows)

    def confidence_table(self, result: BacktestResult) -> pd.DataFrame:
        buckets = [
            ("< 50%", 0.0, 0.50),
            ("50-60%", 0.50, 0.60),
            ("60-70%", 0.60, 0.70),
            ("70%+", 0.70, 1.01),
        ]
        rows = []
        for label, lo, hi in buckets:
            mask = (result.confidence >= lo) & (result.confidence < hi)
            if not mask.any():
                continue
            r = result.returns[mask]
            trades = [t for t in result.trades if lo <= t.confidence < hi]
            pnls = self._trade_pnls_from_equity(result, trades)
            win_rate = sum(1 for p in pnls if p > 0) / len(pnls) if pnls else 0.0
            rows.append(
                {
                    "Confidence": label,
                    "Trades": len(trades),
                    "Sharpe": self._sharpe(r) if r.std() > 0 else 0.0,
                    "Win Rate": win_rate * 100,
                    "Avg P&L": float(np.mean(pnls)) if pnls else 0.0,
                }
            )
        return pd.DataFrame(rows)

    def run_benchmarks(
        self,
        ohlcv: pd.DataFrame,
        result: BacktestResult,
        config: dict[str, Any],
        n_random_seeds: int = 100,
    ) -> pd.DataFrame:
        """Buy-hold, 200 SMA trend, random allocation baseline."""
        ohlcv = ohlcv.copy()
        ohlcv.columns = [c.lower() for c in ohlcv.columns]
        # Align prices to the backtest's equity index.
        #
        # Alpaca daily bars may be timestamped (timezone and/or time-of-day) differently
        # than the backtest index (which is derived from feature timestamps). A plain
        # `reindex(idx)` can therefore miss almost all rows, and `ffill()` then produces
        # a misleading benchmark series.
        idx = pd.DatetimeIndex(result.equity_curve.index)
        idx_norm = idx.tz_convert(None) if idx.tz is not None else idx
        idx_norm = idx_norm.normalize()

        bars_idx = pd.DatetimeIndex(ohlcv.index)
        bars_idx = bars_idx.tz_convert(None) if bars_idx.tz is not None else bars_idx
        ohlcv.index = bars_idx.normalize()
        ohlcv = ohlcv[~ohlcv.index.duplicated(keep="last")].sort_index()

        full_close = ohlcv["close"]
        prices = full_close.reindex(idx_norm, method="ffill").bfill()
        prices.index = idx_norm

        rows = []

        # Buy and hold
        bh_returns = prices.pct_change().fillna(0)
        bh_equity = (1 + bh_returns).cumprod() * self._initial_capital(config)
        rows.append(self._benchmark_row("Buy & Hold", bh_equity, bh_returns))

        # 200 SMA trend — compute SMA on full history, then align to OOS window
        sma200 = full_close.rolling(200).mean().reindex(idx_norm, method="ffill")
        trend_alloc = (prices > sma200).astype(float)
        trend_returns = trend_alloc.shift(1).fillna(0) * bh_returns
        trend_equity = (1 + trend_returns).cumprod() * self._initial_capital(config)
        rows.append(self._benchmark_row("200 SMA Trend", trend_equity, trend_returns))

        # Strategy
        rows.append(
            self._benchmark_row(
                "Regime Strategy",
                result.equity_curve,
                result.returns,
            )
        )

        # Random allocation baseline
        bt = Backtester(config)
        random_sharpes = []
        for seed in range(n_random_seeds):
            rng = np.random.default_rng(seed)
            random_result = self._random_allocation_backtest(ohlcv, bt, rng, idx)
            random_sharpes.append(self._sharpe(random_result.returns))

        rows.append(
            {
                "Benchmark": "Random Allocation",
                "Total Return %": np.nan,
                "CAGR %": np.nan,
                "Sharpe": float(np.mean(random_sharpes)),
                "Max DD %": np.nan,
                "Calmar": np.nan,
                "Note": f"mean/std Sharpe over {n_random_seeds} seeds: "
                f"{np.mean(random_sharpes):.2f} / {np.std(random_sharpes):.2f}",
            }
        )

        return pd.DataFrame(rows)

    def worst_case_metrics(
        self, returns: pd.Series, equity: pd.Series
    ) -> dict[str, float]:
        worst_day = float(returns.min()) * 100
        weekly = returns.resample("W").sum()
        monthly = returns.resample("ME").sum()
        worst_week = float(weekly.min()) * 100 if len(weekly) else 0.0
        worst_month = float(monthly.min()) * 100 if len(monthly) else 0.0

        losses = (returns < 0).astype(int)
        max_consec = 0
        streak = 0
        for v in losses:
            if v:
                streak += 1
                max_consec = max(max_consec, streak)
            else:
                streak = 0

        underwater = self._longest_underwater(equity)
        return {
            "worst_day_pct": worst_day,
            "worst_week_pct": worst_week,
            "worst_month_pct": worst_month,
            "max_consecutive_loss_days": max_consec,
            "longest_underwater_days": underwater,
        }

    def print_report(
        self,
        metrics: dict[str, Any],
        benchmarks: pd.DataFrame | None = None,
    ) -> None:
        if "error" in metrics:
            self.console.print(f"[red]{metrics['error']}[/]")
            return

        core = Table(title="Core Performance", show_header=True)
        core.add_column("Metric")
        core.add_column("Value", justify="right")
        for k, v in [
            ("Total Return", f"{metrics['total_return_pct']:.2f}%"),
            ("CAGR", f"{metrics['cagr_pct']:.2f}%"),
            ("Sharpe", f"{metrics['sharpe_ratio']:.2f}"),
            ("Sortino", f"{metrics['sortino_ratio']:.2f}"),
            ("Calmar", f"{metrics['calmar_ratio']:.2f}"),
            ("Max Drawdown", f"{metrics['max_drawdown_pct']:.2f}% ({metrics['max_drawdown_days']} days)"),
            ("Total Rebalances", str(metrics.get("total_trades", 0))),
            ("Profit Factor", f"{metrics.get('profit_factor', 0):.2f}"),
            ("Final Equity", f"${metrics['final_equity']:,.2f}"),
        ]:
            core.add_row(k, v)
        self.console.print(core)

        if isinstance(metrics.get("regime_table"), pd.DataFrame) and not metrics["regime_table"].empty:
            self._print_df_table(metrics["regime_table"], "Regime-Specific Performance")

        if isinstance(metrics.get("confidence_table"), pd.DataFrame) and not metrics["confidence_table"].empty:
            self._print_df_table(metrics["confidence_table"], "Confidence-Bucketed Performance")

        wc = metrics.get("worst_case", {})
        if wc:
            wc_table = Table(title="Worst Case", show_header=True)
            wc_table.add_column("Metric")
            wc_table.add_column("Value", justify="right")
            for k, v in wc.items():
                wc_table.add_row(k.replace("_", " ").title(), f"{v:.2f}")
            self.console.print(wc_table)

        if benchmarks is not None and not benchmarks.empty:
            self._print_df_table(benchmarks, "Benchmark Comparison")

    def save_outputs(
        self,
        result: BacktestResult,
        metrics: dict[str, Any],
        output_dir: str | Path,
        benchmarks: pd.DataFrame | None = None,
    ) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        dfs = result.to_dataframes()
        dfs["equity_curve"].to_csv(out / "equity_curve.csv")
        dfs["regime_history"].to_csv(out / "regime_history.csv")
        if not dfs["trade_log"].empty:
            dfs["trade_log"].to_csv(out / "trade_log.csv", index=False)

        if benchmarks is not None:
            benchmarks.to_csv(out / "benchmark_comparison.csv", index=False)

        summary = {k: v for k, v in metrics.items() if not isinstance(v, pd.DataFrame)}
        pd.Series(summary).to_csv(out / "summary_metrics.csv")
        if isinstance(metrics.get("regime_table"), pd.DataFrame):
            metrics["regime_table"].to_csv(out / "regime_performance.csv", index=False)
        if isinstance(metrics.get("confidence_table"), pd.DataFrame):
            metrics["confidence_table"].to_csv(out / "confidence_buckets.csv", index=False)

        try:
            from backtest.regime_plot import save_regime_price_plot

            plot_path = save_regime_price_plot(result, out / "regime_plot.png")
            if plot_path is not None:
                import logging

                logging.getLogger(__name__).info("Saved regime plot to %s", plot_path)
        except ImportError:
            import logging

            logging.getLogger(__name__).warning(
                "matplotlib not installed; skipping regime_plot.png"
            )

        return out

    # ------------------------------------------------------------------ helpers
    def _sharpe(self, returns: pd.Series) -> float:
        if returns.std() == 0:
            return 0.0
        ann = returns.mean() * self.periods_per_year
        vol = returns.std() * math.sqrt(self.periods_per_year)
        return (ann - self.risk_free_rate) / vol

    def _sortino(self, returns: pd.Series) -> float:
        downside = returns[returns < 0]
        if len(downside) == 0 or downside.std() == 0:
            return 0.0
        ann = returns.mean() * self.periods_per_year
        dvol = downside.std() * math.sqrt(self.periods_per_year)
        return (ann - self.risk_free_rate) / dvol

    def _max_drawdown(self, equity: pd.Series) -> tuple[float, int]:
        cummax = equity.cummax()
        dd = (equity - cummax) / cummax
        max_dd = float(dd.min())
        duration = 0
        max_dur = 0
        for d in dd:
            if d < 0:
                duration += 1
                max_dur = max(max_dur, duration)
            else:
                duration = 0
        return max_dd, max_dur

    def _trade_metrics(self, result: BacktestResult) -> dict[str, Any]:
        trades = result.trades
        if not trades:
            return {
                "total_trades": 0,
                "win_rate_pct": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "profit_factor": 0.0,
                "avg_holding_period_days": 0.0,
            }

        pnls = self._trade_pnls_from_equity(result, trades)
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        win_rate = len(wins) / len(pnls) if pnls else 0.0
        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        pf = gross_win / gross_loss if gross_loss > 0 else float("inf")

        holding = self._avg_holding_period(result)

        return {
            "total_trades": len(trades),
            "win_rate_pct": win_rate * 100,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": pf,
            "avg_holding_period_days": holding,
        }

    def _trade_pnls_from_equity(
        self, result: BacktestResult, trades: list
    ) -> list[float]:
        if not trades:
            return []
        pnls: list[float] = []
        for i, t in enumerate(trades):
            if i == 0:
                idx = result.equity_curve.index.get_indexer([t.date], method="pad")[0]
                prev_eq = (
                    float(result.equity_curve.iloc[max(0, idx - 1)])
                    if idx >= 0
                    else float(result.equity_curve.iloc[0])
                )
            else:
                prev_eq = trades[i - 1].equity_after
            pnls.append(t.equity_after - prev_eq)
        return pnls

    def _avg_holding_period(self, result: BacktestResult) -> float:
        if len(result.trades) < 2:
            return 0.0
        gaps = []
        dates = [t.date for t in result.trades]
        for i in range(1, len(dates)):
            gaps.append((dates[i] - dates[i - 1]).days)
        return float(np.mean(gaps)) if gaps else 0.0

    def _regime_trades(self, result: BacktestResult, regime: str) -> list:
        return [t for t in result.trades if t.regime == regime]

    def _benchmark_row(
        self, name: str, equity: pd.Series, returns: pd.Series
    ) -> dict[str, Any]:
        n_years = len(returns) / self.periods_per_year
        total_ret = equity.iloc[-1] / equity.iloc[0] - 1
        cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / max(n_years, 1e-9)) - 1
        max_dd, _ = self._max_drawdown(equity)
        calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
        return {
            "Benchmark": name,
            "Total Return %": total_ret * 100,
            "CAGR %": cagr * 100,
            "Sharpe": self._sharpe(returns),
            "Max DD %": max_dd * 100,
            "Calmar": calmar,
            "Note": "",
        }

    def _random_allocation_backtest(
        self,
        ohlcv: pd.DataFrame,
        bt: Backtester,
        rng: np.random.Generator,
        index: pd.DatetimeIndex,
    ) -> BacktestResult:
        """Random allocation changes at similar frequency to strategy."""
        prices = ohlcv.reindex(index)["close"].ffill()
        capital = bt.initial_capital
        cash = capital
        shares = 0
        alloc = 0.0
        equity_vals = []
        allocs = [0.25, 0.60, 0.95, 1.1875]
        rebalance_every = max(5, len(index) // max(len(bt.config.get("backtest", {})), 1))

        for i, (ts, px) in enumerate(prices.items()):
            eq = cash + shares * px
            if i > 0 and i % rebalance_every == 0:
                target = float(rng.choice(allocs))
                if abs(target - alloc) > bt.rebalance_threshold:
                    target_shares = int(eq * target / px)
                    delta = target_shares - shares
                    cash -= delta * px
                    shares = target_shares
                    alloc = target
            equity_vals.append(cash + shares * px)

        equity_series = pd.Series(equity_vals, index=index)
        return BacktestResult(
            symbol="RANDOM",
            equity_curve=equity_series,
            returns=equity_series.pct_change().fillna(0),
            allocations=pd.Series(0.0, index=index),
            regimes=pd.Series("RANDOM", index=index),
            confidence=pd.Series(0.5, index=index),
        )

    def _longest_underwater(self, equity: pd.Series) -> int:
        cummax = equity.cummax()
        underwater = equity < cummax
        duration = 0
        max_dur = 0
        for u in underwater:
            if u:
                duration += 1
                max_dur = max(max_dur, duration)
            else:
                duration = 0
        return max_dur

    def _print_df_table(self, df: pd.DataFrame, title: str) -> None:
        table = Table(title=title, show_header=True)
        for col in df.columns:
            table.add_column(str(col))
        for _, row in df.iterrows():
            table.add_row(*[f"{v:.2f}" if isinstance(v, float) else str(v) for v in row])
        self.console.print(table)

    @staticmethod
    def _initial_capital(config: dict[str, Any]) -> float:
        return float(config.get("backtest", {}).get("initial_capital", 100_000))
