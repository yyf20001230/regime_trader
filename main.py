#!/usr/bin/env python3
"""Regime Trader entry point and orchestration loop (live + research modes)."""

from __future__ import annotations

import argparse
import json
import signal as os_signal
import sys
import time
import traceback
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from queue import Queue, Empty
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.env_loader import bootstrap_env

if "pytest" not in sys.modules:
    bootstrap_env(ROOT)

from backtest.backtester import Backtester
from backtest.data_loader import load_ohlcv
from backtest.performance import PerformanceAnalyzer
from backtest.stress_test import StressTester
from broker.alpaca_client import AlpacaClient, AlpacaClientError
from broker.order_executor import OrderExecutor
from broker.position_tracker import PositionTracker
from core.hmm_engine import HMMEngine, RegimeState, resolve_hmm_model_path
from core.portfolio_allocator import PortfolioAllocator
from core.portfolio_universe import combined_universe
from core.regime_strategies import StrategyOrchestrator, backtest_symbol_output_dir, config_for_symbol
from core.signal_generator import SignalGenerator
from core.risk_manager import RiskManager
from core.symbol_selector import DailySelection, ScoredCandidate, SymbolSelector
from data.feature_engineering import FeatureEngineer, recommended_history_calendar_days
from data.market_data import MarketDataProvider
from monitoring.alerts import AlertManager
from monitoring.dashboard import Dashboard, DashboardState
from monitoring.logger import log_regime, log_trade, setup_logger, update_log_context


def load_config(path: Path | None = None) -> dict:
    config_path = path or ROOT / "config" / "settings.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def run_backtest(
    config: dict,
    symbols: list[str],
    start: str | None = None,
    end: str | None = None,
    compare: bool = False,
    csv_path: Path | None = None,
    output_dir: Path | None = None,
    *,
    use_risk_manager: bool | None = None,
) -> None:
    logger = setup_logger(config=config)
    bt_cfg = config.setdefault("backtest", {})
    if use_risk_manager is not None:
        bt_cfg["use_risk_manager"] = use_risk_manager
    out_base = Path(output_dir or bt_cfg.get("output_dir", ROOT / "results"))
    experiment = bt_cfg.get("experiment") or config.get("hmm", {}).get("experiment")
    if experiment and output_dir is None:
        out_base = out_base / str(experiment)
    analyzer = PerformanceAnalyzer(risk_free_rate=bt_cfg.get("risk_free_rate", 0.045))
    if bt_cfg.get("use_risk_manager"):
        logger.info("Risk manager enabled for backtest")

    for symbol in symbols:
        logger.info("Backtest %s | %s → %s", symbol, start or "earliest", end or "latest")
        ohlcv = load_ohlcv(symbol, config, start=start, end=end, csv_path=csv_path)

        if len(ohlcv) < config["hmm"].get("min_train_bars", 504) + 50:
            logger.error("Insufficient bars for %s (%d rows)", symbol, len(ohlcv))
            continue

        bt = Backtester(config)
        result = bt.run(ohlcv, symbol)
        metrics = analyzer.analyze(result)

        benchmarks = None
        if compare:
            benchmarks = analyzer.run_benchmarks(ohlcv, result, config)

        sym_dir = backtest_symbol_output_dir(config, symbol, out_base)
        analyzer.save_outputs(result, metrics, sym_dir, benchmarks)
        analyzer.print_report(metrics, benchmarks)

        logger.info("Results saved to %s (regime_plot.png, regime_history.csv)", sym_dir)


def run_portfolio_backtest(
    config: dict,
    symbols: list[str],
    start: str | None = None,
    end: str | None = None,
    compare: bool = False,
    csv_path: Path | None = None,
    output_dir: Path | None = None,
    *,
    label: str | None = None,
    use_risk_manager: bool | None = None,
) -> None:
    from backtest.portfolio_backtester import PortfolioBacktester, equal_weight_benchmark

    logger = setup_logger(config=config)
    bt_cfg = config.setdefault("backtest", {})
    if use_risk_manager is not None:
        bt_cfg["use_risk_manager"] = use_risk_manager
    if bt_cfg.get("use_risk_manager"):
        logger.info("Risk manager enabled for portfolio backtest")
    out_base = Path(output_dir or bt_cfg.get("output_dir", ROOT / "results"))
    experiment = bt_cfg.get("experiment") or config.get("hmm", {}).get("experiment")
    if experiment and output_dir is None:
        out_base = out_base / str(experiment)
    portfolio_label = label or "portfolio"
    logger.info(
        "Portfolio backtest %s | symbols=%s | %s → %s",
        portfolio_label,
        symbols,
        start or "earliest",
        end or "latest",
    )

    ohlcv_map: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = load_ohlcv(sym, config, start=start, end=end, csv_path=csv_path)
        if len(df) < config["hmm"].get("min_train_bars", 504) + 50:
            logger.error("Insufficient bars for %s (%d rows)", sym, len(df))
            continue
        ohlcv_map[sym] = df

    if len(ohlcv_map) < 2:
        logger.error("Portfolio backtest requires at least 2 symbols with data")
        return

    bt = PortfolioBacktester(config)
    result = bt.run(ohlcv_map, label=portfolio_label, symbols=list(ohlcv_map.keys()))
    analyzer = PerformanceAnalyzer(risk_free_rate=bt_cfg.get("risk_free_rate", 0.045))
    metrics = analyzer.analyze(result.to_backtest_result())

    benchmarks = None
    if compare:
        capital = float(bt_cfg.get("initial_capital", 100_000))
        ew = equal_weight_benchmark(
            ohlcv_map, result.equity_curve.index, result.symbols, capital
        )
        ew_ret = ew.pct_change().fillna(0)
        ew_metrics = {
            "Benchmark": "Equal-Weight B&H",
            "Total Return %": (ew.iloc[-1] / ew.iloc[0] - 1) * 100,
            "Sharpe": analyzer._sharpe(ew_ret),
        }
        strat = {
            "Benchmark": "Regime Portfolio",
            "Total Return %": metrics["total_return_pct"],
            "Sharpe": metrics["sharpe_ratio"],
        }
        benchmarks = pd.DataFrame([ew_metrics, strat])

    out_dir = out_base / portfolio_label
    out_dir.mkdir(parents=True, exist_ok=True)
    result.equity_curve.to_frame("equity").to_csv(out_dir / "equity_curve.csv")
    result.weight_history.to_csv(out_dir / "weight_history.csv")
    if result.trades:
        pd.DataFrame([vars(t) for t in result.trades]).to_csv(
            out_dir / "trade_log.csv", index=False
        )
    pd.Series({k: v for k, v in metrics.items() if not isinstance(v, pd.DataFrame)}).to_csv(
        out_dir / "summary_metrics.csv"
    )
    if benchmarks is not None:
        benchmarks.to_csv(out_dir / "benchmark_comparison.csv", index=False)

    analyzer.print_report(metrics, benchmarks)
    logger.info("Portfolio results saved to %s", out_dir)


def run_stress_test(
    config: dict,
    symbols: list[str],
    start: str | None = None,
    end: str | None = None,
    csv_path: Path | None = None,
) -> None:
    from rich.console import Console
    from rich.table import Table

    logger = setup_logger(config=config)
    console = Console()
    tester = StressTester(config)

    for symbol in symbols:
        logger.info("Stress test %s", symbol)
        ohlcv = load_ohlcv(symbol, config, start=start, end=end, csv_path=csv_path)
        results = tester.run_all(ohlcv, symbol, crash_sims=min(30, tester.n_crash_sims))

        table = Table(title=f"Stress Test — {symbol}")
        table.add_column("Test")
        table.add_column("Metric")
        table.add_column("Value", justify="right")

        crash = results["crash_monte_carlo"]
        for k, v in crash.items():
            table.add_row("Crash MC", k, f"{v:.2f}" if isinstance(v, float) else str(v))

        for row in results["gap_risk"]:
            table.add_row(
                "Gap Risk",
                f"ATR {row['ATR Multiple']}×",
                f"mean {row['Actual Mean Loss %']:.2f}%",
            )

        misc = results["misclassification"]
        for k, v in misc.items():
            table.add_row("Misclassification", k, str(v))

        console.print(table)


class LiveOrchestrator:
    """Main live-trading loop: data feed → features → HMM → strategy → risk → orders."""

    def __init__(
        self,
        config: dict[str, Any],
        symbols: list[str],
        *,
        dry_run: bool = False,
        wait_if_closed: bool = False,
        bar_timeframe: str = "5Min",
        model_path: Path | None = None,
        snapshot_path: Path | None = None,
        dashboard_path: Path | None = None,
    ) -> None:
        self.config = config
        self.symbols = symbols
        self.dry_run = dry_run
        self.wait_if_closed = wait_if_closed
        self.bar_timeframe = bar_timeframe
        self.model_path_override = model_path
        self.snapshot_path = snapshot_path or (ROOT / "state_snapshot.json")
        self._dashboard_path = dashboard_path or (ROOT / "dashboard_state.json")
        self._per_symbol_hmm = bool(config.get("hmm", {}).get("per_symbol", True))

        self.logger = setup_logger(config=config)
        self.alerts = AlertManager(config)
        self._dashboard_refresh = float(
            config.get("monitoring", {}).get("dashboard_refresh_seconds", 5)
        )
        self._feed_stale_seconds = int(
            config.get("monitoring", {}).get("feed_stale_seconds", 180)
        )

        self.client = AlpacaClient.from_config(config)
        self.risk = RiskManager(config)
        self.positions = PositionTracker(
            self.client, risk_manager=self.risk, config=config
        )
        self.executor = OrderExecutor(self.client, config)
        self.data = MarketDataProvider(self.client, config)
        self.fe = FeatureEngineer(config=config)
        self.signal_gen = SignalGenerator(config, hmm_engine=HMMEngine(config), risk_manager=self.risk)
        self.selector = SymbolSelector(config)
        self.allocator = PortfolioAllocator(config)

        self._stop = False
        self._signals: list[dict[str, Any]] = []
        self._latest_regime: str = "unknown"
        self._previous_regime: str = "unknown"
        self._regime_probability: float = 0.0
        self._regime_stability_bars: int = 0
        self._api_latency_ms: float = 0.0
        self._signals_paused: bool = False
        self._feed_was_healthy: bool = True
        self._last_dashboard_refresh: float = 0.0
        self._bar_queue: Queue[dict[str, Any]] = Queue()
        self._minute_cache: dict[str, pd.DataFrame] = {}
        self._ohlcv: dict[str, pd.DataFrame] = {}
        self._hmm_by_symbol: dict[str, HMMEngine] = {}
        self._last_weekly_train: datetime | None = None
        self._selection_date: date | None = None
        self._daily_selection: DailySelection | None = None
        self._allowed_symbols: set[str] = set()
        self._portfolio_targets: dict[str, float] = {}
        self._orchestrator_by_symbol: dict[str, StrategyOrchestrator] = {}
        self._fe_by_symbol: dict[str, FeatureEngineer] = {}

    # ------------------------------- lifecycle
    def startup(self) -> None:
        acct = self.client.get_account()
        equity = float(acct.get("equity", 0.0))
        self.risk.circuit_breaker.update(equity, hmm_regime=self._latest_regime)
        self._update_log_context(acct)
        self.logger.info(
            "Connected | mode=%s equity=%.2f buying_power=%.2f status=%s",
            "paper" if self.client.paper else "LIVE",
            acct.get("equity", 0.0),
            acct.get("buying_power", 0.0),
            acct.get("status", ""),
        )

        if not self._wait_for_market_open_if_needed():
            self._refresh_dashboard_state(force=True)
            return

        # Sync positions + seed risk state.
        self.positions.startup()
        self.positions.refresh()

        # Recover local state if present (best-effort).
        self._load_snapshot_if_present()

        # Load historical bars and ensure HMM is available.
        self._prime_history()
        self._ensure_hmm()
        self._log_portfolio_config()

        # Start WebSocket feeds.
        self._start_feeds()

        self._refresh_daily_selection(date.today())

        self._print_system_state()
        self._refresh_dashboard_state(force=True)
        self.logger.info("System online")

    def _update_log_context(self, account: dict[str, Any] | None = None) -> None:
        acct = account or self.client.get_account()
        pos = self.positions.summary()
        day_start = getattr(self.positions, "_day_start_equity", 0.0) or 0.0
        equity = float(acct.get("equity", 0.0))
        daily_pnl = equity - day_start if day_start > 0 else 0.0
        update_log_context(
            regime=self._latest_regime,
            probability=self._regime_probability,
            equity=equity,
            positions=int(pos.get("open_positions", 0)),
            daily_pnl=daily_pnl,
        )
        if day_start > 0:
            self.alerts.large_pnl((equity - day_start) / day_start)

    def run_forever(self) -> None:
        try:
            self.startup()
            while not self._stop:
                try:
                    bar = self._bar_queue.get(timeout=1.0)
                except Empty:
                    continue
                self._on_bar_close(bar)
        except KeyboardInterrupt:
            self.logger.info("KeyboardInterrupt received")
        except Exception:
            self._handle_unhandled_exception()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self.logger.info("Shutdown: stopping data feeds")
        try:
            self.data.stop_stream()
        except Exception:
            pass
        try:
            self.positions.stop_trade_stream()
        except Exception:
            pass

        # Never close positions here — stops remain at broker.
        self._save_snapshot()
        self._print_session_summary()

    def request_stop(self) -> None:
        self._stop = True

    # ------------------------------- startup helpers
    def _fe_for_symbol(self, sym: str) -> FeatureEngineer:
        if sym not in self._fe_by_symbol:
            self._fe_by_symbol[sym] = FeatureEngineer(
                config=config_for_symbol(self.config, sym)
            )
        return self._fe_by_symbol[sym]

    def _log_portfolio_config(self) -> None:
        """Log portfolio/ETF mode and trading mode at startup."""
        paper = bool(self.config.get("broker", {}).get("paper_trading", True))
        if self.dry_run:
            self.logger.info("Dry-run mode — no orders will be sent")
        elif not paper:
            self.logger.warning("*** LIVE TRADING — paper_trading is FALSE in settings.yaml ***")

        pf = self.config.get("portfolio", {})
        etf = pf.get("etf_mode", {})
        etfs = pf.get("etf_symbols", [])
        self.logger.info(
            "Portfolio config | symbols=%d max_exposure=%.0f%% realloc=%.2f "
            "etf_mode=%s max_etf_names=%s etf_cap=%.0f%% etfs=%s",
            len(self.symbols),
            float(pf.get("max_exposure", 0.8)) * 100,
            float(pf.get("reallocation_threshold", 0.03)),
            etf.get("enabled", True),
            etf.get("max_etf_names", 2),
            float(etf.get("max_etf_exposure", 0.25)) * 100,
            ",".join(etfs),
        )

    def _wait_for_market_open_if_needed(self) -> bool:
        if self.client.is_market_open():
            return True
        msg = "Market closed"
        if not self.wait_if_closed:
            self.logger.warning("%s — exiting (use --wait-market-open to wait)", msg)
            return False
        self.logger.warning("%s — waiting for open", msg)
        while not self._stop:
            self._refresh_dashboard_state(force=True)
            clock = self.client.get_clock()
            if clock.get("is_open"):
                return True
            time.sleep(30)
        return False

    def _prime_history(self) -> None:
        min_bars = int(self.config.get("hmm", {}).get("min_train_bars", 504))
        lookback = recommended_history_calendar_days(min_bars)
        for sym in self.symbols:
            df = self.data.fetch_history(sym, lookback_days=lookback)
            self._ohlcv[sym] = df
            self._minute_cache[sym] = pd.DataFrame(columns=df.columns)

    def _hmm_model_path(self, symbol: str | None = None) -> Path:
        if not self._per_symbol_hmm:
            return self.model_path_override or resolve_hmm_model_path(
                None, self.config, root=ROOT
            )
        sym = symbol or self.symbols[0]
        if self.model_path_override is not None:
            if self.model_path_override.is_dir():
                return self.model_path_override / f"{sym.upper()}.pkl"
            return self.model_path_override
        return resolve_hmm_model_path(sym, self.config, root=ROOT)

    def _ensure_hmm(self) -> None:
        now = datetime.now(timezone.utc)
        stale_days = 7

        if self._per_symbol_hmm:
            for sym in self.symbols:
                self._ensure_hmm_for_symbol(sym, now, stale_days)
            if self._hmm_by_symbol:
                self._activate_hmm(self.symbols[0])
            return

        path = self._hmm_model_path()
        must_retrain = True
        if path.exists():
            age = now - datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            must_retrain = age > timedelta(days=stale_days)
            if not must_retrain:
                try:
                    self.signal_gen.hmm.load_model(path)
                    self._hmm_by_symbol[self.symbols[0]] = self.signal_gen.hmm
                    self._last_weekly_train = now - age
                    self.logger.info("Loaded shared HMM from %s (age=%s)", path, age)
                    return
                except Exception as e:
                    self.logger.warning("Failed loading HMM model (%s); will retrain", e)
                    must_retrain = True

        if must_retrain:
            self._train_hmm(now)

    def _ensure_hmm_for_symbol(
        self, sym: str, now: datetime, stale_days: int
    ) -> None:
        path = self._hmm_model_path(sym)
        if path.exists():
            age = now - datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            if age <= timedelta(days=stale_days):
                try:
                    engine = HMMEngine(self.config)
                    engine.load_model(path)
                    self._hmm_by_symbol[sym] = engine
                    self.logger.info("Loaded HMM for %s from %s (age=%s)", sym, path, age)
                    if self._last_weekly_train is None:
                        self._last_weekly_train = now - age
                    return
                except Exception as e:
                    self.logger.warning("Failed loading HMM for %s (%s); will retrain", sym, e)

        self._train_hmm(now, symbol=sym)

    def _activate_hmm(self, sym: str) -> None:
        engine = self._hmm_by_symbol.get(sym)
        if engine is None:
            raise KeyError(f"No HMM loaded for {sym}")
        self.signal_gen.hmm = engine
        infos = engine.get_regime_info()
        if isinstance(infos, dict):
            self.signal_gen.orchestrator.update_regime_infos(infos)

    def _train_hmm(self, now: datetime | None = None, *, symbol: str | None = None) -> None:
        now = now or datetime.now(timezone.utc)
        targets = [symbol] if symbol else (
            self.symbols if self._per_symbol_hmm else [self.symbols[0]]
        )

        for sym in targets:
            ohlcv = self._ohlcv.get(sym)
            if ohlcv is None or ohlcv.empty:
                raise RuntimeError(f"No history available for HMM training ({sym})")
            features = self._fe_for_symbol(sym).compute_features(ohlcv)
            min_bars = int(self.config.get("hmm", {}).get("min_train_bars", 504))
            if len(features) < min_bars:
                raise RuntimeError(
                    f"Insufficient bars for HMM training on {sym} ({len(features)})"
                )

            engine = self._hmm_by_symbol.get(sym) or HMMEngine(self.config)
            engine.fit(features)
            path = self._hmm_model_path(sym if self._per_symbol_hmm else None)
            engine.save_model(path)
            self._hmm_by_symbol[sym] = engine
            self.logger.info("Trained and saved HMM for %s to %s", sym, path)

        self._last_weekly_train = now
        self._activate_hmm(targets[0])
        self.alerts.hmm_retrained(", ".join(targets))

    def _start_feeds(self) -> None:
        # Quotes for spread checks (risk layer).
        try:
            self.data.subscribe_quotes(self.symbols, self._on_quote)
        except Exception as e:
            self.logger.warning("Quote stream not started: %s", e)

        # Bars: subscribe to 1-min and aggregate to 5-min close events by default.
        try:
            self.data.subscribe_bars(self.symbols, "1Min", self._on_minute_bar)
        except Exception as e:
            self.logger.warning("Bar stream not started: %s", e)

    def _print_system_state(self) -> None:
        acct = self.client.get_account()
        pos = self.positions.summary()
        targets = {
            k: round(v, 4)
            for k, v in self._portfolio_targets.items()
            if v > 0
        }
        self.logger.info(
            "State | equity=%.2f cash=%.2f exposure=%.2f positions=%d",
            acct.get("equity", 0.0),
            acct.get("cash", 0.0),
            pos.get("exposure", 0.0),
            pos.get("open_positions", 0),
        )
        if self._daily_selection:
            self.logger.info(
                "Selection | buy=%s sell=%s targets=%s",
                self._daily_selection.symbols_to_buy,
                self._daily_selection.symbols_to_sell,
                targets,
            )

    # ------------------------------- streaming callbacks
    def _on_quote(self, quote: dict[str, Any]) -> None:
        # MarketDataProvider already caches latest quotes; no action needed here.
        _ = quote

    def _on_minute_bar(self, bar: dict[str, Any]) -> None:
        """Aggregate minute bars into 5-minute bar close events."""
        sym = bar.get("symbol")
        ts = bar.get("timestamp")
        if not sym or ts is None:
            return

        ts = pd.Timestamp(ts)
        # Keep minute cache as DataFrame, resample to desired timeframe.
        row = pd.DataFrame(
            {
                "open": [bar["open"]],
                "high": [bar["high"]],
                "low": [bar["low"]],
                "close": [bar["close"]],
                "volume": [bar["volume"]],
            },
            index=[ts],
        )
        cache = self._minute_cache.get(sym)
        if cache is None or cache.empty:
            cache = row
        else:
            cache = pd.concat([cache, row]).sort_index()
            cache = cache[~cache.index.duplicated(keep="last")]

        # Keep the last ~2 days of minute bars to cap memory.
        cutoff = ts - pd.Timedelta(days=2)
        cache = cache.loc[cache.index >= cutoff]
        self._minute_cache[sym] = cache

        tf = self.bar_timeframe.lower()
        if tf in ("5min", "5m", "5"):
            rule = "5min"
        elif tf in ("1min", "1m", "1"):
            rule = "1min"
        else:
            rule = "5min"

        ohlc = cache.resample(rule, label="right", closed="right").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna()
        if ohlc.empty:
            return

        last_ts = ohlc.index[-1]
        # Push only when a new resampled bar completes (monotonic).
        existing = self._ohlcv.get(sym)
        if existing is None or existing.empty or last_ts > existing.index.max():
            out = ohlc.iloc[-1].to_dict()
            out["symbol"] = sym
            out["timestamp"] = last_ts
            self._bar_queue.put(out)

    # ------------------------------- symbol evaluation & daily selection
    def _append_bar(self, sym: str, bar: dict[str, Any]) -> pd.DataFrame:
        ts = pd.Timestamp(bar["timestamp"])
        row = pd.DataFrame(
            {
                "open": [bar["open"]],
                "high": [bar["high"]],
                "low": [bar["low"]],
                "close": [bar["close"]],
                "volume": [bar["volume"]],
            },
            index=[ts],
        )
        df = self._ohlcv.get(sym)
        if df is None or df.empty:
            df = row
        else:
            df = pd.concat([df, row]).sort_index()
            df = df[~df.index.duplicated(keep="last")]
        self._ohlcv[sym] = df
        return df

    def _latest_price(self, sym: str) -> float:
        df = self._ohlcv.get(sym)
        if df is not None and not df.empty:
            return float(df["close"].iloc[-1])
        quote = self.data.get_latest_quote(sym)
        if quote and quote.get("bid") and quote.get("ask"):
            return float((quote["bid"] + quote["ask"]) / 2)
        return 0.0

    def _infer_regime(
        self, sym: str, df: pd.DataFrame
    ) -> tuple[RegimeState, float, bool]:
        """Return (regime_state, flicker_rate, uncertainty)."""
        self._activate_hmm(sym)
        self.signal_gen.hmm.reset_inference_state()
        try:
            features = self._fe_for_symbol(sym).compute_features(df)
        except Exception as e:
            self.alerts.send("warning", f"Features failed {sym}: {e}", "features")
            raise

        if features.empty:
            raise ValueError(f"No features for {sym}")

        try:
            regime_state = self.signal_gen.hmm.predict_regime_filtered(features)
        except Exception as e:
            self.alerts.send("warning", f"HMM failed {sym}: {e}", "hmm_infer")
            regime_state = RegimeState(
                label=self._latest_regime if self._latest_regime != "unknown" else "UNKNOWN",
                state_id=-1,
                probability=0.0,
                state_probabilities={},
                timestamp=datetime.now(timezone.utc),
                is_confirmed=False,
                consecutive_bars=0,
            )

        self._regime_probability = float(regime_state.probability)
        self._regime_stability_bars = int(regime_state.consecutive_bars)

        flicker_changes = self.signal_gen.hmm.get_regime_flicker_rate()
        flicker_rate = flicker_changes / max(1, self.signal_gen.hmm.flicker_window)
        if flicker_rate >= self.risk.flicker_rate_threshold:
            self.alerts.flicker_exceeded(flicker_rate, self.risk.flicker_rate_threshold)
        uncertainty = (
            (not regime_state.is_confirmed)
            or regime_state.is_flickering
            or flicker_rate >= self.risk.flicker_rate_threshold
        )
        return regime_state, flicker_rate, uncertainty

    def _orchestrator_for_symbol(self, sym: str) -> StrategyOrchestrator:
        if sym not in self._orchestrator_by_symbol:
            self._orchestrator_by_symbol[sym] = StrategyOrchestrator(
                config_for_symbol(self.config, sym)
            )
        return self._orchestrator_by_symbol[sym]

    def _evaluate_symbol(self, sym: str) -> ScoredCandidate:
        df = self._ohlcv.get(sym)
        if df is None or df.empty or len(df) < 50:
            return ScoredCandidate(symbol=sym, score=0.0)

        try:
            regime_state, flicker_rate, uncertainty = self._infer_regime(sym, df)
        except (ValueError, Exception):
            return ScoredCandidate(symbol=sym, score=0.0)

        current_weight = self.positions.get_weight(sym)
        strategy_signal = self._orchestrator_for_symbol(sym).generate_signal(
            sym,
            df,
            regime_state,
            is_flickering=regime_state.is_flickering,
            current_weight=current_weight,
        )
        return self.selector.build_candidate(
            sym,
            df,
            regime_state,
            strategy_signal,
            uncertainty=uncertainty,
        )

    def _build_portfolio_state(
        self,
        regime_state: RegimeState,
        flicker_rate: float,
        uncertainty: bool,
    ) -> Any:
        quotes = {s: (self.data.get_latest_quote(s) or {}) for s in self.symbols}
        returns_history = {
            s: self._ohlcv[s]["close"]
            for s in self.symbols
            if s in self._ohlcv and "close" in self._ohlcv[s]
        }
        return self.positions.build_portfolio_state(
            flicker_rate=flicker_rate,
            is_regime_uncertain=uncertainty,
            is_low_vol_regime=(
                regime_state.vol_tier.value == "calm"
                if hasattr(regime_state, "vol_tier")
                else False
            ),
            quotes=quotes,
            returns_history=returns_history,
        )

    def _refresh_daily_selection(self, trade_date: date) -> None:
        """Score full universe; keep top-N; exit names that dropped out."""
        self.risk.reset_daily_counters()
        self.logger.info("Refreshing daily symbol selection for %s", trade_date)
        self.positions.refresh()

        if (
            self._last_weekly_train
            and datetime.now(timezone.utc) - self._last_weekly_train > timedelta(days=7)
        ):
            try:
                self.logger.info("Weekly retrain due; retraining HMM")
                self._train_hmm()
            except Exception as e:
                self.alerts.send("warning", f"Weekly retrain failed: {e}", "hmm_retrain")

        candidates = [self._evaluate_symbol(sym) for sym in self.symbols]
        held = [s for s, p in self.positions.positions.items() if p.qty > 0]
        selection = self.selector.build_daily_selection(candidates, held)
        current_weights = {s: self.positions.get_weight(s) for s in self.symbols}

        winner_candidates = [
            c for c in selection.candidates if c.symbol in selection.selected_symbols
        ]
        plan = self.allocator.compute_targets(
            winner_candidates,
            current_weights,
            symbols_to_flatten=selection.symbols_to_sell,
        )
        selection.target_weights = plan.target_weights

        self._daily_selection = selection
        self._portfolio_targets = dict(plan.target_weights)
        self._allowed_symbols = set(selection.symbols_to_buy)
        self._selection_date = trade_date

        if selection.selected_symbols:
            top = selection.candidates[0]
            if top.regime_state:
                new_regime = top.regime_state.label
                self.alerts.regime_change(self._previous_regime, new_regime)
                if self._previous_regime != new_regime:
                    log_regime(
                        self.logger,
                        f"Regime change {self._previous_regime} -> {new_regime}",
                        symbol=top.symbol,
                    )
                self._previous_regime = self._latest_regime
                self._latest_regime = new_regime
                self._regime_probability = float(top.regime_state.probability)
                self._regime_stability_bars = int(top.regime_state.consecutive_bars)
                self.positions.set_regime(new_regime)

        for sym in selection.symbols_to_sell:
            self._flatten_symbol(sym, reason="selection_exit")

        self.logger.info(
            "Portfolio targets | buy=%s sell=%s weights=%s",
            selection.symbols_to_buy,
            selection.symbols_to_sell,
            {k: round(v, 4) for k, v in plan.target_weights.items() if v > 0},
        )

        self._signals = [
            {
                "symbol": c.symbol,
                "action": (
                    "buy"
                    if c.symbol in selection.symbols_to_buy
                    else "sell"
                    if c.symbol in selection.symbols_to_sell
                    else "ranked"
                ),
                "score": round(c.score, 4),
                "rank": c.rank,
                "target_weight": round(
                    plan.target_weights.get(c.symbol, 0.0), 4
                ),
            }
            for c in selection.candidates[:10]
        ]
        self._save_snapshot()

    def _flatten_symbol(self, sym: str, *, reason: str = "not_in_top_n") -> None:
        pos = self.positions.positions.get(sym)
        if not pos or pos.qty <= 0:
            return
        price = self._latest_price(sym)
        if price <= 0:
            self.logger.warning("Cannot flatten %s — no price", sym)
            return
        acct = self.client.get_account()
        equity = float(acct.get("portfolio_value", acct.get("equity", 0.0)) or 0.0)
        self.logger.info("Exit (%s) | %s qty=%.2f", reason, sym, pos.qty)
        if self.dry_run:
            return
        self.executor.submit_target_weight_order(
            sym, 0.0, pos.qty, price, equity, signal=None, risk_decision=None
        )
        self.risk.record_trade(sym, "sell")

    def _execute_trade_for_symbol(
        self,
        sym: str,
        price: float,
        candidate: ScoredCandidate | None = None,
    ) -> None:
        """Risk-check and rebalance a symbol in today's top-N."""
        if candidate is None:
            candidate = self._evaluate_symbol(sym)
        if sym not in self._allowed_symbols:
            return
        if candidate.strategy_signal is None or candidate.regime_state is None:
            return

        portfolio_target = float(self._portfolio_targets.get(sym, 0.0))

        regime_state = candidate.regime_state
        strategy_signal = candidate.strategy_signal
        strategy_signal.position_size_pct = min(
            portfolio_target,
            float(self.config.get("risk", {}).get("max_single_position", 0.15)),
        )
        strategy_signal.leverage = 1.0
        flicker_changes = self.signal_gen.hmm.get_regime_flicker_rate()
        flicker_rate = flicker_changes / max(1, self.signal_gen.hmm.flicker_window)
        uncertainty = (
            (not regime_state.is_confirmed)
            or regime_state.is_flickering
            or flicker_rate >= self.risk.flicker_rate_threshold
        )

        try:
            portfolio_state = self._build_portfolio_state(
                regime_state, flicker_rate, uncertainty
            )
        except Exception as e:
            self.alerts.send("warning", f"Portfolio state failed: {e}", "portfolio_state")
            return

        decision = self.risk.validate_signal(strategy_signal, portfolio_state)
        candidate.risk_decision = decision
        if not decision.approved:
            self.logger.info(
                "Signal rejected | %s reason=%s score=%.3f",
                sym,
                decision.rejection_reason,
                candidate.score,
            )
            return

        if decision.modifications:
            self.logger.info(
                "Signal modified | %s modifications=%s score=%.3f",
                sym,
                decision.modifications,
                candidate.score,
            )

        sig = decision.modified_signal
        assert sig is not None
        target_weight = float(sig.position_size_pct)
        current_weight = self.positions.get_weight(sym)
        if abs(target_weight - current_weight) <= self.allocator.reallocation_threshold:
            return

        pos = self.positions.positions.get(sym)
        current_qty = float(pos.qty) if pos else 0.0
        acct = self.client.get_account()
        equity = float(acct.get("portfolio_value", acct.get("equity", 0.0)) or 0.0)

        self._signals = [
            {
                "symbol": sym,
                "action": "target",
                "target_weight": target_weight,
                "score": round(candidate.score, 4),
                "rank": candidate.rank,
                "leverage": sig.leverage,
                "regime": regime_state.label,
            }
        ]

        if self.dry_run:
            self.logger.info(
                "Dry-run | %s score=%.3f target=%.3f lev=%.2f",
                sym,
                candidate.score,
                target_weight,
                sig.leverage,
            )
            return

        cb = portfolio_state.circuit_breaker_status
        if cb.close_all_positions:
            self.logger.warning("Circuit breaker requires closing all positions")
            self.alerts.circuit_breaker("close_all_positions")
            self.executor.close_all_positions(cancel_orders=True)
            return
        if cb.trading_halted:
            self.alerts.circuit_breaker("trading_halted")

        result = self.executor.submit_target_weight_order(
            sym,
            target_weight * sig.leverage,
            current_qty,
            price,
            equity,
            signal=sig,
            risk_decision=decision,
        )
        if result is not None:
            log_trade(
                self.logger,
                f"Order submitted | {sym} side={result.side} qty={result.qty}",
                symbol=sym,
                action=result.side,
            )
            self.risk.record_trade(sym, "buy" if result.side == "buy" else "sell")
            if sig.stop_loss and pos:
                if pos.stop_level is None:
                    pos.stop_level = sig.stop_loss
                elif sig.stop_loss > pos.stop_level:
                    self.executor.modify_stop(
                        sym, sig.stop_loss, pos.stop_level, side="long"
                    )
                    pos.stop_level = sig.stop_loss

    def _check_feed_health(self) -> bool:
        healthy = self.data.is_feed_healthy(self._feed_stale_seconds)
        if not healthy and self._feed_was_healthy:
            self._signals_paused = True
            self.alerts.data_feed_down()
            self.logger.warning("Data feed stale — pausing new signals (stops remain active)")
        elif healthy and not self._feed_was_healthy:
            self._signals_paused = False
            self.logger.info("Data feed restored — resuming signals")
        self._feed_was_healthy = healthy
        return healthy

    def _refresh_dashboard_state(self, *, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_dashboard_refresh < self._dashboard_refresh:
            return
        self._last_dashboard_refresh = now

        try:
            t0 = time.perf_counter()
            acct = self.client.get_account()
            self._api_latency_ms = (time.perf_counter() - t0) * 1000
        except AlpacaClientError as e:
            self.alerts.api_lost(str(e))
            self._api_latency_ms = 0.0
            acct = {"equity": 0.0, "cash": 0.0}

        pos_summary = self.positions.summary()
        day_start = getattr(self.positions, "_day_start_equity", 0.0) or 0.0
        equity = float(acct.get("equity", 0.0))
        daily_pnl = equity - day_start if day_start > 0 else 0.0
        daily_pnl_pct = daily_pnl / day_start if day_start > 0 else 0.0
        cb = self.risk.circuit_breaker.check()

        hmm_age_days = 0.0
        if self._last_weekly_train:
            hmm_age_days = (
                datetime.now(timezone.utc) - self._last_weekly_train
            ).total_seconds() / 86400

        positions = []
        for sym, pos in self.positions.positions.items():
            pl_pct = (
                (pos.current_price - pos.avg_entry) / pos.avg_entry * 100
                if pos.avg_entry > 0
                else 0.0
            )
            hours = pos.holding_period_days * 24
            positions.append(
                {
                    "symbol": sym,
                    "qty": pos.qty,
                    "price": pos.current_price,
                    "pl_pct": pl_pct,
                    "stop": pos.stop_level or 0.0,
                    "holding_hours": hours,
                }
            )

        signals = [
            {
                "time": datetime.now(timezone.utc).strftime("%H:%M"),
                "symbol": s.get("symbol", ""),
                "action": s.get("action", ""),
                "detail": (
                    f"target={s.get('target_weight', 0):.0%}"
                    if s.get("target_weight") is not None
                    else f"score={s.get('score', 0):.3f}"
                ),
            }
            for s in self._signals[:5]
        ]

        state = DashboardState(
            regime=self._latest_regime,
            regime_probability=self._regime_probability,
            stability_bars=self._regime_stability_bars,
            flicker_count=self.signal_gen.hmm.get_regime_flicker_rate()
            if self.signal_gen.hmm
            else 0,
            flicker_window=self.signal_gen.hmm.flicker_window
            if self.signal_gen.hmm
            else 20,
            equity=equity,
            daily_pnl=daily_pnl,
            daily_pnl_pct=daily_pnl_pct,
            allocation_pct=float(pos_summary.get("exposure", 0.0)),
            leverage=float(self.config.get("risk", {}).get("max_leverage", 1.0)),
            positions=positions,
            signals=signals,
            daily_dd_pct=abs(min(0.0, daily_pnl_pct)),
            daily_dd_limit=float(
                self.config.get("risk", {}).get("circuit_breaker", {}).get(
                    "daily_dd_halt", 0.03
                )
            ),
            peak_dd_pct=abs(float(getattr(cb, "drawdown_from_peak_pct", 0.0) or 0.0)),
            peak_dd_limit=float(
                self.config.get("risk", {}).get("circuit_breaker", {}).get(
                    "max_dd_from_peak", 0.10
                )
            ),
            data_ok=self.data.is_feed_healthy(self._feed_stale_seconds),
            api_ok=self._api_latency_ms > 0,
            api_latency_ms=self._api_latency_ms,
            hmm_age_days=hmm_age_days,
            paper=bool(self.config.get("broker", {}).get("paper_trading", True)),
            signals_paused=self._signals_paused,
        )
        Dashboard.save_state(self._dashboard_path, state)
        self._update_log_context(acct)

    # ------------------------------- per-bar processing
    def _on_bar_close(self, bar: dict[str, Any]) -> None:
        sym = str(bar["symbol"])
        ts = pd.Timestamp(bar["timestamp"])
        trade_date = ts.date()

        df = self._append_bar(sym, bar)
        self._check_feed_health()
        self._refresh_dashboard_state()

        if self._selection_date != trade_date:
            self._refresh_daily_selection(trade_date)

        if self._signals_paused or sym not in self._allowed_symbols:
            return

        price = float(bar["close"])
        candidate = None
        if self._daily_selection:
            for c in self._daily_selection.candidates:
                if c.symbol == sym:
                    candidate = c
                    break

        self._execute_trade_for_symbol(sym, price, candidate=candidate)

        if int(time.time()) % 60 == 0:
            self._save_snapshot()

    # ------------------------------- persistence
    def _load_snapshot_if_present(self) -> None:
        if not self.snapshot_path.exists():
            return
        try:
            payload = json.loads(self.snapshot_path.read_text())
            ohlcv = payload.get("ohlcv", {})
            for sym, rows in ohlcv.items():
                df = pd.DataFrame(rows)
                if not df.empty and "timestamp" in df.columns:
                    df["timestamp"] = pd.to_datetime(df["timestamp"])
                    df = df.set_index("timestamp").sort_index()
                    self._ohlcv[sym] = df[["open", "high", "low", "close", "volume"]]
            self._latest_regime = payload.get("latest_regime", self._latest_regime)
            sel = payload.get("daily_selection", {})
            if sel:
                self._selection_date = date.fromisoformat(sel["trade_date"])
                self._allowed_symbols = set(
                    sel.get("symbols_to_buy", sel.get("selected_symbols", []))
                )
                self._portfolio_targets = {
                    k: float(v) for k, v in sel.get("target_weights", {}).items()
                }
            self.logger.info("Recovered state from %s", self.snapshot_path)
        except Exception as e:
            self.logger.warning("Failed to load snapshot: %s", e)

    def _save_snapshot(self) -> None:
        try:
            out: dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "symbols": list(self.symbols),
                "latest_regime": self._latest_regime,
                "daily_selection": {
                    "trade_date": (
                        self._selection_date.isoformat()
                        if self._selection_date
                        else date.today().isoformat()
                    ),
                    "symbols_to_buy": (
                        self._daily_selection.symbols_to_buy
                        if self._daily_selection
                        else sorted(self._allowed_symbols)
                    ),
                    "symbols_to_sell": (
                        self._daily_selection.symbols_to_sell
                        if self._daily_selection
                        else []
                    ),
                    "target_weights": self._portfolio_targets,
                    "scores": (
                        self._daily_selection.scores_by_symbol
                        if self._daily_selection
                        else {}
                    ),
                },
                "ohlcv": {},
            }
            for sym, df in self._ohlcv.items():
                tail = df.tail(500).copy()
                tail = tail.reset_index().rename(columns={"index": "timestamp"})
                tail["timestamp"] = tail["timestamp"].astype(str)
                out["ohlcv"][sym] = tail.to_dict(orient="records")
            self.snapshot_path.write_text(json.dumps(out, indent=2))
        except Exception as e:
            self.logger.warning("Snapshot save failed: %s", e)

    # ------------------------------- errors / reporting
    def _handle_unhandled_exception(self) -> None:
        tb = traceback.format_exc()
        self.logger.error("Unhandled exception:\n%s", tb)
        self._save_snapshot()
        self.alerts.send("critical", "Unhandled exception; state saved", "unhandled")

    def _print_session_summary(self) -> None:
        try:
            acct = self.client.get_account()
            self.logger.info(
                "Session summary | equity=%.2f positions=%d regime=%s",
                acct.get("equity", 0.0),
                self.positions.open_count,
                self._latest_regime,
            )
        except Exception:
            pass


def run_dashboard(
    config: dict,
    *,
    dashboard_state_path: Path | None = None,
) -> None:
    logger = setup_logger(config=config)
    client = AlpacaClient.from_config(config)
    positions = PositionTracker(client, config=config)
    refresh = config.get("monitoring", {}).get("dashboard_refresh_seconds", 5)
    state_path = dashboard_state_path or (ROOT / "dashboard_state.json")
    risk_cfg = config.get("risk", {})
    cb_cfg = risk_cfg.get("circuit_breaker", {})

    def data_fn() -> DashboardState:
        cached = Dashboard.load_state(state_path)
        try:
            t0 = time.perf_counter()
            account = client.get_account()
            latency = (time.perf_counter() - t0) * 1000
        except AlpacaClientError:
            account = {"equity": 0.0, "cash": 0.0}
            latency = 0.0

        pos_map = positions.refresh()
        day_start = getattr(positions, "_day_start_equity", 0.0) or 0.0
        equity = float(account.get("equity", 0.0))
        daily_pnl = equity - day_start if day_start > 0 else 0.0
        daily_pnl_pct = daily_pnl / day_start if day_start > 0 else 0.0

        live_positions = []
        for sym, pos in pos_map.items():
            pl_pct = (
                (pos.current_price - pos.avg_entry) / pos.avg_entry * 100
                if pos.avg_entry > 0
                else 0.0
            )
            live_positions.append(
                {
                    "symbol": sym,
                    "qty": pos.qty,
                    "price": pos.current_price,
                    "pl_pct": pl_pct,
                    "stop": pos.stop_level or 0.0,
                    "holding_hours": pos.holding_period_days * 24,
                }
            )

        if cached is not None:
            cached.equity = equity
            cached.daily_pnl = daily_pnl
            cached.daily_pnl_pct = daily_pnl_pct
            cached.positions = live_positions or cached.positions
            cached.api_latency_ms = latency
            cached.api_ok = latency > 0
            cached.paper = bool(config.get("broker", {}).get("paper_trading", True))
            return cached

        return DashboardState(
            regime="unknown",
            equity=equity,
            daily_pnl=daily_pnl,
            daily_pnl_pct=daily_pnl_pct,
            allocation_pct=sum(abs(p.weight) for p in pos_map.values()),
            leverage=float(risk_cfg.get("max_leverage", 1.0)),
            positions=live_positions,
            daily_dd_pct=abs(min(0.0, daily_pnl_pct)),
            daily_dd_limit=float(cb_cfg.get("daily_dd_halt", 0.03)),
            peak_dd_limit=float(cb_cfg.get("max_dd_from_peak", 0.10)),
            api_latency_ms=latency,
            api_ok=latency > 0,
            paper=bool(config.get("broker", {}).get("paper_trading", True)),
        )

    logger.info("Starting dashboard (Ctrl+C to stop)")
    Dashboard(refresh_seconds=refresh).run_live(data_fn)


def _train_symbol_hmm(
    config: dict,
    symbol: str,
    ohlcv: pd.DataFrame,
    fe: FeatureEngineer,
    *,
    model_path: Path,
    logger: Any,
) -> None:
    min_bars = int(config.get("hmm", {}).get("min_train_bars", 504))
    features = fe.compute_features(ohlcv)
    if len(features) < min_bars:
        raise RuntimeError(
            f"Insufficient feature rows for {symbol}: got {len(features)}, need {min_bars}. "
            f"Raw OHLCV bars={len(ohlcv)}."
        )
    hmm = HMMEngine(config)
    hmm.fit(features)
    hmm.save_model(model_path)
    logger.info("Trained %s HMM -> %s (%d regimes)", symbol, model_path, hmm.metadata.n_regimes if hmm.metadata else 0)


def run_train_only(config: dict, symbols: list[str], model_path: Path | None = None) -> None:
    logger = setup_logger(config=config)
    client = AlpacaClient.from_config(config)
    data = MarketDataProvider(client, config)
    fe = FeatureEngineer(config=config)
    per_symbol = bool(config.get("hmm", {}).get("per_symbol", True))
    min_bars = int(config.get("hmm", {}).get("min_train_bars", 504))
    lookback = recommended_history_calendar_days(min_bars)

    targets = symbols if per_symbol else [symbols[0]]
    if not per_symbol and len(symbols) > 1:
        logger.warning(
            "hmm.per_symbol=false — training shared model on %s only (ignoring others)",
            targets[0],
        )

    for sym in targets:
        ohlcv = data.fetch_history(sym, lookback_days=lookback)
        features = fe.compute_features(ohlcv)
        if len(features) < min_bars:
            lookback = int(lookback * 1.5)
            logger.warning(
                "%s: only %d feature rows (need %d); refetching %d calendar days",
                sym,
                len(features),
                min_bars,
                lookback,
            )
            ohlcv = data.fetch_history(sym, lookback_days=lookback)

        path = (
            model_path
            if model_path is not None and len(targets) == 1
            else resolve_hmm_model_path(sym if per_symbol else None, config, root=ROOT)
        )
        _train_symbol_hmm(config, sym, ohlcv, fe, model_path=path, logger=logger)

    logger.info("Train-only complete | %d model(s) saved", len(targets))


def main() -> None:
    parser = argparse.ArgumentParser(description="Regime Trader")
    parser.add_argument(
        "mode",
        choices=["backtest", "portfolio-backtest", "live", "dashboard", "train-only"],
        help="Run mode",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Symbol(s) e.g. SPY QQQ",
    )
    parser.add_argument("--symbol", default=None, help="Single symbol (alias)")
    parser.add_argument("--start", default=None, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="End date YYYY-MM-DD")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run benchmark comparisons (buy-hold, SMA200, random)",
    )
    parser.add_argument(
        "--use-risk-manager",
        action="store_true",
        help="Apply risk manager (position limits, circuit breakers) during backtest",
    )
    parser.add_argument(
        "--stress-test",
        action="store_true",
        help="Run stress tests instead of standard backtest",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Backtest results directory (default: backtest.output_dir in config)",
    )
    parser.add_argument("--config", type=Path, default=None, help="Settings YAML path")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Alpaca credentials .env (default: .env or REGIME_TRADER_ENV_FILE)",
    )
    parser.add_argument(
        "--snapshot-path",
        type=Path,
        default=None,
        help="Live state snapshot JSON (default: state_snapshot.json)",
    )
    parser.add_argument(
        "--dashboard-state-path",
        type=Path,
        default=None,
        help="Dashboard state JSON (default: dashboard_state.json)",
    )
    parser.add_argument("--csv", type=Path, default=None, help="OHLCV CSV path")
    parser.add_argument(
        "--portfolio-label",
        default=None,
        help="Label for portfolio backtest output folder (default: portfolio)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Live mode without orders")
    parser.add_argument(
        "--wait-market-open",
        action="store_true",
        help="Live mode: wait until market open instead of exiting",
    )
    parser.add_argument(
        "--bar-timeframe",
        default="5Min",
        help="Live mode bar timeframe (default 5Min; uses 1Min WS and aggregates)",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to persisted HMM model (default: models/hmm/<SYMBOL>.pkl when per_symbol=true)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.mode in ("portfolio-backtest", "live") and not args.symbols and not args.symbol:
        symbols = combined_universe(config)
    else:
        symbols = args.symbols or ([args.symbol] if args.symbol else ["SPY"])

    if args.mode == "backtest":
        if args.stress_test:
            run_stress_test(config, symbols, args.start, args.end, args.csv)
        else:
            run_backtest(
                config,
                symbols,
                start=args.start,
                end=args.end,
                compare=args.compare,
                csv_path=args.csv,
                output_dir=args.output_dir,
                use_risk_manager=True if args.use_risk_manager else None,
            )
    elif args.mode == "portfolio-backtest":
        run_portfolio_backtest(
            config,
            symbols,
            start=args.start,
            end=args.end,
            compare=args.compare,
            csv_path=args.csv,
            output_dir=args.output_dir,
            label=args.portfolio_label or "combined",
            use_risk_manager=True if args.use_risk_manager else None,
        )
    elif args.mode == "live":
        orchestrator = LiveOrchestrator(
            config,
            symbols,
            dry_run=args.dry_run,
            wait_if_closed=args.wait_market_open,
            bar_timeframe=args.bar_timeframe,
            model_path=args.model_path,
            snapshot_path=args.snapshot_path,
            dashboard_path=args.dashboard_state_path,
        )

        def _sig_handler(_sig, _frame):
            orchestrator.logger.info("Signal received; shutting down")
            orchestrator.request_stop()

        os_signal.signal(os_signal.SIGINT, _sig_handler)
        os_signal.signal(os_signal.SIGTERM, _sig_handler)
        orchestrator.run_forever()
    elif args.mode == "dashboard":
        run_dashboard(config, dashboard_state_path=args.dashboard_state_path)
    elif args.mode == "train-only":
        run_train_only(config, symbols, model_path=args.model_path)


if __name__ == "__main__":
    main()
