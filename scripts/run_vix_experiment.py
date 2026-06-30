#!/usr/bin/env python3
"""
Baseline vs VIX-z-score regime experiment.

1. baseline_no_vix — 14-feature HMM, no VIX in regime classification
2. vix_zscore_regime — 15-feature HMM with vix_open_zscore observable

Writes:
  hmm_models/<experiment>/<SYMBOL>.pkl
  results/<experiment>/<SYMBOL>/summary_metrics.csv
  results/<experiment>/<SYMBOL>/benchmark_comparison.csv  (with --compare)
  results/<experiment>/experiment_summary.csv
"""

from __future__ import annotations

import argparse
import copy
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.backtester import Backtester
from backtest.data_loader import load_ohlcv
from backtest.performance import PerformanceAnalyzer
from core.hmm_engine import resolve_hmm_model_path
from core.regime_strategies import config_for_symbol, backtest_symbol_output_dir
from data.feature_engineering import FeatureEngineer, recommended_history_calendar_days
from data.vix_data import clear_vix_cache
from main import _train_symbol_hmm, load_config, setup_logger

DEFAULT_SYMBOLS = [
    "SPY",
    "QQQ",
    "VOO",
    "AAPL",
    "MU",
    "MSFT",
    "AMZN",
    "GOOGL",
    "NVDA",
    "META",
    "TSLA",
    "AMD",
]
DEFAULT_START = "2015-01-01"
DEFAULT_END = "2026-04-30"

EXPERIMENTS = {
    "baseline_no_vix": {"features.use_vix_regime": False},
    "vix_zscore_regime": {"features.use_vix_regime": True},
}


def apply_experiment(config: dict, experiment: str) -> dict:
    cfg = copy.deepcopy(config)
    cfg.setdefault("hmm", {})["experiment"] = experiment
    cfg.setdefault("backtest", {})["experiment"] = experiment
    patches = EXPERIMENTS[experiment]
    for key, value in patches.items():
        section, field = key.split(".", 1)
        cfg.setdefault(section, {})[field] = value
    cfg.setdefault("vix", {})["affects_allocation"] = False
    cfg.setdefault("vix", {})["affects_selection"] = False
    return cfg


def train_all(config: dict, symbols: list[str], logger) -> None:
    fe = FeatureEngineer(config=config)
    for sym in symbols:
        ohlcv = load_ohlcv(sym, config, start=None, end=None)
        path = resolve_hmm_model_path(sym, config, root=ROOT)
        _train_symbol_hmm(config, sym, ohlcv, fe, model_path=path, logger=logger)


def _benchmark_row_metrics(benchmarks: pd.DataFrame, label: str) -> dict[str, float | None]:
    row = benchmarks[benchmarks["Benchmark"] == label]
    if row.empty:
        return {"total_return_pct": None, "sharpe_ratio": None, "max_drawdown_pct": None}
    r = row.iloc[0]
    return {
        "total_return_pct": float(r["Total Return %"]) if pd.notna(r["Total Return %"]) else None,
        "sharpe_ratio": float(r["Sharpe"]) if pd.notna(r["Sharpe"]) else None,
        "max_drawdown_pct": float(r["Max DD %"]) if pd.notna(r["Max DD %"]) else None,
    }


def backtest_all(
    config: dict,
    symbols: list[str],
    start: str,
    end: str,
    logger,
    *,
    compare: bool = True,
    random_benchmark_seeds: int = 100,
) -> pd.DataFrame:
    bt_cfg = config.get("backtest", {})
    out_base = ROOT / bt_cfg.get("output_dir", "results")
    experiment = config.get("hmm", {}).get("experiment")
    if experiment:
        out_base = out_base / str(experiment)
    analyzer = PerformanceAnalyzer(risk_free_rate=bt_cfg.get("risk_free_rate", 0.045))
    rows: list[dict] = []

    for sym in symbols:
        logger.info("Backtest %s [%s]", sym, experiment)
        ohlcv = load_ohlcv(sym, config, start=start, end=end)
        if len(ohlcv) < config["hmm"].get("min_train_bars", 504) + 50:
            logger.error("Insufficient bars for %s (%d)", sym, len(ohlcv))
            continue
        symbol_config = config_for_symbol(config, sym)
        result = Backtester(symbol_config).run(ohlcv, sym)
        metrics = analyzer.analyze(result)
        benchmarks = None
        if compare:
            benchmarks = analyzer.run_benchmarks(
                ohlcv,
                result,
                symbol_config,
                n_random_seeds=random_benchmark_seeds,
            )
        sym_dir = backtest_symbol_output_dir(symbol_config, sym, out_base)
        analyzer.save_outputs(result, metrics, sym_dir, benchmarks=benchmarks)
        row: dict = {
            "experiment": experiment,
            "symbol": sym,
            "total_return_pct": metrics.get("total_return_pct"),
            "sharpe_ratio": metrics.get("sharpe_ratio"),
            "max_drawdown_pct": metrics.get("max_drawdown_pct"),
            "n_trades": metrics.get("total_trades"),
        }
        if benchmarks is not None:
            bh = _benchmark_row_metrics(benchmarks, "Buy & Hold")
            row["buyhold_return_pct"] = bh["total_return_pct"]
            row["buyhold_sharpe"] = bh["sharpe_ratio"]
            row["buyhold_max_dd_pct"] = bh["max_drawdown_pct"]
            if bh["total_return_pct"] is not None:
                row["return_vs_buyhold"] = row["total_return_pct"] - bh["total_return_pct"]
            if bh["sharpe_ratio"] is not None:
                row["sharpe_vs_buyhold"] = row["sharpe_ratio"] - bh["sharpe_ratio"]
        rows.append(row)
        if benchmarks is not None:
            bh_ret = row.get("buyhold_return_pct")
            logger.info(
                "%s | return=%.2f%% sharpe=%.3f | B&H return=%.2f%% sharpe=%.3f",
                sym,
                metrics.get("total_return_pct", 0),
                metrics.get("sharpe_ratio", 0),
                bh_ret or 0,
                row.get("buyhold_sharpe") or 0,
            )
        else:
            logger.info(
                "%s | return=%.2f%% sharpe=%.3f",
                sym,
                metrics.get("total_return_pct", 0),
                metrics.get("sharpe_ratio", 0),
            )
    return pd.DataFrame(rows)


def run_phase(
    base_config: dict,
    experiment: str,
    symbols: list[str],
    start: str,
    end: str,
    *,
    train: bool,
    backtest: bool,
    compare: bool = True,
    random_benchmark_seeds: int = 100,
) -> pd.DataFrame:
    clear_vix_cache()
    config = apply_experiment(base_config, experiment)
    logger = setup_logger()
    logger.info("=== Experiment: %s (use_vix_regime=%s) ===", experiment, config["features"]["use_vix_regime"])

    if train:
        train_all(config, symbols, logger)

    if backtest:
        return backtest_all(
            config,
            symbols,
            start,
            end,
            logger,
            compare=compare,
            random_benchmark_seeds=random_benchmark_seeds,
        )
    return pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="VIX regime ablation: baseline vs VIX z-score HMM")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "settings.yaml")
    parser.add_argument(
        "--only",
        choices=list(EXPERIMENTS.keys()) + ["both"],
        default="both",
        help="Run baseline, vix experiment, or both",
    )
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="Skip benchmark_comparison.csv (buy & hold, 200 SMA, random) per symbol",
    )
    parser.add_argument(
        "--random-benchmark-seeds",
        type=int,
        default=100,
        help="Random-allocation seeds for benchmark table (default: 100)",
    )
    args = parser.parse_args()

    base = load_config(args.config)
    summaries: list[pd.DataFrame] = []
    to_run = list(EXPERIMENTS.keys()) if args.only == "both" else [args.only]

    for exp in to_run:
        df = run_phase(
            base,
            exp,
            args.symbols,
            args.start,
            args.end,
            train=not args.skip_train,
            backtest=not args.skip_backtest,
            compare=not args.no_compare,
            random_benchmark_seeds=args.random_benchmark_seeds,
        )
        if not df.empty:
            summaries.append(df)
            if not args.no_compare:
                exp_dir = ROOT / "results" / exp
                df.to_csv(exp_dir / "experiment_summary.csv", index=False)

    if summaries:
        combined = pd.concat(summaries, ignore_index=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = ROOT / "results" / f"vix_experiment_comparison_{stamp}.csv"
        combined.to_csv(out, index=False)
        combined.to_csv(ROOT / "results" / "vix_experiment_comparison_latest.csv", index=False)
        print("\n=== Experiment comparison ===")
        print(combined.to_string(index=False))
        print(f"\nSaved: {out}")

        pivot = combined.pivot_table(
            index="symbol",
            columns="experiment",
            values=["total_return_pct", "sharpe_ratio"],
        )
        print("\n=== Pivot (return % / Sharpe) ===")
        print(pivot.to_string())


if __name__ == "__main__":
    main()
