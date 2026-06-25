#!/usr/bin/env python3
"""
Per-symbol improved policy experiment vs prior baselines.

Policies (see core/symbol_policy.py):
  - Baseline HMM: SPY, VOO, MSFT, NVDA, GOOGL, AMD
  - VIX HMM: QQQ, AAPL, META, TSLA
  - Trend-follow floor: MU, TSLA, META, AMZN
  - Wider rebalance + confirmed-regime + stop exits on high-beta names

Outputs:
  hmm_models/improved_per_symbol_v1/<SYMBOL>.pkl
  results/improved_per_symbol_v1/<SYMBOL>/benchmark_comparison.csv
"""

from __future__ import annotations

import argparse
import copy
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.symbol_policy import (
    BASELINE_HMM_SYMBOLS,
    TREND_FOLLOW_SYMBOLS,
    VIX_HMM_SYMBOLS,
    build_symbol_override,
)
from scripts.run_vix_experiment import (  # noqa: E402
    DEFAULT_END,
    DEFAULT_START,
    DEFAULT_SYMBOLS,
    backtest_all,
    train_all,
)
from data.vix_data import clear_vix_cache
from main import load_config, setup_logger

EXPERIMENT_NAME = "improved_per_symbol_v1"


def apply_improved_policy(config: dict) -> dict:
    cfg = copy.deepcopy(config)
    cfg.setdefault("hmm", {})["experiment"] = EXPERIMENT_NAME
    cfg.setdefault("backtest", {})["experiment"] = EXPERIMENT_NAME
    cfg.setdefault("features", {})["use_vix_regime"] = False
    cfg.setdefault("vix", {})["affects_allocation"] = False
    cfg.setdefault("vix", {})["affects_selection"] = False

    overrides = cfg.setdefault("strategy", {}).setdefault("symbol_overrides", {})
    for sym in DEFAULT_SYMBOLS:
        overrides[sym.upper()] = {
            **overrides.get(sym.upper(), {}),
            **build_symbol_override(sym),
        }
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Improved per-symbol policy experiment")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "settings.yaml")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--random-benchmark-seeds", type=int, default=100)
    args = parser.parse_args()

    base = apply_improved_policy(load_config(args.config))
    logger = setup_logger()
    logger.info("=== Experiment: %s ===", EXPERIMENT_NAME)
    logger.info("Baseline HMM: %s", sorted(BASELINE_HMM_SYMBOLS))
    logger.info("VIX HMM: %s", sorted(VIX_HMM_SYMBOLS))
    logger.info("Trend-follow: %s", sorted(TREND_FOLLOW_SYMBOLS))

    clear_vix_cache()
    if not args.skip_train:
        train_all(base, args.symbols, logger)

    if not args.skip_backtest:
        df = backtest_all(
            base,
            args.symbols,
            args.start,
            args.end,
            logger,
            compare=not args.no_compare,
            random_benchmark_seeds=args.random_benchmark_seeds,
        )
        if not df.empty:
            out_dir = ROOT / "results" / EXPERIMENT_NAME
            out_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_dir / "experiment_summary.csv", index=False)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            combined_path = ROOT / "results" / f"{EXPERIMENT_NAME}_comparison_{stamp}.csv"
            df.to_csv(combined_path, index=False)
            df.to_csv(ROOT / "results" / f"{EXPERIMENT_NAME}_comparison_latest.csv", index=False)
            print("\n=== Improved policy results ===")
            print(df.to_string(index=False))
            print(f"\nSaved: {combined_path}")


if __name__ == "__main__":
    main()
