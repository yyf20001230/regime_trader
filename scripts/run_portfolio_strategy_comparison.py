#!/usr/bin/env python3
"""
Portfolio backtests: risk manager on vs off, vs equal-weight B&H and prior single-name experiments.

Outputs:
  results/portfolio_comparison/portfolio_risk_manager/
  results/portfolio_comparison/portfolio_no_risk/
  results/portfolio_comparison/strategy_comparison.csv
"""

from __future__ import annotations

import copy
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.data_loader import load_ohlcv
from backtest.performance import PerformanceAnalyzer
from backtest.portfolio_backtester import PortfolioBacktester, equal_weight_benchmark
from core.portfolio_universe import combined_universe
from core.symbol_policy import build_symbol_override
from monitoring.logger import setup_logger

START, END = "2015-01-01", "2026-04-30"


def load_cfg() -> dict:
    with open(ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def apply_improved_policy(config: dict) -> dict:
    cfg = copy.deepcopy(config)
    overrides = cfg.setdefault("strategy", {}).setdefault("symbol_overrides", {})
    for sym in combined_universe(cfg):
        overrides[sym.upper()] = {
            **overrides.get(sym.upper(), {}),
            **build_symbol_override(sym),
        }
    cfg.setdefault("backtest", {})["use_stop_exits"] = True
    return cfg


def run_portfolio(
    cfg: dict,
    *,
    use_risk_manager: bool,
    label: str,
    walk_forward: bool,
) -> dict:
    cfg = copy.deepcopy(cfg)
    bt = cfg.setdefault("backtest", {})
    bt["use_risk_manager"] = use_risk_manager
    bt["use_stop_exits"] = True
    bt["portfolio_walk_forward"] = walk_forward
    symbols = combined_universe(cfg)
    logger = setup_logger()
    logger.info(
        "Portfolio %s | risk=%s walk_forward=%s | %d symbols",
        label,
        use_risk_manager,
        walk_forward,
        len(symbols),
    )

    ohlcv = {}
    for s in symbols:
        df = load_ohlcv(s, cfg, start=START, end=END)
        if len(df) < cfg["hmm"].get("min_train_bars", 504) + 50:
            logger.warning("Skip %s: only %d bars", s, len(df))
            continue
        ohlcv[s] = df
    symbols = list(ohlcv.keys())

    result = PortfolioBacktester(cfg).run(ohlcv, label=label, symbols=symbols)
    analyzer = PerformanceAnalyzer(risk_free_rate=bt.get("risk_free_rate", 0.045))
    metrics = analyzer.analyze(result.to_backtest_result())

    capital = float(bt.get("initial_capital", 100_000))
    ew = equal_weight_benchmark(ohlcv, result.equity_curve.index, symbols, capital)
    ew_sh = analyzer._sharpe(ew.pct_change().fillna(0))
    ew_ret = (ew.iloc[-1] / ew.iloc[0] - 1) * 100

    out_dir = ROOT / "results" / "portfolio_comparison" / label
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
    bench = pd.DataFrame(
        [
            {"Benchmark": "Equal-Weight B&H", "Total Return %": ew_ret, "Sharpe": ew_sh},
            {
                "Benchmark": label,
                "Total Return %": metrics["total_return_pct"],
                "Sharpe": metrics["sharpe_ratio"],
            },
        ]
    )
    bench.to_csv(out_dir / "benchmark_comparison.csv", index=False)

    stop_trades = sum(1 for t in result.trades if getattr(t, "exit_reason", "") == "stop_loss")
    return {
        "strategy": label,
        "total_return_pct": metrics["total_return_pct"],
        "sharpe_ratio": metrics["sharpe_ratio"],
        "max_drawdown_pct": metrics["max_drawdown_pct"],
        "n_trades": len(result.trades),
        "stop_loss_trades": stop_trades,
        "buyhold_return_pct": ew_ret,
        "buyhold_sharpe": ew_sh,
        "return_vs_buyhold": metrics["total_return_pct"] - ew_ret,
        "sharpe_vs_buyhold": metrics["sharpe_ratio"] - ew_sh,
        "use_risk_manager": use_risk_manager,
        "walk_forward": walk_forward,
    }


def load_single_name_reference(path: Path, name: str) -> dict | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "total_return_pct" not in df.columns:
        return None
    return {
        "strategy": name,
        "total_return_pct": df["total_return_pct"].mean(),
        "sharpe_ratio": df["sharpe_ratio"].mean(),
        "max_drawdown_pct": df["max_drawdown_pct"].mean(),
        "n_trades": df["n_trades"].mean() if "n_trades" in df.columns else None,
        "note": f"equal-weight avg of {len(df)} single-symbol backtests (not a true portfolio)",
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Use walk-forward HMM retrain (slower, matches single-symbol backtests)",
    )
    args = parser.parse_args()

    base = apply_improved_policy(load_cfg())
    rows: list[dict] = []

    rows.append(
        run_portfolio(
            base,
            use_risk_manager=True,
            label="portfolio_risk_manager",
            walk_forward=args.walk_forward,
        )
    )
    rows.append(
        run_portfolio(
            base,
            use_risk_manager=False,
            label="portfolio_no_risk",
            walk_forward=args.walk_forward,
        )
    )

    for ref_name, ref_path in [
        ("single_name_improved_avg", ROOT / "results/improved_per_symbol_v1/experiment_summary.csv"),
        ("single_name_baseline_avg", ROOT / "results/baseline_no_vix/experiment_summary.csv"),
        ("single_name_vix_avg", ROOT / "results/vix_zscore_regime/experiment_summary.csv"),
    ]:
        ref = load_single_name_reference(ref_path, ref_name)
        if ref:
            rows.append(ref)

    # Legacy combined portfolio (no risk, no improved policy)
    legacy = ROOT / "results/portfolio/combined/summary_metrics.csv"
    if legacy.exists():
        s = pd.read_csv(legacy, index_col=0).iloc[:, 0]
        rows.append(
            {
                "strategy": "portfolio_legacy_combined",
                "total_return_pct": float(s.get("total_return_pct", 0)),
                "sharpe_ratio": float(s.get("sharpe_ratio", 0)),
                "max_drawdown_pct": float(s.get("max_drawdown_pct", 0)),
                "note": "prior run_portfolio_backtests.py (no risk, default symbol config)",
            }
        )

    df = pd.DataFrame(rows)
    out = ROOT / "results/portfolio_comparison/strategy_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    df.to_csv(ROOT / "results/portfolio_comparison" / f"strategy_comparison_{stamp}.csv", index=False)

    print("\n=== Portfolio strategy comparison ===\n")
    cols = [
        "strategy",
        "total_return_pct",
        "sharpe_ratio",
        "max_drawdown_pct",
        "return_vs_buyhold",
        "sharpe_vs_buyhold",
        "n_trades",
        "stop_loss_trades",
    ]
    show = [c for c in cols if c in df.columns]
    print(df[show].to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
