#!/usr/bin/env python3
"""Run the combined ETF + stock portfolio backtest."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.data_loader import load_ohlcv
from backtest.performance import PerformanceAnalyzer
from backtest.portfolio_backtester import PortfolioBacktester, equal_weight_benchmark
from core.portfolio_universe import combined_universe
from monitoring.logger import setup_logger

START, END = "2015-01-01", "2026-04-30"


def load_cfg() -> dict:
    with open(ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def main() -> None:
    cfg = load_cfg()
    cfg.setdefault("backtest", {})["portfolio_walk_forward"] = False
    symbols = combined_universe(cfg)
    out_dir = ROOT / "results" / "portfolio" / "combined"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger()

    logger.info("Combined portfolio backtest | %d symbols | %s → %s", len(symbols), START, END)
    ohlcv = {s: load_ohlcv(s, cfg, start=START, end=END) for s in symbols}

    result = PortfolioBacktester(cfg).run(ohlcv, label="combined", symbols=symbols)
    analyzer = PerformanceAnalyzer(risk_free_rate=cfg.get("backtest", {}).get("risk_free_rate", 0.045))
    metrics = analyzer.analyze(result.to_backtest_result())
    capital = float(cfg.get("backtest", {}).get("initial_capital", 100_000))
    ew = equal_weight_benchmark(ohlcv, result.equity_curve.index, symbols, capital)
    ew_ret = (ew.iloc[-1] / ew.iloc[0] - 1) * 100
    ew_sh = analyzer._sharpe(ew.pct_change().fillna(0))

    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    result.equity_curve.to_frame("equity").to_csv(out_dir / "equity_curve.csv")
    result.weight_history.to_csv(out_dir / "weight_history.csv")
    if result.trades:
        pd.DataFrame([vars(t) for t in result.trades]).to_csv(out_dir / "trade_log.csv", index=False)

    bench = pd.DataFrame(
        [
            {"Benchmark": "Equal-Weight B&H", "Total Return %": ew_ret, "Sharpe": ew_sh},
            {
                "Benchmark": "Regime Portfolio",
                "Total Return %": metrics["total_return_pct"],
                "Sharpe": metrics["sharpe_ratio"],
            },
        ]
    )
    bench.to_csv(out_dir / "benchmark_comparison.csv", index=False)
    pd.Series({k: v for k, v in metrics.items() if not isinstance(v, pd.DataFrame)}).to_csv(
        out_dir / "summary_metrics.csv"
    )

    etf_cols = [c for c in result.weight_history.columns if c in cfg.get("portfolio", {}).get("etf_symbols", [])]
    if etf_cols:
        result.weight_history[etf_cols].sum(axis=1).to_frame("etf_gross_exposure").to_csv(
            out_dir / "etf_exposure.csv"
        )

    logger.info(
        "Combined done | return=%.1f%% sharpe=%.2f ew=%.1f%% ew_sh=%.2f trades=%d",
        metrics["total_return_pct"],
        metrics["sharpe_ratio"],
        ew_ret,
        ew_sh,
        len(result.trades),
    )
    analyzer.print_report(metrics, bench)


if __name__ == "__main__":
    main()
