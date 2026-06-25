"""
Grid-search reallocation_threshold and exit_score on the combined portfolio.

ETF risk is handled by portfolio.etf_mode (caps/slots), not separate backtests.
"""

from __future__ import annotations

import copy
import json
import logging
import sys
import warnings
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

from backtest.data_loader import load_ohlcv
from backtest.performance import PerformanceAnalyzer
from backtest.portfolio_backtester import PortfolioBacktester, equal_weight_benchmark
from core.portfolio_universe import combined_universe

START, END = "2015-01-01", "2026-04-30"
REALLOC_GRID = [0.03, 0.05, 0.07, 0.10]
EXIT_SCORE_GRID = [0.02, 0.03, 0.05, 0.08]


def load_cfg() -> dict:
    with open(ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def apply_params(cfg: dict, reallocation_threshold: float, exit_score: float) -> dict:
    c = copy.deepcopy(cfg)
    c.setdefault("backtest", {})["portfolio_walk_forward"] = False
    c.setdefault("portfolio", {})["reallocation_threshold"] = reallocation_threshold
    c.setdefault("selection", {})["exit_score"] = exit_score
    return c


def main() -> None:
    cfg = load_cfg()
    symbols = combined_universe(cfg)
    out_dir = ROOT / "results" / "portfolio_tune"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading OHLCV for combined universe ({len(symbols)} symbols)…")
    ohlcv = {s: load_ohlcv(s, cfg, start=START, end=END) for s in symbols}

    prep = PortfolioBacktester(apply_params(cfg, 0.03, 0.02))
    print("Precomputing signals…", flush=True)
    ctx = prep.prepare_context(ohlcv, symbols=symbols)

    analyzer = PerformanceAnalyzer(risk_free_rate=cfg.get("backtest", {}).get("risk_free_rate", 0.045))
    capital = float(cfg.get("backtest", {}).get("initial_capital", 100_000))
    rows: list[dict] = []
    best: dict | None = None
    best_score = float("-inf")
    total = len(REALLOC_GRID) * len(EXIT_SCORE_GRID)
    done = 0

    for reallocation_threshold in REALLOC_GRID:
        for exit_score in EXIT_SCORE_GRID:
            done += 1
            tuned = apply_params(cfg, reallocation_threshold, exit_score)
            result = PortfolioBacktester(tuned).simulate(ctx, label="combined")
            metrics = analyzer.analyze(result.to_backtest_result())
            ew = equal_weight_benchmark(ohlcv, result.equity_curve.index, symbols, capital)
            ew_ret = float((ew.iloc[-1] / ew.iloc[0] - 1) * 100)
            ew_sh = float(analyzer._sharpe(ew.pct_change().fillna(0)))
            ret = float(metrics["total_return_pct"])
            sh = float(metrics["sharpe_ratio"])
            beat_ret = ret > ew_ret
            beat_sh = sh > ew_sh
            composite = sh + (0.25 if beat_ret else 0.0) + (0.25 if beat_sh else 0.0)
            row = {
                "reallocation_threshold": reallocation_threshold,
                "exit_score": exit_score,
                "total_return_pct": ret,
                "sharpe_ratio": sh,
                "max_drawdown_pct": float(metrics["max_drawdown_pct"]),
                "total_trades": len(result.trades),
                "ew_return_pct": ew_ret,
                "ew_sharpe": ew_sh,
                "beat_ew_return": bool(beat_ret),
                "beat_ew_sharpe": bool(beat_sh),
                "composite_score": float(composite),
            }
            rows.append(row)
            print(
                f"  [{done}/{total}] realloc={reallocation_threshold:.2f} exit={exit_score:.2f} "
                f"ret={ret:.1f}% sh={sh:.2f}",
                flush=True,
            )
            if composite > best_score:
                best_score = composite
                best = row

    grid_df = pd.DataFrame(rows).sort_values(
        ["composite_score", "sharpe_ratio", "total_return_pct"], ascending=False
    )
    grid_df.to_csv(out_dir / "combined_grid.csv", index=False)
    assert best is not None
    with open(out_dir / "combined_best.json", "w") as f:
        json.dump(best, f, indent=2)

    rec = {
        "portfolio": {
            "reallocation_threshold": best["reallocation_threshold"],
            "etf_mode": {"exit_score": best["exit_score"]},
        },
        "selection": {"exit_score": best["exit_score"]},
    }
    with open(out_dir / "recommended_profiles.yaml", "w") as f:
        yaml.dump(rec, f, default_flow_style=False, sort_keys=False)

    print(
        f"\nBEST combined | realloc={best['reallocation_threshold']:.2f} "
        f"exit={best['exit_score']:.2f} return={best['total_return_pct']:.1f}% "
        f"sharpe={best['sharpe_ratio']:.2f} beat_ew_sh={best['beat_ew_sharpe']}"
    )
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
