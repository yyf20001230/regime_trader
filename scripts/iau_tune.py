"""Targeted IAU parameter search vs buy-and-hold (2015 window)."""

from __future__ import annotations

import copy
import logging
import sys
import warnings
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

from backtest.backtester import Backtester
from backtest.data_loader import load_ohlcv
from backtest.performance import PerformanceAnalyzer

START, END = "2015-01-01", "2026-04-30"
SYMBOL = "IAU"
HMM = {"min_confidence": 0.30, "stability_bars": 1, "transition_size_mult": 1.0}


def apply_override(cfg: dict, ov: dict) -> dict:
    c = copy.deepcopy(cfg)
    c.setdefault("strategy", {}).setdefault("symbol_overrides", {})[SYMBOL] = ov
    return c


def variants() -> list[dict]:
    return [
        # SPY-style hybrid
        {
            "allocation_mode": "trend_vol_hybrid",
            "vol_multiplier_turbulent": 1.0,
            "vol_multiplier_moderate": 1.0,
            "vol_multiplier_calm": 1.0,
            "mid_vol_allocation_no_trend": 1.0,
            "low_vol_allocation": 1.0,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.45,
            "hmm": HMM,
        },
        {
            "allocation_mode": "trend_vol_hybrid",
            "vol_multiplier_turbulent": 1.0,
            "vol_multiplier_moderate": 1.0,
            "vol_multiplier_calm": 1.0,
            "mid_vol_allocation_no_trend": 0.95,
            "low_vol_allocation": 1.0,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.50,
            "hmm": HMM,
        },
        # tiered full-in (INTC-style)
        {
            "allocation_mode": "tiered",
            "low_vol_allocation": 1.0,
            "mid_vol_allocation_trend": 1.0,
            "mid_vol_allocation_no_trend": 1.0,
            "high_vol_allocation": 0.95,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.50,
            "hmm": HMM,
        },
        {
            "allocation_mode": "tiered",
            "low_vol_allocation": 1.0,
            "mid_vol_allocation_trend": 1.0,
            "mid_vol_allocation_no_trend": 1.0,
            "high_vol_allocation": 1.0,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.45,
            "hmm": HMM,
        },
        # trend-follow floor (TSM-style)
        {
            "allocation_mode": "trend_follow",
            "trend_follow_min_allocation": 1.0,
            "trend_follow_ema_period": 200,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.50,
            "hmm": HMM,
        },
        {
            "allocation_mode": "trend_follow",
            "trend_follow_min_allocation": 0.95,
            "trend_follow_ema_period": 200,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.45,
            "hmm": HMM,
        },
        {
            "allocation_mode": "trend_follow",
            "trend_follow_min_allocation": 1.0,
            "trend_follow_ema_period": 100,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.50,
            "hmm": HMM,
        },
        # baseline loosen HMM only
        {
            "allocation_mode": "trend_vol_hybrid",
            "rebalance_threshold": 0.45,
            "hmm": HMM,
        },
        # Stay fully invested — gold ETF trends; minimize cash / stop exits
        {
            "allocation_mode": "trend_vol_hybrid",
            "vol_multiplier_turbulent": 1.0,
            "vol_multiplier_moderate": 1.0,
            "vol_multiplier_calm": 1.0,
            "mid_vol_allocation_no_trend": 1.0,
            "high_vol_allocation": 1.0,
            "low_vol_allocation": 1.0,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.55,
            "hmm": {"min_confidence": 0.25, "stability_bars": 1, "transition_size_mult": 1.0},
            "backtest": {"use_stop_exits": False, "rebalance_on_confirmed_regime": False},
        },
        {
            "allocation_mode": "trend_vol_hybrid",
            "vol_multiplier_turbulent": 1.0,
            "vol_multiplier_moderate": 1.0,
            "vol_multiplier_calm": 1.0,
            "mid_vol_allocation_no_trend": 1.0,
            "high_vol_allocation": 1.0,
            "low_vol_allocation": 1.0,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.60,
            "hmm": {"min_confidence": 0.25, "stability_bars": 1, "transition_size_mult": 1.0},
            "backtest": {"use_stop_exits": False},
        },
        {
            "allocation_mode": "tiered",
            "low_vol_allocation": 1.0,
            "mid_vol_allocation_trend": 1.0,
            "mid_vol_allocation_no_trend": 1.0,
            "high_vol_allocation": 1.0,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.55,
            "hmm": {"min_confidence": 0.25, "stability_bars": 1, "transition_size_mult": 1.0},
            "backtest": {"use_stop_exits": False},
        },
        {
            "allocation_mode": "trend_follow",
            "trend_follow_min_allocation": 1.0,
            "trend_follow_ema_period": 50,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.55,
            "hmm": {"min_confidence": 0.25, "stability_bars": 1, "transition_size_mult": 1.0},
            "backtest": {"use_stop_exits": False},
        },
    ]


def main() -> None:
    cfg = yaml.safe_load(open("config/settings.yaml"))
    analyzer = PerformanceAnalyzer(risk_free_rate=0.045)
    ohlcv = load_ohlcv(SYMBOL, cfg, start=START, end=END)

    bh_ret = bh_sh = None
    rows: list[tuple] = []
    for ov in variants():
        c = apply_override(cfg, ov)
        result = Backtester(c).run(ohlcv.copy(), SYMBOL)
        m = analyzer.analyze(result)
        bench = analyzer.run_benchmarks(ohlcv, result, c)
        bh = bench.loc[bench["Benchmark"] == "Buy & Hold"].iloc[0]
        bh_ret = float(bh["Total Return %"])
        bh_sh = float(bh["Sharpe"])
        beat_ret = m["total_return_pct"] > bh_ret
        beat_sh = m["sharpe_ratio"] > bh_sh
        rows.append((ov, m["total_return_pct"], m["sharpe_ratio"], beat_ret, beat_sh))

    rows.sort(key=lambda x: (x[3] + x[4], x[1], x[2]), reverse=True)
    print(f"{SYMBOL} B&H ret={bh_ret:.1f}% sharpe={bh_sh:.2f}")
    for ov, ret, sh, br, bs in rows:
        tag = "WIN" if br and bs else ("ret" if br else ("sh" if bs else "   "))
        print(f"  [{tag}] ret={ret:.1f}% sh={sh:.2f} {ov.get('allocation_mode')} rb={ov.get('rebalance_threshold')}")


if __name__ == "__main__":
    main()
