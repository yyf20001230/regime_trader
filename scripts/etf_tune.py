"""Quick ETF parameter search vs buy-and-hold (2015 window)."""
from __future__ import annotations

import copy
import logging
import warnings

import yaml

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

from backtest.backtester import Backtester
from backtest.data_loader import load_ohlcv
from backtest.performance import PerformanceAnalyzer

START, END = "2015-01-01", "2026-04-30"
ETFS = ["SPY", "QQQ", "VOO"]


def apply_override(cfg: dict, sym: str, ov: dict) -> dict:
    c = copy.deepcopy(cfg)
    c.setdefault("strategy", {}).setdefault("symbol_overrides", {})[sym] = ov
    return c


def variants() -> list[dict]:
    out: list[dict] = []
    for hv in [0.90, 0.95, 1.0]:
        for lv in [1.0, 1.25]:
            for rb in [0.40, 0.45, 0.50]:
                out.append(
                    {
                        "allocation_mode": "tiered",
                        "high_vol_allocation": hv,
                        "low_vol_allocation": 1.0,
                        "mid_vol_allocation_trend": 1.0,
                        "low_vol_leverage": lv,
                        "rebalance_threshold": rb,
                    }
                )
    for nt in [0.90, 0.95, 1.0]:
        for lv in [1.0, 1.25]:
            for rb in [0.35, 0.40, 0.45]:
                out.append(
                    {
                        "allocation_mode": "trend_vol_hybrid",
                        "vol_multiplier_turbulent": 1.0,
                        "vol_multiplier_moderate": 1.0,
                        "vol_multiplier_calm": 1.0,
                        "mid_vol_allocation_no_trend": nt,
                        "low_vol_allocation": 1.0,
                        "low_vol_leverage": lv,
                        "rebalance_threshold": rb,
                    }
                )
    return out


def main() -> None:
    cfg = yaml.safe_load(open("config/settings.yaml"))
    analyzer = PerformanceAnalyzer(risk_free_rate=0.045)
    grid = variants()
    ohlcv = {s: load_ohlcv(s, cfg, start=START, end=END) for s in ETFS}

    for sym in ETFS:
        bh_ret = bh_sh = None
        winners: list[tuple] = []
        for ov in grid:
            c = apply_override(cfg, sym, ov)
            result = Backtester(c).run(ohlcv[sym].copy(), sym)
            m = analyzer.analyze(result)
            bench = analyzer.run_benchmarks(ohlcv[sym], result, c)
            bh = bench.loc[bench["Benchmark"] == "Buy & Hold"].iloc[0]
            bh_ret = float(bh["Total Return %"])
            bh_sh = float(bh["Sharpe"])
            beat_ret = m["total_return_pct"] > bh_ret
            beat_sh = m["sharpe_ratio"] > bh_sh
            if beat_ret or beat_sh:
                winners.append(
                    (ov, m["total_return_pct"], m["sharpe_ratio"], beat_ret, beat_sh)
                )
        winners.sort(key=lambda x: (x[3] + x[4], x[1], x[2]), reverse=True)
        print(f"\n{sym} B&H ret={bh_ret:.1f}% sharpe={bh_sh:.2f} winners={len(winners)}")
        for ov, ret, sh, br, bs in winners[:3]:
            print(f"  ret={ret:.1f}% sh={sh:.2f} beat_ret={br} beat_sh={bs} {ov}")


if __name__ == "__main__":
    main()
