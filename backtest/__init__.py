"""Backtesting and performance analysis."""

from backtest.backtester import (
    BacktestResult,
    Backtester,
    BarRecord,
    TradeRecord,
)
from backtest.data_loader import load_ohlcv, generate_synthetic_ohlcv
from backtest.performance import PerformanceAnalyzer
from backtest.stress_test import StressTester

__all__ = [
    "Backtester",
    "BacktestResult",
    "BarRecord",
    "TradeRecord",
    "PerformanceAnalyzer",
    "StressTester",
    "load_ohlcv",
    "generate_synthetic_ohlcv",
]
