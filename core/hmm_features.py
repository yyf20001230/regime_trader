"""HMM observable column names (shared by feature engineering and HMM engine)."""

from __future__ import annotations

FEATURE_COLUMNS: tuple[str, ...] = (
    "log_return_1",
    "log_return_5",
    "log_return_20",
    "realized_vol_20",
    "vol_ratio_5_20",
    "volume_zscore_50",
    "volume_trend_10",
    "adx_14",
    "sma_50_slope",
    "rsi_14_zscore",
    "dist_sma_200_pct",
    "roc_10",
    "roc_20",
    "atr_norm_14",
)

VIX_FEATURE_COLUMN = "vix_open_zscore"


def hmm_feature_columns(config: dict | None = None) -> tuple[str, ...]:
    cols = list(FEATURE_COLUMNS)
    if config and config.get("features", {}).get("use_vix_regime"):
        cols.append(VIX_FEATURE_COLUMN)
    return tuple(cols)


def vix_regime_enabled(config: dict | None) -> bool:
    return bool((config or {}).get("features", {}).get("use_vix_regime", False))
