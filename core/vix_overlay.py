"""VIX tier helpers for cross-sectional scoring (not position sizing unless enabled)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import pandas as pd

from data.vix_data import vix_open_series


@dataclass(frozen=True)
class VixTier:
    name: str
    multiplier: float


class VixOverlay:
    """
    Session-open VIX lookup and tier mapping.

    `affects_allocation` defaults to false so VIX informs regime/selection only.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        vix = config.get("vix", {})
        self.enabled = bool(vix.get("enabled", False))
        self.affects_allocation = bool(vix.get("affects_allocation", False))
        self.calm_max = float(vix.get("calm_max", 15))
        self.elevated_min = float(vix.get("elevated_min", 20))
        self.high_min = float(vix.get("high_min", 25))
        self.extreme_min = float(vix.get("extreme_min", 30))
        mult = vix.get("multipliers", {})
        self._multipliers = {
            "calm": float(mult.get("calm", 1.05)),
            "normal": float(mult.get("normal", 1.0)),
            "elevated": float(mult.get("elevated", 0.92)),
            "high": float(mult.get("high", 0.80)),
            "extreme": float(mult.get("extreme", 0.65)),
        }
        self.max_allocation = float(vix.get("max_allocation", 1.0))
        self._series = vix_open_series(config) if self.enabled else pd.Series(dtype=float)

    def _as_date(self, as_of: datetime | date | pd.Timestamp | None) -> pd.Timestamp | None:
        if as_of is None:
            return None
        if isinstance(as_of, pd.Timestamp):
            ts = as_of
        elif isinstance(as_of, datetime):
            ts = pd.Timestamp(as_of)
        elif isinstance(as_of, date):
            ts = pd.Timestamp(as_of)
        else:
            return None
        if ts.tz is not None:
            ts = ts.tz_convert(None)
        return ts.normalize()

    def vix_at(self, as_of: datetime | date | pd.Timestamp | None) -> float | None:
        if not self.enabled or self._series.empty or as_of is None:
            return None
        ts = self._as_date(as_of)
        if ts is None:
            return None
        if ts in self._series.index:
            val = self._series.loc[ts]
        else:
            hist = self._series.loc[self._series.index <= ts]
            if hist.empty:
                return None
            val = hist.iloc[-1]
        return float(val) if pd.notna(val) else None

    def tier_for_vix(self, level: float) -> VixTier:
        if level < self.calm_max:
            return VixTier("calm", self._multipliers["calm"])
        if level >= self.extreme_min:
            return VixTier("extreme", self._multipliers["extreme"])
        if level >= self.high_min:
            return VixTier("high", self._multipliers["high"])
        if level >= self.elevated_min:
            return VixTier("elevated", self._multipliers["elevated"])
        return VixTier("normal", self._multipliers["normal"])

    def apply(
        self,
        allocation: float,
        as_of: datetime | date | pd.Timestamp | None,
    ) -> tuple[float, str]:
        if not self.affects_allocation or not self.enabled:
            return allocation, ""
        level = self.vix_at(as_of)
        if level is None:
            return allocation, ""
        tier = self.tier_for_vix(level)
        scaled = min(allocation * tier.multiplier, self.max_allocation)
        note = f"VIX={level:.1f} tier={tier.name} ×{tier.multiplier:.2f}"
        return scaled, note
