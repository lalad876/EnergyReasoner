"""Time-of-use (TOU) tariff support for scenario-level price experiments.

The environment itself only sees buy/sell price arrays.  This module provides
an explicit, configurable tariff transform so a scenario can be run under a
TOU tariff without changing the raw-data loader or the battery/grid physics.

A tariff is a 24-hour local-time price table.  Periods must cover every hour of
the day exactly once; this prevents silent gaps from becoming unexpectedly free
electricity (or unmet assumptions) during a DP run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .microgrid import ScenarioArrays


@dataclass(frozen=True)
class TouPeriod:
    """One local-time price period, with ``end_hour`` exclusive."""

    name: str
    start_hour: int
    end_hour: int
    price_eur_per_kwh: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("TOU period name must not be empty")
        if not isinstance(self.start_hour, int) or not isinstance(
            self.end_hour, int
        ):
            raise ValueError("TOU period hours must be integers")
        if not 0 <= self.start_hour < self.end_hour <= 24:
            raise ValueError(
                "TOU period must satisfy 0 <= start_hour < end_hour <= 24, "
                f"got {self.start_hour!r}..{self.end_hour!r}"
            )
        if not np.isfinite(self.price_eur_per_kwh):
            raise ValueError(
                "TOU period price must be finite, "
                f"got {self.price_eur_per_kwh!r}"
            )
        if self.price_eur_per_kwh < 0.0:
            raise ValueError(
                "TOU period price must be non-negative, "
                f"got {self.price_eur_per_kwh!r}"
            )


@dataclass(frozen=True)
class TouTariff:
    """A daily TOU tariff defined in a named local timezone."""

    name: str
    timezone: str
    periods: tuple[TouPeriod, ...]
    sell_price_eur_per_kwh: float = 0.05

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("TOU tariff name must not be empty")
        try:
            ZoneInfo(self.timezone)
        except Exception as exc:
            raise ValueError(
                f"unknown TOU tariff timezone {self.timezone!r}"
            ) from exc
        if not self.periods:
            raise ValueError("TOU tariff must contain at least one period")
        if not np.isfinite(self.sell_price_eur_per_kwh):
            raise ValueError("TOU sell price must be finite")
        if self.sell_price_eur_per_kwh < 0.0:
            raise ValueError("TOU sell price must be non-negative")

        coverage = np.zeros(24, dtype=int)
        for period in self.periods:
            coverage[period.start_hour : period.end_hour] += 1
        if np.any(coverage != 1):
            bad = np.flatnonzero(coverage != 1)
            raise ValueError(
                "TOU periods must cover each local hour exactly once; "
                f"bad hours: {bad.tolist()}"
            )

    @property
    def hourly_buy_prices_eur_per_kwh(self) -> np.ndarray:
        """Return a length-24 buy-price table indexed by local hour."""
        prices = np.full(24, np.nan, dtype=float)
        for period in self.periods:
            prices[period.start_hour : period.end_hour] = (
                period.price_eur_per_kwh
            )
        if not np.isfinite(prices).all():
            raise RuntimeError("TOU tariff has uncovered hours")
        return prices

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "timezone": self.timezone,
            "periods": [
                {
                    "name": p.name,
                    "start_hour": p.start_hour,
                    "end_hour": p.end_hour,
                    "price_eur_per_kwh": p.price_eur_per_kwh,
                }
                for p in self.periods
            ],
            "sell_price_eur_per_kwh": self.sell_price_eur_per_kwh,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TouTariff":
        payload = dict(data)
        periods = tuple(TouPeriod(**p) for p in payload.pop("periods", []))
        return cls(periods=periods, **payload)

    @classmethod
    def from_json(cls, path: str | Path) -> "TouTariff":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            f.write("\n")


def apply_tou_tariff(
    scenario: ScenarioArrays,
    tariff: TouTariff,
) -> ScenarioArrays:
    """Return a copy of ``scenario`` with TOU buy/sell prices.

    Timestamps in ``ScenarioArrays`` are stored as naive UTC.  They are
    localized to UTC here and converted to the tariff's local timezone before
    the local-hour lookup.  The underlying load/renewable/validity arrays are
    unchanged.
    """
    if scenario.timestamps is None:
        raise ValueError(
            "apply_tou_tariff requires scenario.timestamps to resolve local "
            "time-of-day periods"
        )

    timestamps = pd.DatetimeIndex(scenario.timestamps)
    if timestamps.tz is None:
        timestamps = timestamps.tz_localize("UTC")
    else:
        timestamps = timestamps.tz_convert("UTC")
    local_hours = timestamps.tz_convert(tariff.timezone).hour.to_numpy()

    buy = tariff.hourly_buy_prices_eur_per_kwh[local_hours]
    sell = np.full(len(buy), tariff.sell_price_eur_per_kwh, dtype=float)

    meta = dict(scenario.meta)
    meta.update(
        {
            "price_mode": "tou",
            "tariff_name": tariff.name,
            "tariff_timezone": tariff.timezone,
            "tariff": tariff.to_dict(),
        }
    )

    return ScenarioArrays(
        pv_kw=scenario.pv_kw.copy(),
        wind_kw=scenario.wind_kw.copy(),
        load_kw=scenario.load_kw.copy(),
        price_buy_eur_per_kwh=buy,
        price_sell_eur_per_kwh=sell,
        timestamps=scenario.timestamps.copy(),
        valid_mask=scenario.valid_mask.copy(),
        spot_price_eur_per_kwh=None,
        meta=meta,
    )


__all__ = ["TouPeriod", "TouTariff", "apply_tou_tariff"]
