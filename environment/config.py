"""Configuration objects for the EnergyReasoner microgrid environment.

Units used throughout the environment:
- power: kW
- energy: kWh
- time: hours (one scenario row per hour)
- price: EUR / kWh

The configuration is stored as JSON so the environment has no dependency on
PyYAML.  See ``configs/scenario_tou.json`` for the frozen V1.0 training and
evaluation parameters, and ``configs/scenario.json`` for the wholesale control.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _require_positive(name: str, value: float) -> None:
    if float(value) <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")


def _require_non_negative(name: str, value: float) -> None:
    if float(value) < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")


@dataclass
class BatteryConfig:
    """Battery energy storage parameters.

    Sign convention: positive power = charging, negative = discharging.
    The usable energy window is ``[soc_min, soc_max] * capacity``; the battery
    model already enforces this window, so an episode never needs to handle
    energy above/below the operational SOC limits.
    """

    rated_power_kw: float = 200.0
    capacity_kwh: float = 800.0
    soc_min: float = 0.10
    soc_max: float = 0.90
    eta_charge: float = 0.90
    eta_discharge: float = 0.90
    initial_soc: float = 0.50
    dt_hours: float = 1.0

    def __post_init__(self) -> None:
        _require_positive("rated_power_kw", self.rated_power_kw)
        _require_positive("capacity_kwh", self.capacity_kwh)
        _require_positive("dt_hours", self.dt_hours)
        if not 0.0 <= self.soc_min < self.soc_max <= 1.0:
            raise ValueError(
                "soc_min and soc_max must satisfy 0 <= soc_min < soc_max <= 1, "
                f"got {self.soc_min!r} and {self.soc_max!r}"
            )
        if not 0.0 < self.eta_charge <= 1.0:
            raise ValueError(f"eta_charge must be in (0, 1], got {self.eta_charge!r}")
        if not 0.0 < self.eta_discharge <= 1.0:
            raise ValueError(
                f"eta_discharge must be in (0, 1], got {self.eta_discharge!r}"
            )
        if not self.soc_min <= self.initial_soc <= self.soc_max:
            raise ValueError(
                "initial_soc must be within [soc_min, soc_max], "
                f"got {self.initial_soc!r}"
            )

    @property
    def min_energy_kwh(self) -> float:
        return self.capacity_kwh * self.soc_min

    @property
    def max_energy_kwh(self) -> float:
        return self.capacity_kwh * self.soc_max

    @property
    def usable_energy_kwh(self) -> float:
        return self.max_energy_kwh - self.min_energy_kwh

    @property
    def round_trip_efficiency(self) -> float:
        return self.eta_charge * self.eta_discharge


@dataclass
class RewardConfig:
    """Penalty coefficients used by the environment reward.

    The reward is ``-(grid_cost + curtail_penalty + violation_penalty +
    unserved_load_penalty + degradation_cost)``.  Degradation is a linear
    throughput cost: ``(charge_kwh + discharge_kwh) *
    degradation_cost_eur_per_kwh``.  Terminal storage value is intentionally
    not part of the environment; it belongs to the rolling-horizon RL wrapper.
    """

    curtailment_penalty_eur_per_kwh: float = 0.05
    violation_penalty_eur_per_kwh: float = 1.0
    unserved_load_penalty_eur_per_kwh: float = 10.0
    degradation_cost_eur_per_kwh: float = 0.015

    def __post_init__(self) -> None:
        _require_non_negative(
            "curtailment_penalty_eur_per_kwh",
            self.curtailment_penalty_eur_per_kwh,
        )
        _require_non_negative(
            "violation_penalty_eur_per_kwh", self.violation_penalty_eur_per_kwh
        )
        _require_non_negative(
            "unserved_load_penalty_eur_per_kwh",
            self.unserved_load_penalty_eur_per_kwh,
        )
        _require_non_negative(
            "degradation_cost_eur_per_kwh",
            self.degradation_cost_eur_per_kwh,
        )


@dataclass
class ScenarioConfig:
    """Physical and economic parameters of the industrial-park microgrid."""

    battery: BatteryConfig = field(default_factory=BatteryConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    # Renewable and load ratings.
    pv_kwp: float = 400.0
    pv_inverter_kw: float = 360.0
    wind_rated_kw: float = 200.0
    load_max_kw: float = 500.0
    clip_load_to_max: bool = True

    # Grid connection limits.
    grid_import_max_kw: float = 700.0
    grid_export_max_kw: float = 300.0

    # Data mapping.
    wind_profile_cap: float = 1.0

    # Price model.  ``wholesale`` uses the OPSD day-ahead series with a retail
    # markup; ``fixed`` uses constant industrial tariffs; ``tou`` starts from
    # the wholesale base and replaces the price arrays with a configured
    # time-of-use tariff.  Selling is always modelled with a separate price so
    # import/export never earn the same rate by accident.
    price_mode: str = "wholesale"
    tou_tariff_path: str = "configs/tariff_tou.json"
    buy_markup_eur_per_kwh: float = 0.10
    sell_price_ratio: float = 1.0
    fixed_buy_eur_per_kwh: float = 0.16
    fixed_sell_eur_per_kwh: float = 0.06
    price_splice_utc: str = "2018-10-01"
    load_scale_years: list[int] = field(
        default_factory=lambda: [2015, 2016, 2017]
    )

    def __post_init__(self) -> None:
        for name in (
            "pv_kwp",
            "pv_inverter_kw",
            "wind_rated_kw",
            "load_max_kw",
            "grid_import_max_kw",
            "grid_export_max_kw",
        ):
            _require_positive(name, getattr(self, name))
        if self.wind_profile_cap <= 0.0:
            raise ValueError("wind_profile_cap must be positive")
        if self.price_mode not in {"wholesale", "fixed", "tou"}:
            raise ValueError(
                "price_mode must be 'wholesale', 'fixed' or 'tou', "
                f"got {self.price_mode!r}"
            )
        if not self.tou_tariff_path:
            raise ValueError("tou_tariff_path must not be empty")
        if self.sell_price_ratio < 0.0:
            raise ValueError("sell_price_ratio must be non-negative")
        _require_non_negative(
            "fixed_buy_eur_per_kwh", self.fixed_buy_eur_per_kwh
        )
        _require_non_negative(
            "fixed_sell_eur_per_kwh", self.fixed_sell_eur_per_kwh
        )
        if not self.load_scale_years:
            raise ValueError("load_scale_years must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScenarioConfig":
        payload = dict(data)
        battery = BatteryConfig(**payload.pop("battery", {}))
        reward = RewardConfig(**payload.pop("reward", {}))
        return cls(battery=battery, reward=reward, **payload)

    @classmethod
    def from_json(cls, path: str | Path) -> "ScenarioConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            f.write("\n")


__all__ = ["BatteryConfig", "RewardConfig", "ScenarioConfig"]
