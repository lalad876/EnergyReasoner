"""Forecast-to-policy interface for the EnergyReasoner microgrid.

This module is the boundary between the forecast layer and the simulator.  It
does three things:

1. Defines a forecast window with exactly the information a policy may see:
   future PV, wind, load and price forecasts plus the current battery state.
2. Converts a forecast-based policy output into six normalized battery-power
   actions (the V1.0 action contract) and executes them through
   :class:`environment.microgrid.MicrogridEnv`.
3. Provides a small seasonal-naive forecast provider so the interface can be
   smoke-tested before the final forecasting model exists.

The policy itself is deliberately just a callable.  It can be an LLM wrapper, a
rule controller, or a future SFT/GRPO policy.  The simulator still uses actuals
for reward calculation; only the policy observation is forecast-based.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from environment.config import ScenarioConfig
from environment.data import DEFAULT_TRAINING_CONFIG, load_scenario
from environment.microgrid import EpisodeResult, MicrogridEnv, ScenarioArrays

_EPS = 1e-9
DEFAULT_HORIZON_HOURS = 24
DEFAULT_BLOCK_HOURS = 6
DEFAULT_ACTION_LEVELS = (
    -1.0,
    -0.75,
    -0.5,
    -0.25,
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
)
DEFAULT_START = "2019-01-01 00:00:00"


def _as_1d_float(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _as_float_list(value: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(value, dtype=float)]


def _as_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _as_timestamp_list(value: np.ndarray | None) -> list[str] | None:
    if value is None:
        return None
    return [str(v) for v in np.asarray(value)]


@dataclass(frozen=True)
class ForecastWindow:
    """A 24-hour forecast visible at one decision origin.

    ``price_buy_eur_per_kwh`` and ``price_sell_eur_per_kwh`` must be known in
    advance for the selected price design.  The current TOU/fixed designs have
    deterministic prices; a wholesale-price policy would need a real price
    forecast instead.
    """

    origin_idx: int
    origin_timestamp: Any
    pv_kw: np.ndarray
    wind_kw: np.ndarray
    load_kw: np.ndarray
    price_buy_eur_per_kwh: np.ndarray
    price_sell_eur_per_kwh: np.ndarray
    target_timestamps: np.ndarray | None = None
    source: str = "unknown"

    def __post_init__(self) -> None:
        if not isinstance(self.origin_idx, int) or self.origin_idx < 0:
            raise ValueError("origin_idx must be a non-negative integer")
        arrays = {}
        for name in (
            "pv_kw",
            "wind_kw",
            "load_kw",
            "price_buy_eur_per_kwh",
            "price_sell_eur_per_kwh",
        ):
            array = _as_1d_float(getattr(self, name), name)
            if array.size == 0:
                raise ValueError(f"{name} must not be empty")
            if array.size != arrays.get("_n", array.size):
                raise ValueError("all forecast arrays must have the same length")
            arrays[name] = array
            arrays["_n"] = array.size
            object.__setattr__(self, name, array)
        if any((arrays[name] < -_EPS).any() for name in ("pv_kw", "wind_kw")):
            raise ValueError("PV and wind forecasts must be non-negative")
        if any(
            (arrays[name] < -_EPS).any()
            for name in ("load_kw", "price_buy_eur_per_kwh", "price_sell_eur_per_kwh")
        ):
            raise ValueError("load and price forecasts must be non-negative")

        if self.target_timestamps is not None:
            timestamps = np.asarray(self.target_timestamps)
            if timestamps.ndim != 1 or timestamps.size != arrays["_n"]:
                raise ValueError(
                    "target_timestamps must be 1-D and match the forecast length"
                )
            object.__setattr__(self, "target_timestamps", timestamps)
        if not self.source:
            raise ValueError("forecast source must not be empty")

    @property
    def horizon_hours(self) -> int:
        return int(len(self.pv_kw))


@dataclass(frozen=True)
class PolicyObservation:
    """The complete model-visible information set for one decision origin.

    The observation intentionally contains forecasts, not future actual values.
    The environment separately receives actual exogenous data when it executes
    the resulting actions.
    """

    forecast: ForecastWindow
    soc: float
    battery_rated_power_kw: float
    battery_capacity_kwh: float
    soc_min: float
    soc_max: float
    eta_charge: float
    eta_discharge: float
    dt_hours: float
    grid_import_max_kw: float
    grid_export_max_kw: float
    block_hours: int
    action_levels: tuple[float, ...]
    price_mode: str

    def __post_init__(self) -> None:
        if not np.isfinite(self.soc):
            raise ValueError("soc must be finite")
        if not self.soc_min - _EPS <= self.soc <= self.soc_max + _EPS:
            raise ValueError(
                f"soc {self.soc!r} is outside [{self.soc_min}, {self.soc_max}]"
            )
        if self.block_hours <= 0:
            raise ValueError("block_hours must be positive")
        if self.dt_hours <= 0:
            raise ValueError("dt_hours must be positive")
        if self.block_hours > self.forecast.horizon_hours:
            raise ValueError(
                "block_hours cannot exceed the forecast horizon: "
                f"{self.block_hours} > {self.forecast.horizon_hours}"
            )
        levels = tuple(float(v) for v in self.action_levels)
        if not levels:
            raise ValueError("action_levels must not be empty")
        if any(not np.isfinite(v) or v < -1.0 or v > 1.0 for v in levels):
            raise ValueError("action_levels must be finite and within [-1, 1]")

    @property
    def origin_idx(self) -> int:
        return self.forecast.origin_idx

    @property
    def horizon_hours(self) -> int:
        return self.forecast.horizon_hours

    def to_prompt_dict(self) -> dict[str, Any]:
        """Return a JSON-ready, model-facing observation.

        This is the canonical information set for a policy prompt.  It contains
        no future actuals, no scenario arrays, and no reward information.
        """
        forecast = self.forecast
        return {
            "task": "microgrid_battery_dispatch",
            "forecast_origin_utc": _as_timestamp(forecast.origin_timestamp),
            "forecast_horizon_hours": self.horizon_hours,
            "decision_horizon_hours": self.block_hours,
            "forecast_source": forecast.source,
            "price_mode": self.price_mode,
            "current_state": {
                "soc": float(self.soc),
            },
            "forecast": {
                "timestamp_utc": _as_timestamp_list(forecast.target_timestamps),
                "pv_kw": _as_float_list(forecast.pv_kw),
                "wind_kw": _as_float_list(forecast.wind_kw),
                "load_kw": _as_float_list(forecast.load_kw),
                "buy_price_eur_per_kwh": _as_float_list(
                    forecast.price_buy_eur_per_kwh
                ),
                "sell_price_eur_per_kwh": _as_float_list(
                    forecast.price_sell_eur_per_kwh
                ),
            },
            "battery": {
                "rated_power_kw": float(self.battery_rated_power_kw),
                "capacity_kwh": float(self.battery_capacity_kwh),
                "soc_min": float(self.soc_min),
                "soc_max": float(self.soc_max),
                "eta_charge": float(self.eta_charge),
                "eta_discharge": float(self.eta_discharge),
                "dt_hours": float(self.dt_hours),
            },
            "grid": {
                "import_max_kw": float(self.grid_import_max_kw),
                "export_max_kw": float(self.grid_export_max_kw),
            },
            "action_space": {
                "name": "battery_power_ratio",
                "levels": list(self.action_levels),
                "rated_power_kw": float(self.battery_rated_power_kw),
                "sign_convention": "positive=charge, negative=discharge",
                "output_length": self.block_hours,
            },
            "output_schema": {
                "battery_power_ratio": (
                    f"{self.block_hours} values, each selected from "
                    "action_space.levels"
                )
            },
        }

    def to_prompt_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_prompt_dict(), ensure_ascii=False, **kwargs)


class ForecastProvider(Protocol):
    """Minimal interface for anything that supplies a forecast window."""

    horizon_hours: int

    def forecast(self, origin_idx: int) -> ForecastWindow:
        ...


class Policy(Protocol):
    """A policy maps one observation to one block of normalized actions."""

    def __call__(
        self, observation: PolicyObservation
    ) -> Sequence[float] | Mapping[str, Any]:
        ...


def _normalize_action_levels(
    action_levels: Sequence[float],
) -> tuple[float, ...]:
    levels = tuple(sorted({float(v) for v in action_levels}))
    if not levels:
        raise ValueError("action_levels must not be empty")
    if any(not np.isfinite(v) or v < -1.0 or v > 1.0 for v in levels):
        raise ValueError("action_levels must be finite and within [-1, 1]")
    if not any(abs(v) <= _EPS for v in levels):
        raise ValueError("action_levels must include a zero action")
    return levels


def _extract_action_values(values: Any) -> Any:
    if isinstance(values, Mapping):
        for key in ("battery_power_ratio", "actions", "action"):
            if key in values:
                return values[key]
        raise ValueError(
            "policy mapping must contain 'battery_power_ratio', 'actions' or "
            "'action'"
        )
    return values


def _normalize_action_block(
    values: Any,
    *,
    block_hours: int,
    action_levels: tuple[float, ...],
    snap_to_levels: bool,
    strict_grid: bool,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    raw = np.asarray(_extract_action_values(values), dtype=float)
    if raw.ndim != 1:
        raise ValueError("policy actions must be one-dimensional")
    if raw.size != block_hours:
        raise ValueError(
            f"policy must return {block_hours} actions, got {raw.size}"
        )
    if not np.isfinite(raw).all():
        raise ValueError("policy actions must be finite")
    if (np.abs(raw) > 1.0 + _EPS).any():
        raise ValueError("normalized policy actions must be within [-1, 1]")

    raw_tuple = tuple(float(v) for v in raw)
    if strict_grid:
        for value in raw_tuple:
            if min(abs(value - level) for level in action_levels) > _EPS:
                raise ValueError(
                    f"action {value!r} is not one of the allowed action levels"
                )
        return raw_tuple, raw_tuple

    if snap_to_levels:
        differences = np.abs(raw[:, None] - np.asarray(action_levels)[None, :])
        snapped = tuple(float(action_levels[i]) for i in differences.argmin(axis=1))
        return raw_tuple, snapped
    return raw_tuple, raw_tuple


def build_policy_observation(
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    forecast: ForecastWindow,
    *,
    soc: float,
    block_hours: int = DEFAULT_BLOCK_HOURS,
    action_levels: Sequence[float] = DEFAULT_ACTION_LEVELS,
) -> PolicyObservation:
    """Build the policy-visible observation from a forecast window and state."""
    return PolicyObservation(
        forecast=forecast,
        soc=float(soc),
        battery_rated_power_kw=float(config.battery.rated_power_kw),
        battery_capacity_kwh=float(config.battery.capacity_kwh),
        soc_min=float(config.battery.soc_min),
        soc_max=float(config.battery.soc_max),
        eta_charge=float(config.battery.eta_charge),
        eta_discharge=float(config.battery.eta_discharge),
        dt_hours=float(config.battery.dt_hours),
        grid_import_max_kw=float(config.grid_import_max_kw),
        grid_export_max_kw=float(config.grid_export_max_kw),
        block_hours=int(block_hours),
        action_levels=_normalize_action_levels(action_levels),
        price_mode=str(scenario.meta.get("price_mode", "unknown")),
    )


@dataclass(frozen=True)
class SeasonalNaiveForecaster:
    """Park-scale seasonal-naive forecast used for interface smoke tests.

    At origin ``t`` the provider copies the previous 24 hours of actual PV,
    wind and load into the next 24 hours.  It never reads future PV/wind/load
    actuals.  Prices are taken from the future price arrays only for TOU or
    fixed scenarios, where the schedule is known in advance.
    """

    scenario: ScenarioArrays
    horizon_hours: int = DEFAULT_HORIZON_HOURS
    lag_hours: int = DEFAULT_HORIZON_HOURS
    source: str = "seasonal_naive_park_lag24"
    known_price_modes: tuple[str, ...] = ("tou", "fixed")

    def __post_init__(self) -> None:
        if self.horizon_hours <= 0:
            raise ValueError("horizon_hours must be positive")
        if self.lag_hours < self.horizon_hours:
            raise ValueError("lag_hours must be at least horizon_hours")
        if not self.source:
            raise ValueError("source must not be empty")

    def forecast(self, origin_idx: int) -> ForecastWindow:
        origin = int(origin_idx)
        n = len(self.scenario)
        if origin < self.lag_hours:
            raise ValueError(
                f"origin_idx {origin} has less than {self.lag_hours} hours of history"
            )
        if origin + self.horizon_hours > n:
            raise ValueError(
                f"origin_idx {origin} leaves fewer than {self.horizon_hours} "
                "hours in the scenario"
            )
        history_start = origin - self.lag_hours
        if not self.scenario.valid_mask[history_start:origin].all():
            raise ValueError("forecast history contains invalid hours")
        if not self.scenario.valid_mask[
            origin : origin + self.horizon_hours
        ].all():
            raise ValueError("forecast target window contains invalid hours")

        price_mode = str(self.scenario.meta.get("price_mode", "unknown"))
        if price_mode not in self.known_price_modes:
            raise ValueError(
                "a known price schedule is required for this provider; "
                f"price_mode={price_mode!r}, expected one of "
                f"{self.known_price_modes!r}"
            )

        # Only historical actuals are used for the central forecast.  Future
        # actuals are intentionally not touched here.
        pv = self.scenario.pv_kw[history_start:origin].copy()
        wind = self.scenario.wind_kw[history_start:origin].copy()
        load = self.scenario.load_kw[history_start:origin].copy()
        # Keep the most recent horizon_hours when lag_hours > horizon_hours.
        pv = pv[-self.horizon_hours :]
        wind = wind[-self.horizon_hours :]
        load = load[-self.horizon_hours :]

        timestamps = self.scenario.timestamps
        origin_timestamp = None if timestamps is None else timestamps[origin]
        target_timestamps = (
            None
            if timestamps is None
            else timestamps[origin : origin + self.horizon_hours].copy()
        )

        return ForecastWindow(
            origin_idx=origin,
            origin_timestamp=origin_timestamp,
            pv_kw=pv,
            wind_kw=wind,
            load_kw=load,
            price_buy_eur_per_kwh=(
                self.scenario.price_buy_eur_per_kwh[
                    origin : origin + self.horizon_hours
                ].copy()
            ),
            price_sell_eur_per_kwh=(
                self.scenario.price_sell_eur_per_kwh[
                    origin : origin + self.horizon_hours
                ].copy()
            ),
            target_timestamps=target_timestamps,
            source=self.source,
        )


@dataclass(frozen=True)
class RollingBlock:
    """One executed 6-hour decision block."""

    origin_idx: int
    observation: PolicyObservation
    raw_actions: tuple[float, ...]
    normalized_actions: tuple[float, ...]
    actions_kw: tuple[float, ...]
    episode: EpisodeResult


@dataclass(frozen=True)
class RollingResult:
    """A continuous rolling run made of 6-hour decision blocks."""

    blocks: list[RollingBlock]
    episode: EpisodeResult
    initial_soc: float
    stop_reason: str
    forecast_source: str

    def summary(self) -> dict[str, Any]:
        usable_kwh = 0.0
        if self.blocks:
            observation = self.blocks[0].observation
            usable_kwh = (
                observation.battery_capacity_kwh
                * (observation.soc_max - observation.soc_min)
            )
        cycles = (
            self.episode.total_throughput_kwh / (2.0 * usable_kwh)
            if usable_kwh > 0.0
            else None
        )
        return {
            "blocks": len(self.blocks),
            "stop_reason": self.stop_reason,
            "forecast_source": self.forecast_source,
            "initial_soc": self.initial_soc,
            "final_soc": self.episode.final_soc,
            "total_cost_eur": self.episode.total_cost_eur,
            "total_grid_cost_eur": self.episode.total_grid_cost_eur,
            "total_degradation_cost_eur": (
                self.episode.total_degradation_cost_eur
            ),
            "total_charge_kwh": self.episode.total_charge_kwh,
            "total_discharge_kwh": self.episode.total_discharge_kwh,
            "total_throughput_kwh": self.episode.total_throughput_kwh,
            "equivalent_full_cycles": cycles,
            "event_hours": dict(self.episode.event_hours),
        }


def run_rolling_policy(
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    forecaster: ForecastProvider,
    policy: Policy,
    *,
    start_idx: int = 0,
    n_blocks: int | None = None,
    initial_soc: float | None = None,
    block_hours: int = DEFAULT_BLOCK_HOURS,
    forecast_hours: int = DEFAULT_HORIZON_HOURS,
    action_levels: Sequence[float] = DEFAULT_ACTION_LEVELS,
    snap_to_levels: bool = True,
    strict_grid: bool = False,
) -> RollingResult:
    """Execute a forecast-based policy in continuous 6-hour blocks.

    Each block:
    - receives one :class:`PolicyObservation` with a 24-hour forecast,
    - returns six normalized actions,
    - executes all six hours in the environment,
    - advances the state and asks the policy again at the next origin.

    The environment sees actuals at execution time; the policy never receives
    future actuals through this interface.
    """
    if block_hours <= 0:
        raise ValueError("block_hours must be positive")
    if forecast_hours <= 0:
        raise ValueError("forecast_hours must be positive")
    if block_hours > forecast_hours:
        raise ValueError("block_hours cannot exceed forecast_hours")
    if n_blocks is not None and n_blocks <= 0:
        raise ValueError("n_blocks must be positive or None")
    levels = _normalize_action_levels(action_levels)

    env = MicrogridEnv(
        scenario,
        config,
        start_idx=start_idx,
        initial_soc=initial_soc,
    )
    blocks: list[RollingBlock] = []
    all_steps = []
    stop_reason = "requested_blocks"

    while n_blocks is None or len(blocks) < n_blocks:
        if env.done:
            stop_reason = "scenario_end"
            break
        origin = env.t
        if origin + forecast_hours > len(scenario):
            stop_reason = "forecast_horizon_end"
            break
        if origin + block_hours > len(scenario):
            stop_reason = "block_end"
            break
        if not scenario.valid_mask[origin : origin + block_hours].all():
            stop_reason = "invalid_block"
            break
        if not scenario.valid_mask[
            origin : origin + forecast_hours
        ].all():
            stop_reason = "invalid_forecast_window"
            break

        forecast = forecaster.forecast(origin)
        if forecast.horizon_hours != forecast_hours:
            raise ValueError(
                "forecaster returned horizon "
                f"{forecast.horizon_hours}, expected {forecast_hours}"
            )
        assert env.state is not None
        observation = build_policy_observation(
            scenario,
            config,
            forecast,
            soc=env.state.soc,
            block_hours=block_hours,
            action_levels=levels,
        )
        raw_actions, normalized_actions = _normalize_action_block(
            policy(observation),
            block_hours=block_hours,
            action_levels=levels,
            snap_to_levels=snap_to_levels,
            strict_grid=strict_grid,
        )
        actions_kw = tuple(
            value * config.battery.rated_power_kw
            for value in normalized_actions
        )
        block_episode = env.run(actions_kw, reset=False)
        if len(block_episode.steps) != block_hours:
            raise RuntimeError(
                "environment executed "
                f"{len(block_episode.steps)} hours, expected {block_hours}"
            )
        all_steps.extend(block_episode.steps)
        blocks.append(
            RollingBlock(
                origin_idx=origin,
                observation=observation,
                raw_actions=raw_actions,
                normalized_actions=normalized_actions,
                actions_kw=actions_kw,
                episode=block_episode,
            )
        )

    if not blocks:
        raise ValueError(f"no executable blocks; stop_reason={stop_reason!r}")

    episode = EpisodeResult.from_steps(all_steps, initial_soc=env.initial_soc)
    return RollingResult(
        blocks=blocks,
        episode=episode,
        initial_soc=env.initial_soc,
        stop_reason=stop_reason,
        forecast_source=blocks[0].observation.forecast.source,
    )


@dataclass(frozen=True)
class ForecastThresholdPolicy:
    """A transparent forecast-based TOU rule for interface smoke tests.

    This is not the final rule baseline.  It only demonstrates that a policy
    can consume the observation and produce six valid actions.
    """

    charge_below_eur_per_kwh: float = 0.10
    discharge_above_eur_per_kwh: float = 0.20
    charge_ratio: float = 0.50
    discharge_ratio: float = -0.50
    soc_charge_max: float = 0.85
    soc_discharge_min: float = 0.15

    def __post_init__(self) -> None:
        if self.charge_below_eur_per_kwh > self.discharge_above_eur_per_kwh:
            raise ValueError(
                "charge_below_eur_per_kwh must not exceed "
                "discharge_above_eur_per_kwh"
            )
        if not -1.0 <= self.discharge_ratio <= 0.0:
            raise ValueError("discharge_ratio must be in [-1, 0]")
        if not 0.0 <= self.charge_ratio <= 1.0:
            raise ValueError("charge_ratio must be in [0, 1]")
        if not 0.0 <= self.soc_discharge_min < self.soc_charge_max <= 1.0:
            raise ValueError(
                "SOC policy bounds must satisfy "
                "0 <= soc_discharge_min < soc_charge_max <= 1"
            )

    def __call__(self, observation: PolicyObservation) -> list[float]:
        """Return six actions while tracking approximate SOC feasibility.

        The environment remains the authority on feasibility; this small
        projection avoids making the demo needlessly violate SOC limits just
        because a rule repeats the same action for six hours.
        """
        capacity = observation.battery_capacity_kwh
        energy = observation.soc * capacity
        charge_limit = min(
            observation.soc_max * capacity,
            self.soc_charge_max * capacity,
        )
        discharge_limit = max(
            observation.soc_min * capacity,
            self.soc_discharge_min * capacity,
        )
        rated_kw = observation.battery_rated_power_kw
        dt = observation.dt_hours
        levels = observation.action_levels
        positive_levels = [v for v in levels if v > _EPS]
        negative_levels = [v for v in levels if v < -_EPS]

        actions: list[float] = []
        for hour in range(observation.block_hours):
            price = float(observation.forecast.price_buy_eur_per_kwh[hour])
            desired = 0.0
            if (
                price <= self.charge_below_eur_per_kwh
                and energy < charge_limit - _EPS
            ):
                desired = self.charge_ratio
            elif (
                price >= self.discharge_above_eur_per_kwh
                and energy > discharge_limit + _EPS
            ):
                desired = self.discharge_ratio

            applied = 0.0
            if desired > _EPS and positive_levels:
                max_ratio = (
                    (charge_limit - energy)
                    / (observation.eta_charge * rated_kw * dt)
                )
                candidates = [
                    level
                    for level in positive_levels
                    if level <= desired + _EPS
                    and level <= max_ratio + _EPS
                ]
                if candidates:
                    applied = max(candidates)
                    energy += observation.eta_charge * applied * rated_kw * dt
            elif desired < -_EPS and negative_levels:
                max_ratio = (
                    (energy - discharge_limit)
                    * observation.eta_discharge
                    / (rated_kw * dt)
                )
                candidates = [
                    level
                    for level in negative_levels
                    if level >= desired - _EPS
                    and abs(level) <= max_ratio + _EPS
                ]
                if candidates:
                    applied = min(candidates)
                    energy -= (
                        abs(applied) * rated_kw * dt
                        / observation.eta_discharge
                    )
            actions.append(float(applied))
        return actions


def _timestamp_to_index(scenario: ScenarioArrays, value: str) -> int:
    if scenario.timestamps is None:
        raise ValueError("scenario does not have timestamps")
    target = np.datetime64(value)
    index = int(np.searchsorted(scenario.timestamps, target, side="left"))
    if index >= len(scenario) or scenario.timestamps[index] != target:
        raise ValueError(f"timestamp {value!r} is not an exact scenario hour")
    return index


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a forecast-based rolling policy through the microgrid "
            "environment (24h forecast -> 6 normalized actions)."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_TRAINING_CONFIG),
        help="scenario JSON (default: configs/scenario_tou.json)",
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help=f"UTC decision origin (default: {DEFAULT_START})",
    )
    parser.add_argument(
        "--blocks",
        type=int,
        default=4,
        help="number of 6-hour blocks to execute (default: 4)",
    )
    parser.add_argument(
        "--initial-soc",
        type=float,
        default=None,
        help="initial SOC (default: scenario config)",
    )
    parser.add_argument(
        "--charge-below",
        type=float,
        default=0.10,
        help="charge when forecast buy price is at or below this value",
    )
    parser.add_argument(
        "--discharge-above",
        type=float,
        default=0.20,
        help="discharge when forecast buy price is at or above this value",
    )
    parser.add_argument(
        "--save-observation",
        default=None,
        help="optional path to save the first model-facing observation JSON",
    )
    args = parser.parse_args(argv)

    config = ScenarioConfig.from_json(args.config)
    scenario = load_scenario(config=config)
    start_idx = _timestamp_to_index(scenario, args.start)
    forecaster = SeasonalNaiveForecaster(scenario=scenario)
    policy = ForecastThresholdPolicy(
        charge_below_eur_per_kwh=args.charge_below,
        discharge_above_eur_per_kwh=args.discharge_above,
    )

    result = run_rolling_policy(
        scenario,
        config,
        forecaster,
        policy,
        start_idx=start_idx,
        n_blocks=args.blocks,
        initial_soc=args.initial_soc,
    )

    print("=" * 72)
    print("Forecast-to-policy rolling run")
    print("=" * 72)
    print(
        f"scenario: {args.config}; price mode: "
        f"{scenario.meta.get('price_mode', 'unknown')}; "
        f"forecast source: {result.forecast_source}"
    )
    for block in result.blocks:
        print(
            f"origin {block.origin_idx:>6} "
            f"({block.observation.forecast.origin_timestamp}) "
            f"SOC {block.observation.soc:.3f} -> "
            f"{block.episode.final_soc:.3f}; "
            f"actions (normalized): {block.normalized_actions}"
        )
    print("-" * 72)
    print(json.dumps(result.summary(), indent=2, ensure_ascii=False))

    if args.save_observation:
        output_path = Path(args.save_observation)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            result.blocks[0].observation.to_prompt_json(indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"saved first observation to {output_path}")
    return 0


__all__ = [
    "DEFAULT_ACTION_LEVELS",
    "DEFAULT_BLOCK_HOURS",
    "DEFAULT_HORIZON_HOURS",
    "ForecastProvider",
    "ForecastThresholdPolicy",
    "ForecastWindow",
    "Policy",
    "PolicyObservation",
    "RollingBlock",
    "RollingResult",
    "SeasonalNaiveForecaster",
    "build_policy_observation",
    "run_rolling_policy",
]


if __name__ == "__main__":
    raise SystemExit(main())
