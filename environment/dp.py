"""Perfect-foresight dynamic-programming baseline.

This module turns the one-off DP analysis into a reusable baseline.  It uses
the same battery model, power balance, curtailment rule, throughput-based
degradation cost and penalty structure as
:class:`environment.microgrid.MicrogridEnv`, so its dispatch can be executed
through the environment and checked against the DP cost.

The DP is a *benchmark*, not a deployable policy: it sees the whole horizon's
actual prices, load and renewables.  It is useful for
- measuring the economic headroom of a scenario,
- generating upper-bound labels for supervised training, and
- comparing price designs (for example wholesale vs. time-of-use).

The state is battery energy on a uniform SOC grid.  The action set is the same
nine normalized levels used by the LLM contract.  The terminal value is linear
in final energy, valued at the horizon's mean buy price by default:

    V_T(E) = terminal_price * (E - E_initial)

so ending with more energy than the initial state earns a credit and ending
with less pays a charge.  The reported ``battery_value_eur`` is net of
throughput degradation:

    no_storage_cost - (operating_cost - terminal_value).

``gross_battery_value_eur`` adds degradation back for the same dispatch; it is
not the value of a separately re-optimized no-degradation policy.

Usage from the project root::

    .venv/Scripts/python.exe -m environment.dp

This runs 2019 under the frozen wholesale scenario and the default TOU tariff,
prints a comparison, and writes ``results/dp_baseline.json`` plus dispatch CSV
files under ``results/dp_dispatch/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .config import ScenarioConfig
from .data import DEFAULT_CONFIG, fill_invalid_hours, load_scenario
from .microgrid import EpisodeResult, MicrogridEnv, ScenarioArrays
from .tariffs import TouTariff, apply_tou_tariff

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOU_CONFIG = ROOT / "configs" / "tariff_tou.json"
DEFAULT_OUTPUT = ROOT / "results" / "dp_baseline.json"
DEFAULT_DISPATCH_DIR = ROOT / "results" / "dp_dispatch"
DEFAULT_START = "2019-01-01 00:00:00"
DEFAULT_END = "2020-01-01 00:00:00"

_EPS = 1e-9
_TIE_BREAK_EUR_PER_KW = 1e-10


@dataclass
class DPSolution:
    """Raw output of the backward DP and its forward simulation."""

    actions_kw: np.ndarray
    soc_path: np.ndarray
    step_costs_eur: np.ndarray
    start_idx: int
    length: int
    initial_soc: float
    final_soc: float
    terminal_price_eur_per_kwh: float
    terminal_value_eur: float
    predicted_net_cost_eur: float
    operating_cost_eur: float
    net_cost_eur: float
    soc_bins: int
    action_levels_kw: np.ndarray
    value_by_hour_eur: np.ndarray


def _validate_horizon(
    scenario: ScenarioArrays,
    start_idx: int,
    length: int | None,
) -> tuple[int, int, int]:
    n = len(scenario)
    if not 0 <= start_idx < n:
        raise ValueError(f"start_idx must be in [0, {n - 1}], got {start_idx!r}")
    stop = n if length is None else start_idx + int(length)
    if stop <= start_idx or stop > n:
        raise ValueError(
            f"invalid horizon start_idx={start_idx!r}, length={length!r}, "
            f"scenario length={n}"
        )
    if not scenario.valid_mask[start_idx:stop].all():
        bad = np.flatnonzero(~scenario.valid_mask[start_idx:stop])
        raise ValueError(
            "DP horizon contains invalid hours; fill or reject them first "
            f"(relative indices {bad[:10].tolist()})"
        )
    return start_idx, stop, stop - start_idx


def _build_action_levels(
    config: ScenarioConfig,
    action_levels: Sequence[float] | None,
) -> np.ndarray:
    if action_levels is None:
        normalized = np.linspace(-1.0, 1.0, 9, dtype=float)
    else:
        normalized = np.asarray(action_levels, dtype=float)
        if normalized.ndim != 1 or normalized.size == 0:
            raise ValueError("action_levels must be a non-empty 1-D sequence")
        if not np.isfinite(normalized).all():
            raise ValueError("action_levels must be finite")
        if np.any(np.abs(normalized) > 1.0 + _EPS):
            raise ValueError("normalized action levels must be in [-1, 1]")

    normalized = np.unique(np.sort(normalized))
    if not np.any(np.abs(normalized) <= _EPS):
        raise ValueError("action_levels must include a zero-power action")
    return normalized * config.battery.rated_power_kw


def _power_bounds(
    energy_kwh: np.ndarray,
    config: ScenarioConfig,
) -> tuple[np.ndarray, np.ndarray]:
    b = config.battery
    headroom = np.maximum(0.0, b.max_energy_kwh - energy_kwh)
    available = np.maximum(0.0, energy_kwh - b.min_energy_kwh)
    p_max = np.minimum(
        b.rated_power_kw,
        headroom / (b.eta_charge * b.dt_hours),
    )
    p_min = -np.minimum(
        b.rated_power_kw,
        available * b.eta_discharge / b.dt_hours,
    )
    return p_min, p_max


def _evaluate_actions(
    action_kw: np.ndarray,
    energy_kwh: np.ndarray,
    pv_kw: float,
    wind_kw: float,
    load_kw: float,
    price_buy_eur_per_kwh: float,
    price_sell_eur_per_kwh: float,
    config: ScenarioConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a grid of actions.

    ``action_kw`` has shape ``(n_states, n_actions)``; ``energy_kwh`` has shape
    ``(n_states, 1)``.  Returns ``(cost_eur, next_energy_kwh, feasible)``.

    Infeasible SOC/rated actions and charging actions that would exceed the
    import limit are marked infeasible.  A feasible DP therefore never incurs
    the environment's SOC/grid-import violation penalty.  Unserved load,
    curtailment, and throughput-based battery degradation are still costed
    exactly as in the environment.
    """
    if not math.isclose(
        config.battery.dt_hours, 1.0, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("DP baseline assumes hourly scenario arrays (dt=1.0)")

    # Match MicrogridEnv.step(), which clamps exogenous values at zero.
    pv_kw = max(0.0, float(pv_kw))
    wind_kw = max(0.0, float(wind_kw))
    load_kw = max(0.0, float(load_kw))

    b = config.battery
    p_min, p_max = _power_bounds(energy_kwh, config)
    feasible = (action_kw >= p_min - _EPS) & (action_kw <= p_max + _EPS)

    # The environment only clips *charging* against the import limit.  Restrict
    # the DP action instead: it is the best feasible action for a benchmark.
    p_max_import = (
        config.grid_import_max_kw - load_kw + pv_kw + wind_kw
    )
    feasible &= ~(
        (action_kw > _EPS) & (action_kw > p_max_import + _EPS)
    )

    # Infeasible entries get a harmless placeholder action; their cost is inf.
    p = np.where(feasible, action_kw, 0.0)
    grid_raw = load_kw + p - pv_kw - wind_kw
    renewable = pv_kw + wind_kw
    curtailed = np.maximum(
        0.0, -config.grid_export_max_kw - grid_raw
    )
    curtailed = np.minimum(curtailed, renewable)
    grid = grid_raw + curtailed

    # Match MicrogridEnv's numerical safety fallback.
    extra = np.minimum(
        np.maximum(0.0, -config.grid_export_max_kw - grid),
        np.maximum(0.0, renewable - curtailed),
    )
    curtailed = curtailed + extra
    grid = grid + extra
    grid = np.maximum(grid, -config.grid_export_max_kw)

    unserved = np.maximum(0.0, grid - config.grid_import_max_kw)
    grid = np.minimum(grid, config.grid_import_max_kw)
    imports = np.maximum(grid, 0.0)
    exports = np.maximum(-grid, 0.0)
    throughput_kwh = (
        np.maximum(p, 0.0) + np.maximum(-p, 0.0)
    ) * b.dt_hours

    cost = (
        imports * price_buy_eur_per_kwh
        - exports * price_sell_eur_per_kwh
        + curtailed * config.reward.curtailment_penalty_eur_per_kwh
        + unserved * config.reward.unserved_load_penalty_eur_per_kwh
        + throughput_kwh * config.reward.degradation_cost_eur_per_kwh
    )
    cost = np.where(feasible, cost, np.inf)

    next_energy = (
        energy_kwh
        + b.eta_charge * np.maximum(p, 0.0)
        - np.maximum(-p, 0.0) / b.eta_discharge
    )
    next_energy = np.clip(
        next_energy, b.min_energy_kwh, b.max_energy_kwh
    )
    return cost, next_energy, feasible


def solve_dp(
    scenario: ScenarioArrays,
    config: ScenarioConfig | None = None,
    *,
    start_idx: int = 0,
    length: int | None = None,
    initial_soc: float | None = None,
    soc_bins: int = 81,
    action_levels: Sequence[float] | None = None,
    terminal_price_eur_per_kwh: float | None = None,
) -> DPSolution:
    """Solve the perfect-foresight DP and simulate the resulting policy."""
    config = config or ScenarioConfig()
    start, stop, horizon = _validate_horizon(scenario, start_idx, length)
    if soc_bins < 2:
        raise ValueError(f"soc_bins must be >= 2, got {soc_bins!r}")

    b = config.battery
    initial = b.initial_soc if initial_soc is None else float(initial_soc)
    if not (b.soc_min - _EPS <= initial <= b.soc_max + _EPS):
        raise ValueError(
            f"initial_soc must be in [{b.soc_min}, {b.soc_max}], "
            f"got {initial!r}"
        )
    initial_soc = float(initial)
    initial_energy = initial_soc * b.capacity_kwh

    action_levels_kw = _build_action_levels(config, action_levels)
    soc_grid = np.linspace(b.soc_min, b.soc_max, int(soc_bins))
    energy_grid = soc_grid * b.capacity_kwh

    buy = scenario.price_buy_eur_per_kwh[start:stop]
    if terminal_price_eur_per_kwh is None:
        terminal_price = float(np.mean(buy))
    else:
        terminal_price = float(terminal_price_eur_per_kwh)
    if not math.isfinite(terminal_price):
        raise ValueError("terminal price must be finite")

    # V[t] is the optimal cost-to-go at the start of hour t.  Final energy is a
    # credit, so the terminal *cost* is the negative of the terminal value.
    # V_by_hour is stored for forward simulation.
    V = -terminal_price * (energy_grid - initial_energy)
    V_by_hour = np.empty((horizon + 1, int(soc_bins)), dtype=float)
    V_by_hour[horizon] = V

    energy_column = energy_grid[:, None]
    action_row = action_levels_kw[None, :]
    for t in range(stop - 1, start - 1, -1):
        cost, next_energy, _ = _evaluate_actions(
            action_kw=action_row,
            energy_kwh=energy_column,
            pv_kw=float(scenario.pv_kw[t]),
            wind_kw=float(scenario.wind_kw[t]),
            load_kw=float(scenario.load_kw[t]),
            price_buy_eur_per_kwh=float(scenario.price_buy_eur_per_kwh[t]),
            price_sell_eur_per_kwh=float(scenario.price_sell_eur_per_kwh[t]),
            config=config,
        )
        continuation = np.interp(next_energy, energy_grid, V)
        q = cost + continuation
        q = q + _TIE_BREAK_EUR_PER_KW * np.abs(action_row)
        if not np.isfinite(q).any(axis=1).all():
            raise RuntimeError(
                f"DP has no feasible action at hour {t}; this should be "
                "impossible because p=0 is always feasible"
            )
        V = np.min(q, axis=1)
        V_by_hour[t - start] = V

    predicted_net_cost = float(
        np.interp(initial_energy, energy_grid, V_by_hour[0])
    )

    # Forward-simulate the value-function policy at the actual continuous
    # energy state.  This avoids rounding the state to the nearest SOC bin.
    actions: list[float] = []
    soc_path: list[float] = [initial_soc]
    step_costs: list[float] = []
    energy = initial_energy
    for t in range(start, stop):
        cost, next_energy, feasible = _evaluate_actions(
            action_kw=action_row,
            energy_kwh=np.array([[energy]], dtype=float),
            pv_kw=float(scenario.pv_kw[t]),
            wind_kw=float(scenario.wind_kw[t]),
            load_kw=float(scenario.load_kw[t]),
            price_buy_eur_per_kwh=float(scenario.price_buy_eur_per_kwh[t]),
            price_sell_eur_per_kwh=float(scenario.price_sell_eur_per_kwh[t]),
            config=config,
        )
        continuation = np.interp(
            next_energy, energy_grid, V_by_hour[t - start + 1]
        )
        q = cost + continuation
        q = q + _TIE_BREAK_EUR_PER_KW * np.abs(action_row)
        q = q[0]
        if not np.isfinite(q).any():
            raise RuntimeError(
                f"DP has no feasible action during simulation at hour {t}"
            )
        action_index = int(np.argmin(q))
        if not bool(feasible[0, action_index]):
            raise RuntimeError(
                f"DP selected an infeasible action at hour {t}"
            )
        power = float(action_levels_kw[action_index])
        actions.append(power)
        step_costs.append(float(cost[0, action_index]))
        energy = float(next_energy[0, action_index])
        soc_path.append(energy / b.capacity_kwh)

    actions_array = np.asarray(actions, dtype=float)
    soc_array = np.asarray(soc_path, dtype=float)
    costs_array = np.asarray(step_costs, dtype=float)
    operating_cost = float(costs_array.sum())
    terminal_value = float(
        terminal_price * (energy - initial_energy)
    )
    net_cost = operating_cost - terminal_value

    return DPSolution(
        actions_kw=actions_array,
        soc_path=soc_array,
        step_costs_eur=costs_array,
        start_idx=start,
        length=horizon,
        initial_soc=initial_soc,
        final_soc=float(soc_array[-1]),
        terminal_price_eur_per_kwh=terminal_price,
        terminal_value_eur=terminal_value,
        predicted_net_cost_eur=predicted_net_cost,
        operating_cost_eur=operating_cost,
        net_cost_eur=net_cost,
        soc_bins=int(soc_bins),
        action_levels_kw=action_levels_kw,
        value_by_hour_eur=V_by_hour,
    )


@dataclass
class DPBaselineResult:
    """Result of executing a DP policy through the canonical environment."""

    label: str
    start_idx: int
    length: int
    initial_soc: float
    final_soc: float
    min_soc: float
    max_soc: float
    no_storage_cost_eur: float
    dp_operating_cost_eur: float
    terminal_price_eur_per_kwh: float
    terminal_value_eur: float
    dp_net_cost_eur: float
    battery_value_eur: float
    battery_value_share: float | None
    gross_battery_value_eur: float
    gross_battery_value_share: float | None
    degradation_cost_eur_per_kwh: float
    degradation_cost_eur: float
    charge_kwh: float
    discharge_kwh: float
    throughput_kwh: float
    equivalent_full_cycles: float
    value_per_throughput_eur_per_kwh: float | None
    grid_cost_eur: float
    curtail_cost_eur: float
    violation_cost_eur: float
    unserved_cost_eur: float
    import_kwh: float
    export_kwh: float
    curtailed_kwh: float
    mean_charge_buy_price_eur_per_kwh: float | None
    mean_discharge_buy_price_eur_per_kwh: float | None
    mean_discharge_sell_price_eur_per_kwh: float | None
    soc_bins: int
    n_actions: int
    predicted_net_cost_eur: float
    executed_net_cost_eur: float
    price_mode: str
    tariff_name: str | None
    start_timestamp: str | None
    end_timestamp: str | None
    episode: EpisodeResult

    @property
    def actions_kw(self) -> np.ndarray:
        """Hourly requested battery powers, in kW."""
        return np.asarray(
            [s.requested_power_kw for s in self.episode.steps], dtype=float
        )

    @property
    def soc_path(self) -> np.ndarray:
        """SOC after each hour, with the initial SOC prepended."""
        return np.asarray(
            [self.initial_soc]
            + [s.soc_after for s in self.episode.steps],
            dtype=float,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "price_mode": self.price_mode,
            "tariff_name": self.tariff_name,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "start_idx": self.start_idx,
            "length": self.length,
            "initial_soc": self.initial_soc,
            "final_soc": self.final_soc,
            "min_soc": self.min_soc,
            "max_soc": self.max_soc,
            "no_storage_cost_eur": self.no_storage_cost_eur,
            "dp_operating_cost_eur": self.dp_operating_cost_eur,
            "terminal_price_eur_per_kwh": (
                self.terminal_price_eur_per_kwh
            ),
            "terminal_value_eur": self.terminal_value_eur,
            "dp_net_cost_eur": self.dp_net_cost_eur,
            "battery_value_eur": self.battery_value_eur,
            "battery_value_share": self.battery_value_share,
            "gross_battery_value_eur": self.gross_battery_value_eur,
            "gross_battery_value_share": self.gross_battery_value_share,
            "degradation_cost_eur_per_kwh": (
                self.degradation_cost_eur_per_kwh
            ),
            "degradation_cost_eur": self.degradation_cost_eur,
            "charge_kwh": self.charge_kwh,
            "discharge_kwh": self.discharge_kwh,
            "throughput_kwh": self.throughput_kwh,
            "equivalent_full_cycles": self.equivalent_full_cycles,
            "value_per_throughput_eur_per_kwh": (
                self.value_per_throughput_eur_per_kwh
            ),
            "grid_cost_eur": self.grid_cost_eur,
            "curtail_cost_eur": self.curtail_cost_eur,
            "violation_cost_eur": self.violation_cost_eur,
            "unserved_cost_eur": self.unserved_cost_eur,
            "import_kwh": self.import_kwh,
            "export_kwh": self.export_kwh,
            "curtailed_kwh": self.curtailed_kwh,
            "mean_charge_buy_price_eur_per_kwh": (
                self.mean_charge_buy_price_eur_per_kwh
            ),
            "mean_discharge_buy_price_eur_per_kwh": (
                self.mean_discharge_buy_price_eur_per_kwh
            ),
            "mean_discharge_sell_price_eur_per_kwh": (
                self.mean_discharge_sell_price_eur_per_kwh
            ),
            "soc_bins": self.soc_bins,
            "n_actions": self.n_actions,
            "predicted_net_cost_eur": self.predicted_net_cost_eur,
            "executed_net_cost_eur": self.executed_net_cost_eur,
        }

    def dispatch_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for step in self.episode.steps:
            rows.append(
                {
                    "t": step.t,
                    "timestamp": (
                        "" if step.timestamp is None else str(step.timestamp)
                    ),
                    "action_kw": step.requested_power_kw,
                    "applied_power_kw": step.applied_power_kw,
                    "soc": step.soc_after,
                    "grid_kw": step.grid_kw,
                    "price_buy_eur_per_kwh": step.price_buy_eur_per_kwh,
                    "price_sell_eur_per_kwh": step.price_sell_eur_per_kwh,
                    "grid_cost_eur": step.grid_cost_eur,
                    "curtail_cost_eur": step.curtail_cost_eur,
                    "violation_cost_eur": step.violation_cost_eur,
                    "unserved_load_cost_eur": step.unserved_load_cost_eur,
                    "degradation_cost_eur": step.degradation_cost_eur,
                    "total_cost_eur": step.total_cost_eur,
                    "charge_kwh": step.charge_kwh,
                    "discharge_kwh": step.discharge_kwh,
                    "curtailed_kw": step.curtailed_kw,
                    "unserved_load_kw": step.unserved_load_kw,
                }
            )
        return rows


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float | None:
    total = float(weights.sum())
    if total <= 0.0:
        return None
    return float(np.sum(values * weights) / total)


def run_dp_baseline(
    scenario: ScenarioArrays,
    config: ScenarioConfig | None = None,
    *,
    label: str = "dp",
    start_idx: int = 0,
    length: int | None = None,
    initial_soc: float | None = None,
    soc_bins: int = 81,
    action_levels: Sequence[float] | None = None,
    terminal_price_eur_per_kwh: float | None = None,
) -> DPBaselineResult:
    """Solve and execute a perfect-foresight DP baseline.

    The DP policy is executed through :class:`MicrogridEnv`; the execution cost
    is checked against the DP's own cost.  The environment should report no SOC
    or grid-import clipping, because the DP restricts itself to feasible
    actions.
    """
    config = config or ScenarioConfig()
    solution = solve_dp(
        scenario,
        config,
        start_idx=start_idx,
        length=length,
        initial_soc=initial_soc,
        soc_bins=soc_bins,
        action_levels=action_levels,
        terminal_price_eur_per_kwh=terminal_price_eur_per_kwh,
    )

    # No-storage reference through the canonical environment.
    no_storage_env = MicrogridEnv(
        scenario,
        config,
        start_idx=solution.start_idx,
        initial_soc=solution.initial_soc,
    )
    no_storage_episode = no_storage_env.run(
        np.zeros(solution.length, dtype=float),
        reset=False,
    )
    if len(no_storage_episode.steps) != solution.length:
        raise RuntimeError("no-storage episode length does not match DP horizon")
    no_storage_cost = no_storage_episode.total_cost_eur

    # Execute the DP policy through the same environment.
    env = MicrogridEnv(
        scenario,
        config,
        start_idx=solution.start_idx,
        initial_soc=solution.initial_soc,
    )
    episode = env.run(solution.actions_kw, reset=False)
    if len(episode.steps) != solution.length:
        raise RuntimeError("DP episode length does not match DP horizon")

    if episode.total_violation_cost_eur > 1e-6:
        raise RuntimeError(
            "DP policy incurred environment violation cost "
            f"{episode.total_violation_cost_eur:.6f}; DP feasibility does not "
            "match MicrogridEnv projection"
        )
    if abs(episode.total_cost_eur - solution.operating_cost_eur) > 1e-6:
        raise RuntimeError(
            "DP simulated cost does not match environment execution: "
            f"DP={solution.operating_cost_eur:.6f}, "
            f"env={episode.total_cost_eur:.6f}"
        )

    steps = episode.steps
    min_soc = min([solution.initial_soc] + [s.soc_after for s in steps])
    max_soc = max([solution.initial_soc] + [s.soc_after for s in steps])
    charge_kwh = episode.total_charge_kwh
    discharge_kwh = episode.total_discharge_kwh
    throughput_kwh = episode.total_throughput_kwh
    terminal_value = solution.terminal_value_eur
    degradation_cost = episode.total_degradation_cost_eur
    dp_net_cost = episode.total_cost_eur - terminal_value
    battery_value = no_storage_cost - dp_net_cost
    battery_value_share = (
        battery_value / no_storage_cost if no_storage_cost > 0.0 else None
    )
    gross_battery_value = battery_value + degradation_cost
    gross_battery_value_share = (
        gross_battery_value / no_storage_cost
        if no_storage_cost > 0.0
        else None
    )
    equivalent_full_cycles = (
        discharge_kwh / config.battery.usable_energy_kwh
        if config.battery.usable_energy_kwh > 0.0
        else float("nan")
    )
    value_per_throughput = (
        battery_value / throughput_kwh if throughput_kwh > 0.0 else None
    )

    charge_steps = [s for s in steps if s.charge_kwh > _EPS]
    discharge_steps = [s for s in steps if s.discharge_kwh > _EPS]
    mean_charge_buy = _weighted_mean(
        np.asarray([s.price_buy_eur_per_kwh for s in charge_steps]),
        np.asarray([s.charge_kwh for s in charge_steps]),
    )
    mean_discharge_buy = _weighted_mean(
        np.asarray([s.price_buy_eur_per_kwh for s in discharge_steps]),
        np.asarray([s.discharge_kwh for s in discharge_steps]),
    )
    mean_discharge_sell = _weighted_mean(
        np.asarray([s.price_sell_eur_per_kwh for s in discharge_steps]),
        np.asarray([s.discharge_kwh for s in discharge_steps]),
    )

    def timestamp_at(index: int) -> str | None:
        if scenario.timestamps is None:
            return None
        return str(scenario.timestamps[index])

    return DPBaselineResult(
        label=label,
        start_idx=solution.start_idx,
        length=solution.length,
        initial_soc=solution.initial_soc,
        final_soc=episode.final_soc,
        min_soc=float(min_soc),
        max_soc=float(max_soc),
        no_storage_cost_eur=float(no_storage_cost),
        dp_operating_cost_eur=float(episode.total_cost_eur),
        terminal_price_eur_per_kwh=solution.terminal_price_eur_per_kwh,
        terminal_value_eur=float(terminal_value),
        dp_net_cost_eur=float(dp_net_cost),
        battery_value_eur=float(battery_value),
        battery_value_share=(
            None if battery_value_share is None else float(battery_value_share)
        ),
        gross_battery_value_eur=float(gross_battery_value),
        gross_battery_value_share=(
            None
            if gross_battery_value_share is None
            else float(gross_battery_value_share)
        ),
        degradation_cost_eur_per_kwh=float(
            config.reward.degradation_cost_eur_per_kwh
        ),
        degradation_cost_eur=float(degradation_cost),
        charge_kwh=float(charge_kwh),
        discharge_kwh=float(discharge_kwh),
        throughput_kwh=float(throughput_kwh),
        equivalent_full_cycles=float(equivalent_full_cycles),
        value_per_throughput_eur_per_kwh=(
            None
            if value_per_throughput is None
            else float(value_per_throughput)
        ),
        grid_cost_eur=float(episode.total_grid_cost_eur),
        curtail_cost_eur=float(episode.total_curtail_cost_eur),
        violation_cost_eur=float(episode.total_violation_cost_eur),
        unserved_cost_eur=float(episode.total_unserved_cost_eur),
        import_kwh=float(episode.total_import_kwh),
        export_kwh=float(episode.total_export_kwh),
        curtailed_kwh=float(episode.total_curtailed_kwh),
        mean_charge_buy_price_eur_per_kwh=mean_charge_buy,
        mean_discharge_buy_price_eur_per_kwh=mean_discharge_buy,
        mean_discharge_sell_price_eur_per_kwh=mean_discharge_sell,
        soc_bins=solution.soc_bins,
        n_actions=int(len(solution.action_levels_kw)),
        predicted_net_cost_eur=solution.predicted_net_cost_eur,
        executed_net_cost_eur=float(dp_net_cost),
        price_mode=str(
            scenario.meta.get("price_mode", config.price_mode)
        ),
        tariff_name=(
            None
            if scenario.meta.get("tariff_name") is None
            else str(scenario.meta["tariff_name"])
        ),
        start_timestamp=timestamp_at(solution.start_idx),
        end_timestamp=timestamp_at(
            solution.start_idx + solution.length - 1
        ),
        episode=episode,
    )


def _to_datetime64(value: str) -> np.datetime64:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return np.datetime64(timestamp.to_datetime64())


def slice_by_time(
    scenario: ScenarioArrays,
    start: str,
    end: str,
) -> ScenarioArrays:
    """Slice a timestamped scenario to ``[start, end)``."""
    if scenario.timestamps is None:
        raise ValueError("slice_by_time requires scenario.timestamps")
    start_ts = _to_datetime64(start)
    end_ts = _to_datetime64(end)
    if end_ts <= start_ts:
        raise ValueError("end must be after start")
    timestamps = np.asarray(scenario.timestamps)
    begin = int(np.searchsorted(timestamps, start_ts, side="left"))
    stop = int(np.searchsorted(timestamps, end_ts, side="left"))
    if begin >= len(timestamps) or stop <= begin:
        raise ValueError(
            f"no scenario hours in [{start}, {end}); available range "
            f"{timestamps[0]}..{timestamps[-1]}"
        )
    return scenario.slice(begin, stop)


def _save_dispatch_csv(path: Path, result: DPBaselineResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = result.dispatch_rows()
    if not rows:
        raise ValueError("cannot write an empty dispatch")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: float | None, digits: int = 0) -> str:
    if value is None:
        return "n/a"
    if digits == 0:
        return f"{value:,.0f}"
    return f"{value:,.{digits}f}"


def _print_comparison(results: dict[str, DPBaselineResult]) -> None:
    print("=" * 104)
    print("Perfect-foresight DP baseline")
    print("=" * 104)
    print(
        f"{'scenario':<12} {'no-storage':>12} {'DP net':>12} "
        f"{'battery net':>12} {'share':>8} {'cycles':>8} "
        f"{'throughput':>12} {'final SOC':>9}"
    )
    for label, result in results.items():
        share = (
            "n/a"
            if result.battery_value_share is None
            else f"{100.0 * result.battery_value_share:.2f}%"
        )
        print(
            f"{label:<12} "
            f"{_fmt(result.no_storage_cost_eur):>12} "
            f"{_fmt(result.dp_net_cost_eur):>12} "
            f"{_fmt(result.battery_value_eur):>12} "
            f"{share:>8} "
            f"{_fmt(result.equivalent_full_cycles, 1):>8} "
            f"{_fmt(result.throughput_kwh):>12} "
            f"{result.final_soc:>9.3f}"
        )
    print("-" * 104)
    for label, result in results.items():
        print(
            f"{label}: charge {_fmt(result.charge_kwh)} kWh, "
            f"discharge {_fmt(result.discharge_kwh)} kWh, "
            f"mean charge buy "
            f"{_fmt(result.mean_charge_buy_price_eur_per_kwh, 4)} EUR/kWh, "
            f"mean discharge buy "
            f"{_fmt(result.mean_discharge_buy_price_eur_per_kwh, 4)} EUR/kWh, "
            f"degradation {_fmt(result.degradation_cost_eur)} EUR "
            f"({result.degradation_cost_eur_per_kwh:.4f} EUR/kWh), "
            f"gross value {_fmt(result.gross_battery_value_eur)} EUR"
        )
    print("=" * 104)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the perfect-foresight DP baseline on the original wholesale "
            "scenario and a TOU tariff."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help=(
            "scenario JSON (default: configs/scenario.json; "
            "use configs/scenario_tou.json for the TOU training config)"
        ),
    )
    parser.add_argument(
        "--tou-config",
        default=None,
        help=(
            "TOU tariff JSON (default: the config's tou_tariff_path, "
            "or configs/tariff_tou.json)"
        ),
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help=f"inclusive UTC start (default: {DEFAULT_START})",
    )
    parser.add_argument(
        "--end",
        default=DEFAULT_END,
        help=f"exclusive UTC end (default: {DEFAULT_END})",
    )
    parser.add_argument("--soc-bins", type=int, default=81)
    parser.add_argument("--initial-soc", type=float, default=None)
    parser.add_argument("--terminal-price", type=float, default=None)
    parser.add_argument(
        "--degradation-cost",
        type=float,
        default=None,
        help=(
            "override throughput degradation cost in EUR/kWh "
            "(default: value in scenario JSON)"
        ),
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="summary JSON path",
    )
    parser.add_argument(
        "--dispatch-dir",
        default=str(DEFAULT_DISPATCH_DIR),
        help="directory for per-hour dispatch CSV files",
    )
    parser.add_argument(
        "--no-dispatch",
        action="store_true",
        help="do not write per-hour dispatch CSV files",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    config = (
        ScenarioConfig.from_json(config_path)
        if config_path.exists()
        else ScenarioConfig()
    )
    if args.degradation_cost is not None:
        config = replace(
            config,
            reward=replace(
                config.reward,
                degradation_cost_eur_per_kwh=args.degradation_cost,
            ),
        )

    # This CLI intentionally compares the base wholesale scenario with TOU.
    # If the supplied config is already a TOU training config, load its raw
    # wholesale base first; otherwise the "wholesale" label would silently be
    # TOU as well.
    if args.tou_config is None:
        if config.tou_tariff_path:
            tou_path = Path(config.tou_tariff_path)
            if not tou_path.is_absolute():
                tou_path = ROOT / tou_path
        else:
            tou_path = DEFAULT_TOU_CONFIG
    else:
        tou_path = Path(args.tou_config)

    base_config = config
    if config.price_mode == "tou":
        base_config = replace(config, price_mode="wholesale")

    scenario = load_scenario(config=base_config)
    period = slice_by_time(scenario, args.start, args.end)
    period = fill_invalid_hours(period)
    filled = int(period.meta.get("invalid_hours_filled", 0))
    if filled:
        print(
            f"filled {filled} invalid hour(s) in "
            f"[{args.start}, {args.end}) by linear interpolation"
        )

    tariff = TouTariff.from_json(tou_path)
    tou_period = apply_tou_tariff(period, tariff)

    results: dict[str, DPBaselineResult] = {}
    for label, scenario_part in (
        ("wholesale", period),
        ("tou", tou_period),
    ):
        print(f"running DP: {label} ...")
        results[label] = run_dp_baseline(
            scenario_part,
            config,
            label=label,
            start_idx=0,
            length=len(scenario_part),
            initial_soc=args.initial_soc,
            soc_bins=args.soc_bins,
            terminal_price_eur_per_kwh=args.terminal_price,
        )

    _print_comparison(results)

    payload = {
        "metadata": {
            "generated_by": "environment.dp",
            "config": str(config_path),
            "config_price_mode": config.price_mode,
            "tou_config": str(tou_path),
            "start": args.start,
            "end": args.end,
            "hours": len(period),
            "invalid_hours_filled": filled,
            "soc_bins": args.soc_bins,
            "initial_soc": results["wholesale"].initial_soc,
            "terminal_price_mode": (
                "explicit"
                if args.terminal_price is not None
                else "mean_buy_price_per_scenario"
            ),
            "terminal_price_eur_per_kwh": args.terminal_price,
            "degradation_cost_eur_per_kwh": (
                config.reward.degradation_cost_eur_per_kwh
            ),
            "note": (
                "Perfect-foresight DP benchmark. It is not a forecast-based "
                "policy and must not be used as an input feature."
            ),
        },
        "results": {label: result.summary() for label, result in results.items()},
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"saved summary to {output_path}")

    if not args.no_dispatch:
        dispatch_dir = Path(args.dispatch_dir)
        for label, result in results.items():
            path = dispatch_dir / f"dp_dispatch_{label}.csv"
            _save_dispatch_csv(path, result)
            print(f"saved dispatch to {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
