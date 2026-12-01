"""Control-oriented battery energy storage model.

This is deliberately not an electrochemical or degradation model.  It provides
the physics needed for dispatch experiments:

    E_{t+1} = E_t + eta_charge * P_charge * dt
                    - P_discharge / eta_discharge * dt

with positive power = charging and negative power = discharging.  SOC limits
are enforced by a projection layer so that requested actions can be logged as
violations while the simulator continues with a feasible action.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import BatteryConfig

_EPS = 1e-9


@dataclass(frozen=True)
class BatteryState:
    """Energy state of the battery.

    ``capacity_kwh`` is stored as well so that ``soc`` is available without
    passing the model around.
    """

    energy_kwh: float
    capacity_kwh: float

    @property
    def soc(self) -> float:
        return self.energy_kwh / self.capacity_kwh

    def with_energy(self, energy_kwh: float) -> "BatteryState":
        return BatteryState(
            energy_kwh=float(energy_kwh), capacity_kwh=self.capacity_kwh
        )


@dataclass(frozen=True)
class BatteryStepInfo:
    """Diagnostics for one battery transition."""

    requested_power_kw: float
    applied_power_kw: float
    charge_kwh: float
    discharge_kwh: float
    throughput_kwh: float
    soc_before: float
    soc_after: float
    energy_delta_kwh: float
    clipped_kw: float
    clipped_reason: str
    energy_clamped_kwh: float


class BatteryModel:
    """Battery dynamics, feasible-power bounds and action projection."""

    def __init__(self, config: BatteryConfig):
        self.config = config

    @property
    def min_energy_kwh(self) -> float:
        return self.config.min_energy_kwh

    @property
    def max_energy_kwh(self) -> float:
        return self.config.max_energy_kwh

    @property
    def usable_energy_kwh(self) -> float:
        return self.config.usable_energy_kwh

    def initial_state(self, soc: float | None = None) -> BatteryState:
        """Create an initial state at ``soc`` (default: configured initial SOC)."""
        value = self.config.initial_soc if soc is None else float(soc)
        if not math.isfinite(value):
            raise ValueError(f"soc must be finite, got {value!r}")
        if not (
            self.config.soc_min - _EPS
            <= value
            <= self.config.soc_max + _EPS
        ):
            raise ValueError(
                f"soc must be within [{self.config.soc_min}, "
                f"{self.config.soc_max}], got {value!r}"
            )
        return BatteryState(
            energy_kwh=value * self.config.capacity_kwh,
            capacity_kwh=self.config.capacity_kwh,
        )

    def power_bounds(
        self,
        state: BatteryState,
        dt_hours: float | None = None,
    ) -> tuple[float, float]:
        """Return the feasible ``(p_min, p_max)`` in kW.

        ``p_max`` is the largest charging power that still respects both the
        rated power and the SOC upper limit.  ``p_min`` (negative) is the
        largest discharging power that respects rated power and SOC lower limit.
        """
        dt = self.config.dt_hours if dt_hours is None else float(dt_hours)
        if dt <= 0.0:
            raise ValueError(f"dt_hours must be positive, got {dt!r}")

        headroom_kwh = max(0.0, self.max_energy_kwh - state.energy_kwh)
        available_kwh = max(0.0, state.energy_kwh - self.min_energy_kwh)

        p_max = min(
            self.config.rated_power_kw,
            headroom_kwh / (self.config.eta_charge * dt),
        )
        p_min = -min(
            self.config.rated_power_kw,
            available_kwh * self.config.eta_discharge / dt,
        )
        return p_min, p_max

    def project(
        self,
        state: BatteryState,
        requested_power_kw: float,
        dt_hours: float | None = None,
        lower_bound_kw: float | None = None,
        upper_bound_kw: float | None = None,
    ) -> tuple[float, float, str, bool]:
        """Project a requested power into the feasible interval.

        Additional external bounds can be supplied (for example, a grid import
        limit).  Returns ``(applied_power_kw, clipped_kw, reason,
        infeasible_intersection)``.  When the intersection is empty, the model
        applies the lower bound (maximum discharge) so the caller can record the
        remaining unserved load rather than silently dropping it.
        """
        p_min, p_max = self.power_bounds(state, dt_hours)
        if lower_bound_kw is not None:
            p_min = max(p_min, float(lower_bound_kw))
        if upper_bound_kw is not None:
            p_max = min(p_max, float(upper_bound_kw))

        requested = float(requested_power_kw)
        if not math.isfinite(requested):
            raise ValueError(f"requested_power_kw must be finite, got {requested!r}")

        infeasible = p_min > p_max + _EPS
        if infeasible:
            applied = p_min
            reason = "infeasible_external_bounds"
        else:
            applied = min(max(requested, p_min), p_max)
            if requested > p_max + _EPS:
                reason = "upper_bound"
            elif requested < p_min - _EPS:
                reason = "lower_bound"
            else:
                reason = "none"

        return applied, requested - applied, reason, infeasible

    def step(
        self,
        state: BatteryState,
        applied_power_kw: float,
        dt_hours: float | None = None,
    ) -> tuple[BatteryState, BatteryStepInfo]:
        """Advance the battery by one interval.

        ``applied_power_kw`` is expected to be feasible.  It is clamped as a
        safety net; the returned diagnostics make any clamping visible.
        """
        dt = self.config.dt_hours if dt_hours is None else float(dt_hours)
        if dt <= 0.0:
            raise ValueError(f"dt_hours must be positive, got {dt!r}")

        p_min, p_max = self.power_bounds(state, dt)
        requested = float(applied_power_kw)
        p = min(max(requested, p_min), p_max)
        clipped = requested - p

        charge_kwh = max(p, 0.0) * dt
        discharge_kwh = max(-p, 0.0) * dt
        energy_delta = (
            self.config.eta_charge * charge_kwh
            - discharge_kwh / self.config.eta_discharge
        )
        energy_next_raw = state.energy_kwh + energy_delta
        energy_next = min(max(energy_next_raw, 0.0), self.config.capacity_kwh)
        energy_clamped = energy_next_raw - energy_next

        next_state = BatteryState(
            energy_kwh=energy_next,
            capacity_kwh=self.config.capacity_kwh,
        )
        info = BatteryStepInfo(
            requested_power_kw=requested,
            applied_power_kw=p,
            charge_kwh=charge_kwh,
            discharge_kwh=discharge_kwh,
            throughput_kwh=charge_kwh + discharge_kwh,
            soc_before=state.soc,
            soc_after=next_state.soc,
            energy_delta_kwh=next_state.energy_kwh - state.energy_kwh,
            clipped_kw=clipped,
            clipped_reason="soc_or_power" if abs(clipped) > _EPS else "none",
            energy_clamped_kwh=energy_clamped,
        )
        return next_state, info

    def __repr__(self) -> str:
        cfg = self.config
        return (
            "BatteryModel("
            f"{cfg.rated_power_kw:g} kW, {cfg.capacity_kwh:g} kWh, "
            f"SOC [{cfg.soc_min:g}, {cfg.soc_max:g}], "
            f"eta_c={cfg.eta_charge:g}, eta_d={cfg.eta_discharge:g})"
        )


__all__ = ["BatteryModel", "BatteryState", "BatteryStepInfo"]
