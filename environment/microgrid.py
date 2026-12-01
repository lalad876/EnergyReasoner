"""Hourly microgrid environment for industrial-park dispatch experiments.

The environment is a pure simulator.  It receives actual exogenous data
(PV, wind, load, prices) and battery actions.  Forecasts are *not* used here;
the policy wrapper is responsible for building the information set that the
model sees.  This separation is what keeps forecast error and policy quality
from being mixed together.

Power balance (positive grid = import, negative grid = export):

    P_grid = P_load + P_battery - P_pv - P_wind - P_curtailed

Sign convention: positive battery power = charging, negative = discharging.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

from .battery import BatteryModel, BatteryState
from .config import ScenarioConfig

_EPS = 1e-9


@dataclass
class ScenarioArrays:
    """Actual exogenous time series for one scenario.

    All arrays are one-dimensional and aligned to the same hourly index.  A
    ``valid_mask`` marks hours that may be simulated; invalid hours are kept in
    the arrays so that window construction can reject whole blocks without
    silently changing the time axis.
    """

    pv_kw: np.ndarray
    wind_kw: np.ndarray
    load_kw: np.ndarray
    price_buy_eur_per_kwh: np.ndarray
    price_sell_eur_per_kwh: np.ndarray
    timestamps: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    spot_price_eur_per_kwh: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "pv_kw",
            "wind_kw",
            "load_kw",
            "price_buy_eur_per_kwh",
            "price_sell_eur_per_kwh",
        ):
            array = np.asarray(getattr(self, name), dtype=float)
            if array.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional")
            setattr(self, name, array)

        n = len(self.pv_kw)
        for name in (
            "wind_kw",
            "load_kw",
            "price_buy_eur_per_kwh",
            "price_sell_eur_per_kwh",
        ):
            if len(getattr(self, name)) != n:
                raise ValueError(
                    f"all scenario arrays must have the same length; "
                    f"pv_kw has {n}, {name} has {len(getattr(self, name))}"
                )

        if self.timestamps is not None:
            self.timestamps = np.asarray(self.timestamps)
            if len(self.timestamps) != n:
                raise ValueError("timestamps must have the same length as arrays")

        if self.valid_mask is None:
            self.valid_mask = np.ones(n, dtype=bool)
        else:
            self.valid_mask = np.asarray(self.valid_mask, dtype=bool)
            if len(self.valid_mask) != n:
                raise ValueError("valid_mask must have the same length as arrays")

        if self.spot_price_eur_per_kwh is not None:
            self.spot_price_eur_per_kwh = np.asarray(
                self.spot_price_eur_per_kwh, dtype=float
            )
            if len(self.spot_price_eur_per_kwh) != n:
                raise ValueError(
                    "spot_price_eur_per_kwh must have the same length as arrays"
                )

        # Valid hours must contain finite physical data.  Invalid hours may
        # contain NaN and are rejected by MicrogridEnv.step().
        for name in (
            "pv_kw",
            "wind_kw",
            "load_kw",
            "price_buy_eur_per_kwh",
            "price_sell_eur_per_kwh",
        ):
            array = getattr(self, name)
            bad = self.valid_mask & ~np.isfinite(array)
            if bad.any():
                index = int(np.flatnonzero(bad)[0])
                raise ValueError(
                    f"{name} has a non-finite value at valid index {index}"
                )

    def __len__(self) -> int:
        return len(self.pv_kw)

    def slice(self, start: int, stop: int | None = None) -> "ScenarioArrays":
        return ScenarioArrays(
            pv_kw=self.pv_kw[start:stop],
            wind_kw=self.wind_kw[start:stop],
            load_kw=self.load_kw[start:stop],
            price_buy_eur_per_kwh=self.price_buy_eur_per_kwh[start:stop],
            price_sell_eur_per_kwh=self.price_sell_eur_per_kwh[start:stop],
            timestamps=None
            if self.timestamps is None
            else self.timestamps[start:stop],
            valid_mask=self.valid_mask[start:stop],
            spot_price_eur_per_kwh=None
            if self.spot_price_eur_per_kwh is None
            else self.spot_price_eur_per_kwh[start:stop],
            meta=dict(self.meta),
        )

    def is_valid(self, start: int, length: int = 1) -> bool:
        return bool(self.valid_mask[start : start + length].all())


@dataclass
class StepResult:
    """One hourly transition, with all reward components made explicit."""

    t: int
    timestamp: Any
    requested_power_kw: float
    applied_power_kw: float
    soc_before: float
    soc_after: float
    pv_kw: float
    wind_kw: float
    load_kw: float
    curtailed_kw: float
    curtailed_pv_kw: float
    curtailed_wind_kw: float
    grid_kw: float
    price_buy_eur_per_kwh: float
    price_sell_eur_per_kwh: float
    import_kwh: float
    export_kwh: float
    grid_cost_eur: float
    curtail_cost_eur: float
    violation_cost_eur: float
    unserved_load_cost_eur: float
    degradation_cost_eur: float
    total_cost_eur: float
    reward: float
    charge_kwh: float
    discharge_kwh: float
    throughput_kwh: float
    clipped_kw: float
    clip_reason: str
    soc_power_violation_kw: float
    grid_import_violation_kw: float
    unserved_load_kw: float
    unserved_kwh: float
    done: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.timestamp is not None:
            payload["timestamp"] = str(self.timestamp)
        return payload


@dataclass
class EpisodeResult:
    """Aggregated result of a sequence of hourly steps."""

    steps: list[StepResult]
    initial_soc: float
    final_soc: float
    total_cost_eur: float
    total_reward: float
    total_grid_cost_eur: float
    total_curtail_cost_eur: float
    total_violation_cost_eur: float
    total_unserved_cost_eur: float
    total_degradation_cost_eur: float
    total_import_kwh: float
    total_export_kwh: float
    total_curtailed_kwh: float
    total_charge_kwh: float
    total_discharge_kwh: float
    total_throughput_kwh: float
    total_unserved_kwh: float
    event_hours: dict[str, int]

    @classmethod
    def from_steps(
        cls, steps: Sequence[StepResult], initial_soc: float
    ) -> "EpisodeResult":
        if not steps:
            raise ValueError("cannot build an EpisodeResult from zero steps")
        steps = list(steps)
        return cls(
            steps=steps,
            initial_soc=float(initial_soc),
            final_soc=float(steps[-1].soc_after),
            total_cost_eur=float(sum(s.total_cost_eur for s in steps)),
            total_reward=float(sum(s.reward for s in steps)),
            total_grid_cost_eur=float(sum(s.grid_cost_eur for s in steps)),
            total_curtail_cost_eur=float(
                sum(s.curtail_cost_eur for s in steps)
            ),
            total_violation_cost_eur=float(
                sum(s.violation_cost_eur for s in steps)
            ),
            total_unserved_cost_eur=float(
                sum(s.unserved_load_cost_eur for s in steps)
            ),
            total_degradation_cost_eur=float(
                sum(s.degradation_cost_eur for s in steps)
            ),
            total_import_kwh=float(sum(s.import_kwh for s in steps)),
            total_export_kwh=float(sum(s.export_kwh for s in steps)),
            total_curtailed_kwh=float(sum(s.curtailed_kw for s in steps)),
            total_charge_kwh=float(sum(s.charge_kwh for s in steps)),
            total_discharge_kwh=float(sum(s.discharge_kwh for s in steps)),
            total_throughput_kwh=float(sum(s.throughput_kwh for s in steps)),
            total_unserved_kwh=float(sum(s.unserved_kwh for s in steps)),
            event_hours={
                "soc_or_power_clip": int(
                    sum(s.soc_power_violation_kw > _EPS for s in steps)
                ),
                "grid_import_clip": int(
                    sum(s.grid_import_violation_kw > _EPS for s in steps)
                ),
                "unserved_load": int(
                    sum(s.unserved_load_kw > _EPS for s in steps)
                ),
                "curtailment": int(
                    sum(s.curtailed_kw > _EPS for s in steps)
                ),
            },
        )

    def summary(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("steps", None)
        return payload


class MicrogridEnv:
    """Single-bus microgrid simulator with one BESS.

    The environment does not decide actions, does not see forecasts, and does
    not add a terminal value.  A caller can run:
    - a 6-hour block: ``env.run(actions_of_length_6)``, or
    - a full day/year: ``env.run(actions_of_length_T)``, or
    - rolling blocks: repeatedly call ``env.run(actions, reset=False)``.

    Safety projection:
    - requested power is first clipped to the battery's SOC/rated bounds;
    - then charging is clipped so that ``load + charge - renewables`` does not
      exceed the import limit;
    - the clipped amount is logged and penalised, never silently discarded;
    - export-limit surplus is curtailed; unserved load is logged separately.
    """

    def __init__(
        self,
        scenario: ScenarioArrays,
        config: ScenarioConfig | None = None,
        start_idx: int = 0,
        initial_soc: float | None = None,
    ):
        self.scenario = scenario
        self.config = config or ScenarioConfig()
        self.battery = BatteryModel(self.config.battery)
        if not math.isclose(
            self.config.battery.dt_hours, 1.0, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                "ScenarioArrays are hourly; battery.dt_hours must be 1.0"
            )
        self.t = 0
        self.state: BatteryState | None = None
        self.initial_soc = 0.0
        self._episode_start_idx = int(start_idx)
        self.reset(start_idx=start_idx, initial_soc=initial_soc)

    @property
    def done(self) -> bool:
        return self.t >= len(self.scenario)

    def reset(
        self,
        start_idx: int = 0,
        initial_soc: float | None = None,
    ) -> BatteryState:
        if not 0 <= start_idx < len(self.scenario):
            raise ValueError(
                f"start_idx must be in [0, {len(self.scenario) - 1}], "
                f"got {start_idx!r}"
            )
        self.t = int(start_idx)
        self._episode_start_idx = int(start_idx)
        self.state = self.battery.initial_state(initial_soc)
        self.initial_soc = self.state.soc
        return self.state

    def step(self, requested_power_kw: float) -> StepResult:
        """Execute one hourly action and return the transition."""
        if self.done:
            raise RuntimeError("episode is done; call reset() or run()")

        t = self.t
        if not self.scenario.valid_mask[t]:
            raise ValueError(
                f"scenario step {t} is invalid; reject this window before "
                "simulation"
            )

        dt = self.config.battery.dt_hours
        assert self.state is not None

        pv = max(0.0, float(self.scenario.pv_kw[t]))
        wind = max(0.0, float(self.scenario.wind_kw[t]))
        load = max(0.0, float(self.scenario.load_kw[t]))
        price_buy = float(self.scenario.price_buy_eur_per_kwh[t])
        price_sell = float(self.scenario.price_sell_eur_per_kwh[t])
        requested = float(requested_power_kw)
        if not math.isfinite(requested):
            raise ValueError(
                f"requested_power_kw must be finite, got {requested!r}"
            )

        # 1) Battery SOC / rated-power feasibility.
        p_min_soc, p_max_soc = self.battery.power_bounds(self.state, dt)
        p_after_soc = min(max(requested, p_min_soc), p_max_soc)
        soc_power_violation_kw = requested - p_after_soc

        # 2) Import limit.  We only clip *charging*; whether to discharge to
        # serve load is a policy decision.  If load alone exceeds the import
        # limit, the shortfall is recorded as unserved load below.
        p_max_import = (
            self.config.grid_import_max_kw - load + pv + wind
        )
        p_applied = p_after_soc
        if p_applied > 0.0 and p_applied > p_max_import:
            p_applied = max(0.0, p_max_import)
        grid_import_violation_kw = p_after_soc - p_applied

        # 3) Power balance before curtailment.
        grid_raw = load + p_applied - pv - wind

        # 4) Export-limit curtailment.  Curtailment can only reduce renewable
        # output; it cannot create energy.
        renewable = pv + wind
        curtailed_kw = max(
            0.0, -self.config.grid_export_max_kw - grid_raw
        )
        curtailed_kw = min(curtailed_kw, renewable)
        grid_kw = grid_raw + curtailed_kw

        # Numerical safety: the algebra above should already satisfy the
        # export limit.  If not, curtail the remaining renewable surplus.
        if grid_kw < -self.config.grid_export_max_kw - _EPS:
            extra = min(
                -self.config.grid_export_max_kw - grid_kw,
                max(0.0, renewable - curtailed_kw),
            )
            curtailed_kw += extra
            grid_kw += extra
        if grid_kw < -self.config.grid_export_max_kw - _EPS:
            grid_kw = -self.config.grid_export_max_kw

        # 5) Import limit after curtailment; any remaining shortfall is
        # unserved load (a reliability violation).
        unserved_load_kw = max(
            0.0, grid_kw - self.config.grid_import_max_kw
        )
        grid_kw = min(grid_kw, self.config.grid_import_max_kw)

        # 6) Battery physics.  This is done before cost accounting because the
        # degradation cost is charged on actual throughput.
        next_state, battery_info = self.battery.step(
            self.state, p_applied, dt
        )

        # 7) Costs and rewards.
        import_kwh = max(grid_kw, 0.0) * dt
        export_kwh = max(-grid_kw, 0.0) * dt
        grid_cost = import_kwh * price_buy - export_kwh * price_sell

        curtailed_kwh = curtailed_kw * dt
        curtail_cost = (
            curtailed_kwh
            * self.config.reward.curtailment_penalty_eur_per_kwh
        )

        violation_kwh = (
            abs(soc_power_violation_kw) + abs(grid_import_violation_kw)
        ) * dt
        violation_cost = (
            violation_kwh
            * self.config.reward.violation_penalty_eur_per_kwh
        )

        unserved_kwh = unserved_load_kw * dt
        unserved_cost = (
            unserved_kwh
            * self.config.reward.unserved_load_penalty_eur_per_kwh
        )

        degradation_cost = (
            battery_info.throughput_kwh
            * self.config.reward.degradation_cost_eur_per_kwh
        )

        total_cost = (
            grid_cost
            + curtail_cost
            + violation_cost
            + unserved_cost
            + degradation_cost
        )
        reward = -total_cost

        # 8) Curtailment attribution for renewable-specific diagnostics.
        if renewable > _EPS:
            curtail_share = min(1.0, curtailed_kw / renewable)
            curtailed_pv_kw = pv * curtail_share
            curtailed_wind_kw = wind * curtail_share
        else:
            curtailed_pv_kw = 0.0
            curtailed_wind_kw = 0.0

        reasons: list[str] = []
        if abs(soc_power_violation_kw) > _EPS:
            reasons.append("soc_or_power")
        if abs(grid_import_violation_kw) > _EPS:
            reasons.append("grid_import")
        clip_reason = "+".join(reasons) if reasons else "none"

        timestamp = (
            None if self.scenario.timestamps is None
            else self.scenario.timestamps[t]
        )
        done = (t + 1) >= len(self.scenario)

        result = StepResult(
            t=t,
            timestamp=timestamp,
            requested_power_kw=requested,
            applied_power_kw=p_applied,
            soc_before=self.state.soc,
            soc_after=next_state.soc,
            pv_kw=pv,
            wind_kw=wind,
            load_kw=load,
            curtailed_kw=curtailed_kw,
            curtailed_pv_kw=curtailed_pv_kw,
            curtailed_wind_kw=curtailed_wind_kw,
            grid_kw=grid_kw,
            price_buy_eur_per_kwh=price_buy,
            price_sell_eur_per_kwh=price_sell,
            import_kwh=import_kwh,
            export_kwh=export_kwh,
            grid_cost_eur=grid_cost,
            curtail_cost_eur=curtail_cost,
            violation_cost_eur=violation_cost,
            unserved_load_cost_eur=unserved_cost,
            degradation_cost_eur=degradation_cost,
            total_cost_eur=total_cost,
            reward=reward,
            charge_kwh=battery_info.charge_kwh,
            discharge_kwh=battery_info.discharge_kwh,
            throughput_kwh=battery_info.throughput_kwh,
            clipped_kw=requested - p_applied,
            clip_reason=clip_reason,
            soc_power_violation_kw=soc_power_violation_kw,
            grid_import_violation_kw=grid_import_violation_kw,
            unserved_load_kw=unserved_load_kw,
            unserved_kwh=unserved_kwh,
            done=done,
        )

        self.state = next_state
        self.t = t + 1
        return result

    def run(
        self,
        actions: Sequence[float],
        start_idx: int | None = None,
        initial_soc: float | None = None,
        reset: bool = True,
    ) -> EpisodeResult:
        """Run a block of hourly actions and aggregate the result.

        ``actions`` may contain 6, 24, or more values; the environment itself
        does not impose the LLM action-count contract.  If the scenario ends
        before the actions, the episode stops early.
        """
        if reset:
            self.reset(
                start_idx=(
                    self._episode_start_idx
                    if start_idx is None
                    else int(start_idx)
                ),
                initial_soc=initial_soc,
            )
        episode_initial_soc = self.state.soc if self.state is not None else 0.0
        steps: list[StepResult] = []
        for power in actions:
            if self.done:
                break
            steps.append(self.step(float(power)))
        return EpisodeResult.from_steps(steps, initial_soc=episode_initial_soc)

    def __repr__(self) -> str:
        return (
            f"MicrogridEnv(t={self.t}, n={len(self.scenario)}, "
            f"soc={self.state.soc:.3f})"
            if self.state is not None
            else f"MicrogridEnv(n={len(self.scenario)})"
        )


__all__ = [
    "EpisodeResult",
    "MicrogridEnv",
    "ScenarioArrays",
    "StepResult",
]
