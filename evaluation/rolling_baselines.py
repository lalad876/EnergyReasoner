"""Rolling-policy baselines with one consistent terminal-value accounting.

All rolling policies see the same forecast provider and execute on the same
actual hours.  The perfect-foresight DP is included only as an upper bound and
uses the same terminal price.  This is the reference table that SFT/RFT/GRPO
policies should be compared against.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from environment.config import ScenarioConfig
from environment.data import DEFAULT_TRAINING_CONFIG, load_scenario
from environment.dp import run_dp_baseline
from environment.microgrid import ScenarioArrays
from forecasting.forecast_v0 import ForecastV0
from forecasting.policy_interface import (
    ForecastThresholdPolicy,
    PolicyObservation,
    RollingResult,
    SeasonalNaiveForecaster,
    run_rolling_policy,
)
from training.dp_labels import SPLIT_RANGES, RollingDPPolicy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "evaluation" / "rolling_baselines.json"


@dataclass(frozen=True)
class ZeroPolicy:
    """No battery action; keeps the initial SOC for the whole run."""

    def __call__(self, observation: PolicyObservation) -> list[float]:
        return [0.0] * observation.block_hours


def _range_indices(
    scenario: ScenarioArrays,
    start: str,
    end: str,
) -> tuple[int, int]:
    if scenario.timestamps is None:
        raise ValueError("evaluation requires scenario timestamps")
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None)
    if end_ts.tzinfo is not None:
        end_ts = end_ts.tz_convert("UTC").tz_localize(None)
    start_idx = int(
        np.searchsorted(
            scenario.timestamps,
            np.datetime64(start_ts.to_datetime64()),
            side="left",
        )
    )
    end_idx = int(
        np.searchsorted(
            scenario.timestamps,
            np.datetime64(end_ts.to_datetime64()),
            side="left",
        )
    )
    if start_idx >= len(scenario) or end_idx <= start_idx:
        raise ValueError(f"invalid evaluation range {start!r}..{end!r}")
    return start_idx, end_idx


def _rolling_row(
    name: str,
    result: RollingResult,
    *,
    initial_soc: float,
    terminal_price: float,
    no_storage_cost: float,
    config: ScenarioConfig,
) -> dict[str, Any]:
    usable = config.battery.usable_energy_kwh
    capacity = config.battery.capacity_kwh
    energy_initial = initial_soc * capacity
    energy_final = result.episode.final_soc * capacity
    terminal_value = terminal_price * (energy_final - energy_initial)
    raw_cost = result.episode.total_cost_eur
    net_cost = raw_cost - terminal_value
    cycles = (
        result.episode.total_discharge_kwh / usable if usable > 0 else None
    )
    start = result.episode.steps[0]
    end = result.episode.steps[-1]
    return {
        "name": name,
        "deployable": name != "perfect_foresight_dp",
        "start_timestamp": str(start.timestamp),
        "end_timestamp": str(end.timestamp),
        "hours": len(result.episode.steps),
        "blocks": len(result.blocks),
        "initial_soc": initial_soc,
        "final_soc": result.episode.final_soc,
        "raw_cost_eur": raw_cost,
        "terminal_value_eur": terminal_value,
        "net_cost_eur": net_cost,
        "battery_value_eur": no_storage_cost - net_cost,
        "battery_value_share": (
            (no_storage_cost - net_cost) / no_storage_cost
            if no_storage_cost
            else None
        ),
        "grid_cost_eur": result.episode.total_grid_cost_eur,
        "curtailment_cost_eur": float(
            sum(step.curtail_cost_eur for step in result.episode.steps)
        ),
        "unserved_load_cost_eur": float(
            sum(step.unserved_load_cost_eur for step in result.episode.steps)
        ),
        "violation_cost_eur": float(
            sum(step.violation_cost_eur for step in result.episode.steps)
        ),
        "degradation_cost_eur": result.episode.total_degradation_cost_eur,
        "grid_import_kwh": float(
            sum(step.import_kwh for step in result.episode.steps)
        ),
        "grid_export_kwh": float(
            sum(step.export_kwh for step in result.episode.steps)
        ),
        "throughput_kwh": float(
            sum(step.throughput_kwh for step in result.episode.steps)
        ),
        "charge_kwh": result.episode.total_charge_kwh,
        "discharge_kwh": result.episode.total_discharge_kwh,
        "equivalent_full_cycles": cycles,
        "event_hours": dict(result.episode.event_hours),
        "forecast_source": result.forecast_source,
        "stop_reason": result.stop_reason,
    }


def _run_rolling(
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    *,
    start_idx: int,
    stop_idx: int,
    provider: ForecastV0,
    policy: Any,
    initial_soc: float,
) -> RollingResult:
    # Keep history before the split start, but not actuals after the split end.
    run_scenario = scenario.slice(0, stop_idx)
    return run_rolling_policy(
        run_scenario,
        config,
        provider,
        policy,
        start_idx=start_idx,
        initial_soc=initial_soc,
    )


def evaluate_split(
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    *,
    split: str,
    start: str,
    end: str,
    initial_soc: float | None = None,
    soc_bins: int = 81,
) -> dict[str, Any]:
    start_idx, stop_idx = _range_indices(scenario, start, end)
    if initial_soc is None:
        initial_soc = config.battery.initial_soc
    run_scenario = scenario.slice(0, stop_idx)
    provider = ForecastV0(
        base=SeasonalNaiveForecaster(run_scenario, horizon_hours=24, lag_hours=24)
    )

    zero = _run_rolling(
        scenario,
        config,
        start_idx=start_idx,
        stop_idx=stop_idx,
        provider=provider,
        policy=ZeroPolicy(),
        initial_soc=initial_soc,
    )
    threshold = _run_rolling(
        scenario,
        config,
        start_idx=start_idx,
        stop_idx=stop_idx,
        provider=provider,
        policy=ForecastThresholdPolicy(),
        initial_soc=initial_soc,
    )
    rolling_dp = _run_rolling(
        scenario,
        config,
        start_idx=start_idx,
        stop_idx=stop_idx,
        provider=provider,
        policy=RollingDPPolicy(config=config, soc_bins=soc_bins),
        initial_soc=initial_soc,
    )

    lengths = {
        len(zero.episode.steps),
        len(threshold.episode.steps),
        len(rolling_dp.episode.steps),
    }
    if len(lengths) != 1:
        raise RuntimeError(
            "rolling policies did not execute the same number of hours: "
            f"{sorted(lengths)}"
        )
    length = lengths.pop()
    executed = scenario.slice(start_idx, start_idx + length)
    terminal_price = float(np.mean(executed.price_buy_eur_per_kwh))
    no_storage_cost = zero.episode.total_cost_eur

    rows = [
        _rolling_row(
            "no_storage",
            zero,
            initial_soc=initial_soc,
            terminal_price=terminal_price,
            no_storage_cost=no_storage_cost,
            config=config,
        ),
        _rolling_row(
            "forecast_threshold",
            threshold,
            initial_soc=initial_soc,
            terminal_price=terminal_price,
            no_storage_cost=no_storage_cost,
            config=config,
        ),
        _rolling_row(
            "forecast_constrained_dp",
            rolling_dp,
            initial_soc=initial_soc,
            terminal_price=terminal_price,
            no_storage_cost=no_storage_cost,
            config=config,
        ),
    ]

    perfect = run_dp_baseline(
        scenario,
        config,
        label="perfect_foresight_dp",
        start_idx=start_idx,
        length=length,
        initial_soc=initial_soc,
        soc_bins=soc_bins,
        terminal_price_eur_per_kwh=terminal_price,
    )
    rows.append(
        {
            "name": "perfect_foresight_dp",
            "deployable": False,
            "start_timestamp": perfect.start_timestamp,
            "end_timestamp": perfect.end_timestamp,
            "hours": perfect.length,
            "blocks": None,
            "initial_soc": perfect.initial_soc,
            "final_soc": perfect.final_soc,
            "raw_cost_eur": perfect.dp_operating_cost_eur,
            "terminal_value_eur": perfect.terminal_value_eur,
            "net_cost_eur": perfect.dp_net_cost_eur,
            "battery_value_eur": perfect.battery_value_eur,
            "battery_value_share": perfect.battery_value_share,
            "grid_cost_eur": perfect.grid_cost_eur,
            "degradation_cost_eur": perfect.degradation_cost_eur,
            "charge_kwh": perfect.charge_kwh,
            "discharge_kwh": perfect.discharge_kwh,
            "equivalent_full_cycles": perfect.equivalent_full_cycles,
            "event_hours": dict(perfect.episode.event_hours),
            "forecast_source": "future_actuals",
            "stop_reason": None,
        }
    )

    return {
        "split": split,
        "start": start,
        "end": end,
        "start_idx": start_idx,
        "stop_idx": stop_idx,
        "hours": length,
        "initial_soc": initial_soc,
        "terminal_price_eur_per_kwh": terminal_price,
        "soc_bins": soc_bins,
        "policies": rows,
    }


def _print_table(result: dict[str, Any]) -> None:
    print("=" * 96)
    print(
        f"{result['split']}: {result['hours']} hours | "
        f"initial SOC {result['initial_soc']:.3f} | "
        f"terminal price {result['terminal_price_eur_per_kwh']:.4f} EUR/kWh"
    )
    print("=" * 96)
    print(
        f"{'policy':<24} {'raw EUR':>12} {'net EUR':>12} "
        f"{'value EUR':>12} {'cycles':>8} {'final SOC':>10}"
    )
    for row in result["policies"]:
        cycles = row["equivalent_full_cycles"]
        print(
            f"{row['name']:<24} {row['raw_cost_eur']:>12,.2f} "
            f"{row['net_cost_eur']:>12,.2f} "
            f"{row['battery_value_eur']:>12,.2f} "
            f"{cycles:>8.1f} {row['final_soc']:>10.3f}"
        )
    print("=" * 96)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare no-storage, threshold, forecast-DP and perfect DP."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_TRAINING_CONFIG),
        help="scenario JSON (default: configs/scenario_tou.json)",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test", "both"),
        default="both",
    )
    parser.add_argument("--initial-soc", type=float, default=None)
    parser.add_argument("--soc-bins", type=int, default=81)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)

    config = ScenarioConfig.from_json(Path(args.config))
    scenario = load_scenario(config=config)
    splits = ["val", "test"] if args.split == "both" else [args.split]
    results: dict[str, Any] = {
        "metadata": {
            "config": str(args.config),
            "note": (
                "rolling policies use forecast v0; perfect-foresight DP is an "
                "upper bound only"
            ),
        },
        "splits": {},
    }
    for split in splits:
        start, end = SPLIT_RANGES[split]
        result = evaluate_split(
            scenario,
            config,
            split=split,
            start=start,
            end=end,
            initial_soc=args.initial_soc,
            soc_bins=args.soc_bins,
        )
        results["splits"][split] = result
        _print_table(result)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"saved to {output}")
    return 0


__all__ = ["ZeroPolicy", "evaluate_split", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
