"""Generate SFT labels with a forecast-constrained rolling DP.

The important separation is:

- the label policy sees only the 24-hour forecast window, current SOC and device
  parameters;
- the DP is solved on that forecast window, not on future actuals;
- the environment executes the first six actions against actuals and records
  the realised cost, which is metadata only and never enters the prompt.

This is different from :mod:`environment.dp`, which is a perfect-foresight
upper bound.  The perfect-foresight DP must not be used as an SFT label.

Run from the project root::

    .venv/Scripts/python.exe -m training.dp_labels --split train
    .venv/Scripts/python.exe -m training.dp_labels --split val
    .venv/Scripts/python.exe -m training.dp_labels --split test

Or generate all three splits in one call::

    .venv/Scripts/python.exe -m training.dp_labels --split all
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
from environment.dp import solve_dp
from environment.microgrid import ScenarioArrays
from forecasting.forecast_v0 import ForecastV0, available_origins
from forecasting.policy_interface import (
    DEFAULT_ACTION_LEVELS,
    DEFAULT_BLOCK_HOURS,
    DEFAULT_HORIZON_HOURS,
    ForecastProvider,
    PolicyObservation,
    RollingResult,
    SeasonalNaiveForecaster,
    run_rolling_policy,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "dataset"
DEFAULT_OUTPUT_TEMPLATE = "sft_{split}.jsonl"
DEFAULT_SUMMARY = ROOT / "dataset" / "dp_labels_summary.json"

SPLIT_RANGES = {
    "train": ("2015-01-01 00:00:00", "2018-01-01 00:00:00"),
    "val": ("2018-01-01 00:00:00", "2019-01-01 00:00:00"),
    "test": ("2019-01-01 00:00:00", "2020-01-01 00:00:00"),
}
_EPS = 1e-9


def _range_indices(
    scenario: ScenarioArrays,
    start: str,
    end: str,
) -> tuple[int, int]:
    """Resolve a [start, end) timestamp range to scenario indices.

    Unlike ``forecast_v0._timestamp_to_index``, the end timestamp may be one
    hour after the last scenario hour (for example 2020-01-01 for a 2019
    split).
    """
    if scenario.timestamps is None:
        raise ValueError("label generation requires scenario timestamps")
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None)
    if end_ts.tzinfo is not None:
        end_ts = end_ts.tz_convert("UTC").tz_localize(None)
    start_np = np.datetime64(start_ts.to_datetime64())
    end_np = np.datetime64(end_ts.to_datetime64())
    start_idx = int(np.searchsorted(scenario.timestamps, start_np, side="left"))
    end_idx = int(np.searchsorted(scenario.timestamps, end_np, side="left"))
    if start_idx >= len(scenario):
        raise ValueError(
            f"start {start!r} is after the available scenario range "
            f"{scenario.timestamps[0]}..{scenario.timestamps[-1]}"
        )
    if end_idx <= start_idx:
        raise ValueError(f"end {end!r} must be after start {start!r}")
    return start_idx, end_idx


def forecast_window_to_scenario(
    observation: PolicyObservation,
) -> ScenarioArrays:
    """Build the forecast-only scenario that the label DP is allowed to see."""
    forecast = observation.forecast
    horizon = forecast.horizon_hours
    return ScenarioArrays(
        pv_kw=forecast.pv_kw,
        wind_kw=forecast.wind_kw,
        load_kw=forecast.load_kw,
        price_buy_eur_per_kwh=forecast.price_buy_eur_per_kwh,
        price_sell_eur_per_kwh=forecast.price_sell_eur_per_kwh,
        timestamps=forecast.target_timestamps,
        valid_mask=np.ones(horizon, dtype=bool),
        meta={
            "price_mode": observation.price_mode,
            "forecast_source": forecast.source,
        },
    )


@dataclass(frozen=True)
class RollingDPPolicy:
    """A DP policy solved on the forecast window visible to a model.

    The DP horizon is the full forecast horizon (24 h by default).  Only the
    first decision block (6 h by default) is returned.  Energy left at the end
    of the forecast horizon is valued at the mean forecast buy price, matching
    the terminal-value convention in :func:`environment.dp.solve_dp`.
    """

    config: ScenarioConfig
    soc_bins: int = 81
    terminal_price_mode: str = "forecast_mean_buy"

    def __post_init__(self) -> None:
        if self.soc_bins < 2:
            raise ValueError("soc_bins must be >= 2")
        if self.terminal_price_mode != "forecast_mean_buy":
            raise ValueError(
                "only terminal_price_mode='forecast_mean_buy' is supported"
            )

    def __call__(self, observation: PolicyObservation) -> list[float]:
        forecast_scenario = forecast_window_to_scenario(observation)
        if self.terminal_price_mode == "forecast_mean_buy":
            terminal_price = float(
                np.mean(observation.forecast.price_buy_eur_per_kwh)
            )
        else:  # pragma: no cover - guarded by __post_init__
            raise ValueError(self.terminal_price_mode)

        solution = solve_dp(
            forecast_scenario,
            self.config,
            start_idx=0,
            length=observation.horizon_hours,
            initial_soc=observation.soc,
            soc_bins=self.soc_bins,
            action_levels=DEFAULT_ACTION_LEVELS,
            terminal_price_eur_per_kwh=terminal_price,
        )
        actions = (
            solution.actions_kw[: observation.block_hours]
            / self.config.battery.rated_power_kw
        )
        return np.clip(actions, -1.0, 1.0).astype(float).tolist()


def _next_available_origin(
    scenario: ScenarioArrays,
    *,
    search_from: int,
    stop_idx: int,
    history_hours: int,
    horizon_hours: int,
    block_hours: int,
    origin_step_hours: int,
) -> int | None:
    """Find the next origin whose history and forecast window are valid."""
    for origin in available_origins(
        scenario,
        start_idx=max(0, search_from),
        stop_idx=stop_idx,
        origin_step_hours=origin_step_hours,
        history_hours=history_hours,
        horizon_hours=horizon_hours,
    ):
        if origin + block_hours <= stop_idx:
            return origin
    return None


def _block_record(
    *,
    split: str,
    block_index: int,
    block: Any,
    episode_index: int,
    episode_origin: int,
) -> dict[str, Any]:
    observation = block.observation
    episode = block.episode
    events = dict(episode.event_hours)
    is_valid = bool(
        episode.total_violation_cost_eur <= _EPS
        and episode.total_unserved_cost_eur <= _EPS
        and events.get("soc_or_power_clip", 0) == 0
        and events.get("grid_import_clip", 0) == 0
        and events.get("unserved_load", 0) == 0
    )
    return {
        "id": f"{split}-{observation.origin_idx:06d}",
        "split": split,
        "prompt": observation.to_prompt_dict(),
        "completion": {
            "battery_power_ratio": [
                float(value) for value in block.normalized_actions
            ]
        },
        "metadata": {
            "episode_index": int(episode_index),
            "episode_origin_idx": int(episode_origin),
            "block_index": int(block_index),
            "origin_idx": int(observation.origin_idx),
            "origin_timestamp": str(observation.forecast.origin_timestamp),
            "forecast_source": observation.forecast.source,
            "soc_before": float(observation.soc),
            "soc_after": float(episode.final_soc),
            "label_actions_kw": [float(value) for value in block.actions_kw],
            "actual_block_cost_eur": float(episode.total_cost_eur),
            "actual_block_reward_eur": float(-episode.total_cost_eur),
            "actual_block_grid_cost_eur": float(episode.total_grid_cost_eur),
            "actual_block_degradation_cost_eur": float(
                episode.total_degradation_cost_eur
            ),
            "actual_block_curtail_cost_eur": float(
                episode.total_curtail_cost_eur
            ),
            "actual_block_violation_cost_eur": float(
                episode.total_violation_cost_eur
            ),
            "actual_block_unserved_cost_eur": float(
                episode.total_unserved_cost_eur
            ),
            "actual_block_import_kwh": float(episode.total_import_kwh),
            "actual_block_export_kwh": float(episode.total_export_kwh),
            "actual_block_event_hours": events,
            "valid": is_valid,
        },
    }


def generate_label_records(
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    *,
    split: str,
    start: str,
    end: str,
    initial_soc: float | None = None,
    soc_bins: int = 81,
    block_hours: int = DEFAULT_BLOCK_HOURS,
    forecast_hours: int = DEFAULT_HORIZON_HOURS,
    history_hours: int = DEFAULT_HORIZON_HOURS,
    origin_step_hours: int = DEFAULT_BLOCK_HOURS,
    max_blocks: int | None = None,
    drop_violating: bool = False,
) -> list[dict[str, Any]]:
    """Generate continuous rolling labels over every valid segment in a split.

    The scenario is sliced at the split end only.  History before the split
    start remains available, so a forecast at 00:00 on the first validation day
    can legitimately use the previous day's actuals.  Invalid hours split an
    episode rather than being silently filled.
    """
    if block_hours <= 0 or forecast_hours <= 0:
        raise ValueError("block_hours and forecast_hours must be positive")
    if block_hours > forecast_hours:
        raise ValueError("block_hours cannot exceed forecast_hours")
    if history_hours < forecast_hours:
        raise ValueError("history_hours must be at least forecast_hours")
    if max_blocks is not None and max_blocks <= 0:
        raise ValueError("max_blocks must be positive or None")
    if scenario.timestamps is None:
        raise ValueError("label generation requires scenario timestamps")

    start_idx, stop_idx = _range_indices(scenario, start, end)
    scenario_for_run = scenario.slice(0, stop_idx)
    provider: ForecastProvider = ForecastV0(
        base=SeasonalNaiveForecaster(
            scenario_for_run,
            horizon_hours=forecast_hours,
            lag_hours=history_hours,
        )
    )
    policy = RollingDPPolicy(config=config, soc_bins=soc_bins)

    records: list[dict[str, Any]] = []
    episode_index = 0
    search_from = start_idx

    while search_from < stop_idx and (
        max_blocks is None or len(records) < max_blocks
    ):
        origin = _next_available_origin(
            scenario_for_run,
            search_from=search_from,
            stop_idx=stop_idx,
            history_hours=history_hours,
            horizon_hours=forecast_hours,
            block_hours=block_hours,
            origin_step_hours=origin_step_hours,
        )
        if origin is None:
            break

        result: RollingResult = run_rolling_policy(
            scenario_for_run,
            config,
            provider,
            policy,
            start_idx=origin,
            n_blocks=None,
            initial_soc=initial_soc,
            block_hours=block_hours,
            forecast_hours=forecast_hours,
            action_levels=DEFAULT_ACTION_LEVELS,
            snap_to_levels=True,
        )
        for block_index, block in enumerate(result.blocks):
            record = _block_record(
                split=split,
                block_index=block_index,
                block=block,
                episode_index=episode_index,
                episode_origin=origin,
            )
            if not drop_violating or record["metadata"]["valid"]:
                records.append(record)
                if max_blocks is not None and len(records) >= max_blocks:
                    break

        episode_index += 1
        last_step = result.episode.steps[-1].t
        next_search = last_step + 1
        if next_search <= origin:
            next_search = origin + block_hours
        search_from = next_search

    return records


def summarize_records(
    records: Sequence[dict[str, Any]],
    config: ScenarioConfig,
) -> dict[str, Any]:
    if not records:
        return {
            "blocks": 0,
            "valid_blocks": 0,
            "invalid_blocks": 0,
        }
    total_cost = sum(
        r["metadata"]["actual_block_cost_eur"] for r in records
    )
    total_grid = sum(
        r["metadata"]["actual_block_grid_cost_eur"] for r in records
    )
    total_degradation = sum(
        r["metadata"]["actual_block_degradation_cost_eur"] for r in records
    )
    total_curtail = sum(
        r["metadata"]["actual_block_curtail_cost_eur"] for r in records
    )
    total_unserved = sum(
        r["metadata"]["actual_block_unserved_cost_eur"] for r in records
    )
    action_counts: dict[str, int] = {}
    for record in records:
        for action in record["completion"]["battery_power_ratio"]:
            key = f"{float(action):.2f}"
            action_counts[key] = action_counts.get(key, 0) + 1

    # Label-side battery throughput, before any environment clipping.
    requested_throughput = sum(
        abs(action) * config.battery.rated_power_kw * config.battery.dt_hours
        for record in records
        for action in record["completion"]["battery_power_ratio"]
    )
    cycles = (
        requested_throughput / (2.0 * config.battery.usable_energy_kwh)
        if config.battery.usable_energy_kwh > 0
        else None
    )
    event_totals: dict[str, int] = {}
    for record in records:
        for name, value in record["metadata"]["actual_block_event_hours"].items():
            event_totals[name] = event_totals.get(name, 0) + int(value)
    return {
        "blocks": len(records),
        "valid_blocks": sum(bool(r["metadata"]["valid"]) for r in records),
        "invalid_blocks": sum(
            not bool(r["metadata"]["valid"]) for r in records
        ),
        "total_actual_cost_eur": float(total_cost),
        "total_actual_grid_cost_eur": float(total_grid),
        "total_actual_degradation_cost_eur": float(total_degradation),
        "total_actual_curtail_cost_eur": float(total_curtail),
        "total_actual_unserved_cost_eur": float(total_unserved),
        "requested_throughput_kwh": float(requested_throughput),
        "requested_equivalent_full_cycles": cycles,
        "action_counts": dict(
            sorted(action_counts.items(), key=lambda kv: float(kv[0]))
        ),
        "event_hours": dict(sorted(event_totals.items())),
    }


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _print_summary(
    split: str,
    records: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    output: Path,
) -> None:
    print("=" * 78)
    print(f"DP labels: {split}")
    print("=" * 78)
    if not records:
        print("no blocks generated")
        return
    print(f"output: {output}")
    print(
        f"blocks: {summary['blocks']} "
        f"(valid {summary['valid_blocks']}, invalid {summary['invalid_blocks']})"
    )
    print(
        f"actual cost: {summary['total_actual_cost_eur']:,.2f} EUR; "
        f"grid {summary['total_actual_grid_cost_eur']:,.2f} EUR; "
        f"degradation {summary['total_actual_degradation_cost_eur']:,.2f} EUR; "
        f"curtail {summary['total_actual_curtail_cost_eur']:,.2f} EUR; "
        f"unserved {summary['total_actual_unserved_cost_eur']:,.2f} EUR"
    )
    print(
        f"requested throughput: "
        f"{summary['requested_throughput_kwh']:,.1f} kWh; "
        f"equivalent cycles: "
        f"{summary['requested_equivalent_full_cycles']:.1f}"
    )
    print(f"event hours: {summary['event_hours']}")
    print(f"action counts: {summary['action_counts']}")
    print("=" * 78)


def _run_split(
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    *,
    split: str,
    start: str,
    end: str,
    output: Path,
    initial_soc: float | None,
    soc_bins: int,
    max_blocks: int | None,
    drop_violating: bool,
) -> dict[str, Any]:
    records = generate_label_records(
        scenario,
        config,
        split=split,
        start=start,
        end=end,
        initial_soc=initial_soc,
        soc_bins=soc_bins,
        max_blocks=max_blocks,
        drop_violating=drop_violating,
    )
    summary = summarize_records(records, config)
    summary.update(
        {
            "split": split,
            "start": start,
            "end": end,
            "output": str(output),
            "initial_soc": (
                config.battery.initial_soc
                if initial_soc is None
                else float(initial_soc)
            ),
            "soc_bins": soc_bins,
            "drop_violating": drop_violating,
        }
    )
    write_jsonl(output, records)
    _print_summary(split, records, summary, output)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate SFT labels by rolling a forecast-constrained DP through "
            "the microgrid environment."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_TRAINING_CONFIG),
        help="scenario JSON (default: configs/scenario_tou.json)",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="train",
        help="data split to generate (default: train)",
    )
    parser.add_argument(
        "--start",
        default=None,
        help="optional custom start (overrides the split range)",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="optional custom end, exclusive (overrides the split range)",
    )
    parser.add_argument(
        "--split-name",
        default=None,
        help="split name to store when using custom --start/--end",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="directory for JSONL outputs",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="explicit output JSONL path for a single split",
    )
    parser.add_argument(
        "--summary-output",
        default=str(DEFAULT_SUMMARY),
        help="summary JSON path",
    )
    parser.add_argument("--initial-soc", type=float, default=None)
    parser.add_argument("--soc-bins", type=int, default=81)
    parser.add_argument(
        "--max-blocks",
        type=int,
        default=None,
        help="optional smoke-test block limit per split",
    )
    parser.add_argument(
        "--drop-violating",
        action="store_true",
        help="omit blocks with environment SOC/grid clipping",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    config = ScenarioConfig.from_json(config_path)
    scenario = load_scenario(config=config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.split == "all":
        if args.start is not None or args.end is not None:
            raise ValueError("--start/--end cannot be combined with --split all")
        splits = ["train", "val", "test"]
    else:
        splits = [args.split]

    summaries: dict[str, Any] = {}
    for split in splits:
        if args.split == "all":
            start, end = SPLIT_RANGES[split]
        else:
            default_start, default_end = SPLIT_RANGES[split]
            start = args.start if args.start is not None else default_start
            end = args.end if args.end is not None else default_end
        split_name = args.split_name if args.split_name is not None else split
        if args.output is not None and len(splits) == 1:
            output_path = Path(args.output)
        else:
            output_path = output_dir / DEFAULT_OUTPUT_TEMPLATE.format(
                split=split_name
            )
        summaries[split_name] = _run_split(
            scenario,
            config,
            split=split_name,
            start=start,
            end=end,
            output=output_path,
            initial_soc=args.initial_soc,
            soc_bins=args.soc_bins,
            max_blocks=args.max_blocks,
            drop_violating=args.drop_violating,
        )

    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": {
                    "generated_by": "training.dp_labels",
                    "config": str(config_path),
                    "forecast": "seasonal_naive_park_lag24_v0",
                    "note": (
                        "Labels are DP actions on the model-visible 24h "
                        "forecast, executed for 6h against actuals. "
                        "Perfect-foresight DP is not used."
                    ),
                },
                "splits": summaries,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")
    print(f"saved summary to {summary_path}")
    return 0


__all__ = [
    "RollingDPPolicy",
    "forecast_window_to_scenario",
    "generate_label_records",
    "summarize_records",
    "write_jsonl",
]


if __name__ == "__main__":
    raise SystemExit(main())
