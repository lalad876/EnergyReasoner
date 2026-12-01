"""Park-level forecast v0: seasonal naive with residual quantile bands.

This module freezes the first forecast baseline used by the experiment.  It
does not train a large forecasting model.  It deliberately keeps the forecast
small and auditable:

- the central forecast for PV, wind and load is the value observed at the same
  hour on the previous day (lag 24);
- only observations strictly before the decision origin are used to build it;
- p10/p90 bands come from residual quantiles estimated on a separate fitting
  period;
- future actual values are used only by the offline evaluation code, never to
  build a policy observation.

The policy interface in :mod:`forecasting.policy_interface` already contains
the same seasonal-naive provider.  ``ForecastV0`` wraps it so the experiment
has an explicit object with a fitted calibration and an evaluation report.

Run from the project root::

    .venv/Scripts/python.exe -m forecasting.forecast_v0 \
        --start 2018-01-01 --end 2019-01-01
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd

from environment.config import ScenarioConfig
from environment.data import DEFAULT_TRAINING_CONFIG, load_scenario
from environment.microgrid import ScenarioArrays

from .policy_interface import ForecastWindow, SeasonalNaiveForecaster

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "results" / "forecasting"
DEFAULT_EVAL_START = "2018-01-01 00:00:00"
DEFAULT_EVAL_END = "2019-01-01 00:00:00"
DEFAULT_FIT_START = "2015-03-01 00:00:00"
DEFAULT_FIT_END = "2018-01-01 00:00:00"

TARGETS = ("pv_kw", "wind_kw", "load_kw")
TARGET_LABELS = {
    "pv_kw": "pv",
    "wind_kw": "wind",
    "load_kw": "load",
}
QUANTILES = (0.1, 0.5, 0.9)

_EPS = 1e-9


def _to_datetime64(value: str | pd.Timestamp) -> np.datetime64:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return np.datetime64(timestamp.to_datetime64())


def _timestamp_to_index(scenario: ScenarioArrays, value: str) -> int:
    if scenario.timestamps is None:
        raise ValueError("scenario does not have timestamps")
    target = _to_datetime64(value)
    index = int(np.searchsorted(scenario.timestamps, target, side="left"))
    if index >= len(scenario) or scenario.timestamps[index] != target:
        available_first = scenario.timestamps[0]
        available_last = scenario.timestamps[-1]
        raise ValueError(
            f"timestamp {value!r} is not an exact scenario hour; available "
            f"range {available_first}..{available_last}"
        )
    return index


def _range_indices(
    scenario: ScenarioArrays,
    start: str,
    end: str,
) -> tuple[int, int]:
    """Resolve ``[start, end)``; the end may be just after the last hour."""
    if scenario.timestamps is None:
        raise ValueError("scenario does not have timestamps")
    start_idx = int(
        np.searchsorted(scenario.timestamps, _to_datetime64(start), side="left")
    )
    end_idx = int(
        np.searchsorted(scenario.timestamps, _to_datetime64(end), side="left")
    )
    if start_idx >= len(scenario):
        raise ValueError(
            f"start {start!r} is after the available scenario range "
            f"{scenario.timestamps[0]}..{scenario.timestamps[-1]}"
        )
    if end_idx <= start_idx:
        raise ValueError(f"end {end!r} must be after start {start!r}")
    return start_idx, end_idx


def available_origins(
    scenario: ScenarioArrays,
    *,
    start_idx: int = 0,
    stop_idx: int | None = None,
    origin_step_hours: int = 6,
    history_hours: int = 24,
    horizon_hours: int = 24,
) -> Iterator[int]:
    """Yield decision origins with valid history and valid target windows.

    ``stop_idx`` is exclusive and also bounds the forecast target window, so a
    train/validation/test split never evaluates a forecast that reaches into
    the next split.  Origins are aligned to the scenario's hourly time axis
    every ``origin_step_hours`` hours.
    """
    if origin_step_hours <= 0:
        raise ValueError("origin_step_hours must be positive")
    if history_hours <= 0:
        raise ValueError("history_hours must be positive")
    if horizon_hours <= 0:
        raise ValueError("horizon_hours must be positive")

    n = len(scenario)
    stop = n if stop_idx is None else int(stop_idx)
    if not 0 <= start_idx < n:
        raise ValueError(f"start_idx must be in [0, {n - 1}]")
    if not start_idx < stop <= n:
        raise ValueError(
            f"stop_idx must be in ({start_idx}, {n}], got {stop!r}"
        )

    first = max(int(start_idx), history_hours)
    for index in range(first, stop - horizon_hours + 1):
        if scenario.timestamps is not None:
            elapsed_hours = (
                scenario.timestamps[index] - scenario.timestamps[0]
            ) / np.timedelta64(1, "h")
            if int(elapsed_hours) % origin_step_hours != 0:
                continue
        elif index % origin_step_hours != 0:
            continue
        if not scenario.valid_mask[index - history_hours : index].all():
            continue
        if not scenario.valid_mask[index : index + horizon_hours].all():
            continue
        yield index


@dataclass(frozen=True)
class QuantileForecast:
    """Probabilistic forecast for PV, wind and load at one origin."""

    origin_idx: int
    origin_timestamp: Any
    target_timestamps: np.ndarray | None
    p10: dict[str, np.ndarray]
    p50: dict[str, np.ndarray]
    p90: dict[str, np.ndarray]
    source: str

    def __post_init__(self) -> None:
        lengths = {
            len(self.p50[target])
            for target in TARGETS
            if target in self.p50
        }
        if set(self.p50) != set(TARGETS):
            raise ValueError(f"p50 must contain exactly {TARGETS!r}")
        if set(self.p10) != set(TARGETS) or set(self.p90) != set(TARGETS):
            raise ValueError("p10, p50 and p90 must contain the same targets")
        if len(lengths) != 1:
            raise ValueError("all target forecasts must have the same length")
        horizon = lengths.pop()
        if horizon <= 0:
            raise ValueError("forecast horizon must be positive")
        if self.target_timestamps is not None:
            timestamps = np.asarray(self.target_timestamps)
            if timestamps.ndim != 1 or len(timestamps) != horizon:
                raise ValueError(
                    "target_timestamps must be 1-D and match the forecast length"
                )
            object.__setattr__(self, "target_timestamps", timestamps)
        for target in TARGETS:
            for name, values in (
                ("p10", self.p10[target]),
                ("p50", self.p50[target]),
                ("p90", self.p90[target]),
            ):
                array = np.asarray(values, dtype=float)
                if array.ndim != 1 or len(array) != horizon:
                    raise ValueError(f"{name}[{target}] has the wrong shape")
                if not np.isfinite(array).all():
                    raise ValueError(f"{name}[{target}] must be finite")
                if (array < -_EPS).any():
                    raise ValueError(f"{name}[{target}] must be non-negative")
                object.__setattr__(self, name, {**getattr(self, name), target: array})
            if (self.p10[target] > self.p50[target] + _EPS).any():
                raise ValueError(f"p10 exceeds p50 for {target}")
            if (self.p50[target] > self.p90[target] + _EPS).any():
                raise ValueError(f"p50 exceeds p90 for {target}")

    @property
    def horizon_hours(self) -> int:
        return int(len(self.p50[TARGETS[0]]))


@dataclass(frozen=True)
class ForecastV0:
    """Seasonal-naive central forecast plus fitted p10/p90 residual bands."""

    base: SeasonalNaiveForecaster
    q10_offsets: dict[str, np.ndarray] | None = None
    q90_offsets: dict[str, np.ndarray] | None = None
    source: str = "seasonal_naive_park_lag24_v0"
    fit_origins: int = 0
    fit_start: str | None = None
    fit_end: str | None = None

    def __post_init__(self) -> None:
        if (self.q10_offsets is None) != (self.q90_offsets is None):
            raise ValueError("q10_offsets and q90_offsets must both be set or None")
        if not self.source:
            raise ValueError("source must not be empty")
        if self.q10_offsets is None:
            return
        horizon = self.base.horizon_hours
        for target in TARGETS:
            if target not in self.q10_offsets or target not in self.q90_offsets:
                raise ValueError(f"missing calibration offsets for {target}")
            for name, values in (
                ("q10", self.q10_offsets[target]),
                ("q90", self.q90_offsets[target]),
            ):
                array = np.asarray(values, dtype=float)
                if array.ndim != 1 or len(array) != horizon:
                    raise ValueError(f"{name}[{target}] must have length {horizon}")
                if not np.isfinite(array).all():
                    raise ValueError(f"{name}[{target}] must be finite")
                object.__setattr__(
                    self,
                    f"{name}_offsets",
                    {**getattr(self, f"{name}_offsets"), target: array},
                )
        for target in TARGETS:
            if (self.q10_offsets[target] > self.q90_offsets[target] + _EPS).any():
                raise ValueError(f"q10 offset exceeds q90 offset for {target}")

    @property
    def horizon_hours(self) -> int:
        return self.base.horizon_hours

    def forecast(self, origin_idx: int) -> ForecastWindow:
        """Return the central (p50) forecast window used by a policy."""
        window = self.base.forecast(origin_idx)
        return replace(window, source=self.source)

    def forecast_quantiles(self, origin_idx: int) -> QuantileForecast:
        """Return p10/p50/p90 forecasts for offline evaluation."""
        window = self.base.forecast(origin_idx)
        central = {
            target: np.asarray(getattr(window, target), dtype=float)
            for target in TARGETS
        }
        if self.q10_offsets is None or self.q90_offsets is None:
            lower = central
            upper = central
        else:
            lower = {
                target: np.maximum(0.0, central[target] + self.q10_offsets[target])
                for target in TARGETS
            }
            upper = {
                target: np.maximum(0.0, central[target] + self.q90_offsets[target])
                for target in TARGETS
            }
        return QuantileForecast(
            origin_idx=origin_idx,
            origin_timestamp=window.origin_timestamp,
            target_timestamps=window.target_timestamps,
            p10=lower,
            p50=central,
            p90=upper,
            source=self.source,
        )


def fit_forecast_v0(
    scenario: ScenarioArrays,
    *,
    base: SeasonalNaiveForecaster | None = None,
    origins: Sequence[int] | None = None,
    fit_start: str | None = None,
    fit_end: str | None = None,
    origin_step_hours: int = 6,
    history_hours: int = 24,
    horizon_hours: int = 24,
    quantiles: tuple[float, float] = (0.1, 0.9),
) -> ForecastV0:
    """Fit residual quantile offsets on a historical fitting period.

    The central forecast is not fitted.  Only the lower and upper offsets are
    estimated, so the p50 seen by a policy is identical to the seasonal-naive
    history-only forecast.
    """
    if quantiles[0] >= quantiles[1]:
        raise ValueError("quantiles must be ordered low < high")
    if not 0.0 < quantiles[0] < 1.0 or not 0.0 < quantiles[1] < 1.0:
        raise ValueError("quantiles must be in (0, 1)")

    base = base or SeasonalNaiveForecaster(
        scenario,
        horizon_hours=horizon_hours,
        lag_hours=history_hours,
    )
    if base.horizon_hours != horizon_hours:
        raise ValueError(
            f"base horizon {base.horizon_hours} != requested {horizon_hours}"
        )

    if origins is None:
        start_idx = 0 if fit_start is None else _timestamp_to_index(scenario, fit_start)
        stop_idx = (
            len(scenario)
            if fit_end is None
            else _timestamp_to_index(scenario, fit_end)
        )
        origins = list(
            available_origins(
                scenario,
                start_idx=start_idx,
                stop_idx=stop_idx,
                origin_step_hours=origin_step_hours,
                history_hours=history_hours,
                horizon_hours=horizon_hours,
            )
        )
    else:
        origins = [int(index) for index in origins]

    if not origins:
        raise ValueError("no valid fitting origins; check fit range and valid mask")

    errors: dict[str, list[np.ndarray]] = {target: [] for target in TARGETS}
    for origin in origins:
        window = base.forecast(origin)
        for target in TARGETS:
            actual = np.asarray(
                getattr(scenario, target)[origin : origin + horizon_hours],
                dtype=float,
            )
            predicted = np.asarray(getattr(window, target), dtype=float)
            errors[target].append(actual - predicted)

    offsets_low: dict[str, np.ndarray] = {}
    offsets_high: dict[str, np.ndarray] = {}
    for target in TARGETS:
        stacked = np.stack(errors[target])
        offsets_low[target] = np.quantile(stacked, quantiles[0], axis=0)
        offsets_high[target] = np.quantile(stacked, quantiles[1], axis=0)

    return ForecastV0(
        base=base,
        q10_offsets=offsets_low,
        q90_offsets=offsets_high,
        fit_origins=len(origins),
        fit_start=fit_start,
        fit_end=fit_end,
    )


def _pinball_loss(actual: np.ndarray, predicted: np.ndarray, q: float) -> float:
    error = actual - predicted
    return float(np.mean(np.maximum(q * error, (q - 1.0) * error)))


def evaluate_forecast_v0(
    scenario: ScenarioArrays,
    model: ForecastV0,
    origins: Sequence[int],
) -> dict[str, Any]:
    """Evaluate p10/p50/p90 forecasts against future actuals.

    Future actuals are used only here, for offline scoring.  They are never
    passed into ``ForecastV0.forecast`` or a policy observation.
    """
    origins = [int(origin) for origin in origins]
    records: list[dict[str, Any]] = []
    for origin in origins:
        forecast = model.forecast_quantiles(int(origin))
        horizon = forecast.horizon_hours
        actual_slice = {
            target: np.asarray(
                getattr(scenario, target)[origin : origin + horizon],
                dtype=float,
            )
            for target in TARGETS
        }
        for h in range(horizon):
            timestamp = (
                None
                if forecast.target_timestamps is None
                else forecast.target_timestamps[h]
            )
            for target in TARGETS:
                records.append(
                    {
                        "forecast_origin": forecast.origin_timestamp,
                        "timestamp": timestamp,
                        "horizon": h + 1,
                        "target": TARGET_LABELS[target],
                        "actual": float(actual_slice[target][h]),
                        "p10": float(forecast.p10[target][h]),
                        "p50": float(forecast.p50[target][h]),
                        "p90": float(forecast.p90[target][h]),
                    }
                )

    if not records:
        raise ValueError("no forecast records were produced")

    metrics: dict[str, Any] = {
        "source": model.source,
        "horizon_hours": model.horizon_hours,
        "n_origins": len(origins),
        "targets": {},
    }
    for target in TARGETS:
        target_records = [r for r in records if r["target"] == TARGET_LABELS[target]]
        actual = np.asarray([r["actual"] for r in target_records], dtype=float)
        p10 = np.asarray([r["p10"] for r in target_records], dtype=float)
        p50 = np.asarray([r["p50"] for r in target_records], dtype=float)
        p90 = np.asarray([r["p90"] for r in target_records], dtype=float)
        metrics["targets"][TARGET_LABELS[target]] = {
            "n_observations": int(len(actual)),
            "mae": float(np.mean(np.abs(actual - p50))),
            "rmse": float(np.sqrt(np.mean((actual - p50) ** 2))),
            "bias": float(np.mean(actual - p50)),
            "pinball_p10": _pinball_loss(actual, p10, 0.1),
            "pinball_p50": _pinball_loss(actual, p50, 0.5),
            "pinball_p90": _pinball_loss(actual, p90, 0.9),
            "mean_pinball": float(
                np.mean(
                    [
                        _pinball_loss(actual, p10, 0.1),
                        _pinball_loss(actual, p50, 0.5),
                        _pinball_loss(actual, p90, 0.9),
                    ]
                )
            ),
            "picp_80": float(np.mean((actual >= p10) & (actual <= p90))),
            "mpiw_80": float(np.mean(p90 - p10)),
        }
    return {
        "metadata": {
            "generated_by": "forecasting.forecast_v0",
            "fit_origins": model.fit_origins,
            "fit_start": model.fit_start,
            "fit_end": model.fit_end,
            "note": (
                "Seasonal-naive p50 with training-period residual p10/p90 "
                "bands. Future actuals are used for evaluation only."
            ),
        },
        "metrics": metrics,
        "records": records,
    }


def _calibration_payload(model: ForecastV0) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "source": model.source,
        "fit_origins": model.fit_origins,
        "fit_start": model.fit_start,
        "fit_end": model.fit_end,
        "horizon_hours": model.horizon_hours,
        "targets": {},
    }
    if model.q10_offsets is not None and model.q90_offsets is not None:
        for target in TARGETS:
            payload["targets"][TARGET_LABELS[target]] = {
                "q10": [float(v) for v in model.q10_offsets[target]],
                "q90": [float(v) for v in model.q90_offsets[target]],
            }
    return payload


def _print_metrics(metrics: dict[str, Any]) -> None:
    print("=" * 92)
    print("Forecast v0 evaluation")
    print("=" * 92)
    print(
        f"source: {metrics['source']}; origins: {metrics['n_origins']}; "
        f"horizon: {metrics['horizon_hours']} h"
    )
    print(
        f"{'target':<8} {'MAE':>10} {'RMSE':>10} {'bias':>10} "
        f"{'pinball':>10} {'PICP80':>8} {'MPIW80':>10}"
    )
    for target, values in metrics["targets"].items():
        print(
            f"{target:<8} "
            f"{values['mae']:>10.3f} "
            f"{values['rmse']:>10.3f} "
            f"{values['bias']:>10.3f} "
            f"{values['mean_pinball']:>10.3f} "
            f"{values['picp_80']:>8.3f} "
            f"{values['mpiw_80']:>10.3f}"
        )
    print("=" * 92)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fit and evaluate the park-level seasonal-naive forecast v0 "
            "(24 h horizon, 6 h origins)."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_TRAINING_CONFIG),
        help="scenario JSON (default: configs/scenario_tou.json)",
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_EVAL_START,
        help=f"evaluation start (default: {DEFAULT_EVAL_START})",
    )
    parser.add_argument(
        "--end",
        default=DEFAULT_EVAL_END,
        help=f"evaluation end, exclusive (default: {DEFAULT_EVAL_END})",
    )
    parser.add_argument(
        "--fit-start",
        default=DEFAULT_FIT_START,
        help=f"calibration fit start (default: {DEFAULT_FIT_START})",
    )
    parser.add_argument(
        "--fit-end",
        default=DEFAULT_FIT_END,
        help=f"calibration fit end, exclusive (default: {DEFAULT_FIT_END})",
    )
    parser.add_argument(
        "--origin-step-hours",
        type=int,
        default=6,
        help="decision-origin spacing in hours (default: 6)",
    )
    parser.add_argument("--history-hours", type=int, default=24)
    parser.add_argument("--horizon-hours", type=int, default=24)
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="skip residual quantile fitting; p10=p50=p90",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="directory for predictions, metrics and calibration JSON",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    config = ScenarioConfig.from_json(config_path)
    scenario = load_scenario(config=config)
    if scenario.timestamps is None:
        raise ValueError("forecast evaluation requires scenario timestamps")

    fit_start_idx, fit_end_idx = _range_indices(
        scenario, args.fit_start, args.fit_end
    )
    eval_start_idx, eval_end_idx = _range_indices(
        scenario, args.start, args.end
    )

    base = SeasonalNaiveForecaster(
        scenario,
        horizon_hours=args.horizon_hours,
        lag_hours=args.history_hours,
    )
    if args.no_calibration:
        model = ForecastV0(base=base)
    else:
        fit_origins = list(
            available_origins(
                scenario,
                start_idx=fit_start_idx,
                stop_idx=fit_end_idx,
                origin_step_hours=args.origin_step_hours,
                history_hours=args.history_hours,
                horizon_hours=args.horizon_hours,
            )
        )
        model = fit_forecast_v0(
            scenario,
            base=base,
            origins=fit_origins,
            fit_start=args.fit_start,
            fit_end=args.fit_end,
            origin_step_hours=args.origin_step_hours,
            history_hours=args.history_hours,
            horizon_hours=args.horizon_hours,
        )

    eval_origins = list(
        available_origins(
            scenario,
            start_idx=eval_start_idx,
            stop_idx=eval_end_idx,
            origin_step_hours=args.origin_step_hours,
            history_hours=args.history_hours,
            horizon_hours=args.horizon_hours,
        )
    )
    if not eval_origins:
        raise ValueError("no valid evaluation origins; check date range and valid mask")

    evaluation = evaluate_forecast_v0(scenario, model, eval_origins)
    evaluation["metadata"].update(
        {
            "config": str(config_path),
            "start": args.start,
            "end": args.end,
            "origin_step_hours": args.origin_step_hours,
            "history_hours": args.history_hours,
            "calibrated": model.q10_offsets is not None,
        }
    )
    _print_metrics(evaluation["metrics"])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records_path = output_dir / "forecast_v0_predictions.csv"
    metrics_path = output_dir / "forecast_v0_metrics.json"
    calibration_path = output_dir / "forecast_v0_calibration.json"

    pd.DataFrame(evaluation["records"]).to_csv(records_path, index=False)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": evaluation["metadata"],
                "metrics": evaluation["metrics"],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")
    with open(calibration_path, "w", encoding="utf-8") as f:
        json.dump(_calibration_payload(model), f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"saved predictions to {records_path}")
    print(f"saved metrics to {metrics_path}")
    print(f"saved calibration to {calibration_path}")
    return 0


__all__ = [
    "ForecastV0",
    "QuantileForecast",
    "TARGETS",
    "available_origins",
    "evaluate_forecast_v0",
    "fit_forecast_v0",
]


if __name__ == "__main__":
    raise SystemExit(main())
