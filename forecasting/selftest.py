"""Self-tests for the forecast-to-policy interface.

Run from the project root:

    .venv/Scripts/python.exe -m forecasting.selftest

The tests are synthetic and do not depend on the raw data file.
"""

from __future__ import annotations

import json

import numpy as np

from environment.config import ScenarioConfig
from environment.microgrid import ScenarioArrays
from forecasting.forecast_v0 import (
    ForecastV0,
    available_origins,
    evaluate_forecast_v0,
    fit_forecast_v0,
)
from forecasting.policy_interface import (
    DEFAULT_BLOCK_HOURS,
    DEFAULT_HORIZON_HOURS,
    ForecastThresholdPolicy,
    PolicyObservation,
    SeasonalNaiveForecaster,
    build_policy_observation,
    run_rolling_policy,
)


def synthetic_scenario(price_mode: str = "tou", n: int = 96) -> ScenarioArrays:
    t = np.arange(n)
    # Historical PV is non-zero; future actual PV is zero.  A leak-free
    # seasonal-naive forecast must repeat the history, not the future zeros.
    pv = np.where(t < 24, 10.0, 0.0)
    wind = np.full(n, 5.0)
    load = np.full(n, 100.0)
    hour = t % 24
    buy = np.where(hour < 7, 0.08, np.where(hour < 10, 0.15, 0.24))
    sell = np.full(n, 0.05)
    return ScenarioArrays(
        pv_kw=pv,
        wind_kw=wind,
        load_kw=load,
        price_buy_eur_per_kwh=buy,
        price_sell_eur_per_kwh=sell,
        timestamps=np.datetime64("2019-01-01T00:00:00")
        + t.astype("timedelta64[h]"),
        valid_mask=np.ones(n, dtype=bool),
        meta={"price_mode": price_mode},
    )


def assert_raises(exc_type, fn) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__}")


def test_forecast_interface() -> None:
    config = ScenarioConfig()
    scenario = synthetic_scenario()
    forecaster = SeasonalNaiveForecaster(scenario)

    window = forecaster.forecast(24)
    assert window.horizon_hours == 24
    assert np.allclose(window.pv_kw, scenario.pv_kw[:24])
    # The future actual PV is zero, so this catches accidental future leakage.
    assert not np.allclose(window.pv_kw, scenario.pv_kw[24:48])
    assert np.allclose(window.price_buy_eur_per_kwh, scenario.price_buy_eur_per_kwh[24:48])

    observation = build_policy_observation(
        scenario,
        config,
        window,
        soc=0.5,
        block_hours=6,
    )
    prompt = observation.to_prompt_dict()
    assert prompt["forecast_horizon_hours"] == 24
    assert prompt["decision_horizon_hours"] == 6
    assert len(prompt["forecast"]["pv_kw"]) == 24
    assert prompt["action_space"]["output_length"] == 6
    assert "actual" not in json.dumps(prompt).lower()
    json.dumps(prompt)

    # The simplest policy executes six actions and advances the SOC.
    class ChargePolicy:
        def __call__(self, observation: PolicyObservation) -> list[float]:
            return [0.25] * observation.block_hours

    result = run_rolling_policy(
        scenario,
        config,
        forecaster,
        ChargePolicy(),
        start_idx=24,
        n_blocks=2,
        initial_soc=0.2,
        snap_to_levels=True,
    )
    assert len(result.blocks) == 2
    assert result.stop_reason == "requested_blocks"
    assert len(result.episode.steps) == 12
    assert result.blocks[0].actions_kw == (50.0,) * 6
    assert result.blocks[1].origin_idx == 30
    assert result.episode.final_soc > 0.2
    assert result.episode.final_soc <= config.battery.soc_max
    assert result.episode.event_hours["soc_or_power_clip"] == 0

    # Continuous values are snapped to the nine-level action grid by default.
    class ContinuousPolicy:
        def __call__(self, observation: PolicyObservation) -> list[float]:
            return [0.49] * observation.block_hours

    snapped = run_rolling_policy(
        scenario,
        config,
        forecaster,
        ContinuousPolicy(),
        start_idx=24,
        n_blocks=1,
        initial_soc=0.5,
        snap_to_levels=True,
    )
    assert snapped.blocks[0].raw_actions == (0.49,) * 6
    assert snapped.blocks[0].normalized_actions == (0.5,) * 6

    # The rule policy is also a valid policy object.
    rule_result = run_rolling_policy(
        scenario,
        config,
        forecaster,
        ForecastThresholdPolicy(),
        start_idx=24,
        n_blocks=1,
        initial_soc=0.5,
    )
    assert len(rule_result.blocks[0].normalized_actions) == 6

    # Wrong action count must be rejected, not silently truncated.
    class ShortPolicy:
        def __call__(self, observation: PolicyObservation) -> list[float]:
            return [0.0] * 5

    assert_raises(
        ValueError,
        lambda: run_rolling_policy(
            scenario,
            config,
            forecaster,
            ShortPolicy(),
            start_idx=24,
            n_blocks=1,
        ),
    )

    # Strict grid mode rejects values between allowed levels.
    assert_raises(
        ValueError,
        lambda: run_rolling_policy(
            scenario,
            config,
            forecaster,
            ContinuousPolicy(),
            start_idx=24,
            n_blocks=1,
            strict_grid=True,
        ),
    )

    # Wholesale prices are not known in advance, so this provider must refuse
    # to create a supposedly leak-free forecast observation.
    wholesale = synthetic_scenario(price_mode="wholesale")
    assert_raises(
        ValueError,
        lambda: SeasonalNaiveForecaster(wholesale).forecast(24),
    )

    # A 24-hour forecast with a 6-hour decision block is the frozen contract.
    assert DEFAULT_BLOCK_HOURS == 6
    assert DEFAULT_HORIZON_HOURS == 24

    print("forecast policy interface tests passed")


def test_forecast_v0() -> None:
    scenario = synthetic_scenario(n=168)
    base = SeasonalNaiveForecaster(scenario)
    fit_origins = list(
        available_origins(scenario, start_idx=24, stop_idx=96)
    )
    assert fit_origins
    model = fit_forecast_v0(
        scenario,
        base=base,
        origins=fit_origins,
        fit_start="2019-01-01 00:00:00",
        fit_end="2019-01-05 00:00:00",
    )
    assert isinstance(model, ForecastV0)
    assert model.q10_offsets is not None
    assert model.q90_offsets is not None

    eval_origins = list(
        available_origins(scenario, start_idx=96, stop_idx=144)
    )
    assert eval_origins
    quantiles = model.forecast_quantiles(eval_origins[0])
    assert quantiles.horizon_hours == DEFAULT_HORIZON_HOURS
    central = model.forecast(eval_origins[0])
    assert central.source.endswith("v0")
    for target in ("pv_kw", "wind_kw", "load_kw"):
        assert quantiles.p10[target].shape == (24,)
        assert quantiles.p50[target].shape == (24,)
        assert quantiles.p90[target].shape == (24,)
        assert np.all(quantiles.p10[target] <= quantiles.p50[target] + 1e-9)
        assert np.all(quantiles.p50[target] <= quantiles.p90[target] + 1e-9)
    assert np.allclose(
        central.load_kw, quantiles.p50["load_kw"]
    )

    evaluation = evaluate_forecast_v0(scenario, model, eval_origins)
    assert evaluation["metrics"]["n_origins"] == len(eval_origins)
    assert len(evaluation["records"]) == len(eval_origins) * 24 * 3
    for target in ("pv", "wind", "load"):
        metrics = evaluation["metrics"]["targets"][target]
        assert metrics["n_observations"] == len(eval_origins) * 24
        assert metrics["mae"] >= 0.0
        assert 0.0 <= metrics["picp_80"] <= 1.0

    # A policy must stop before an invalid forecast target window, not raise.
    gapped = synthetic_scenario(n=96)
    gapped.valid_mask[-6:] = False
    gapped_forecaster = SeasonalNaiveForecaster(gapped)

    class ZeroPolicy:
        def __call__(self, observation: PolicyObservation) -> list[float]:
            return [0.0] * observation.block_hours

    stopped = run_rolling_policy(
        gapped,
        ScenarioConfig(),
        gapped_forecaster,
        ZeroPolicy(),
        start_idx=24,
        n_blocks=None,
        initial_soc=0.5,
    )
    assert stopped.stop_reason == "invalid_forecast_window"
    assert stopped.episode.steps[-1].t < len(gapped) - 6

    print("forecast v0 tests passed")


if __name__ == "__main__":
    test_forecast_interface()
    test_forecast_v0()
