"""Self-tests for the microgrid environment.

Run from the project root:

    .venv/Scripts/python.exe -m environment.selftest

No pytest dependency is required.  The tests use synthetic arrays so they are
independent of the raw data and run in milliseconds.
"""

from __future__ import annotations

import math

import numpy as np

from .baselines import run_rule_baseline
from .battery import BatteryModel
from .config import BatteryConfig, RewardConfig, ScenarioConfig
from .data import DEFAULT_TRAINING_CONFIG, fill_invalid_hours
from .dp import run_dp_baseline
from .microgrid import EpisodeResult, MicrogridEnv, ScenarioArrays
from .tariffs import TouPeriod, TouTariff, apply_tou_tariff


def approx(actual: float, expected: float, tol: float = 1e-6) -> bool:
    return math.isclose(actual, expected, rel_tol=tol, abs_tol=tol)


def one_step_scenario(
    pv: float = 0.0,
    wind: float = 0.0,
    load: float = 100.0,
    buy: float = 0.10,
    sell: float = 0.05,
) -> ScenarioArrays:
    return ScenarioArrays(
        pv_kw=np.array([pv], dtype=float),
        wind_kw=np.array([wind], dtype=float),
        load_kw=np.array([load], dtype=float),
        price_buy_eur_per_kwh=np.array([buy], dtype=float),
        price_sell_eur_per_kwh=np.array([sell], dtype=float),
        timestamps=np.array(["2019-01-01T00:00:00"], dtype="datetime64[ns]"),
    )


def synthetic_day(n: int = 24) -> ScenarioArrays:
    t = np.arange(n, dtype=float)
    pv = np.maximum(0.0, 400.0 * np.sin(2.0 * np.pi * ((t % 24) - 6.0) / 24.0))
    wind = 100.0 + 30.0 * np.sin(2.0 * np.pi * t / 24.0 + 0.5)
    load = 300.0 + 50.0 * np.sin(2.0 * np.pi * ((t % 24) - 8.0) / 24.0)
    price = 0.12 + 0.04 * np.sin(2.0 * np.pi * ((t % 24) - 17.0) / 24.0)
    return ScenarioArrays(
        pv_kw=pv,
        wind_kw=wind,
        load_kw=load,
        price_buy_eur_per_kwh=price,
        price_sell_eur_per_kwh=price - 0.05,
        timestamps=np.arange(
            np.datetime64("2019-01-01T00:00:00"),
            np.datetime64("2019-01-01T00:00:00") + np.timedelta64(n, "h"),
            np.timedelta64(1, "h"),
        ),
    )


def price_block_scenario(n: int = 48) -> ScenarioArrays:
    """Constant load with cheap first half and expensive second half."""
    t = np.arange(n)
    price = np.where(t < n // 2, 0.05, 0.30)
    return ScenarioArrays(
        pv_kw=np.zeros(n, dtype=float),
        wind_kw=np.zeros(n, dtype=float),
        load_kw=np.full(n, 100.0, dtype=float),
        price_buy_eur_per_kwh=price,
        price_sell_eur_per_kwh=price.copy(),
        timestamps=np.datetime64("2019-01-01T00:00:00")
        + t.astype("timedelta64[h]"),
    )


def test_dp_and_tariffs() -> None:
    config = ScenarioConfig()

    # A one-hour horizon at a positive price has no arbitrage opportunity; the
    # DP should hold the battery and the terminal value must not create value.
    one_hour = price_block_scenario(1)
    one_hour.price_buy_eur_per_kwh[:] = 0.30
    one_hour.price_sell_eur_per_kwh[:] = 0.30
    single = run_dp_baseline(one_hour, config, soc_bins=21)
    assert abs(single.battery_value_eur) < 1e-6
    assert approx(single.episode.steps[0].requested_power_kw, 0.0)

    # Cheap-then-expensive prices must produce positive arbitrage value and the
    # DP's own predicted net cost must match the environment execution.
    scenario = price_block_scenario(48)
    result = run_dp_baseline(scenario, config, soc_bins=81)
    assert result.battery_value_eur > 1.0
    assert result.charge_kwh > 0.0
    assert result.discharge_kwh > 0.0
    assert approx(result.violation_cost_eur, 0.0)
    assert abs(result.executed_net_cost_eur - result.predicted_net_cost_eur) < 1.0
    assert result.episode.event_hours["soc_or_power_clip"] == 0
    assert result.episode.event_hours["grid_import_clip"] == 0

    # Degradation enters the DP objective and is reported separately.
    degraded = run_dp_baseline(
        scenario,
        ScenarioConfig(
            reward=RewardConfig(degradation_cost_eur_per_kwh=0.02)
        ),
        soc_bins=81,
    )
    assert degraded.degradation_cost_eur > 0.0
    assert approx(
        degraded.degradation_cost_eur,
        degraded.throughput_kwh * 0.02,
    )
    assert degraded.battery_value_eur < result.battery_value_eur
    assert approx(
        degraded.gross_battery_value_eur,
        degraded.battery_value_eur + degraded.degradation_cost_eur,
    )
    assert (
        abs(
            degraded.executed_net_cost_eur
            - degraded.predicted_net_cost_eur
        )
        < 1.0
    )

    # TOU transform: local hour lookup and separate sell price.
    tariff = TouTariff(
        name="test_tou",
        timezone="UTC",
        periods=(
            TouPeriod("valley", 0, 12, 0.05),
            TouPeriod("peak", 12, 24, 0.30),
        ),
        sell_price_eur_per_kwh=0.04,
    )
    day = price_block_scenario(24)
    tou = apply_tou_tariff(day, tariff)
    assert approx(float(tou.price_buy_eur_per_kwh[0]), 0.05)
    assert approx(float(tou.price_buy_eur_per_kwh[12]), 0.30)
    assert approx(float(tou.price_sell_eur_per_kwh[12]), 0.04)
    assert tou.meta["price_mode"] == "tou"

    # The frozen training config must load as a TOU scenario, not accidentally
    # as wholesale-with-tou metadata.
    training_config = ScenarioConfig.from_json(DEFAULT_TRAINING_CONFIG)
    assert training_config.price_mode == "tou"
    assert training_config.tou_tariff_path == "configs/tariff_tou.json"

    # Offline invalid-hour fill: valid observations are unchanged and interior
    # gaps are linearly interpolated.
    invalid = ScenarioArrays(
        pv_kw=np.array([1.0, np.nan, 3.0]),
        wind_kw=np.array([0.0, np.nan, 2.0]),
        load_kw=np.array([100.0, np.nan, 300.0]),
        price_buy_eur_per_kwh=np.array([0.10, np.nan, 0.30]),
        price_sell_eur_per_kwh=np.array([0.05, np.nan, 0.15]),
        timestamps=np.array(
            [
                "2019-01-01T00:00:00",
                "2019-01-01T01:00:00",
                "2019-01-01T02:00:00",
            ],
            dtype="datetime64[ns]",
        ),
        valid_mask=np.array([True, False, True]),
    )
    filled = fill_invalid_hours(invalid)
    assert filled.valid_mask.all()
    assert approx(float(filled.load_kw[1]), 200.0)
    assert approx(float(filled.price_buy_eur_per_kwh[1]), 0.20)
    assert int(filled.meta["invalid_hours_filled"]) == 1

    print("DP and tariff tests passed")


def test_battery() -> None:
    config = BatteryConfig()
    battery = BatteryModel(config)
    state = battery.initial_state(0.5)

    assert approx(state.energy_kwh, 400.0)
    assert approx(state.soc, 0.5)

    p_min, p_max = battery.power_bounds(state)
    assert approx(p_min, -200.0)
    assert approx(p_max, 200.0)

    # Charging at 200 kW for one hour stores 180 kWh at eta_c = 0.90.
    next_state, info = battery.step(state, 200.0)
    assert approx(info.charge_kwh, 200.0)
    assert approx(info.discharge_kwh, 0.0)
    assert approx(info.throughput_kwh, 200.0)
    assert approx(next_state.energy_kwh, 580.0)
    assert approx(next_state.soc, 0.725)

    # Discharging at 200 kW for one hour withdraws 222.22 kWh at eta_d = 0.90.
    next_state, info = battery.step(state, -200.0)
    assert approx(info.charge_kwh, 0.0)
    assert approx(info.discharge_kwh, 200.0)
    assert approx(next_state.energy_kwh, 400.0 - 200.0 / 0.9)
    assert approx(next_state.soc, (400.0 - 200.0 / 0.9) / 800.0)

    # SOC limits bind at the operational boundaries.
    at_max = battery.initial_state(0.9)
    p_min_max, p_max_max = battery.power_bounds(at_max)
    assert approx(p_max_max, 0.0)
    assert p_min_max < 0.0

    at_min = battery.initial_state(0.1)
    p_min_min, p_max_min = battery.power_bounds(at_min)
    assert approx(p_min_min, 0.0)
    assert p_max_min > 0.0

    # Projection clips an infeasible request and reports the reason.
    applied, clipped, reason, infeasible = battery.project(state, 1000.0)
    assert approx(applied, 200.0)
    assert approx(clipped, 800.0)
    assert reason == "upper_bound"
    assert infeasible is False

    applied, clipped, reason, infeasible = battery.project(state, -1000.0)
    assert approx(applied, -200.0)
    assert approx(clipped, -800.0)
    assert reason == "lower_bound"
    assert infeasible is False

    # External bound (e.g. grid import) can tighten the upper bound.
    applied, clipped, _, _ = battery.project(
        state, 200.0, upper_bound_kw=100.0
    )
    assert approx(applied, 100.0)
    assert approx(clipped, 100.0)

    # Empty intersection is reported explicitly.
    _, _, _, infeasible = battery.project(
        state, 0.0, lower_bound_kw=100.0, upper_bound_kw=0.0
    )
    assert infeasible is True

    print("battery tests passed")


def test_environment() -> None:
    config = ScenarioConfig()

    # Base case: no renewables, no battery action -> import serves the load.
    env = MicrogridEnv(
        one_step_scenario(load=100.0, buy=0.10, sell=0.05),
        config,
        initial_soc=0.5,
    )
    result = env.step(0.0)
    assert approx(result.grid_kw, 100.0)
    assert approx(result.import_kwh, 100.0)
    assert approx(result.export_kwh, 0.0)
    assert approx(result.grid_cost_eur, 10.0)
    assert approx(result.total_cost_eur, 10.0)
    assert approx(result.reward, -10.0)
    assert approx(result.soc_before, 0.5)
    assert approx(result.soc_after, 0.5)
    assert result.done is True

    # Export-limit curtailment: 600 kW surplus, 300 kW export limit -> 300 kW
    # curtailed, 300 kW exported.
    env = MicrogridEnv(
        one_step_scenario(pv=400.0, wind=200.0, load=0.0, buy=0.10, sell=0.05),
        config,
        initial_soc=0.5,
    )
    result = env.step(0.0)
    assert approx(result.grid_kw, -300.0)
    assert approx(result.curtailed_kw, 300.0)
    assert approx(result.curtailed_pv_kw, 200.0)
    assert approx(result.curtailed_wind_kw, 100.0)
    assert approx(result.grid_cost_eur, -15.0)
    assert approx(result.curtail_cost_eur, 15.0)
    assert approx(result.total_cost_eur, 0.0)
    assert approx(result.reward, 0.0)

    # Charging absorbs surplus and avoids curtailment.
    env = MicrogridEnv(
        one_step_scenario(pv=500.0, wind=0.0, load=100.0, buy=0.10, sell=0.05),
        config,
        initial_soc=0.5,
    )
    result = env.step(200.0)
    assert approx(result.applied_power_kw, 200.0)
    assert approx(result.grid_kw, -200.0)
    assert approx(result.curtailed_kw, 0.0)
    assert approx(result.charge_kwh, 200.0)
    assert approx(result.soc_after, 0.725)
    assert approx(result.grid_cost_eur, -10.0)
    assert approx(result.degradation_cost_eur, 3.0)
    assert approx(result.total_cost_eur, -7.0)
    assert approx(result.reward, 7.0)

    # Degradation is charged on applied throughput, not requested power.
    degradation_config = ScenarioConfig(
        reward=RewardConfig(degradation_cost_eur_per_kwh=0.02)
    )
    env = MicrogridEnv(
        one_step_scenario(load=100.0, buy=0.10, sell=0.05),
        degradation_config,
        initial_soc=0.5,
    )
    result = env.step(200.0)
    assert approx(result.grid_cost_eur, 30.0)
    assert approx(result.degradation_cost_eur, 4.0)
    assert approx(result.total_cost_eur, 34.0)
    assert approx(result.reward, -34.0)
    episode = MicrogridEnv(
        one_step_scenario(load=100.0, buy=0.10, sell=0.05),
        degradation_config,
        initial_soc=0.5,
    ).run([200.0])
    assert approx(episode.total_degradation_cost_eur, 4.0)

    # SOC violation: request charging at SOC max -> clipped to zero.
    env = MicrogridEnv(
        one_step_scenario(load=100.0, buy=0.10, sell=0.05),
        config,
        initial_soc=0.9,
    )
    result = env.step(100.0)
    assert approx(result.applied_power_kw, 0.0)
    assert approx(result.soc_power_violation_kw, 100.0)
    assert approx(result.grid_kw, 100.0)
    assert approx(result.grid_cost_eur, 10.0)
    assert approx(result.violation_cost_eur, 100.0)
    assert approx(result.total_cost_eur, 110.0)

    # Import limit: charge is clipped so that grid import stays at the limit.
    import_limited = ScenarioConfig(grid_import_max_kw=600.0)
    env = MicrogridEnv(
        one_step_scenario(load=500.0, buy=0.10, sell=0.05),
        import_limited,
        initial_soc=0.5,
    )
    result = env.step(200.0)
    assert approx(result.applied_power_kw, 100.0)
    assert approx(result.grid_kw, 600.0)
    assert approx(result.grid_import_violation_kw, 100.0)
    assert approx(result.violation_cost_eur, 100.0)
    assert approx(result.grid_cost_eur, 60.0)
    assert approx(result.degradation_cost_eur, 1.5)
    assert approx(result.total_cost_eur, 161.5)

    # Import limit exceeded by load itself -> unserved load, not curtailment.
    env = MicrogridEnv(
        one_step_scenario(load=700.0, buy=0.10, sell=0.05),
        import_limited,
        initial_soc=0.5,
    )
    result = env.step(0.0)
    assert approx(result.grid_kw, 600.0)
    assert approx(result.unserved_load_kw, 100.0)
    assert approx(result.unserved_kwh, 100.0)
    assert approx(result.unserved_load_cost_eur, 1000.0)
    assert approx(result.total_cost_eur, 1060.0)

    # Determinism and 6-action block.
    day = synthetic_day(24)
    actions = np.zeros(24, dtype=float)
    first = MicrogridEnv(day, config, initial_soc=0.5).run(actions)
    second = MicrogridEnv(day, config, initial_soc=0.5).run(actions)
    assert approx(first.total_cost_eur, second.total_cost_eur)
    assert approx(first.final_soc, second.final_soc)
    assert len(first.steps) == 24

    six_hour = MicrogridEnv(day, config, initial_soc=0.5).run(
        [0.0, 50.0, 100.0, -50.0, -100.0, 0.0]
    )
    assert isinstance(six_hour, EpisodeResult)
    assert len(six_hour.steps) == 6
    assert 0.1 <= six_hour.final_soc <= 0.9

    # Rule baseline should run without errors.
    rule = run_rule_baseline(day, config, length=24)
    assert len(rule.steps) == 24
    assert math.isfinite(rule.total_cost_eur)

    print("environment tests passed")


def main() -> None:
    test_battery()
    test_environment()
    test_dp_and_tariffs()
    print("all self-tests passed")


if __name__ == "__main__":
    main()
