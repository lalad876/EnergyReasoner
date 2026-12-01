"""Build park-level scenario arrays from the OPSD raw data.

The mapping is intentionally explicit:

- PV and wind use the German normalized profiles, scaled to the park ratings.
  PV is capped by the inverter rating; wind is capped at the park rating and
  any profile value above 1 is recorded before capping.
- Load uses the German national load shape scaled to the park peak.  This is a
  placeholder until the industrial load curve is frozen; the scaling is learned
  only from the configured training years to avoid test-set leakage.
- Prices are spliced: AT day-ahead through 2018-09, DE-LU day-ahead from
  2018-10 onward.  The DE-LU series alone does not cover the training period.
  ``price_mode="tou"`` uses that spliced series only as a base for validity and
  then replaces buy/sell arrays with a configured time-of-use tariff.
- Small price gaps (<= 2 h) are forward-filled and counted; profile/load gaps
  are left as invalid hours so that window construction can reject them.

Run ``python -m environment.data`` to print and save the scenario card.  The
frozen training/evaluation scenario is ``configs/scenario_tou.json``; the
wholesale config remains as an economic control.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ScenarioConfig
from .microgrid import ScenarioArrays
from .tariffs import TouTariff, apply_tou_tariff

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data" / "raw" / "time_series_60min_singleindex.csv"
DEFAULT_CONFIG = ROOT / "configs" / "scenario.json"
DEFAULT_TRAINING_CONFIG = ROOT / "configs" / "scenario_tou.json"
DEFAULT_START = "2015-01-01 00:00:00"
DEFAULT_END = "2019-12-31 23:00:00"

RAW_COLUMNS = [
    "utc_timestamp",
    "DE_solar_profile",
    "DE_wind_onshore_profile",
    "DE_load_actual_entsoe_transparency",
    "AT_price_day_ahead",
    "DE_LU_price_day_ahead",
]


def _parse_utc(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def load_scenario(
    raw_path: str | Path = DEFAULT_RAW,
    config: ScenarioConfig | None = None,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
) -> ScenarioArrays:
    """Load raw OPSD data and map it to one park-level scenario.

    With no explicit config, the frozen TOU training/evaluation scenario is
    loaded.  Pass a config explicitly to load the wholesale control or another
    price design.
    """
    if config is None:
        if DEFAULT_TRAINING_CONFIG.exists():
            config = ScenarioConfig.from_json(DEFAULT_TRAINING_CONFIG)
        elif DEFAULT_CONFIG.exists():
            config = ScenarioConfig.from_json(DEFAULT_CONFIG)
        else:
            config = ScenarioConfig()

    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"raw data file not found: {raw_path}")

    header = pd.read_csv(
        raw_path,
        nrows=0,
        encoding="utf-8-sig",
        skipinitialspace=True,
    )
    header.columns = [str(col).strip() for col in header.columns]
    missing = [col for col in RAW_COLUMNS if col not in header.columns]
    if missing:
        raise ValueError(f"raw CSV is missing required columns: {missing}")

    df = pd.read_csv(
        raw_path,
        usecols=RAW_COLUMNS,
        encoding="utf-8-sig",
        skipinitialspace=True,
        low_memory=False,
    )
    df.columns = [str(col).strip() for col in df.columns]

    df["timestamp"] = pd.to_datetime(
        df["utc_timestamp"], utc=True, errors="coerce"
    )
    df = df.dropna(subset=["timestamp"]).drop(columns=["utc_timestamp"])
    df = (
        df.drop_duplicates(subset=["timestamp"], keep="first")
        .sort_values("timestamp")
        .set_index("timestamp")
    )

    start_ts = _parse_utc(start)
    end_ts = _parse_utc(end)
    index = pd.date_range(start=start_ts, end=end_ts, freq="h")
    df = df.reindex(index)

    for column in RAW_COLUMNS[1:]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    solar_profile = df["DE_solar_profile"].astype(float)
    wind_profile = df["DE_wind_onshore_profile"].astype(float)
    load_mw = df["DE_load_actual_entsoe_transparency"].astype(float)

    # --- PV -----------------------------------------------------------------
    pv_kw_unclipped = solar_profile.clip(lower=0.0) * config.pv_kwp
    pv_inverter_clipped = pv_kw_unclipped > config.pv_inverter_kw + 1e-9
    pv_kw = pv_kw_unclipped.clip(upper=config.pv_inverter_kw)

    # --- Wind ---------------------------------------------------------------
    wind_profile_over_one = wind_profile > 1.0
    wind_kw = (
        wind_profile.clip(lower=0.0, upper=config.wind_profile_cap)
        * config.wind_rated_kw
    )
    wind_kw = wind_kw.clip(upper=config.wind_rated_kw)

    # --- Load ---------------------------------------------------------------
    # Scale by the training-period national peak, not the full period, so the
    # validation/test peaks are allowed to be higher than the training peak.
    train_mask = index.year.isin(config.load_scale_years)
    train_load = load_mw[train_mask].dropna()
    if train_load.empty:
        raise ValueError(
            "no valid load values in the configured load_scale_years "
            f"{config.load_scale_years}"
        )
    train_max_load_mw = float(train_load.max())
    load_scale = config.load_max_kw / train_max_load_mw
    load_kw = load_mw * load_scale
    load_clipped = load_kw > config.load_max_kw + 1e-9
    if config.clip_load_to_max:
        load_kw = load_kw.clip(upper=config.load_max_kw)

    # --- Price --------------------------------------------------------------
    if config.price_mode == "fixed":
        price_buy = pd.Series(
            config.fixed_buy_eur_per_kwh, index=index, dtype=float
        )
        price_sell = pd.Series(
            config.fixed_sell_eur_per_kwh, index=index, dtype=float
        )
        spot_price = pd.Series(np.nan, index=index, dtype=float)
        price_imputed = pd.Series(False, index=index)
        price_source_hours = {"fixed": int(len(index))}
    else:
        split = _parse_utc(config.price_splice_utc)
        at_mask = index < split
        price_mwh = pd.Series(np.nan, index=index, dtype=float)
        price_mwh.loc[at_mask] = df.loc[
            at_mask, "AT_price_day_ahead"
        ]
        price_mwh.loc[~at_mask] = df.loc[
            ~at_mask, "DE_LU_price_day_ahead"
        ]

        price_filled = price_mwh.ffill(limit=2)
        price_imputed = price_mwh.isna() & price_filled.notna()
        spot_price = price_filled / 1000.0
        price_buy = spot_price + config.buy_markup_eur_per_kwh
        price_sell = spot_price * config.sell_price_ratio
        price_source_hours = {
            "AT": int(at_mask.sum()),
            "DE_LU": int((~at_mask).sum()),
        }

    if config.price_mode == "tou":
        # The tariff prices are deterministic and do not depend on the raw
        # wholesale series, so a missing raw price must not invalidate an
        # otherwise usable hour.  Profile/load gaps still invalidate it.
        valid = (
            solar_profile.notna()
            & wind_profile.notna()
            & load_mw.notna()
        )
    else:
        valid = (
            solar_profile.notna()
            & wind_profile.notna()
            & load_mw.notna()
            & np.isfinite(price_buy)
            & np.isfinite(price_sell)
        )
    valid_mask = valid.to_numpy(dtype=bool)

    meta: dict[str, Any] = {
        "raw_path": str(raw_path),
        "start_utc": str(start_ts),
        "end_utc": str(end_ts),
        "n_hours": int(len(index)),
        "n_valid_hours": int(valid_mask.sum()),
        "n_invalid_hours": int((~valid_mask).sum()),
        "load_scale_kw_per_mw": float(load_scale),
        "train_max_load_mw": float(train_max_load_mw),
        "load_clipped_hours": int(load_clipped.sum()),
        "pv_inverter_clipped_hours": int(pv_inverter_clipped.sum()),
        "wind_profile_over_one_hours": int(wind_profile_over_one.sum()),
        "price_imputed_hours": int(price_imputed.sum()),
        "price_source_hours": price_source_hours,
        "price_mode": config.price_mode,
        "price_splice_utc": config.price_splice_utc,
    }

    # ScenarioArrays validates that every valid hour has finite prices.  For
    # TOU, the raw wholesale prices are only a temporary carrier and may have
    # gaps, so construct with the intersection first and restore the desired
    # profile/load validity after the tariff has been applied.
    construction_mask = (
        valid_mask
        & np.isfinite(price_buy.to_numpy(dtype=float))
        & np.isfinite(price_sell.to_numpy(dtype=float))
    )

    scenario = ScenarioArrays(
        pv_kw=pv_kw.to_numpy(dtype=float),
        wind_kw=wind_kw.to_numpy(dtype=float),
        load_kw=load_kw.to_numpy(dtype=float),
        price_buy_eur_per_kwh=price_buy.to_numpy(dtype=float),
        price_sell_eur_per_kwh=price_sell.to_numpy(dtype=float),
        timestamps=index.tz_convert("UTC")
        .tz_localize(None)
        .to_numpy(dtype="datetime64[ns]"),
        valid_mask=construction_mask,
        spot_price_eur_per_kwh=spot_price.to_numpy(dtype=float),
        meta=meta,
    )

    if config.price_mode == "tou":
        tariff_path = Path(config.tou_tariff_path)
        if not tariff_path.is_absolute():
            tariff_path = ROOT / tariff_path
        if not tariff_path.exists():
            raise FileNotFoundError(f"TOU tariff file not found: {tariff_path}")
        tariff = TouTariff.from_json(tariff_path)
        scenario = apply_tou_tariff(scenario, tariff)
        scenario.valid_mask = valid_mask.copy()
        scenario.meta["tou_tariff_path"] = str(tariff_path)

    return scenario


def fill_invalid_hours(
    scenario: ScenarioArrays,
    method: str = "linear",
) -> ScenarioArrays:
    """Fill invalid hours with a deterministic interpolation.

    This is an **offline analysis helper**, not part of the policy information
    set.  It is used by the perfect-foresight DP baseline so a full-year run can
    include hours whose raw price/profile values are missing.  The environment
    itself still rejects invalid hours and must be fed actuals; do not use this
    helper to create SFT/GRPO observations from future data.

    Valid observations are left unchanged.  Invalid points are linearly
    interpolated from the nearest valid observations; edge gaps use the nearest
    valid endpoint.  The returned scenario has an all-true ``valid_mask`` and
    records the original gap count in ``meta``.
    """
    if method != "linear":
        raise ValueError(f"unsupported invalid-hour fill method: {method!r}")

    valid = np.asarray(scenario.valid_mask, dtype=bool)
    n = len(scenario)
    if n == 0:
        raise ValueError("cannot fill an empty scenario")
    if valid.all():
        result = scenario.slice(0, n)
        meta = dict(result.meta)
        meta["invalid_hours_before_fill"] = 0
        meta["invalid_hours_filled"] = 0
        meta["invalid_fill_method"] = method
        meta["n_valid_hours_after_fill"] = n
        meta["n_invalid_hours_after_fill"] = 0
        result.meta = meta
        return result

    valid_index = np.flatnonzero(valid)
    if len(valid_index) == 0:
        raise ValueError("cannot fill invalid hours: no valid observations")

    def filled(array: np.ndarray) -> np.ndarray:
        values = np.asarray(array, dtype=float).copy()
        bad = ~valid
        if bad.any():
            values[bad] = np.interp(
                np.flatnonzero(bad),
                valid_index,
                values[valid_index],
            )
        return values

    spot = (
        None
        if scenario.spot_price_eur_per_kwh is None
        else filled(scenario.spot_price_eur_per_kwh)
    )
    meta = dict(scenario.meta)
    n_filled = int((~valid).sum())
    meta.update(
        {
            "invalid_hours_before_fill": n_filled,
            "invalid_hours_filled": n_filled,
            "invalid_fill_method": method,
            "n_valid_hours_after_fill": n,
            "n_invalid_hours_after_fill": 0,
        }
    )

    return ScenarioArrays(
        pv_kw=filled(scenario.pv_kw),
        wind_kw=filled(scenario.wind_kw),
        load_kw=filled(scenario.load_kw),
        price_buy_eur_per_kwh=filled(scenario.price_buy_eur_per_kwh),
        price_sell_eur_per_kwh=filled(scenario.price_sell_eur_per_kwh),
        timestamps=None
        if scenario.timestamps is None
        else scenario.timestamps.copy(),
        valid_mask=np.ones(n, dtype=bool),
        spot_price_eur_per_kwh=spot,
        meta=meta,
    )


def summarize_scenario(
    scenario: ScenarioArrays,
    config: ScenarioConfig | None = None,
) -> dict[str, Any]:
    """Compute the scenario card: energy, peaks, curtailment, price stats.

    The no-storage numbers are a reference case, not a baseline controller.
    The storage value is a rough order-of-magnitude estimate based on the mean
    daily price spread and one full cycle per day; the DP/rule baseline will
    replace it later.
    """
    config = config or ScenarioConfig()
    valid = scenario.valid_mask
    if not valid.any():
        raise ValueError("scenario has no valid hours")

    pv = scenario.pv_kw[valid]
    wind = scenario.wind_kw[valid]
    load = scenario.load_kw[valid]
    buy = scenario.price_buy_eur_per_kwh[valid]
    sell = scenario.price_sell_eur_per_kwh[valid]
    if scenario.spot_price_eur_per_kwh is not None:
        spot = scenario.spot_price_eur_per_kwh[valid]
    else:
        spot = sell

    hours = int(valid.sum())
    total_hours = int(len(scenario))
    years = hours / 8760.0
    load_energy_mwh = float(load.sum() / 1000.0)
    pv_energy_mwh = float(pv.sum() / 1000.0)
    wind_energy_mwh = float(wind.sum() / 1000.0)
    renewable_energy_mwh = pv_energy_mwh + wind_energy_mwh

    # No-storage reference case.
    grid_raw = load - pv - wind
    curtail = np.maximum(
        0.0, -config.grid_export_max_kw - grid_raw
    )
    curtail = np.minimum(curtail, pv + wind)
    grid = grid_raw + curtail
    unserved = np.maximum(0.0, grid - config.grid_import_max_kw)
    grid = np.minimum(grid, config.grid_import_max_kw)
    imports = np.maximum(grid, 0.0)
    exports = np.maximum(-grid, 0.0)

    no_storage_grid_cost = float(
        (imports * buy).sum() - (exports * sell).sum()
    )
    no_storage_curtail_cost = float(
        curtail.sum()
        * config.reward.curtailment_penalty_eur_per_kwh
    )
    no_storage_unserved_cost = float(
        unserved.sum()
        * config.reward.unserved_load_penalty_eur_per_kwh
    )
    no_storage_total_cost = (
        no_storage_grid_cost
        + no_storage_curtail_cost
        + no_storage_unserved_cost
    )

    # Price statistics and daily spread.
    timestamps = pd.to_datetime(scenario.timestamps[valid])
    price_series = pd.Series(buy, index=timestamps)
    daily_max = price_series.groupby(price_series.index.date).max()
    daily_min = price_series.groupby(price_series.index.date).min()
    daily_spread = daily_max - daily_min
    if len(daily_spread) and np.isfinite(daily_spread.to_numpy()).any():
        mean_daily_spread = float(np.nanmean(daily_spread.to_numpy()))
    else:
        mean_daily_spread = 0.0
    mean_daily_min = (
        float(np.nanmean(daily_min.to_numpy()))
        if len(daily_min) and np.isfinite(daily_min.to_numpy()).any()
        else 0.0
    )
    mean_daily_max = (
        float(np.nanmean(daily_max.to_numpy()))
        if len(daily_max) and np.isfinite(daily_max.to_numpy()).any()
        else 0.0
    )

    # Single full cycle/day estimate: discharge usable energy at the daily
    # maximum buy price and recharge it at the daily minimum.  This is a
    # transparent order-of-magnitude estimate, not a DP result.  It assumes the
    # battery can charge/discharge at the daily min/max, so it is optimistic on
    # timing but conservative on cycle count (one cycle/day).
    single_cycle_value_per_day = (
        config.battery.usable_energy_kwh
        * (
            config.battery.eta_discharge * mean_daily_max
            - mean_daily_min / config.battery.eta_charge
        )
    )
    single_cycle_arbitrage_eur_per_year = max(
        0.0, single_cycle_value_per_day * 365.0
    )
    annual_no_storage_cost = (
        no_storage_total_cost / years if years > 0 else float("nan")
    )
    single_cycle_share = (
        single_cycle_arbitrage_eur_per_year / annual_no_storage_cost
        if annual_no_storage_cost > 0
        else None
    )

    max_import_kw = float(imports.max())
    max_export_kw = float(exports.max())
    max_surplus_kw = float(np.maximum(0.0, -grid_raw).max())

    card: dict[str, Any] = {
        "total_hours": total_hours,
        "valid_hours": hours,
        "years": years,
        "load_peak_kw": float(load.max()),
        "load_mean_kw": float(load.mean()),
        "load_factor": float(load.mean() / load.max()) if load.max() > 0 else None,
        "annual_load_energy_mwh": load_energy_mwh / years,
        "annual_pv_energy_mwh": pv_energy_mwh / years,
        "annual_wind_energy_mwh": wind_energy_mwh / years,
        "annual_renewable_energy_mwh": renewable_energy_mwh / years,
        "renewable_share_of_load": (
            renewable_energy_mwh / load_energy_mwh
            if load_energy_mwh > 0
            else None
        ),
        "pv_peak_kw": float(pv.max()),
        "pv_inverter_utilization": (
            float(pv.max() / config.pv_inverter_kw)
            if config.pv_inverter_kw > 0
            else None
        ),
        "pv_capacity_factor": (
            float(pv.mean() / config.pv_kwp) if config.pv_kwp > 0 else None
        ),
        "wind_peak_kw": float(wind.max()),
        "wind_rated_utilization": (
            float(wind.max() / config.wind_rated_kw)
            if config.wind_rated_kw > 0
            else None
        ),
        "wind_capacity_factor": (
            float(wind.mean() / config.wind_rated_kw)
            if config.wind_rated_kw > 0
            else None
        ),
        "max_no_storage_import_kw": max_import_kw,
        "max_no_storage_export_kw": max_export_kw,
        "max_no_storage_surplus_kw": max_surplus_kw,
        "import_limit_utilization": (
            max_import_kw / config.grid_import_max_kw
            if config.grid_import_max_kw > 0
            else None
        ),
        "export_limit_utilization": (
            max_surplus_kw / config.grid_export_max_kw
            if config.grid_export_max_kw > 0
            else None
        ),
        "annual_no_storage_grid_cost_eur": no_storage_grid_cost / years,
        "annual_no_storage_curtail_cost_eur": no_storage_curtail_cost / years,
        "annual_no_storage_unserved_cost_eur": no_storage_unserved_cost / years,
        "annual_no_storage_total_cost_eur": annual_no_storage_cost,
        "annual_curtailed_energy_mwh": float(curtail.sum() / 1000.0) / years,
        "annual_curtailment_hours": int((curtail > 1e-9).sum()) / years,
        "annual_export_limit_hours": int(
            (grid_raw < -config.grid_export_max_kw - 1e-9).sum()
        )
        / years,
        "annual_unserved_energy_mwh": float(unserved.sum() / 1000.0) / years,
        "price_mean_eur_per_kwh": float(buy.mean()),
        "price_std_eur_per_kwh": float(buy.std()),
        "price_min_eur_per_kwh": float(buy.min()),
        "price_max_eur_per_kwh": float(buy.max()),
        "annual_negative_spot_price_hours": float((spot < 0).sum()) / years,
        "mean_daily_price_spread_eur_per_kwh": mean_daily_spread,
        "mean_daily_buy_min_eur_per_kwh": mean_daily_min,
        "mean_daily_buy_max_eur_per_kwh": mean_daily_max,
        "single_cycle_arbitrage_estimate_eur_per_year": (
            single_cycle_arbitrage_eur_per_year
        ),
        "single_cycle_arbitrage_share_of_no_storage_cost": single_cycle_share,
    }
    card.update(scenario.meta)
    return card


def print_scenario_card(card: dict[str, Any]) -> None:
    """Pretty-print the scenario card to the terminal."""
    def fmt(value: Any, digits: int = 3) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, (int, np.integer)):
            return f"{int(value):,}"
        if isinstance(value, (float, np.floating)):
            return f"{float(value):,.{digits}f}"
        return str(value)

    print("=" * 72)
    print("EnergyReasoner scenario card")
    print("=" * 72)
    print(
        f"period: {card.get('start_utc')} -> {card.get('end_utc')} "
        f"({fmt(card.get('total_hours'), 0)} h total; "
        f"valid {fmt(card.get('valid_hours'), 0)}, "
        f"invalid {fmt(card.get('n_invalid_hours'), 0)}; "
        f"{fmt(card.get('years'), 2)} valid yr)"
    )
    print(
        f"load: peak {fmt(card.get('load_peak_kw'), 1)} kW, "
        f"mean {fmt(card.get('load_mean_kw'), 1)} kW, "
        f"load factor {fmt(card.get('load_factor'), 3)}; "
        f"annual {fmt(card.get('annual_load_energy_mwh'), 1)} MWh"
    )
    print(
        f"PV: annual {fmt(card.get('annual_pv_energy_mwh'), 1)} MWh, "
        f"CF {fmt(card.get('pv_capacity_factor'), 3)}, "
        f"peak {fmt(card.get('pv_peak_kw'), 1)} kW "
        f"(inverter util {fmt(card.get('pv_inverter_utilization'), 3)}); "
        f"inverter-clipped hours {fmt(card.get('pv_inverter_clipped_hours'), 0)}"
    )
    print(
        f"wind: annual {fmt(card.get('annual_wind_energy_mwh'), 1)} MWh, "
        f"CF {fmt(card.get('wind_capacity_factor'), 3)}, "
        f"peak {fmt(card.get('wind_peak_kw'), 1)} kW "
        f"(rated util {fmt(card.get('wind_rated_utilization'), 3)}); "
        f"profile>1 hours {fmt(card.get('wind_profile_over_one_hours'), 0)}"
    )
    print(
        f"renewable share of load: "
        f"{fmt(card.get('renewable_share_of_load'), 3)}"
    )
    print(
        f"grid envelope before storage: import max "
        f"{fmt(card.get('max_no_storage_import_kw'), 1)} kW "
        f"(limit util {fmt(card.get('import_limit_utilization'), 3)}), "
        f"surplus max {fmt(card.get('max_no_storage_surplus_kw'), 1)} kW "
        f"(export util {fmt(card.get('export_limit_utilization'), 3)})"
    )
    print("-" * 72)
    print(
        f"no-storage grid cost: "
        f"{fmt(card.get('annual_no_storage_grid_cost_eur'), 0)} EUR/yr; "
        f"curtailment cost "
        f"{fmt(card.get('annual_no_storage_curtail_cost_eur'), 0)} EUR/yr"
    )
    print(
        f"no-storage total cost: "
        f"{fmt(card.get('annual_no_storage_total_cost_eur'), 0)} EUR/yr; "
        f"curtailed "
        f"{fmt(card.get('annual_curtailed_energy_mwh'), 1)} MWh/yr "
        f"({fmt(card.get('annual_curtailment_hours'), 0)} h/yr)"
    )
    print(
        f"export-limit hours: "
        f"{fmt(card.get('annual_export_limit_hours'), 0)} h/yr; "
        f"unserved "
        f"{fmt(card.get('annual_unserved_energy_mwh'), 3)} MWh/yr"
    )
    print(
        f"price (buy): mean {fmt(card.get('price_mean_eur_per_kwh'), 4)} "
        f"EUR/kWh, range "
        f"[{fmt(card.get('price_min_eur_per_kwh'), 4)}, "
        f"{fmt(card.get('price_max_eur_per_kwh'), 4)}]; "
        f"negative spot hours "
        f"{fmt(card.get('annual_negative_spot_price_hours'), 1)} h/yr"
    )
    print(
        f"mean daily buy-price min/max/spread: "
        f"{fmt(card.get('mean_daily_buy_min_eur_per_kwh'), 4)} / "
        f"{fmt(card.get('mean_daily_buy_max_eur_per_kwh'), 4)} / "
        f"{fmt(card.get('mean_daily_price_spread_eur_per_kwh'), 4)} EUR/kWh; "
        f"single-cycle arbitrage estimate "
        f"{fmt(card.get('single_cycle_arbitrage_estimate_eur_per_year'), 0)} "
        f"EUR/yr "
        f"({fmt(card.get('single_cycle_arbitrage_share_of_no_storage_cost'), 3)} "
        "of no-storage cost; one full cycle/day, not a DP result)"
    )
    print("-" * 72)
    print(
        f"data notes: load scale "
        f"{fmt(card.get('load_scale_kw_per_mw'), 4)} kW/MW, "
        f"load-clipped hours {fmt(card.get('load_clipped_hours'), 0)}, "
        f"price-imputed hours {fmt(card.get('price_imputed_hours'), 0)}; "
        f"price source {card.get('price_source_hours')}"
    )
    print("=" * 72)


if __name__ == "__main__":
    scenario_config = (
        ScenarioConfig.from_json(DEFAULT_CONFIG)
        if DEFAULT_CONFIG.exists()
        else ScenarioConfig()
    )
    scenario = load_scenario(config=scenario_config)
    card = summarize_scenario(scenario, scenario_config)
    print_scenario_card(card)

    output_dir = ROOT / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "scenario_card.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"saved scenario card to {output_path}")
