"""Self-tests for forecast-constrained DP labels.

Run from the project root:

    .venv/Scripts/python.exe -m training.selftest
"""

from __future__ import annotations

import json

import numpy as np

from environment.config import ScenarioConfig
from environment.microgrid import ScenarioArrays
from forecasting.policy_interface import DEFAULT_ACTION_LEVELS
from training.dp_labels import (
    generate_label_records,
    summarize_records,
)
from training.format_sft import (
    compact_prompt,
    format_record,
    parse_completion,
    validate_chat_record,
)


def synthetic_scenario(n: int = 120) -> ScenarioArrays:
    t = np.arange(n)
    pv = np.where((t % 24) >= 8, 20.0, 0.0)
    wind = np.full(n, 8.0)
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
        meta={"price_mode": "tou"},
    )


def test_dp_labels() -> None:
    scenario = synthetic_scenario()
    config = ScenarioConfig()
    records = generate_label_records(
        scenario,
        config,
        split="unit",
        start="2019-01-01 00:00:00",
        end="2019-01-06 00:00:00",
    )
    assert records
    assert all(len(record["completion"]["battery_power_ratio"]) == 6 for record in records)
    assert all(
        value in DEFAULT_ACTION_LEVELS
        for record in records
        for value in record["completion"]["battery_power_ratio"]
    )
    assert all(
        "actual" not in json.dumps(record["prompt"]).lower()
        for record in records
    )
    assert all(record["metadata"]["valid"] for record in records)
    assert all(
        record["metadata"]["actual_block_violation_cost_eur"] == 0.0
        for record in records
    )

    summary = summarize_records(records, config)
    assert summary["blocks"] == len(records)
    assert summary["valid_blocks"] == len(records)
    assert summary["invalid_blocks"] == 0
    assert summary["requested_throughput_kwh"] > 0.0

    chat = format_record(records[0])
    validate_chat_record(chat)
    assert parse_completion(chat["messages"][-1]["content"]) == [
        float(value)
        for value in records[0]["completion"]["battery_power_ratio"]
    ]
    assert "actual_block" not in json.dumps(chat)

    compact = compact_prompt(records[0]["prompt"])
    assert compact["horizon_h"] == 24
    assert compact["decision_h"] == 6
    assert "timestamp_utc" not in json.dumps(compact)
    assert all(
        len(compact["forecast"][key]) == 24
        for key in (
            "pv_kw",
            "wind_kw",
            "load_kw",
            "buy_eur_per_kwh",
            "sell_eur_per_kwh",
        )
    )
    assert len(json.dumps(compact, separators=(",", ":"))) < len(
        json.dumps(records[0]["prompt"], separators=(",", ":"))
    )

    # Invalid hours split episodes; the generator must resume after the gap.
    gapped = synthetic_scenario()
    gapped.valid_mask[60:66] = False
    resumed = generate_label_records(
        gapped,
        config,
        split="unit_gap",
        start="2019-01-01 00:00:00",
        end="2019-01-06 00:00:00",
    )
    assert resumed
    assert any(record["metadata"]["origin_idx"] < 60 for record in resumed)
    assert any(record["metadata"]["origin_idx"] > 66 for record in resumed)
    assert all(
        record["metadata"]["valid"] for record in resumed
    )

    print("DP label tests passed")


if __name__ == "__main__":
    test_dp_labels()
