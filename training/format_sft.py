"""Convert generated DP-label JSONL into tokenizer-agnostic chat records.

The output is deliberately independent of a specific Qwen tokenizer: it stores
standard ``messages`` with ``system``, ``user`` and ``assistant`` roles.  A
later training script can call ``tokenizer.apply_chat_template`` on these
records without re-implementing the data contract.

Run from the project root::

    .venv/Scripts/python.exe -m training.format_sft --split all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from forecasting.policy_interface import DEFAULT_ACTION_LEVELS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "dataset"

SYSTEM_PROMPT = (
    "You are an expert industrial-park microgrid dispatcher. "
    "You receive a 24-hour hourly forecast, the current battery state of "
    "charge, device limits and a discrete action space. Choose six hourly "
    "battery power ratios. Positive values charge the battery; negative "
    "values discharge it. Return only one JSON object with key "
    "'battery_power_ratio' and exactly six values selected from the allowed "
    "action levels. Do not include prose, markdown or extra keys."
)


def _load_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON on line {line_number} of {path}"
                ) from exc


def _round_list(values: Sequence[float], digits: int) -> list[float]:
    return [round(float(value), digits) for value in values]


def compact_prompt(prompt: dict[str, Any]) -> dict[str, Any]:
    """Compact the label prompt for token-efficient chat training.

    The raw prompt keeps full-precision arrays and an explicit 24-hour
    timestamp vector for auditability.  The model does not need either:
    timestamps are consecutive hourly steps, and 0.1 kW / 0.01 EUR precision
    is far below the action granularity (25 kW per level).  Static device
    fields stay in the user payload so one record remains self-contained.
    """
    required = (
        "forecast_origin_utc",
        "forecast",
        "current_state",
        "battery",
        "grid",
        "action_space",
        "price_mode",
    )
    missing = [key for key in required if key not in prompt]
    if missing:
        raise ValueError(f"label prompt is missing {missing!r}")

    forecast = prompt["forecast"]
    expected = (
        "pv_kw",
        "wind_kw",
        "load_kw",
        "buy_price_eur_per_kwh",
        "sell_price_eur_per_kwh",
    )
    missing = [key for key in expected if key not in forecast]
    if missing:
        raise ValueError(f"forecast is missing {missing!r}")
    horizon = int(prompt.get("forecast_horizon_hours", 24))
    for key in expected:
        if len(forecast[key]) != horizon:
            raise ValueError(
                f"forecast[{key!r}] has {len(forecast[key])} values, "
                f"expected {horizon}"
            )

    battery = prompt["battery"]
    grid = prompt["grid"]
    action_space = prompt["action_space"]
    levels = action_space.get("levels", list(DEFAULT_ACTION_LEVELS))
    origin = str(prompt["forecast_origin_utc"])
    origin = origin[:16] if "T" in origin else origin

    return {
        "task": "microgrid_battery_dispatch",
        "origin_utc": origin,
        "horizon_h": horizon,
        "decision_h": int(prompt.get("decision_horizon_hours", 6)),
        "price_mode": str(prompt["price_mode"]),
        "soc": round(float(prompt["current_state"]["soc"]), 4),
        "forecast": {
            "pv_kw": _round_list(forecast["pv_kw"], 1),
            "wind_kw": _round_list(forecast["wind_kw"], 1),
            "load_kw": _round_list(forecast["load_kw"], 1),
            "buy_eur_per_kwh": _round_list(
                forecast["buy_price_eur_per_kwh"], 2
            ),
            "sell_eur_per_kwh": _round_list(
                forecast["sell_price_eur_per_kwh"], 2
            ),
        },
        "battery": {
            "rated_power_kw": float(battery["rated_power_kw"]),
            "capacity_kwh": float(battery["capacity_kwh"]),
            "soc_min": float(battery["soc_min"]),
            "soc_max": float(battery["soc_max"]),
            "eta_charge": float(battery["eta_charge"]),
            "eta_discharge": float(battery["eta_discharge"]),
        },
        "grid": {
            "import_max_kw": float(grid["import_max_kw"]),
            "export_max_kw": float(grid["export_max_kw"]),
        },
        "action_levels": [float(value) for value in levels],
    }


def format_record(record: dict[str, Any]) -> dict[str, Any]:
    """Build one chat record from a DP-label record.

    Only ``prompt`` and ``completion`` enter the messages.  Realised actual
    costs and other diagnostics in ``metadata`` are intentionally omitted so
    they cannot leak into training text.
    """
    for key in ("id", "split", "prompt", "completion"):
        if key not in record:
            raise ValueError(f"label record is missing {key!r}")
    actions = record["completion"].get("battery_power_ratio")
    if not isinstance(actions, list) or len(actions) != 6:
        raise ValueError("completion must contain six battery_power_ratio values")
    normalized = [float(value) for value in actions]
    if any(
        min(abs(value - level) for level in DEFAULT_ACTION_LEVELS) > 1e-9
        for value in normalized
    ):
        raise ValueError("completion contains a value outside the action grid")

    user_content = (
        "Decision task: dispatch the battery for the next six hours using only "
        "the forecast and state below. Return exactly one JSON object; no "
        "prose.\n\n"
        + json.dumps(
            compact_prompt(record["prompt"]),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    assistant_content = json.dumps(
        {"battery_power_ratio": normalized},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return {
        "id": str(record["id"]),
        "split": str(record["split"]),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
    }


def parse_completion(text: str) -> list[float]:
    """Parse and validate an assistant completion."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("assistant completion is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("assistant completion must be a JSON object")
    if set(payload) != {"battery_power_ratio"}:
        raise ValueError(
            "assistant completion must contain only 'battery_power_ratio'"
        )
    values = payload["battery_power_ratio"]
    if not isinstance(values, list) or len(values) != 6:
        raise ValueError("battery_power_ratio must contain six values")
    result = [float(value) for value in values]
    if any(
        min(abs(value - level) for level in DEFAULT_ACTION_LEVELS) > 1e-9
        for value in result
    ):
        raise ValueError("completion contains a value outside the action grid")
    return result


def validate_chat_record(record: dict[str, Any]) -> None:
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError("chat record must have exactly three messages")
    roles = [message.get("role") for message in messages]
    if roles != ["system", "user", "assistant"]:
        raise ValueError("chat record roles must be system/user/assistant")
    if any(not isinstance(message.get("content"), str) for message in messages):
        raise ValueError("all message contents must be strings")
    parse_completion(messages[-1]["content"])
    combined = "\n".join(message["content"] for message in messages)
    if "actual_block" in combined or "actual_block_cost" in combined:
        raise ValueError("realised-cost metadata leaked into chat messages")


def format_file(input_path: Path, output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output_path, "w", encoding="utf-8") as out:
        for record in _load_jsonl(input_path):
            chat = format_record(record)
            validate_chat_record(chat)
            out.write(json.dumps(chat, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert DP-label JSONL files into tokenizer-agnostic chat JSONL."
        )
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="all",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="directory containing sft_{split}.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory for qwen_{split}.jsonl (default: data-dir)",
    )
    parser.add_argument(
        "--prefix",
        default="qwen",
        help="output file prefix (default: qwen)",
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir) if args.output_dir else data_dir
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        input_path = data_dir / f"sft_{split}.jsonl"
        output_path = output_dir / f"{args.prefix}_{split}.jsonl"
        count = format_file(input_path, output_path)
        print(f"{split}: {count} chat records -> {output_path}")
    return 0


__all__ = [
    "SYSTEM_PROMPT",
    "compact_prompt",
    "format_file",
    "format_record",
    "parse_completion",
    "validate_chat_record",
]


if __name__ == "__main__":
    raise SystemExit(main())
