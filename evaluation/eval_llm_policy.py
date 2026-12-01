"""Economic evaluation of an LLM dispatch policy on the rolling simulator.

This is deliberately separate from :mod:`training.eval_sft`:

- ``eval_sft`` checks JSON validity and imitation of the DP labels;
- this script executes the policy's six actions through the real simulator and
  reports net cost, battery value and cycles.

The policy observes exactly the same information as during SFT: a 24-hour
forecast and the current battery state.  Actual PV/wind/load are never placed in
the prompt; the environment receives them only when executing the actions.

Smoke test on CPU with the local 0.5B checkpoint::

    .venv/Scripts/python.exe -m evaluation.eval_llm_policy \
        --model models/Qwen2.5-0.5B-Instruct \
        --adapter results/sft/overfit_4/adapter \
        --split val --max-blocks 2

Full evaluation on the rented GPU::

    python -m evaluation.eval_llm_policy \
        --model models/Qwen2.5-1.5B-Instruct \
        --adapter results/sft/qwen25_15b_lora_v1/adapter \
        --split both
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from environment.config import ScenarioConfig
from environment.data import DEFAULT_TRAINING_CONFIG, load_scenario
from environment.microgrid import ScenarioArrays
from evaluation.rolling_baselines import (
    ZeroPolicy,
    _range_indices,
    _rolling_row,
)
from forecasting.forecast_v0 import ForecastV0
from forecasting.policy_interface import (
    PolicyObservation,
    RollingResult,
    SeasonalNaiveForecaster,
    run_rolling_policy,
)
from training.dp_labels import SPLIT_RANGES
from training.format_sft import SYSTEM_PROMPT, compact_prompt, parse_completion

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
DEFAULT_BASELINE = ROOT / "results" / "evaluation" / "rolling_baselines.json"
DEFAULT_OUTPUT = ROOT / "results" / "evaluation" / "llm_policy_sft.json"


@dataclass
class LLMPolicy:
    """Callable adapter from :class:`PolicyObservation` to six actions."""

    model: Any
    tokenizer: Any
    device: torch.device
    max_new_tokens: int = 64
    fallback: str = "zero"
    records: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.fallback not in {"zero", "raise"}:
            raise ValueError("fallback must be 'zero' or 'raise'")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

    def _build_user_content(self, observation: PolicyObservation) -> str:
        payload = compact_prompt(observation.to_prompt_dict())
        return (
            "Decision task: dispatch the battery for the next six hours using only "
            "the forecast and state below. Return exactly one JSON object; no "
            "prose.\n\n"
            + json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )

    def __call__(self, observation: PolicyObservation) -> list[float]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._build_user_content(observation)},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.device)

        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        new_ids = generated[0, inputs["input_ids"].shape[1] :]
        raw = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        try:
            actions = parse_completion(raw)
            parse_error = None
        except ValueError as exc:
            parse_error = str(exc)
            if self.fallback == "raise":
                raise ValueError(
                    f"failed to parse completion {raw!r}: {exc}"
                ) from exc
            # A parse failure is treated as a no-battery block.  The failure is
            # recorded and reported so it cannot be hidden by the aggregate
            # economic result.
            actions = [0.0] * observation.block_hours

        self.records.append(
            {
                "origin_idx": int(observation.origin_idx),
                "origin_utc": str(observation.forecast.origin_timestamp),
                "soc": float(observation.soc),
                "predicted": list(actions),
                "raw_completion": raw,
                "parse_error": parse_error,
                "parse_ok": parse_error is None,
                "fallback_zero": parse_error is not None,
            }
        )
        return list(actions)


def _resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name != "auto":
        raise ValueError(f"unsupported dtype {name!r}")
    if device.type == "cuda":
        return (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    return torch.float32


def load_policy(
    model_path: str | Path,
    adapter_path: str | Path | None,
    dtype_name: str = "auto",
) -> tuple[LLMPolicy, torch.device]:
    """Load the base model and optional LoRA adapter once."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"model path {str(model_path)!r} does not exist")
    if adapter_path is not None and not Path(adapter_path).exists():
        raise FileNotFoundError(
            f"adapter path {str(adapter_path)!r} does not exist"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = _resolve_dtype(dtype_name, device)
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU evaluation requires --dtype float32")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=True,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.config.use_cache = True
    model.to(device)
    model.eval()

    policy = LLMPolicy(
        model=model,
        tokenizer=tokenizer,
        device=device,
    )
    return policy, device


def _run_llm_policy(
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    *,
    start_idx: int,
    stop_idx: int,
    provider: ForecastV0,
    policy: LLMPolicy,
    initial_soc: float,
    max_blocks: int | None,
) -> RollingResult:
    run_scenario = scenario.slice(0, stop_idx)
    return run_rolling_policy(
        run_scenario,
        config,
        provider,
        policy,
        start_idx=start_idx,
        n_blocks=max_blocks,
        initial_soc=initial_soc,
        snap_to_levels=True,
        strict_grid=False,
    )


def _parse_stats(policy: LLMPolicy) -> dict[str, Any]:
    total = len(policy.records)
    parsed = sum(1 for row in policy.records if row["parse_ok"])
    return {
        "blocks": total,
        "parsed_blocks": parsed,
        "parse_failures": total - parsed,
        "parse_rate": parsed / total if total else None,
        "fallback": policy.fallback,
    }


def _forecast_dp_row(
    baseline_path: str | Path | None,
    split: str,
    hours: int,
) -> dict[str, Any] | None:
    if baseline_path is None:
        return None
    path = Path(baseline_path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    split_payload = payload.get("splits", {}).get(split, {})
    for row in split_payload.get("policies", []):
        if row.get("name") != "forecast_constrained_dp":
            continue
        if row.get("hours") != hours:
            return None
        return row
    return None


def evaluate_split(
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    *,
    split: str,
    start: str,
    end: str,
    policy: LLMPolicy,
    initial_soc: float | None = None,
    max_blocks: int | None = None,
    baseline_path: str | Path | None = None,
) -> dict[str, Any]:
    start_idx, stop_idx = _range_indices(scenario, start, end)
    if initial_soc is None:
        initial_soc = config.battery.initial_soc

    run_scenario = scenario.slice(0, stop_idx)
    provider = ForecastV0(
        base=SeasonalNaiveForecaster(
            run_scenario,
            horizon_hours=24,
            lag_hours=24,
        )
    )

    zero = _run_llm_policy(
        scenario,
        config,
        start_idx=start_idx,
        stop_idx=stop_idx,
        provider=provider,
        policy=ZeroPolicy(),
        initial_soc=initial_soc,
        max_blocks=max_blocks,
    )
    policy.records.clear()
    llm = _run_llm_policy(
        scenario,
        config,
        start_idx=start_idx,
        stop_idx=stop_idx,
        provider=provider,
        policy=policy,
        initial_soc=initial_soc,
        max_blocks=max_blocks,
    )

    if len(zero.episode.steps) != len(llm.episode.steps):
        raise RuntimeError(
            "no-storage and LLM policies executed different numbers of hours: "
            f"{len(zero.episode.steps)} vs {len(llm.episode.steps)}"
        )

    length = len(llm.episode.steps)
    executed = scenario.slice(start_idx, start_idx + length)
    terminal_price = float(np.mean(executed.price_buy_eur_per_kwh))
    no_storage_cost = zero.episode.total_cost_eur

    zero_row = _rolling_row(
        "no_storage",
        zero,
        initial_soc=initial_soc,
        terminal_price=terminal_price,
        no_storage_cost=no_storage_cost,
        config=config,
    )
    llm_row = _rolling_row(
        "llm_sft",
        llm,
        initial_soc=initial_soc,
        terminal_price=terminal_price,
        no_storage_cost=no_storage_cost,
        config=config,
    )

    stats = _parse_stats(policy)
    baseline = _forecast_dp_row(baseline_path, split, length)
    comparison: dict[str, Any] | None = None
    if baseline is not None:
        dp_value = float(baseline["battery_value_eur"])
        llm_value = float(llm_row["battery_value_eur"])
        comparison = {
            "forecast_dp_battery_value_eur": dp_value,
            "llm_battery_value_eur": llm_value,
            "llm_value_ratio_vs_forecast_dp": (
                llm_value / dp_value if dp_value else None
            ),
            "llm_excess_net_cost_eur_vs_forecast_dp": (
                float(llm_row["net_cost_eur"])
                - float(baseline["net_cost_eur"])
            ),
            "forecast_dp_cycles": baseline.get("equivalent_full_cycles"),
            "llm_cycles": llm_row.get("equivalent_full_cycles"),
        }

    return {
        "split": split,
        "start": start,
        "end": end,
        "start_idx": start_idx,
        "stop_idx": stop_idx,
        "hours": length,
        "blocks": len(llm.blocks),
        "initial_soc": initial_soc,
        "terminal_price_eur_per_kwh": terminal_price,
        "policy": {
            "name": "llm_sft",
            **stats,
        },
        "no_storage": zero_row,
        "llm": llm_row,
        "comparison": comparison,
        "block_records": list(policy.records),
    }


def _print_table(result: dict[str, Any]) -> None:
    print("=" * 96)
    print(
        f"{result['split']}: {result['hours']} hours | "
        f"{result['blocks']} blocks | "
        f"initial SOC {result['initial_soc']:.3f} | "
        f"terminal price {result['terminal_price_eur_per_kwh']:.4f} EUR/kWh"
    )
    print("=" * 96)
    print(
        f"{'policy':<24} {'raw EUR':>12} {'net EUR':>12} "
        f"{'value EUR':>12} {'cycles':>8} {'final SOC':>10}"
    )
    for row in (result["no_storage"], result["llm"]):
        cycles = row["equivalent_full_cycles"]
        print(
            f"{row['name']:<24} {row['raw_cost_eur']:>12,.2f} "
            f"{row['net_cost_eur']:>12,.2f} "
            f"{row['battery_value_eur']:>12,.2f} "
            f"{cycles:>8.1f} {row['final_soc']:>10.3f}"
        )
    policy = result["policy"]
    print(
        f"LLM parse: {policy['parsed_blocks']}/{policy['blocks']} "
        f"({policy['parse_rate']:.3f})"
    )
    comparison = result.get("comparison")
    if comparison is not None:
        ratio = comparison["llm_value_ratio_vs_forecast_dp"]
        print(
            "vs forecast-DP: "
            f"value ratio {ratio:.3f} | "
            f"excess net cost "
            f"{comparison['llm_excess_net_cost_eur_vs_forecast_dp']:,.2f} EUR"
        )
    print("=" * 96)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run an LLM SFT policy through the rolling microgrid simulator."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--config", default=str(DEFAULT_TRAINING_CONFIG))
    parser.add_argument("--raw-path", default=None)
    parser.add_argument(
        "--split",
        choices=("val", "test", "both"),
        default="both",
    )
    parser.add_argument(
        "--max-blocks",
        type=int,
        default=None,
        help="limit each split to N blocks for a smoke test",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--initial-soc", type=float, default=None)
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument(
        "--fallback",
        choices=("zero", "raise"),
        default="zero",
        help="action used when JSON parsing fails",
    )
    parser.add_argument("--baseline-json", default=str(DEFAULT_BASELINE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)

    config = ScenarioConfig.from_json(Path(args.config))
    if args.raw_path is None:
        scenario = load_scenario(config=config)
    else:
        scenario = load_scenario(raw_path=args.raw_path, config=config)

    policy, device = load_policy(args.model, args.adapter, args.dtype)
    policy.max_new_tokens = args.max_new_tokens
    policy.fallback = args.fallback

    splits = ["val", "test"] if args.split == "both" else [args.split]
    results: dict[str, Any] = {
        "metadata": {
            "model": str(args.model),
            "adapter": str(args.adapter) if args.adapter else None,
            "config": str(args.config),
            "device": str(device),
            "dtype": str(policy.model.dtype),
            "max_new_tokens": args.max_new_tokens,
            "fallback": args.fallback,
            "note": (
                "LLM sees forecast only; actuals are used only by the "
                "simulator when executing actions."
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
            policy=policy,
            initial_soc=args.initial_soc,
            max_blocks=args.max_blocks,
            baseline_path=args.baseline_json,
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


__all__ = ["LLMPolicy", "evaluate_split", "load_policy", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
