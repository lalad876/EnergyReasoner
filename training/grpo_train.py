"""Simulation-feedback GRPO for the microgrid dispatch policy.

This is the first GRPO entry point.  It starts from the SFT adapter, samples
several six-action completions per forecast prompt, executes each completion in
the real hourly simulator, and updates the LoRA adapter with group-relative
advantages.

Reward design (V1.0):

- valid completion: ``-(block_cost - terminal_energy_value)``
- invalid JSON / wrong action count / off-grid action: ``-invalid_penalty``
- a separate ``format_reward`` returns 1 for valid JSON and 0 otherwise so the
  format rate is visible in the training logs.

``terminal_energy_value`` is ``terminal_price * (soc_end - soc_start) *
capacity``.  It values the energy left in the battery at the end of the block;
it is not a terminal SOC target.  The price is the mean forecast buy price over
the 24-hour window, matching the DP label objective.

Smoke test on CPU with the local 0.5B adapter::

    .venv/Scripts/python.exe -m training.grpo_train \
        --smoke \
        --model models/Qwen2.5-0.5B-Instruct \
        --adapter results/sft/overfit_4/adapter \
        --limit 4

Formal run on the rented A800::

    python -m training.grpo_train \
        --model models/Qwen2.5-1.5B-Instruct \
        --adapter results/sft/qwen25_15b_lora_v1/adapter \
        --output-dir results/grpo/qwen25_15b_grpo_v1 \
        --max-steps 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from environment.config import ScenarioConfig
from environment.data import DEFAULT_TRAINING_CONFIG, load_scenario
from environment.microgrid import MicrogridEnv, ScenarioArrays
from training.format_sft import format_record, parse_completion

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER = (
    ROOT / "results" / "sft" / "qwen25_15b_lora_v1" / "adapter"
)
DEFAULT_TRAIN_FILE = ROOT / "dataset" / "sft_train.jsonl"
DEFAULT_OUTPUT = ROOT / "results" / "grpo" / "qwen25_15b_grpo_v1"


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


def build_grpo_dataset(
    path: str | Path,
    *,
    limit: int | None = None,
) -> Dataset:
    """Build prompt rows with simulator metadata for the reward functions."""
    rows: list[dict[str, Any]] = []
    for record in _load_jsonl(Path(path)):
        metadata = record.get("metadata", {})
        if metadata.get("valid") is False:
            continue
        prompt = record["prompt"]
        forecast_prices = prompt["forecast"]["buy_price_eur_per_kwh"]
        chat = format_record(record)["messages"][:-1]
        rows.append(
            {
                "prompt": chat,
                "origin_idx": int(metadata["origin_idx"]),
                "soc_before": float(metadata["soc_before"]),
                "terminal_price_eur_per_kwh": float(
                    np.mean(np.asarray(forecast_prices, dtype=float))
                ),
                "record_id": str(record["id"]),
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise ValueError(f"no GRPO records loaded from {path}")
    return Dataset.from_list(rows)


def _completion_text(completion: Any) -> str:
    if isinstance(completion, list):
        return str(completion[0]["content"])
    return str(completion)


def _parse_actions(completion: Any) -> list[float] | None:
    try:
        return parse_completion(_completion_text(completion))
    except ValueError:
        return None


def build_reward_functions(
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    *,
    invalid_penalty: float = 1000.0,
) -> tuple[Callable[..., list[float]], Callable[..., list[float]]]:
    """Return ``(dispatch_reward, format_reward)`` closures.

    The simulator is loaded once and shared by all reward calls.  Each
    completion is executed for exactly six hourly steps from the prompt's
    origin and initial SOC.
    """
    if invalid_penalty <= 0.0:
        raise ValueError("invalid_penalty must be positive")
    rated_power_kw = float(config.battery.rated_power_kw)
    capacity_kwh = float(config.battery.capacity_kwh)

    def dispatch_reward(
        prompts: list[Any],
        completions: list[Any],
        origin_idx: list[int],
        soc_before: list[float],
        terminal_price_eur_per_kwh: list[float],
        **kwargs: Any,
    ) -> list[float]:
        rewards: list[float] = []
        for completion, origin, soc, terminal_price in zip(
            completions,
            origin_idx,
            soc_before,
            terminal_price_eur_per_kwh,
        ):
            actions = _parse_actions(completion)
            if actions is None:
                rewards.append(-invalid_penalty)
                continue

            env = MicrogridEnv(
                scenario,
                config,
                start_idx=int(origin),
                initial_soc=float(soc),
            )
            actions_kw = [value * rated_power_kw for value in actions]
            episode = env.run(actions_kw, reset=False)
            if len(episode.steps) != len(actions):
                rewards.append(-invalid_penalty)
                continue

            terminal_value = (
                float(terminal_price)
                * (episode.final_soc - float(soc))
                * capacity_kwh
            )
            rewards.append(
                -(episode.total_cost_eur - terminal_value)
            )
        return rewards

    def format_reward(
        prompts: list[Any],
        completions: list[Any],
        **kwargs: Any,
    ) -> list[float]:
        return [
            1.0 if _parse_actions(completion) is not None else 0.0
            for completion in completions
        ]

    return dispatch_reward, format_reward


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
    dtype_name: str,
) -> tuple[torch.nn.Module, Any, torch.device, torch.dtype]:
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
        raise ValueError("CPU training requires --dtype float32")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=True,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=True,
        )
    model.config.use_cache = True
    model.to(device)
    return model, tokenizer, device, dtype


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _trainable_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Simulation-feedback GRPO for microgrid battery dispatch."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--train-file", default=str(DEFAULT_TRAIN_FILE))
    parser.add_argument("--config", default=str(DEFAULT_TRAINING_CONFIG))
    parser.add_argument("--raw-path", default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--num-epochs", type=float, default=1.0)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--max-prompt-length", type=int, default=1024)
    parser.add_argument("--max-completion-length", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--invalid-penalty", type=float, default=1000.0)
    parser.add_argument("--format-weight", type=float, default=0.05)
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--log-completions", action="store_true")
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="2 steps, 2 generations, 4 samples, beta=0",
    )
    args = parser.parse_args(argv)

    if args.smoke:
        args.max_steps = 2
        args.num_generations = 2
        args.per_device_train_batch_size = 2
        args.gradient_accumulation_steps = 1
        args.max_completion_length = 32
        args.beta = 0.0
        args.temperature = 1.0
        args.logging_steps = 1
        args.save_steps = 2
        args.output_dir = str(ROOT / "results" / "grpo" / "smoke")
        if args.limit is None:
            args.limit = 4

    effective_batch = (
        args.per_device_train_batch_size * args.gradient_accumulation_steps
    )
    if effective_batch % args.num_generations != 0:
        raise ValueError(
            "per_device_train_batch_size * gradient_accumulation_steps "
            f"({effective_batch}) must be divisible by num_generations "
            f"({args.num_generations})"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ScenarioConfig.from_json(Path(args.config))
    if args.raw_path is None:
        scenario = load_scenario(config=config)
    else:
        scenario = load_scenario(raw_path=args.raw_path, config=config)

    dataset = build_grpo_dataset(args.train_file, limit=args.limit)
    model, tokenizer, device, dtype = load_policy(
        args.model, args.adapter, args.dtype
    )
    trainable = _trainable_parameters(model)
    print(f"device: {device} | dtype: {dtype} | trainable params: {trainable:,}")

    dispatch_reward, format_reward = build_reward_functions(
        scenario,
        config,
        invalid_penalty=args.invalid_penalty,
    )

    has_cuda = device.type == "cuda"
    training_args = GRPOConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=None,
        min_p=None,
        repetition_penalty=1.0,
        learning_rate=args.learning_rate,
        beta=args.beta,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_steps=args.save_steps,
        save_total_limit=2,
        save_strategy="no" if args.smoke else "steps",
        eval_strategy="no",
        bf16=has_cuda and dtype == torch.bfloat16,
        fp16=has_cuda and dtype == torch.float16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=has_cuda,
        disable_tqdm=True,
        report_to=[],
        label_names=[],
        seed=args.seed,
        data_seed=args.seed,
        use_cpu=not has_cuda,
        scale_rewards=True,
        loss_type="bnpo",
        mask_truncated_completions=False,
        log_completions=args.log_completions,
    )

    run_config = {
        "model": str(args.model),
        "adapter": str(args.adapter) if args.adapter else None,
        "train_file": str(args.train_file),
        "config": str(args.config),
        "output_dir": str(output_dir),
        "dataset_rows": len(dataset),
        "trainable_params": trainable,
        "device": str(device),
        "dtype": str(dtype),
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "logging_steps": args.logging_steps,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "invalid_penalty": args.invalid_penalty,
        "format_weight": args.format_weight,
        "reward": (
            "-(block_cost - terminal_price * "
            "(soc_end - soc_start) * capacity); invalid=-penalty"
        ),
    }
    _save_json(output_dir / "run_config.json", run_config)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[dispatch_reward, format_reward],
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()

    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = {
        **run_config,
        "log_history": trainer.state.log_history,
        "global_step": trainer.state.global_step,
    }
    _save_json(output_dir / "metrics.json", metrics)
    print(f"saved adapter to {adapter_dir}")
    return 0


__all__ = [
    "build_grpo_dataset",
    "build_reward_functions",
    "load_policy",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
