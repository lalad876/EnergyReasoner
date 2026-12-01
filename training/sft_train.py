"""LoRA-SFT for Qwen on forecast-constrained DP labels.

This is deliberately a small, inspectable training entry point rather than a
framework wrapper.  It trains only on assistant tokens (completion-only loss),
saves a PEFT adapter, and records the exact data/model configuration.

CPU smoke test (the current machine has no CUDA GPU)::

    .venv/Scripts/python.exe -m training.sft_train --smoke

Full training on a GPU machine::

    .venv/Scripts/python.exe -m training.sft_train \
        --output-dir results/sft/qwen25_05b_lora_v1

The 0.5B model is a format/plumbing smoke test.  It is not the intended final
policy model; the same script can load a larger Qwen checkpoint.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from training.sft_data import (
    DEFAULT_DATA_DIR,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL,
    QwenSFTDataset,
    SFTDataCollator,
    load_chat_records,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET_MODULES = (
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
)


def _parse_target_modules(value: str) -> list[str]:
    modules = [part.strip() for part in value.split(",") if part.strip()]
    if not modules:
        raise ValueError("at least one LoRA target module is required")
    return modules


def _dtype_for_device(device: torch.device, requested: str) -> torch.dtype:
    if requested == "float32":
        return torch.float32
    if requested == "bfloat16":
        return torch.bfloat16
    if requested == "float16":
        return torch.float16
    if requested != "auto":
        raise ValueError(f"unsupported dtype {requested!r}")
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "cuda":
        return torch.float16
    return torch.float32


def _subset(
    records: list[dict[str, Any]],
    limit: int | None,
    *,
    seed: int,
    mode: str = "random",
) -> list[dict[str, Any]]:
    if limit is None or limit >= len(records):
        return records
    if limit <= 0:
        raise ValueError("sample limit must be positive or None")
    if mode == "first":
        return records[:limit]
    if mode != "random":
        raise ValueError(f"unsupported subset mode {mode!r}")
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(records)), limit))
    return [records[index] for index in indices]


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LoRA-SFT Qwen on tokenized microgrid dispatch chats."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--val-file", default=None)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "sft" / "qwen25_05b_lora"),
    )
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument(
        "--subset-mode",
        choices=("first", "random"),
        default="random",
        help="how to choose smoke-test subsets (ignored for full data)",
    )
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default=DEFAULT_TARGET_MODULES,
        help="comma-separated LoRA target module names",
    )
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="32 train / 8 eval samples, 10 optimization steps",
    )
    args = parser.parse_args(argv)

    if args.smoke:
        args.max_train_samples = 32
        args.max_eval_samples = 8
        args.max_steps = 10
        args.logging_steps = 1
        args.eval_steps = 10
        args.output_dir = str(ROOT / "results" / "sft" / "smoke")

    if not Path(args.model).exists():
        raise FileNotFoundError(
            f"model path {args.model!r} does not exist; download a local "
            "Qwen checkpoint first"
        )
    set_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = _dtype_for_device(device, args.dtype)
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU training requires --dtype float32")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_file = (
        Path(args.train_file)
        if args.train_file
        else Path(args.data_dir) / "qwen_train.jsonl"
    )
    val_file = (
        Path(args.val_file)
        if args.val_file
        else Path(args.data_dir) / "qwen_val.jsonl"
    )
    train_records = _subset(
        load_chat_records(train_file),
        args.max_train_samples,
        seed=args.seed,
        mode=args.subset_mode,
    )
    val_records = _subset(
        load_chat_records(val_file),
        args.max_eval_samples,
        seed=args.seed + 1,
        mode=args.subset_mode,
    )
    if not train_records:
        raise ValueError("no training records")
    if not val_records:
        raise ValueError("no validation records")

    train_dataset = QwenSFTDataset(
        train_records,
        tokenizer,
        max_length=args.max_length,
    )
    val_dataset = QwenSFTDataset(
        val_records,
        tokenizer,
        max_length=args.max_length,
    )
    collator = SFTDataCollator(tokenizer.pad_token_id or tokenizer.eos_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        local_files_only=True,
    )
    model.config.use_cache = False

    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=_parse_target_modules(args.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    model.to(device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    has_cuda = device.type == "cuda"
    use_bf16 = has_cuda and dtype == torch.bfloat16
    use_fp16 = has_cuda and dtype == torch.float16
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_steps=args.save_steps,
        save_strategy="no" if args.smoke else "steps",
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        prediction_loss_only=True,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=has_cuda,
        disable_tqdm=True,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False}
        if args.gradient_checkpointing
        else None,
        fp16=use_fp16,
        bf16=use_bf16,
        use_cpu=not has_cuda,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        label_names=["labels"],
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
    )

    config_record: dict[str, Any] = {
        "model": str(args.model),
        "train_file": str(train_file),
        "val_file": str(val_file),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "subset_mode": args.subset_mode,
        "max_length": args.max_length,
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": _parse_target_modules(args.target_modules),
        },
        "training": {
            "device": device.type,
            "dtype": str(dtype).replace("torch.", ""),
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "learning_rate": args.learning_rate,
            "num_epochs": args.num_epochs,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "gradient_checkpointing": args.gradient_checkpointing,
        },
    }
    _save_json(output_dir / "run_config.json", config_record)

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(output_dir / "adapter"))
    tokenizer.save_pretrained(str(output_dir / "adapter"))
    _save_json(
        output_dir / "metrics.json",
        {
            "train": train_result.metrics,
            "eval": eval_metrics,
        },
    )
    print(f"saved adapter to {output_dir / 'adapter'}")
    print(f"eval metrics: {json.dumps(eval_metrics, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
