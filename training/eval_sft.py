"""Greedy format/action evaluation for a trained Qwen SFT adapter.

This checks the two things that must hold before any economic evaluation:

1. the model emits one valid JSON object with exactly six action-grid values;
2. the six values match the forecast-constrained DP labels on held-out data.

Run on the validation split::

    .venv/Scripts/python.exe -m training.eval_sft \
        --adapter results/sft/smoke/adapter \
        --split val --limit 16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import torch

from training.format_sft import parse_completion
from training.sft_data import DEFAULT_DATA_DIR, DEFAULT_MODEL, load_chat_records

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "sft" / "generation_eval.json"


def _extract_origin(user_content: str) -> str | None:
    marker = '{"task"'
    start = user_content.find(marker)
    if start < 0:
        return None
    try:
        payload = json.loads(user_content[start:])
    except json.JSONDecodeError:
        return None
    origin = payload.get("origin_utc")
    return None if origin is None else str(origin)


def evaluate_generation(
    *,
    model_path: str,
    adapter_path: str | None,
    data_path: Path,
    limit: int | None,
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.config.use_cache = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    records = load_chat_records(data_path)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        records = records[:limit]

    rows: list[dict[str, Any]] = []
    parse_ok = 0
    exact = 0
    position_correct = 0
    position_total = 0
    abs_error = 0.0
    value_count = 0
    with torch.inference_mode():
        for record in records:
            messages = record["messages"]
            prompt_text = tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                add_special_tokens=False,
            ).to(device)
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_ids = generated[0, inputs["input_ids"].shape[1] :]
            raw = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            gold = parse_completion(messages[-1]["content"])
            try:
                predicted = parse_completion(raw)
                error = None
            except ValueError as exc:
                predicted = None
                error = str(exc)
            row: dict[str, Any] = {
                "id": record.get("id"),
                "origin_utc": _extract_origin(messages[1]["content"]),
                "gold": gold,
                "predicted": predicted,
                "raw_completion": raw,
                "parse_error": error,
                "exact_match": predicted == gold,
            }
            if predicted is not None:
                parse_ok += 1
                exact += int(predicted == gold)
                for gold_value, predicted_value in zip(gold, predicted):
                    position_total += 1
                    position_correct += int(
                        abs(gold_value - predicted_value) < 1e-9
                    )
                    abs_error += abs(gold_value - predicted_value)
                    value_count += 1
            rows.append(row)

    metrics = {
        "records": len(rows),
        "parsed": parse_ok,
        "parse_rate": parse_ok / len(rows) if rows else None,
        "exact_match": exact,
        "exact_match_rate": exact / len(rows) if rows else None,
        "position_accuracy": (
            position_correct / position_total if position_total else None
        ),
        "action_mae": abs_error / value_count if value_count else None,
        "max_new_tokens": max_new_tokens,
    }
    return rows, metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Greedy-parse evaluation of a Qwen SFT adapter."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)

    data_path = Path(args.data_dir) / f"qwen_{args.split}.jsonl"
    rows, metrics = evaluate_generation(
        model_path=args.model,
        adapter_path=args.adapter,
        data_path=data_path,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model,
                "adapter": args.adapter,
                "split": args.split,
                "data": str(data_path),
                "metrics": metrics,
                "examples": rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")

    def fmt(value: float | None, digits: int = 3) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    print("=" * 78)
    print(
        f"{args.split}: {metrics['records']} records | "
        f"parse {fmt(metrics['parse_rate'])} | "
        f"exact {fmt(metrics['exact_match_rate'])} | "
        f"position {fmt(metrics['position_accuracy'])} | "
        f"MAE {fmt(metrics['action_mae'], 4)}"
    )
    for row in rows[:3]:
        print(
            f"  {row['id']}: gold={row['gold']} "
            f"pred={row['predicted']} raw={row['raw_completion'][:80]!r}"
        )
    print(f"saved to {output}")
    print("=" * 78)
    return 0


__all__ = ["evaluate_generation"]


if __name__ == "__main__":
    raise SystemExit(main())
