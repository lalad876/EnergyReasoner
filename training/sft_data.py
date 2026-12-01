"""Tokenizer-aware SFT data for the Qwen chat format.

The chat JSONL produced by :mod:`training.format_sft` is tokenizer-agnostic.
This module applies the Qwen chat template and builds completion-only labels:
all system/user tokens are masked with ``-100``, and loss is computed only on
the assistant JSON and its terminating ``<|im_end|>`` token.

The 0.5B model is used here as a locally available smoke-test model.  The same
code works with a larger Qwen checkpoint by changing ``--model``.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from training.format_sft import validate_chat_record

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "dataset"
DEFAULT_MODEL = ROOT / "models" / "Qwen2.5-0.5B-Instruct"
DEFAULT_MAX_LENGTH = 1024
DEFAULT_TOKEN_STATS = ROOT / "results" / "training" / "qwen_token_stats.json"


def load_chat_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON on line {line_number} of {path}"
                ) from exc
            validate_chat_record(record)
            records.append(record)
    return records


def render_chat(
    tokenizer: PreTrainedTokenizerBase,
    record: dict[str, Any],
) -> tuple[str, str]:
    """Return ``(prompt_text, full_text)`` for one chat record."""
    messages = record["messages"]
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    # Qwen's template appends a newline after the assistant <|im_end|>.
    # Generation stops at <|im_end|>, so keep training identical and drop the
    # post-EOS newline rather than asking the model to predict it.
    if full_text.endswith("\n"):
        full_text = full_text[:-1]
    if not full_text.startswith(prompt_text):
        raise ValueError("rendered full chat does not start with the prompt")
    return prompt_text, full_text


@dataclass(frozen=True)
class TokenizedExample:
    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]
    prompt_length: int
    completion_length: int


def tokenize_chat_record(
    tokenizer: PreTrainedTokenizerBase,
    record: dict[str, Any],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> TokenizedExample:
    """Tokenize one chat record with completion-only labels.

    The function refuses to truncate.  Every current training example fits in
    1024 tokens; silently cutting an assistant completion would train the model
    to stop mid-JSON.
    """
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    prompt_text, full_text = render_chat(tokenizer, record)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("prompt token ids are not a prefix of the full chat")
    if len(full_ids) > max_length:
        raise ValueError(
            f"chat record {record.get('id')!r} has {len(full_ids)} tokens, "
            f"over max_length={max_length}; refusing to truncate a completion"
        )
    completion_length = len(full_ids) - len(prompt_ids)
    if completion_length <= 0:
        raise ValueError("chat record has an empty assistant completion")
    if tokenizer.eos_token_id is not None:
        if full_ids[-1] != tokenizer.eos_token_id:
            raise ValueError(
                "assistant completion does not end with the tokenizer EOS token"
            )
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return TokenizedExample(
        input_ids=full_ids,
        labels=labels,
        attention_mask=[1] * len(full_ids),
        prompt_length=len(prompt_ids),
        completion_length=completion_length,
    )


class QwenSFTDataset(Dataset):
    """A small in-memory dataset of tokenized chat examples."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        self.examples = [
            tokenize_chat_record(tokenizer, record, max_length=max_length)
            for record in records
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        example = self.examples[index]
        return {
            "input_ids": example.input_ids,
            "labels": example.labels,
            "attention_mask": example.attention_mask,
        }


class SFTDataCollator:
    """Pad input ids right and mask padding labels with -100."""

    def __init__(
        self,
        pad_token_id: int,
        *,
        label_pad_token_id: int = -100,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.label_pad_token_id = int(label_pad_token_id)

    def __call__(
        self,
        features: Sequence[dict[str, list[int]]],
    ) -> dict[str, torch.Tensor]:
        max_length = max(len(feature["input_ids"]) for feature in features)
        batch_size = len(features)
        input_ids = torch.full(
            (batch_size, max_length),
            self.pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros(
            (batch_size, max_length),
            dtype=torch.long,
        )
        labels = torch.full(
            (batch_size, max_length),
            self.label_pad_token_id,
            dtype=torch.long,
        )
        for row, feature in enumerate(features):
            length = len(feature["input_ids"])
            input_ids[row, :length] = torch.tensor(
                feature["input_ids"], dtype=torch.long
            )
            attention_mask[row, :length] = torch.tensor(
                feature["attention_mask"], dtype=torch.long
            )
            labels[row, :length] = torch.tensor(
                feature["labels"], dtype=torch.long
            )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def _percentiles(values: Sequence[int]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "min": float(ordered[0]),
        "p50": float(ordered[len(ordered) // 2]),
        "p95": float(ordered[int(len(ordered) * 0.95)]),
        "p99": float(ordered[int(len(ordered) * 0.99)]),
        "max": float(ordered[-1]),
        "mean": float(statistics.mean(ordered)),
    }


def token_stats(
    records: Sequence[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> dict[str, Any]:
    total: list[int] = []
    prompts: list[int] = []
    completions: list[int] = []
    ids: list[str] = []
    for record in records:
        example = tokenize_chat_record(
            tokenizer, record, max_length=max_length
        )
        total.append(len(example.input_ids))
        prompts.append(example.prompt_length)
        completions.append(example.completion_length)
        ids.append(str(record.get("id", "")))
    return {
        "records": len(records),
        "max_length": max_length,
        "truncated": 0,
        "input_tokens": _percentiles(total),
        "prompt_tokens": _percentiles(prompts),
        "completion_tokens": _percentiles(completions),
        "completion_label_tokens_total": sum(completions),
        "first_id": ids[0] if ids else None,
        "last_id": ids[-1] if ids else None,
    }


def build_token_stats(
    data_dir: Path,
    tokenizer: PreTrainedTokenizerBase,
    *,
    splits: Iterable[str] = ("train", "val", "test"),
    max_length: int = DEFAULT_MAX_LENGTH,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "tokenizer": getattr(tokenizer, "name_or_path", None),
        "vocab_size": int(tokenizer.vocab_size),
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "chat_template_present": bool(tokenizer.chat_template),
        "splits": {},
    }
    for split in splits:
        path = data_dir / f"qwen_{split}.jsonl"
        records = load_chat_records(path)
        result["splits"][split] = {
            "path": str(path),
            **token_stats(records, tokenizer, max_length=max_length),
        }
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate Qwen chat templates and completion-only labels."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="all",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_TOKEN_STATS),
        help="token statistics JSON output",
    )
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    stats = build_token_stats(
        Path(args.data_dir),
        tokenizer,
        splits=splits,
        max_length=args.max_length,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print("=" * 78)
    print(f"model: {args.model}")
    print(
        f"tokenizer: {stats['tokenizer']} | vocab {stats['vocab_size']} | "
        f"eos {stats['eos_token']!r} | pad {stats['pad_token']!r}"
    )
    for split, split_stats in stats["splits"].items():
        total = split_stats["input_tokens"]
        prompt = split_stats["prompt_tokens"]
        completion = split_stats["completion_tokens"]
        print(
            f"{split}: {split_stats['records']} records | "
            f"total tokens p50 {total['p50']:.0f}, max {total['max']:.0f} | "
            f"prompt p50 {prompt['p50']:.0f} | "
            f"completion p50 {completion['p50']:.0f}, "
            f"max {completion['max']:.0f} | truncated 0"
        )
    print(f"saved stats to {output}")
    print("=" * 78)
    return 0


__all__ = [
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_MODEL",
    "QwenSFTDataset",
    "SFTDataCollator",
    "TokenizedExample",
    "build_token_stats",
    "load_chat_records",
    "render_chat",
    "token_stats",
    "tokenize_chat_record",
]


if __name__ == "__main__":
    raise SystemExit(main())
