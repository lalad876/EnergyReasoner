"""Tokenizer and label-mask self-tests for Qwen SFT data.

Run from the project root (requires the local Qwen tokenizer)::

    .venv/Scripts/python.exe -m training.selftest_sft
"""

from __future__ import annotations

import json
from pathlib import Path

from training.sft_data import (
    DEFAULT_DATA_DIR,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL,
    SFTDataCollator,
    QwenSFTDataset,
    load_chat_records,
    render_chat,
    tokenize_chat_record,
)


def main() -> int:
    model_path = Path(DEFAULT_MODEL)
    if not model_path.exists():
        print(f"skip: tokenizer model not found at {model_path}")
        return 0

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_path = DEFAULT_DATA_DIR / "qwen_train.jsonl"
    records = load_chat_records(train_path)
    assert records, "no training chat records"
    sample = records[0]
    prompt_text, full_text = render_chat(tokenizer, sample)
    assert full_text.startswith(prompt_text)
    assert full_text.endswith("<|im_end|>")

    example = tokenize_chat_record(
        tokenizer,
        sample,
        max_length=DEFAULT_MAX_LENGTH,
    )
    assert len(example.input_ids) == len(example.labels)
    assert example.prompt_length + example.completion_length == len(
        example.input_ids
    )
    assert all(value == -100 for value in example.labels[: example.prompt_length])
    assert all(value != -100 for value in example.labels[example.prompt_length :])
    assert example.labels[-1] == tokenizer.eos_token_id
    assert example.input_ids[0] != tokenizer.eos_token_id
    assert 20 <= example.completion_length <= 64

    # The tokenizer must never silently truncate an assistant completion.
    try:
        tokenize_chat_record(tokenizer, sample, max_length=64)
    except ValueError:
        pass
    else:
        raise AssertionError("tokenizer accepted a truncating max_length")

    dataset = QwenSFTDataset(
        records[:2],
        tokenizer,
        max_length=DEFAULT_MAX_LENGTH,
    )
    collator = SFTDataCollator(tokenizer.pad_token_id)
    batch = collator([dataset[0], dataset[1]])
    assert batch["input_ids"].shape[0] == 2
    assert batch["input_ids"].shape == batch["labels"].shape
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert (batch["labels"] == -100).any()
    assert (batch["attention_mask"] == 0).any()

    # Realised-cost metadata stays out of the model-visible chat.
    for record in records[:8]:
        serialized = json.dumps(record).lower()
        assert "actual_block" not in serialized
        assert "actual_block_cost" not in serialized

    print(
        f"Qwen SFT tests passed: {len(records)} train records, "
        f"sample {len(example.input_ids)} tokens "
        f"({example.prompt_length} prompt + "
        f"{example.completion_length} completion)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
