"""Continuous-rolling GRPO for microgrid battery dispatch.

This is a custom, multi-block rollout trainer.  It is intentionally separate
from :mod:`training.grpo_train` because TRL's ``GRPOTrainer`` is single-turn.

The policy is reactive, not chat-history-dependent:

- every 6-hour block builds the same prompt used by SFT;
- the prompt contains only the current SOC, the current 24-hour forecast and
  the device/grid parameters;
- previous actions affect the next prompt only through the simulated SOC.

A group contains ``num_generations`` trajectories from the same episode start.
Each trajectory is scored over 48 hours:

    score = -(actual 48h cost + V_fixed(SOC48))

where ``V_fixed`` is the DP continuation cost at the end of the episode.  The
DP table is solved from the forecast available at the last block origin and is
anchored to a fixed reference SOC (0.5 by default), so all candidates in a
group share the same terminal-value table.

Invalid completions terminate that trajectory.  Failed trajectories are
assigned a score just below the worst complete trajectory in the same group,
so they cannot benefit from having paid for fewer blocks.

Smoke test on CPU with the local 0.5B adapter::

    .venv/Scripts/python.exe -m training.grpo_rollout_train \
        --smoke \
        --model models/Qwen2.5-0.5B-Instruct \
        --adapter results/sft/overfit_4/adapter \
        --limit-starts 1 \
        --dtype float32

Single-batch acceptance on the A800::

    python -m training.grpo_rollout_train \
        --model models/Qwen2.5-1.5B-Instruct \
        --adapter results/sft/qwen25_15b_lora_v1/adapter \
        --starts-per-step 4 \
        --num-generations 8 \
        --episode-blocks 8 \
        --max-steps 1 \
        --output-dir results/grpo/acceptance_batch
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from environment.config import ScenarioConfig
from environment.data import DEFAULT_TRAINING_CONFIG, load_scenario
from environment.dp import solve_dp
from environment.microgrid import MicrogridEnv, ScenarioArrays
from forecasting.forecast_v0 import ForecastV0
from forecasting.policy_interface import (
    DEFAULT_ACTION_LEVELS,
    SeasonalNaiveForecaster,
    build_policy_observation,
)
from training.dp_labels import SPLIT_RANGES, forecast_window_to_scenario
from training.format_sft import SYSTEM_PROMPT, compact_prompt, parse_completion

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER = ROOT / "results" / "sft" / "qwen25_15b_lora_v1" / "adapter"
DEFAULT_OUTPUT = ROOT / "results" / "grpo" / "qwen25_15b_continuous"
DEFAULT_HORIZON_HOURS = 24
DEFAULT_BLOCK_HOURS = 6


@dataclass
class BlockSample:
    prompt_ids: list[int]
    completion_ids: list[int]
    old_logprobs: torch.Tensor
    completion_text: str
    format_ok: bool
    failure_reason: str | None
    cost_eur: float
    clip_count: int


@dataclass
class Trajectory:
    gid: int
    tid: int
    blocks: list[BlockSample] = field(default_factory=list)
    complete: bool = True
    total_cost_eur: float = 0.0
    final_soc: float | None = None
    first_failure_block: int | None = None
    failure_reason: str | None = None
    score: float = 0.0
    advantage: float = 0.0
    token_count: int = 0


@dataclass
class GroupResult:
    gid: int
    start_idx: int
    trajectories: list[Trajectory]
    complete_count: int
    all_fail: bool
    reward_mean: float
    reward_std: float
    block_generated: int
    block_valid: int
    clip_steps: int
    executed_steps: int


def _timestamp_index(scenario: ScenarioArrays, value: str) -> int:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return int(
        np.searchsorted(
            scenario.timestamps,
            np.datetime64(timestamp.tz_localize(None).to_datetime64()),
            side="left",
        )
    )


def build_episode_starts(
    scenario: ScenarioArrays,
    split: str,
    *,
    episode_blocks: int,
    block_hours: int,
    forecast_hours: int,
    history_hours: int,
    start_hour: int,
) -> list[int]:
    """Return daily origins whose full rollout and last forecast are valid."""
    start, end = SPLIT_RANGES[split]
    start_idx = _timestamp_index(scenario, start)
    stop_idx = _timestamp_index(scenario, end)
    horizon = (
        episode_blocks * block_hours
        + forecast_hours
        - block_hours
    )
    timestamps = pd.to_datetime(scenario.timestamps)
    starts: list[int] = []
    for origin in range(start_idx, stop_idx):
        if origin + horizon > stop_idx:
            break
        if origin - history_hours < start_idx:
            continue
        stamp = timestamps[origin]
        if stamp.hour != start_hour or stamp.minute != 0:
            continue
        if not scenario.valid_mask[
            origin - history_hours : origin + horizon
        ].all():
            continue
        starts.append(origin)
    if not starts:
        raise ValueError("no valid episode starts")
    return starts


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


def load_policy_and_reference(
    model_path: str | Path,
    adapter_path: str | Path,
    dtype_name: str,
) -> tuple[Any, Any, Any, torch.device]:
    """Load a trainable policy and an independent frozen SFT reference."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = Path(model_path)
    adapter_path = Path(adapter_path)
    if not model_path.exists():
        raise FileNotFoundError(f"model path {str(model_path)!r} does not exist")
    if not adapter_path.exists():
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

    base = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=True,
    )
    policy = PeftModel.from_pretrained(
        base,
        str(adapter_path),
        is_trainable=True,
    )
    policy.eval()
    policy.to(device)

    ref_base = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=True,
    )
    reference = PeftModel.from_pretrained(
        ref_base,
        str(adapter_path),
        is_trainable=False,
    )
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad = False
    reference.to(device)

    return policy, reference, tokenizer, device


def _set_use_cache(model: Any, value: bool) -> None:
    model.config.use_cache = value


def _build_prompt_messages(observation: Any) -> list[dict[str, str]]:
    payload = compact_prompt(observation.to_prompt_dict())
    user_content = (
        "Decision task: dispatch the battery for the next six hours using only "
        "the forecast and state below. Return exactly one JSON object; no "
        "prose.\n\n"
        + json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _decode_completion(
    tokenizer: Any,
    completion_ids: Sequence[int],
) -> str:
    return tokenizer.decode(
        list(completion_ids),
        skip_special_tokens=True,
    ).strip()


def _completion_logprobs(
    model: Any,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    device: torch.device,
    *,
    require_grad: bool,
) -> torch.Tensor:
    """Per-token logprob of the completion under ``model``."""
    if not completion_ids:
        return torch.zeros(0, device=device)
    input_ids = torch.tensor(
        [list(prompt_ids) + list(completion_ids)],
        dtype=torch.long,
        device=device,
    )
    context = (
        torch.enable_grad() if require_grad else torch.no_grad()
    )
    with context:
        try:
            output = model(
                input_ids=input_ids,
                use_cache=False,
                logits_to_keep=len(completion_ids) + 1,
            )
            logits = output.logits[0, : len(completion_ids), :]
        except TypeError:
            output = model(input_ids=input_ids, use_cache=False)
            logits = output.logits[0, -(len(completion_ids) + 1) : -1, :]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        targets = torch.tensor(
            list(completion_ids),
            dtype=torch.long,
            device=device,
        )
        return log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)


def _generate_completions(
    policy: Any,
    tokenizer: Any,
    prompt_texts: Sequence[str],
    *,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[list[int]]:
    encoded = tokenizer(
        list(prompt_texts),
        return_tensors="pt",
        padding=True,
        padding_side="left",
        add_special_tokens=False,
    ).to(device)
    prompt_length = encoded["input_ids"].shape[1]
    _set_use_cache(policy, True)
    with torch.inference_mode():
        generated = policy.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    _set_use_cache(policy, False)
    completions: list[list[int]] = []
    for row in generated:
        ids = row[prompt_length:].tolist()
        if tokenizer.eos_token_id in ids:
            ids = ids[: ids.index(tokenizer.eos_token_id) + 1]
        while ids and ids[-1] == tokenizer.pad_token_id:
            ids.pop()
        completions.append(ids)
    return completions


def _continuation_table(
    provider: ForecastV0,
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    start_idx: int,
    *,
    episode_blocks: int,
    block_hours: int,
    forecast_hours: int,
    initial_soc: float,
    soc_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """DP cost-to-go at the end of the episode, anchored to ``initial_soc``."""
    last_origin = start_idx + (episode_blocks - 1) * block_hours
    forecast = provider.forecast(last_origin)
    observation = build_policy_observation(
        scenario,
        config,
        forecast,
        soc=initial_soc,
        block_hours=block_hours,
    )
    forecast_scenario = forecast_window_to_scenario(observation)
    solution = solve_dp(
        forecast_scenario,
        config,
        start_idx=0,
        length=forecast_hours,
        initial_soc=initial_soc,
        soc_bins=soc_bins,
        action_levels=DEFAULT_ACTION_LEVELS,
        terminal_price_eur_per_kwh=None,
    )
    soc_grid = np.linspace(
        config.battery.soc_min,
        config.battery.soc_max,
        soc_bins,
    )
    return soc_grid, solution.value_by_hour_eur[block_hours]


def _rollout_group(
    *,
    gid: int,
    start_idx: int,
    scenario: ScenarioArrays,
    config: ScenarioConfig,
    provider: ForecastV0,
    policy: Any,
    tokenizer: Any,
    device: torch.device,
    num_generations: int,
    episode_blocks: int,
    block_hours: int,
    initial_soc: float,
    max_prompt_length: int,
    max_completion_length: int,
    temperature: float,
    top_p: float,
) -> GroupResult:
    envs = [
        MicrogridEnv(
            scenario,
            config,
            start_idx=start_idx,
            initial_soc=initial_soc,
        )
        for _ in range(num_generations)
    ]
    trajectories = [
        Trajectory(gid=gid, tid=tid)
        for tid in range(num_generations)
    ]
    active = list(range(num_generations))
    block_generated = 0
    block_valid = 0
    clip_steps = 0
    executed_steps = 0

    for block_index in range(episode_blocks):
        if not active:
            break
        origins = {envs[tid].t for tid in active}
        if len(origins) != 1:
            raise RuntimeError(
                f"active trajectories have different origins: {origins}"
            )
        origin = origins.pop()
        forecast = provider.forecast(origin)

        messages: list[list[dict[str, str]]] = []
        prompt_texts: list[str] = []
        prompt_ids: list[list[int]] = []
        for tid in active:
            soc = envs[tid].state.soc
            observation = build_policy_observation(
                scenario,
                config,
                forecast,
                soc=soc,
                block_hours=block_hours,
            )
            chat = _build_prompt_messages(observation)
            text = tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tokenizer(
                text,
                add_special_tokens=False,
            )["input_ids"]
            if len(ids) > max_prompt_length:
                raise ValueError(
                    f"prompt length {len(ids)} exceeds "
                    f"--max-prompt-length {max_prompt_length}"
                )
            messages.append(chat)
            prompt_texts.append(text)
            prompt_ids.append(ids)

        completions = _generate_completions(
            policy,
            tokenizer,
            prompt_texts,
            device=device,
            max_new_tokens=max_completion_length,
            temperature=temperature,
            top_p=top_p,
        )

        next_active: list[int] = []
        for tid, pids, cids in zip(active, prompt_ids, completions):
            block_generated += 1
            raw = _decode_completion(tokenizer, cids)
            old_logprobs = _completion_logprobs(
                policy,
                pids,
                cids,
                device,
                require_grad=False,
            ).detach().cpu()
            try:
                actions = parse_completion(raw)
                parse_error = None
            except ValueError as exc:
                actions = None
                parse_error = str(exc)

            if actions is None:
                trajectories[tid].blocks.append(
                    BlockSample(
                        prompt_ids=list(pids),
                        completion_ids=list(cids),
                        old_logprobs=old_logprobs,
                        completion_text=raw,
                        format_ok=False,
                        failure_reason=parse_error,
                        cost_eur=0.0,
                        clip_count=0,
                    )
                )
                trajectories[tid].complete = False
                trajectories[tid].first_failure_block = block_index + 1
                trajectories[tid].failure_reason = parse_error
                continue

            block_valid += 1
            actions_kw = [
                value * config.battery.rated_power_kw
                for value in actions
            ]
            episode = envs[tid].run(actions_kw, reset=False)
            if len(episode.steps) != block_hours:
                raise RuntimeError(
                    f"block executed {len(episode.steps)} hours, "
                    f"expected {block_hours}"
                )
            block_clip = sum(
                1 for step in episode.steps if step.clip_reason != "none"
            )
            clip_steps += block_clip
            executed_steps += len(episode.steps)
            trajectories[tid].total_cost_eur += episode.total_cost_eur
            trajectories[tid].blocks.append(
                BlockSample(
                    prompt_ids=list(pids),
                    completion_ids=list(cids),
                    old_logprobs=old_logprobs,
                    completion_text=raw,
                    format_ok=True,
                    failure_reason=None,
                    cost_eur=float(episode.total_cost_eur),
                    clip_count=block_clip,
                )
            )
            next_active.append(tid)
        active = next_active

    complete_count = 0
    for tid, trajectory in enumerate(trajectories):
        trajectory.token_count = sum(
            len(block.completion_ids) for block in trajectory.blocks
        )
        if trajectory.complete:
            complete_count += 1
            trajectory.final_soc = envs[tid].state.soc

    return GroupResult(
        gid=gid,
        start_idx=start_idx,
        trajectories=trajectories,
        complete_count=complete_count,
        all_fail=complete_count == 0,
        reward_mean=0.0,
        reward_std=0.0,
        block_generated=block_generated,
        block_valid=block_valid,
        clip_steps=clip_steps,
        executed_steps=executed_steps,
    )


def _score_group(
    group: GroupResult,
    *,
    soc_grid: np.ndarray,
    value_at_end: np.ndarray,
    failure_margin: float,
    scale_rewards: bool,
    num_generations: int,
) -> None:
    if group.all_fail:
        return
    complete = [
        trajectory
        for trajectory in group.trajectories
        if trajectory.complete
    ]
    for trajectory in complete:
        assert trajectory.final_soc is not None
        continuation = float(
            np.interp(
                trajectory.final_soc,
                soc_grid,
                value_at_end,
            )
        )
        trajectory.score = -(
            trajectory.total_cost_eur + continuation
        )
    worst_complete = min(trajectory.score for trajectory in complete)
    failure_score = worst_complete - failure_margin
    for trajectory in group.trajectories:
        if not trajectory.complete:
            trajectory.score = failure_score
    scores = np.asarray(
        [trajectory.score for trajectory in group.trajectories],
        dtype=float,
    )
    if scores.size != num_generations:
        raise RuntimeError(
            f"expected {num_generations} scores, got {scores.size}"
        )
    mean = float(scores.mean())
    std = float(scores.std())
    group.reward_mean = mean
    group.reward_std = std
    for trajectory in group.trajectories:
        if scale_rewards and std > 1e-8:
            trajectory.advantage = (trajectory.score - mean) / std
        else:
            trajectory.advantage = trajectory.score - mean


def _weighted_loss_step(
    *,
    groups: list[GroupResult],
    policy: Any,
    reference: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    beta: float,
    epsilon: float,
    max_grad_norm: float,
    reference_tolerance: float,
    reference_mean_tolerance: float,
    step_number: int,
    check_reference: bool,
) -> dict[str, float]:
    valid_groups = [group for group in groups if not group.all_fail]
    if not valid_groups:
        return {
            "loss": 0.0,
            "grad_norm": 0.0,
            "kl_mean": 0.0,
            "valid_groups": 0.0,
            "reference_maxdiff": 0.0,
            "reference_mean_absdiff": 0.0,
            "old_current_maxdiff": 0.0,
        }

    num_groups = len(valid_groups)
    num_generations = len(valid_groups[0].trajectories)
    optimizer.zero_grad(set_to_none=True)
    policy.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_kl = 0.0
    total_tokens = 0
    reference_maxdiff = 0.0
    reference_mean_absdiff = 0.0
    old_current_maxdiff = 0.0
    first_check = True

    for group in valid_groups:
        for trajectory in group.trajectories:
            if trajectory.token_count <= 0:
                continue
            weight = (
                1.0
                / (
                    num_groups
                    * num_generations
                    * trajectory.token_count
                )
            )
            for block in trajectory.blocks:
                logp_cur = _completion_logprobs(
                    policy,
                    block.prompt_ids,
                    block.completion_ids,
                    device,
                    require_grad=True,
                )
                logp_old = block.old_logprobs.to(device)
                if logp_old.numel() == 0:
                    continue

                if beta > 0.0:
                    logp_ref = _completion_logprobs(
                        reference,
                        block.prompt_ids,
                        block.completion_ids,
                        device,
                        require_grad=False,
                    ).detach()
                else:
                    logp_ref = torch.zeros_like(logp_cur).detach()

                if first_check:
                    reference_diff = (
                        logp_cur.detach() - logp_ref
                    ).abs()
                    reference_maxdiff = float(reference_diff.max().item())
                    reference_mean_absdiff = float(
                        reference_diff.mean().item()
                    )
                    old_current_maxdiff = float(
                        (logp_cur.detach() - logp_old).abs().max().item()
                    )
                    first_check = False
                    # This check is only a step-0 reference sanity check.
                    # Later steps are allowed to diverge from the frozen SFT
                    # reference; that divergence is exactly the KL term.
                    if check_reference and step_number == 1 and (
                        reference_maxdiff > reference_tolerance
                        or reference_mean_absdiff
                        > reference_mean_tolerance
                    ):
                        raise RuntimeError(
                            "reference model logprob mismatch at step 0: "
                            f"max_abs_diff={reference_maxdiff:.6g} "
                            f"(max tol {reference_tolerance:.6g}), "
                            f"mean_abs_diff={reference_mean_absdiff:.6g} "
                            f"(mean tol {reference_mean_tolerance:.6g}); "
                            "check that the reference is the frozen SFT "
                            "adapter, not the base model"
                        )

                ratio = torch.exp(logp_cur - logp_old)
                advantage = trajectory.advantage
                surrogate = torch.minimum(
                    ratio * advantage,
                    torch.clamp(
                        ratio,
                        1.0 - epsilon,
                        1.0 + epsilon,
                    )
                    * advantage,
                )
                policy_loss = -surrogate
                if beta > 0.0:
                    delta = logp_ref - logp_cur
                    kl = torch.exp(delta) - delta - 1.0
                else:
                    kl = torch.zeros_like(policy_loss)
                token_loss = (policy_loss + beta * kl) * weight
                token_loss.sum().backward()
                total_loss += float(token_loss.sum().detach().item())
                total_kl += float(kl.sum().detach().item())
                total_tokens += int(kl.numel())

    grad_norm = torch.nn.utils.clip_grad_norm_(
        [
            parameter
            for parameter in policy.parameters()
            if parameter.requires_grad
        ],
        max_grad_norm,
    )
    grad_norm_value = float(grad_norm.detach().item())
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    policy.zero_grad(set_to_none=True)
    return {
        "loss": total_loss,
        "grad_norm": grad_norm_value,
        "kl_mean": total_kl / total_tokens if total_tokens else 0.0,
        "valid_groups": float(num_groups),
        "reference_maxdiff": reference_maxdiff,
        "reference_mean_absdiff": reference_mean_absdiff,
        "old_current_maxdiff": old_current_maxdiff,
    }


def _save_adapter(policy: Any, tokenizer: Any, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(path))
    tokenizer.save_pretrained(str(path))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _trainable_parameters(model: Any) -> int:
    return int(
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Continuous-rolling GRPO for microgrid battery dispatch."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--config", default=str(DEFAULT_TRAINING_CONFIG))
    parser.add_argument("--raw-path", default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--limit-starts", type=int, default=None)
    parser.add_argument("--episode-blocks", type=int, default=8)
    parser.add_argument("--starts-per-step", type=int, default=4)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--failure-margin", type=float, default=50.0)
    parser.add_argument("--max-prompt-length", type=int, default=1024)
    parser.add_argument("--max-completion-length", type=int, default=64)
    parser.add_argument("--initial-soc", type=float, default=0.5)
    parser.add_argument("--soc-bins", type=int, default=81)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--skip-reference-check",
        action="store_true",
        help="skip the step-0 reference sanity check (e.g. when resuming)",
    )
    parser.add_argument(
        "--reference-tolerance",
        type=float,
        default=None,
        help=(
            "max abs reference/policy logprob difference; defaults to "
            "1e-4 for float32 and 1e-1 for bf16/fp16"
        ),
    )
    parser.add_argument(
        "--reference-mean-tolerance",
        type=float,
        default=None,
        help=(
            "mean abs reference/policy logprob difference; defaults to "
            "1e-5 for float32 and 1e-2 for bf16/fp16"
        ),
    )
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one start, two generations, two blocks, one step",
    )
    args = parser.parse_args(argv)

    if args.smoke:
        args.limit_starts = 1
        args.episode_blocks = 2
        args.starts_per_step = 1
        args.num_generations = 2
        args.max_steps = 1
        args.max_completion_length = 32
        args.save_steps = 1
        args.logging_steps = 1
        args.output_dir = str(ROOT / "results" / "grpo" / "rollout_smoke")

    effective = args.starts_per_step * args.num_generations
    if effective <= 0:
        raise ValueError("starts-per-step and num-generations must be positive")
    if args.episode_blocks <= 0:
        raise ValueError("episode-blocks must be positive")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ScenarioConfig.from_json(Path(args.config))
    if args.raw_path is None:
        scenario = load_scenario(config=config)
    else:
        scenario = load_scenario(raw_path=args.raw_path, config=config)

    train_start, train_end = SPLIT_RANGES["train"]
    train_stop = _timestamp_index(scenario, train_end)
    run_scenario = scenario.slice(0, train_stop)
    provider = ForecastV0(
        base=SeasonalNaiveForecaster(
            run_scenario,
            horizon_hours=DEFAULT_HORIZON_HOURS,
            lag_hours=DEFAULT_HORIZON_HOURS,
        )
    )

    starts = build_episode_starts(
        scenario,
        "train",
        episode_blocks=args.episode_blocks,
        block_hours=DEFAULT_BLOCK_HOURS,
        forecast_hours=DEFAULT_HORIZON_HOURS,
        history_hours=DEFAULT_HORIZON_HOURS,
        start_hour=0,
    )
    if args.limit_starts is not None:
        starts = starts[: args.limit_starts]
    if not starts:
        raise ValueError("no training starts after --limit-starts")

    policy, reference, tokenizer, device = load_policy_and_reference(
        args.model,
        args.adapter,
        args.dtype,
    )
    if args.gradient_checkpointing:
        policy.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        policy.enable_input_require_grads()

    if args.reference_tolerance is None:
        args.reference_tolerance = (
            1e-4 if policy.dtype == torch.float32 else 1e-1
        )
    if args.reference_mean_tolerance is None:
        args.reference_mean_tolerance = (
            1e-5 if policy.dtype == torch.float32 else 1e-2
        )

    trainable = _trainable_parameters(policy)
    print(
        f"device: {device} | dtype: {policy.dtype} | "
        f"trainable params: {trainable:,} | starts: {len(starts)} | "
        f"reference max/mean tolerance: "
        f"{args.reference_tolerance:.2g}/"
        f"{args.reference_mean_tolerance:.2g}"
    )

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in policy.parameters()
            if parameter.requires_grad
        ],
        lr=args.learning_rate,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=max(args.max_steps, 1),
    )

    rng = random.Random(args.seed)
    rng.shuffle(starts)
    cursor = 0
    continuation_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    log_history: list[dict[str, Any]] = []

    run_config = {
        "model": str(args.model),
        "adapter": str(args.adapter),
        "config": str(args.config),
        "output_dir": str(output_dir),
        "episode_blocks": args.episode_blocks,
        "starts_per_step": args.starts_per_step,
        "num_generations": args.num_generations,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "beta": args.beta,
        "epsilon": args.epsilon,
        "failure_margin": args.failure_margin,
        "initial_soc": args.initial_soc,
        "soc_bins": args.soc_bins,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "reference_tolerance": args.reference_tolerance,
        "reference_mean_tolerance": args.reference_mean_tolerance,
        "skip_reference_check": args.skip_reference_check,
        "reference": "independent frozen base + SFT adapter",
        "terminal_value": (
            "DP V6 at last origin, fixed reference SOC="
            f"{args.initial_soc}"
        ),
        "starts": len(starts),
        "trainable_params": trainable,
        "device": str(device),
        "dtype": str(policy.dtype),
    }
    _save_json(output_dir / "run_config.json", run_config)

    for step in range(1, args.max_steps + 1):
        batch_starts: list[int] = []
        for _ in range(args.starts_per_step):
            if cursor >= len(starts):
                rng.shuffle(starts)
                cursor = 0
            batch_starts.append(starts[cursor])
            cursor += 1

        groups: list[GroupResult] = []
        for gid, start_idx in enumerate(batch_starts):
            group = _rollout_group(
                gid=gid,
                start_idx=start_idx,
                scenario=run_scenario,
                config=config,
                provider=provider,
                policy=policy,
                tokenizer=tokenizer,
                device=device,
                num_generations=args.num_generations,
                episode_blocks=args.episode_blocks,
                block_hours=DEFAULT_BLOCK_HOURS,
                initial_soc=args.initial_soc,
                max_prompt_length=args.max_prompt_length,
                max_completion_length=args.max_completion_length,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            if not group.all_fail:
                if start_idx not in continuation_cache:
                    continuation_cache[start_idx] = _continuation_table(
                        provider,
                        run_scenario,
                        config,
                        start_idx,
                        episode_blocks=args.episode_blocks,
                        block_hours=DEFAULT_BLOCK_HOURS,
                        forecast_hours=DEFAULT_HORIZON_HOURS,
                        initial_soc=args.initial_soc,
                        soc_bins=args.soc_bins,
                    )
                soc_grid, value_at_end = continuation_cache[start_idx]
                _score_group(
                    group,
                    soc_grid=soc_grid,
                    value_at_end=value_at_end,
                    failure_margin=args.failure_margin,
                    scale_rewards=True,
                    num_generations=args.num_generations,
                )
            groups.append(group)

        loss_stats = _weighted_loss_step(
            groups=groups,
            policy=policy,
            reference=reference,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            beta=args.beta,
            epsilon=args.epsilon,
            max_grad_norm=args.max_grad_norm,
            reference_tolerance=args.reference_tolerance,
            reference_mean_tolerance=args.reference_mean_tolerance,
            step_number=step,
            check_reference=not args.skip_reference_check,
        )

        trajectories = [
            trajectory
            for group in groups
            for trajectory in group.trajectories
        ]
        complete = [
            trajectory
            for trajectory in trajectories
            if trajectory.complete
        ]
        block_generated = sum(group.block_generated for group in groups)
        block_valid = sum(group.block_valid for group in groups)
        clip_steps = sum(group.clip_steps for group in groups)
        executed_steps = sum(group.executed_steps for group in groups)
        first_failures = [
            trajectory.first_failure_block
            for trajectory in trajectories
            if trajectory.first_failure_block is not None
        ]
        final_socs = [
            trajectory.final_soc
            for trajectory in complete
            if trajectory.final_soc is not None
        ]
        entry = {
            "step": step,
            "groups": len(groups),
            "trajectories": len(trajectories),
            "complete": len(complete),
            "failed": len(trajectories) - len(complete),
            "all_fail_groups": sum(
                1 for group in groups if group.all_fail
            ),
            "trajectory_success_rate": (
                len(complete) / len(trajectories)
                if trajectories
                else None
            ),
            "block_format_rate": (
                block_valid / block_generated
                if block_generated
                else None
            ),
            "first_failure_blocks": first_failures,
            "clip_rate": (
                clip_steps / executed_steps
                if executed_steps
                else 0.0
            ),
            "reward_mean": (
                float(np.mean([group.reward_mean for group in groups]))
                if groups
                else None
            ),
            "reward_std": (
                float(np.mean([group.reward_std for group in groups]))
                if groups
                else None
            ),
            "advantage_abs_mean": (
                float(
                    np.mean(
                        [
                            abs(trajectory.advantage)
                            for trajectory in trajectories
                        ]
                    )
                )
                if trajectories
                else None
            ),
            "final_soc_mean": (
                float(np.mean(final_socs)) if final_socs else None
            ),
            "lr": float(scheduler.get_last_lr()[0]),
            **loss_stats,
        }
        log_history.append(entry)
        print(json.dumps(entry, ensure_ascii=False))

        if step % args.save_steps == 0 or step == args.max_steps:
            _save_adapter(
                policy,
                tokenizer,
                output_dir / f"checkpoint-{step}" / "adapter",
            )

    _save_adapter(policy, tokenizer, output_dir / "adapter")
    _save_json(
        output_dir / "metrics.json",
        {"run_config": run_config, "log_history": log_history},
    )
    print(f"saved adapter to {output_dir / 'adapter'}")
    return 0


__all__ = [
    "build_episode_starts",
    "load_policy_and_reference",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
