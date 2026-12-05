"""FrogNano configuration, rollout rewards and checkpoint state.

The FrogNano path uses one training trajectory per rollout. Group filtering
and reward shaping run before distributing the batch to training workers.
"""

from __future__ import annotations

import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

SCHEMA_VERSION = 3
REPEATED_THINK_CLOSE_DISCOUNT = 0.1
VALID_END_REASONS = frozenset(
    {
        "natural_finish",
        "protocol_failure",
        "budget_limit",
        "turn_limit",
        "turn_length_truncation",
        "generation_budget",
        "context_limit",
        "time_limit",
        "max_context_length",
        "max_time",
    }
)


def needs_behavior_logprobs(args: Any) -> bool:
    return (
        getattr(getattr(args, "actor", None), "loss_mode", "ppo") == "dppo"
        or args.algo.advantage.is_correction_level != "off"
    )


def frognano_enabled(args: Any) -> bool:
    return bool(getattr(getattr(getattr(args, "algo", None), "frognano", None), "enable", False))


@dataclass(frozen=True)
class LengthPenalty:
    enabled: bool = False
    alpha: float | None = None
    free_tokens: int | None = None
    zero_reward_on_truncation: bool = False

    def __post_init__(self) -> None:
        if self.enabled:
            if self.alpha is None or not math.isfinite(self.alpha) or self.alpha <= 0:
                raise ValueError("Enabled length penalty requires finite positive length_alpha")
            if type(self.free_tokens) is not int or self.free_tokens <= 0:
                raise ValueError("Enabled length penalty requires positive length_free_tokens")

    def rewards(self, success: int, truncated: bool, tokens: int) -> tuple[float, float]:
        if success not in (0, 1) or tokens < 0:
            raise ValueError("Task success must be binary and generated token count nonnegative")
        base = (0.0 if self.zero_reward_on_truncation else 0.5) if truncated else 1.0
        base = base if success else 0.0
        shaped = base
        if self.enabled and success and not truncated and tokens > self.free_tokens:
            shaped -= self.alpha * math.log(tokens / self.free_tokens)
        return base, shaped


def strict_think_format_reward(success: bool, truncated: bool, repeated_turns: int) -> float:
    """Score a patch using independent budget and repeated-close discounts."""
    if not success:
        return 0.0
    base = 0.5 if truncated else 1.0
    return base - REPEATED_THINK_CLOSE_DISCOUNT if repeated_turns > 0 else base


def stamp_rollout_metadata(trajectory: Any) -> None:
    """Record the terminal outcome and generated length."""
    logs = trajectory.extra_logs
    truncated = logs.get("rollout/budget_truncated", trajectory.truncated)
    trajectory.rollout_metadata = {
        "schema_version": SCHEMA_VERSION,
        "assistant_token_count": sum(end - start for start, end in trajectory.action_ranges),
        "task_success": logs.get("rollout/task_success", trajectory.scores),
        "budget_truncated": truncated,
        "end_reason": logs.get("rollout/end_reason", "budget_limit" if truncated else "natural_finish"),
    }
    if "swe/repeated_think_close_turns" in logs:
        trajectory.rollout_metadata["repeated_think_close_turns"] = logs["swe/repeated_think_close_turns"]


def prepare_frognano_batch(
    experiences: Sequence[Any],
    *,
    group_size: int,
    length_penalty: LengthPenalty,
    repeated_think_close_penalty: bool = False,
) -> tuple[list[Any], dict[str, float]]:
    """Validate complete groups, reject uniform groups, then shape rewards.

    Called once per consumed batch before padding or any model forward. Malformed
    metadata is an error; incomplete and uniform groups are counted and dropped.
    The caller owns optimizer/queue handling for an empty result.
    """
    groups: dict[str, list[Any]] = defaultdict(list)
    for experience in experiences:
        if len(experience.group_ids) != 1 or len(experience.rollout_ids) != 1:
            raise ValueError("FrogNano input must have one group/rollout ID per trajectory")
        groups[experience.group_ids[0]].append(experience)
    metrics = {
        f"frognano/{name}_groups": 0.0 for name in ("generated", "incomplete", "zero_variance", "retained")
    }
    metrics["frognano/generated_groups"] = float(len(groups))
    kept: list[Any] = []
    scores, bases, shaped_rewards, lengths = [], [], [], []
    for rollouts in groups.values():
        if len({row.rollout_ids[0] for row in rollouts}) != len(rollouts):
            raise ValueError("FrogNano requires one trajectory per rollout; duplicate rollout ID")
        if len(rollouts) != group_size:
            metrics["frognano/incomplete_groups"] += 1
            continue
        summaries = []
        for rollout in rollouts:
            if len(rollout.rollout_metadata) != 1:
                raise ValueError("Missing FrogNano rollout metadata (legacy dumps are incompatible)")
            meta = rollout.rollout_metadata[0]
            if meta.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("Unsupported FrogNano reward/metadata schema")
            if meta["task_success"] not in (0, 1) or type(meta["budget_truncated"]) is not bool:
                raise ValueError("Invalid binary task success or budget truncation flag")
            tokens = meta["assistant_token_count"]
            if type(tokens) is not int or tokens < 0:
                raise ValueError("Invalid rollout token count")
            if meta["end_reason"] not in VALID_END_REASONS:
                raise ValueError("Invalid rollout end reason")
            if int(rollout.action_mask.sum()) != tokens:
                raise ValueError("DPPO action token count changed: truncated or pre-masked")
            summaries.append((rollout, meta))
        scores.extend(meta["task_success"] for _, meta in summaries)
        successes = [meta["task_success"] for _, meta in summaries]
        if len(set(successes)) == 1:
            metrics["frognano/zero_variance_groups"] += 1
            continue
        metrics["frognano/retained_groups"] += 1
        for rollout, meta in summaries:
            if repeated_think_close_penalty:
                repeated_turns = meta.get("repeated_think_close_turns")
                if type(repeated_turns) is not int or repeated_turns < 0:
                    raise ValueError("Missing or invalid repeated </think> turn count for strict FrogNano reward")
                base = shaped = strict_think_format_reward(
                    meta["task_success"] == 1, meta["budget_truncated"], repeated_turns
                )
            else:
                base, shaped = length_penalty.rewards(
                    meta["task_success"], meta["budget_truncated"], meta["assistant_token_count"]
                )
            bases.append(base)
            shaped_rewards.append(shaped)
            lengths.append(meta["assistant_token_count"])
            rollout.rewards = torch.tensor([shaped], dtype=torch.float32)
            rollout.info["reward"] = rollout.rewards.clone()
            rollout.info["frognano/base_reward"] = torch.tensor([base])
            rollout.info["frognano/length_penalty"] = torch.tensor([base - shaped])
            kept.append(rollout)
    metrics.update(
        {
            "frognano/retained_rollouts": float(len(bases)),
            "frognano/raw_solve_rate": sum(scores) / len(scores) if scores else 0.0,
            "frognano/base_reward_mean": sum(bases) / len(bases) if bases else 0.0,
            "frognano/shaped_reward_mean": sum(shaped_rewards) / len(shaped_rewards) if shaped_rewards else 0.0,
            "frognano/assistant_tokens_mean": sum(lengths) / len(lengths) if lengths else 0.0,
        }
    )
    if lengths:
        quantiles = torch.tensor(lengths, dtype=torch.float64).quantile(
            torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64)
        )
        metrics.update(
            {
                f"frognano/assistant_tokens_p{percentile}": float(value)
                for percentile, value in zip((50, 90, 99), quantiles)
            }
        )
    metrics["frognano/length_penalty_mean"] = (
        sum(base - shaped for base, shaped in zip(bases, shaped_rewards)) / len(bases) if bases else 0.0
    )
    return kept, metrics


def validate_frognano_config(args: Any) -> None:
    profile = args.algo.frognano
    dppo = args.actor.loss_mode == "dppo"
    if getattr(profile, "repeated_think_close_penalty", False):
        if not profile.enable:
            raise ValueError("repeated_think_close_penalty requires algo.frognano.enable")
        if profile.length_penalty_enable:
            raise ValueError("repeated_think_close_penalty uses fixed discounts; disable length_penalty_enable")
        profile.zero_reward_on_truncation = False
    if getattr(profile, "zero_reward_on_truncation", False) and not profile.enable:
        raise ValueError("zero_reward_on_truncation requires algo.frognano.enable")
    if args.algo.advantage.grpo_epsilon is None:
        args.algo.advantage.grpo_epsilon = 1e-6 if profile.enable else 1e-9
    epsilon = args.algo.advantage.grpo_epsilon
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("grpo_epsilon must be finite and positive")
    LengthPenalty(profile.length_penalty_enable, profile.length_alpha, profile.length_free_tokens)
    if profile.enable and not dppo:
        raise ValueError("FrogNano profile requires actor.loss_mode=dppo")
    if getattr(args.ckpt, "load_weights_only", False) and (not dppo or not args.ckpt.load_enable):
        raise ValueError("load_weights_only requires the FrogNano DPPO profile and ckpt.load_enable")
    if not dppo:
        return
    if os.environ.get("LOAD_MODEL_ONLY") == "1":
        raise ValueError("Use ckpt.load_weights_only for a fresh FrogNano climb instead of LOAD_MODEL_ONLY")
    if args.algo.kl.init_coef is None:
        args.algo.kl.init_coef = 0.0
    if not math.isfinite(args.actor.dppo.delta) or not 0 <= args.actor.dppo.delta <= 1:
        raise ValueError("DPPO delta must be in [0,1]")
    if math.isnan(args.actor.dppo.clip_ratio_c) or args.actor.dppo.clip_ratio_c <= 0:
        raise ValueError("DPPO clip_ratio_c must be positive or inf")
    if args.actor.dual_clip is not None or args.actor.eps_clip_low_high is not None:
        raise ValueError("DPPO does not accept PPO dual_clip/eps_clip_low_high")
    if args.algo.advantage.is_correction_level != "off":
        raise ValueError("DPPO includes behavior importance weights; disable extra IS correction")
    if args.algo.advantage.estimator != "grpo":
        raise ValueError("This DPPO implementation requires GRPO advantages")
    if args.train.max_epochs != 1 or args.train.dynamic_batch_enable:
        raise ValueError("DPPO requires one epoch and static whole-batch accumulation")
    if args.rollout.temperature != 1.0 or args.rollout.top_p != 1.0:
        raise ValueError("FrogNano DPPO requires temperature=1 and top_p=1")
    if getattr(args.rollout, "presence_penalty", 0.0):
        fsdp = args.fsdp
        if fsdp.tp_size != 1 or fsdp.cp_size != 1 or fsdp.packing_samples:
            raise ValueError("DPPO presence penalty requires TP1/CP1 without sequence packing")
    if (
        args.algo.kl.init_coef
        or args.algo.kl.use_loss
        or args.algo.kl.target
        or args.actor.entropy_coef
        or args.actor.aux_loss_coef
    ):
        raise ValueError("DPPO recipe requires KL, entropy and auxiliary losses disabled")
    if args.algo.dynamic_filtering_enable or args.reward.clip_range:
        raise ValueError("FrogNano owns group filtering and reward shaping; disable generic filtering/clipping")
    advantage = args.algo.advantage
    if (
        advantage.opd_top_k
        or advantage.opd_repetition_coef
        or advantage.repetition_reward_coef
        or advantage.opd_topk_repetition_min_tokens
    ):
        raise ValueError("DPPO is incompatible with OPD/repetition corrections")
    if args.actor.freezing_steps:
        raise ValueError("DPPO does not support frozen-actor warmup")
    if getattr(args.ckpt, "warm_resume_rollouts", False):
        raise ValueError("DPPO rollout warm resume is not supported; disable warm_resume_rollouts")
    args.train.pad_partial_rollout_batch = True
    if not profile.enable:
        raise ValueError("DPPO currently requires algo.frognano.enable for complete rollout metadata")
    if not profile.smoke_test:
        if args.rollout.n_samples_per_prompt != 8 or args.rollout.batch_size != 32:
            raise ValueError("FrogNano requires 32x8; use explicit algo.frognano.smoke_test for small tests")
        if epsilon != 1e-6 or args.actor.dppo.delta != 0.2:
            raise ValueError("FrogNano requires GRPO epsilon=1e-6 and DPPO delta=0.2")


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu())


def recipe_state(args: Any) -> dict[str, Any]:
    """Choices that must remain identical within one climb."""
    profile = args.algo.frognano
    state = {
        "schema_version": 2,
        "delta": args.actor.dppo.delta,
        "clip_ratio_c": args.actor.dppo.clip_ratio_c,
        "grpo_epsilon": args.algo.advantage.grpo_epsilon,
        "length_penalty_enable": profile.length_penalty_enable,
        "length_alpha": profile.length_alpha,
        "length_free_tokens": profile.length_free_tokens,
        "group_size": args.rollout.n_samples_per_prompt,
        "raw_filter": "binary_task_success",
    }
    # Preserve compatibility with legacy checkpoints using the default policy.
    if getattr(profile, "zero_reward_on_truncation", False):
        state["zero_reward_on_truncation"] = True
    if getattr(profile, "repeated_think_close_penalty", False):
        state["repeated_think_close_penalty"] = True
        state["repeated_think_close_discount"] = REPEATED_THINK_CLOSE_DISCOUNT
    if getattr(args.train, "drop_last_rollout_batch", False):
        state["drop_last_rollout_batch"] = True
    if penalty := getattr(args.rollout, "presence_penalty", 0.0):
        state["presence_penalty"] = penalty
    return state
