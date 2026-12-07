# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import copy
from collections import defaultdict
from datetime import datetime, timezone
import grp
import math
import os
from pathlib import Path
import time
from typing import Dict, Tuple

import ray
import torch
from ray.util.queue import Queue
from tqdm import tqdm

from molt.trainer.algorithm.frognano import LengthPenalty, frognano_enabled, prepare_frognano_batch, recipe_state

from molt.agents.base import _first_scalar
from molt.datasets import PromptDataset
from molt.datasets.utils import blending_datasets
from molt.trainer.algorithm.experience import balance_experiences
from molt.trainer.algorithm.kl_controller import AdaptiveKLController, FixedKLController
from molt.trainer.fsdp import FsdpStrategy
from molt.trainer.rollout.experience_maker import RemoteExperienceMaker
from molt.trainer.rollout.samples_generator import SamplesGenerator, _sample_group_key
from molt.trainer.vllm.vllm_engine import batch_vllm_engine_call
from molt.trainer.workers.actor_group import RayActorGroup
from molt.utils.distributed_sampler import DistributedSampler
from molt.utils.logging_utils import TensorboardLogger, WandbLogger, init_logger
from molt.utils.utils import get_tokenizer
from molt.trainer.async_eval import enabled as async_eval_enabled

logger = init_logger(__name__)


def startup_initial_eval_eligible(args):
    """Only unchanged HF weights may be evaluated before the training side is ready.

    Match the ordinary generator's baseline cadence, including episode-only eval.
    Any checkpoint load is deliberately conservative: even a step-zero or model-only
    load can replace the HF weights and require an initial refit.
    """
    return bool(
        not async_eval_enabled(args)
        and
        getattr(args.eval, "eval_at_start", False)
        and getattr(args.eval, "dataset", None)
        and (getattr(args.eval, "steps", -1) not in (-1, float("inf"))
             or getattr(args.eval, "at_episode_end", False))
        and not getattr(args.ckpt, "load_enable", False)
        and not getattr(args.ckpt, "load_weights_only", False)
    )


def generator_actor_options(node_ip_env="MOLT_GENERATOR_NODE_IP"):
    """Keep node-local control dependencies on an explicitly selected live node."""
    target = os.environ.get(node_ip_env)
    if not target:
        return {}
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    nodes = [node for node in ray.nodes()
             if node.get("Alive") and node.get("NodeManagerAddress") == target]
    if len(nodes) != 1:
        raise RuntimeError(f"Generator node {target!r} must match exactly one live Ray node")
    return {"scheduling_strategy": NodeAffinitySchedulingStrategy(nodes[0]["NodeID"], soft=False)}


def prepare_datasets(strategy, tokenizer):
    args = strategy.args

    # BOTH runner types consume the SAME chat-format dataset (--data.apply_chat_template);
    # Runner.PRERENDER_PROMPT only decides WHERE the template is applied. The step runner needs the
    # dataset to pre-render; the chat runner hands the raw messages to the chat server, which renders
    # them exactly once with the model's own template (a dataset pre-render would double-template and
    # drop the image on structured-content VLMs) — so for chat agents the flag is required, never
    # applied dataset-side.
    from molt.agents.base import load_agent_runner

    prerender = True
    if getattr(args.train, "agent_path", None):
        prerender = getattr(load_agent_runner(args.train.agent_path), "PRERENDER_PROMPT", True)
    if not prerender and not args.data.apply_chat_template:
        raise ValueError(
            "Chat agents consume the same chat-format dataset as step agents: pass "
            "--data.apply_chat_template. The dataset hands the messages through raw; the chat "
            "server renders them once with the model's own template."
        )

    # prepare datasets
    train_data = blending_datasets(
        args.data.prompt_dataset,
        args.data.prompt_probs,
        strategy,
        args.train.seed,
        max_count=args.data.max_samples,
        dataset_split=args.data.prompt_split,
    )

    # Create train dataset
    train_data = train_data.select(range(min(args.data.max_samples, len(train_data))))
    prompts_dataset = PromptDataset(train_data, tokenizer, strategy, prerender=prerender)
    prompts_dataloader = strategy.setup_dataloader(
        prompts_dataset,
        batch_size=1,
        pin_memory=True,
        shuffle=True,
        collate_fn=prompts_dataset.collate_fn,
        num_workers=args.data.dataloader_num_workers,
        sampler=(DistributedSampler(prompts_dataset, num_replicas=1, rank=0, seed=args.train.seed)
                 if getattr(args.train, "continuous_prompt_stream", False) else None),
    )

    # Create eval dataset if eval data exists
    if getattr(args.eval, "dataset", None):
        eval_data = blending_datasets(
            args.eval.dataset,
            None,  # No probability sampling for eval datasets
            strategy,
            dataset_split=args.eval.split,
        )
        # --data.max_samples remains train-only; eval has its own deterministic cap.
        eval_max_samples = getattr(args.eval, "max_samples", None)
        if eval_max_samples is not None:
            if eval_max_samples <= 0 or len(eval_data) < eval_max_samples:
                raise ValueError(
                    f"--eval.max_samples must be positive and no larger than the eval dataset: "
                    f"requested {eval_max_samples}, available {len(eval_data)}"
                )
            eval_data = eval_data.select(range(eval_max_samples))
        eval_dataset = PromptDataset(eval_data, tokenizer, strategy, prerender=prerender)
        eval_dataloader = strategy.setup_dataloader(
            eval_dataset,
            batch_size=1,
            pin_memory=True,
            shuffle=False,
            collate_fn=eval_dataset.collate_fn,
            num_workers=args.data.dataloader_num_workers,
        )
    else:
        eval_dataloader = None

    if getattr(args.train, "max_steps", None) is not None:
        max_steps = getattr(args.train, "max_steps", None)
    elif args.train.force_on_policy:
        # On-policy: one optimizer step per rollout batch (per epoch), regardless
        # of how many samples multi-turn flatten produces. The generator consumes
        # rollout.batch_size prompt-groups per round, so the LR scheduler decays
        # over len(prompts) // rollout.batch_size, not samples // train.batch_size.
        max_steps = len(prompts_dataset) // args.rollout.batch_size * args.train.num_episodes * args.train.max_epochs
    else:
        max_steps = (
            len(prompts_dataset)
            * args.rollout.n_samples_per_prompt
            // args.train.batch_size
            * args.train.num_episodes
            * args.train.max_epochs
        )
    return prompts_dataloader, eval_dataloader, max_steps


def compute_eval_metrics(eval_dataloader, samples_list, n_samples_per_prompt, *, zero_scored_datasources=None):
    """Compute pass@k eval metrics from generated samples.

    Robust to dropped rollouts: samples are grouped by their rollout ``group_id``
    (falling back to the prompt string when group ids are absent) rather than a
    rigid ``reshape(-1, n_samples_per_prompt)``. A rollout dropped during
    generation (empty / zero-action / VLM-truncated — see
    ``SamplesGenerator._process_response_into_experience``) only shrinks that
    prompt's group instead of crashing the reshape or misaligning samples across
    prompt boundaries.
    """
    if not samples_list:
        return {}

    prompt_to_datasource = {}
    for datasources, prompts, _labels, _images, _tools in eval_dataloader:
        for prompt, datasource in zip(prompts, datasources):
            if isinstance(prompt, list):
                # Chat rows pass through as messages; key on the last user turn's text —
                # the same scalar ChatAgentRunner stores as Trajectory.prompt.
                texts = [
                    m.get("content") for m in prompt if m.get("role") == "user" and isinstance(m.get("content"), str)
                ]
                prompt = texts[-1] if texts else str(prompt)
            prompt_to_datasource[prompt] = datasource

    # Each Experience here is a single rollout sample (B=1). Group the per-sample
    # scalars by the rollout group_id (one uuid per prompt group, i.e.
    # per eval prompt instance), NOT by the prompt STRING: two distinct eval rows
    # that render to the same string (same question across blended eval sets, dup
    # rows, or short templated prompts) would otherwise merge into one pass@k
    # group and distort pass1/count/eval_num_samples. Fall back to the prompt
    # string only when group ids are absent. Datasource is still resolved via the
    # prompt string (a benign attribution choice for genuine duplicates).
    grouped: Dict[str, Dict[str, list]] = {}
    group_order = []
    group_prompt: Dict[str, str] = {}
    for s in samples_list:
        prompt = s.prompts[0]
        key = s.group_ids[0] if getattr(s, "group_ids", None) else prompt
        if key not in grouped:
            grouped[key] = {
                "rewards": [],
                "lengths": [],
                "truncated": [],
                "thinking_tokens": [],
                "think_close_found": [],
            }
            group_order.append(key)
            group_prompt[key] = prompt
        score = _first_scalar(getattr(s, 'scores', None))
        grouped[key]["rewards"].append(score if score is not None else _first_scalar(s.rewards))
        grouped[key]["lengths"].append(_first_scalar(s.response_length))
        grouped[key]["truncated"].append(_first_scalar(s.truncated))
        info = getattr(s, "info", {}) or {}
        grouped[key]["thinking_tokens"].append(_first_scalar(info.get("thinking_tokens")))
        grouped[key]["think_close_found"].append(_first_scalar(info.get("think_close_found")))

    metrics = {}
    for key in group_order:
        g = grouped[key]
        prompt = group_prompt[key]
        rewards = [r for r in g["rewards"] if r is not None]
        if not rewards:
            continue
        ds = prompt_to_datasource.get(prompt, "unknown")
        if ds not in metrics:
            metrics[ds] = {
                f"pass{n_samples_per_prompt}": 0.0,
                "pass1": 0.0,
                "count": 0,
                "lengths": [],
                "truncated": [],
                "thinking_tokens": [],
                "think_close_found": [],
            }
        if n_samples_per_prompt > 1:
            metrics[ds][f"pass{n_samples_per_prompt}"] += max(rewards)
        metrics[ds]["pass1"] += sum(rewards) / len(rewards)
        metrics[ds]["count"] += 1
        metrics[ds]["lengths"].extend(x for x in g["lengths"] if x is not None)
        metrics[ds]["truncated"].extend(t for t in g["truncated"] if t is not None)
        metrics[ds]["thinking_tokens"].extend(x for x in g["thinking_tokens"] if x is not None)
        metrics[ds]["think_close_found"].extend(x for x in g["think_close_found"] if x is not None)

    # Fast-eval tails add failures to the denominator, never invented trajectories,
    # lengths, truncation flags, or tokens. Finished infra drops remain excluded.
    zero_counts = {}
    for ds in zero_scored_datasources or ():
        zero_counts[ds] = zero_counts.get(ds, 0) + 1
        if ds not in metrics:
            metrics[ds] = {f'pass{n_samples_per_prompt}': 0.0, 'pass1': 0.0, 'count': 0,
                          'lengths': [], 'truncated': [], 'thinking_tokens': [], 'think_close_found': []}
        metrics[ds]['count'] += 1

    logs = {}
    total_lengths = []
    total_truncated = []
    total_thinking_tokens = []
    total_think_close_found = []
    for ds, m in metrics.items():
        logs[f"eval_{ds}_pass{n_samples_per_prompt}"] = m[f"pass{n_samples_per_prompt}"] / m["count"]
        logs[f"eval_{ds}_pass1"] = m["pass1"] / m["count"]
        if zero_scored_datasources is not None:
            logs[f'eval_{ds}_pass1_upper_bound'] = (m['pass1'] + zero_counts.get(ds, 0)) / m['count']
        if m["lengths"]:
            logs[f"eval_{ds}_response_length_mean"] = sum(m["lengths"]) / len(m["lengths"])
            total_lengths.extend(m["lengths"])
        if m["truncated"]:
            logs[f"eval_{ds}_truncated_rate"] = sum(m["truncated"]) / len(m["truncated"])
            total_truncated.extend(m["truncated"])
        if m["thinking_tokens"]:
            logs[f"eval_{ds}_thinking_tokens_mean"] = sum(m["thinking_tokens"]) / len(m["thinking_tokens"])
            total_thinking_tokens.extend(m["thinking_tokens"])
        if m["think_close_found"]:
            logs[f"eval_{ds}_think_close_found_rate"] = sum(m["think_close_found"]) / len(m["think_close_found"])
            total_think_close_found.extend(m["think_close_found"])

    if total_lengths:
        logs["eval_response_length_mean"] = sum(total_lengths) / len(total_lengths)
    if total_truncated:
        logs["eval_truncated_rate"] = sum(total_truncated) / len(total_truncated)
    if total_thinking_tokens:
        logs["eval_thinking_tokens_mean"] = sum(total_thinking_tokens) / len(total_thinking_tokens)
    if total_think_close_found:
        logs["eval_think_close_found_rate"] = sum(total_think_close_found) / len(total_think_close_found)
    logs["eval_num_samples"] = float(len(samples_list) + sum(zero_counts.values()))
    if zero_scored_datasources is not None:
        logs['eval_completed_num_samples'] = float(len(samples_list))
        logs['eval_unfinished_zero_scored'] = float(sum(zero_counts.values()))

    return logs


def compute_passk_metrics(eval_dataloader, samples, k, summary, *, pass_k=None, avg_k=None):
    """Empirical pass@k from exactly k attempts, with explicit fast-tail zeros.

    With avg_k enabled, avg@k is the first k attempt scores' mean and pass@k
    is their maximum. Completion order does not affect attempt selection.
    Without avg_k, retain the legacy pass@1 estimate (mean of all attempts).
    Infra-incomplete prompt/seed groups are excluded from all metrics together.
    All usable attempts (including excluded groups) remain in saved samples.
    """
    by_group = defaultdict(list)
    for sample in samples:
        by_group[sample.group_ids[0]].append(sample)
    included, totals = [], {}
    pending_count = 0
    for group in summary['groups']:
        if group['dropped'] or (group['pending_attempts'] and not summary['cutoff']):
            continue
        rows = by_group[group['group_id']]
        pending = len(group['pending_attempts'])
        if len(rows) + pending != k:
            raise RuntimeError('pass@k group does not contain exactly k accounted attempts')
        scores = []
        for row in rows:
            score = _first_scalar(getattr(row, 'scores', None))
            score = score if score is not None else _first_scalar(row.rewards)
            if score is None:
                raise RuntimeError('pass@k attempt has no score')
            scores.append(score)
        if avg_k is not None:
            attempts = group['completed_attempts']
            completed_ids = set(attempts)
            pending_ids = set(group['pending_attempts'])
            if (len(attempts) != len(scores) or len(completed_ids) != len(attempts)
                    or completed_ids & pending_ids or completed_ids | pending_ids != set(range(k))):
                raise RuntimeError('Invalid evaluation attempt identities')
            indexed = dict(zip(attempts, scores))
            total = totals.setdefault(group['datasource'], dict(count=0, values=defaultdict(float)))
            total['count'] += 1
            for kind, count in [('avg', avg_k), ('pass', pass_k)]:
                if count is None:
                    continue
                selected = [indexed.get(a, 0.) for a in range(count)]
                upper = [1. if a in pending_ids else indexed[a] for a in range(count)]
                reduce = (lambda values: sum(values) / count) if kind == 'avg' else max
                total['values'][f'{kind}{count}'] += reduce(selected)
                if summary['fast_eval']:
                    total['values'][f'{kind}{count}_upper_bound'] += reduce(upper)
            pending_count += pending
            included.extend(rows)
            continue
        best = max([*scores, 0.0])
        total = totals.setdefault(group['datasource'], dict(count=0, pass1=0., passk=0., upper1=0., upperk=0.))
        total['count'] += 1
        total['pass1'] += sum(scores) / k
        total['passk'] += best
        total['upper1'] += (sum(scores) + pending) / k
        total['upperk'] += 1.0 if pending else best
        pending_count += pending
        included.extend(rows)
    if not totals:
        return {}
    metrics = compute_eval_metrics(eval_dataloader, included, k)
    # Group datasource comes from the original loader row, not prompt text;
    # identical prompts in different datasets must remain separate groups.
    metrics = {key: value for key, value in metrics.items()
               if not key.endswith((f'_pass{k}', '_pass1'))}
    for source, total in totals.items():
        if avg_k is not None:
            for name, value in total['values'].items():
                metrics[f'eval_{source}_{name}'] = value / total['count']
            metrics[f'eval_{source}_num_prompts'] = float(total['count'])
            continue
        metrics[f'eval_{source}_pass1'] = total['pass1'] / total['count']
        metrics[f'eval_{source}_pass{k}'] = total['passk'] / total['count'] if k > 1 else total['pass1'] / total['count']
        metrics[f'eval_{source}_num_prompts'] = float(total['count'])
        if summary['fast_eval']:
            metrics[f'eval_{source}_pass1_upper_bound'] = total['upper1'] / total['count']
            metrics[f'eval_{source}_pass{k}_upper_bound'] = total['upperk'] / total['count']
    metrics.update(eval_pass_k=float(k), eval_num_samples=float(len(included) + pending_count),
        eval_num_prompts=float(sum(t['count'] for t in totals.values())),
        eval_excluded_prompts=float(summary['excluded_prompts']))
    if avg_k is not None:
        metrics.pop('eval_pass_k', None)
        metrics.update(eval_avg_k=float(avg_k), eval_attempts_per_prompt=float(k))
        if pass_k is not None:
            metrics['eval_pass_k'] = float(pass_k)
    if summary['fast_eval']:
        metrics.update(eval_completed_num_samples=float(len(included)),
                       eval_unfinished_zero_scored=float(pending_count))
    return metrics


class BaseRLTrainer:
    """Training-side base class for non-critic policy RL."""

    def __init__(
        self,
        strategy: FsdpStrategy,
        actor_model_group: RayActorGroup,
        reference_model_group: RayActorGroup,
        vllm_engines,
        tokenizer,
        critic_model_group: RayActorGroup = None,
    ) -> None:
        self.strategy = strategy
        self.args = strategy.args

        self.actor_model_group = actor_model_group
        self.reference_model_group = reference_model_group
        self.critic_model_group = critic_model_group
        self.vllm_engines = vllm_engines
        self.tokenizer = tokenizer

        # Critic warmup: freeze the actor's policy update for the first N optimizer
        # steps so the value model can fit the initial rollouts before its early,
        # high-variance advantages start moving the policy. The critic still trains
        # (and the actor buffer is still drained) while frozen. Only with a critic;
        # 0 disables.
        self.freezing_actor_steps = self.args.actor.freezing_steps if critic_model_group is not None else 0

        if self.args.algo.kl.target:
            self.kl_ctl = AdaptiveKLController(
                self.args.algo.kl.init_coef, self.args.algo.kl.target, self.args.algo.kl.horizon
            )
        else:
            self.kl_ctl = FixedKLController(self.args.algo.kl.init_coef)

        self.experience_maker = RemoteExperienceMaker(
            self.actor_model_group,
            self.reference_model_group,
            self.kl_ctl,
            self.strategy,
            tokenizer,
            critic_model_group=self.critic_model_group,
        )

        # Tracking backends
        self.wandb_logger = (
            WandbLogger(self.args)
            if getattr(self.args.logger.wandb, "enable", False) or self.args.logger.wandb.key
            else None
        )
        self.tensorboard_logger = TensorboardLogger(self.args) if self.args.logger.tensorboard_dir else None

        # Best eval metric tracking
        self.best_eval_metric_value = float("-inf")
        self.best_eval_metric_key = getattr(self.args.ckpt, "best_metric_key", "") or ""
        self._latest_eval_metric_value = None
        self.batches_consumed = 0

    def restore_frognano_state(self, checkpoint_states) -> None:
        if checkpoint_states.get("global_step", 0) > 0:
            if checkpoint_states.get("frognano_recipe") != recipe_state(self.args):
                raise ValueError("FrogNano checkpoint recipe differs or is missing; use weights-only for a new climb")
            if "batches_consumed" not in checkpoint_states:
                raise ValueError("FrogNano checkpoint is missing consumption counter")
        for field in ("global_step", "batches_consumed"):
            value = checkpoint_states.get(field, 0)
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid FrogNano checkpoint counter: {field}")
        self.batches_consumed = checkpoint_states.get("batches_consumed", 0)
        if self.batches_consumed < checkpoint_states.get("global_step", 0):
            raise ValueError("Inconsistent FrogNano checkpoint update/consumption counters")

    def restore_best_metric_tracker(self, checkpoint_states) -> None:
        if async_eval_enabled(self.args):
            self.best_eval_metric_key = 'none'
            self._latest_eval_metric_value = None
            return
        if not checkpoint_states:
            return

        checkpoint_metric_key = checkpoint_states.get("best_eval_metric_key")
        checkpoint_metric_value = checkpoint_states.get("best_eval_metric_value")

        if checkpoint_metric_key:
            self.best_eval_metric_key = checkpoint_metric_key
        if checkpoint_metric_value is not None:
            self.best_eval_metric_value = checkpoint_metric_value
            self._latest_eval_metric_value = checkpoint_metric_value

    def fit(self, global_step: int = 0) -> None:
        raise NotImplementedError("fit method is not implemented")

    def train_step(self, rollout_samples, global_step: int) -> Tuple[Dict, int]:
        frog_metrics = {}
        frog = frognano_enabled(self.args)
        if frog:
            self.batches_consumed += 1
            profile = self.args.algo.frognano
            rollout_samples, frog_metrics = prepare_frognano_batch(
                rollout_samples,
                group_size=self.args.rollout.n_samples_per_prompt,
                length_penalty=LengthPenalty(
                    profile.length_penalty_enable, profile.length_alpha, profile.length_free_tokens,
                    zero_reward_on_truncation=getattr(profile, "zero_reward_on_truncation", False),
                ),
                repeated_think_close_penalty=getattr(profile, "repeated_think_close_penalty", False),
            )
            if not rollout_samples:
                return {
                    **frog_metrics,
                    "frognano/empty_batch": 1.0,
                    "frognano/batches_consumed": self.batches_consumed,
                    "frognano/optimizer_updates": global_step,
                    "frognano/skipped_updates": 1.0,
                }, global_step

        # `rollout_samples` are lazy Experiences: each sample's heavy tensors (images / token ids /
        # rollout routing) sit in shared memory (the producing runner's object store) behind a handle.
        # The flow below is the ordinary single-controller RL step — balance, make experience, compute
        # advantages, push, optimize — and only the ranks that consume a sample fetch its heavy tensors
        # (Experience.reload()). So the controller works with light handles and a full image batch
        # never concentrates on one node; the transfer is transparent (Ray resolves each handle where
        # it is used).
        t0 = time.time()
        required_workers = self.actor_model_group.effective_num_actors
        if self.reference_model_group is not None:
            reference_workers = getattr(self.reference_model_group, "effective_num_actors", required_workers)
            required_workers = math.lcm(required_workers, reference_workers)
        experiences = balance_experiences(rollout_samples, self.args, effective_num=required_workers)
        padding_count = sum(
            int(exp.dp_padding.sum().item())
            for exp in experiences
            if exp.dp_padding is not None
        )

        # Decode a real sample before experience construction can replace the rollout's heavy object
        # with top-k candidate tensors. Padding may be first after length balancing.
        first = next(
            exp
            for exp in experiences
            if exp.dp_padding is None or not bool(exp.dp_padding.any().item())
        )
        first_seq = ray.get(first.heavy_ref)["sequences"] if first.heavy_ref is not None else first.sequences
        sample0 = [
            self.tokenizer.decode(first_seq[0], skip_special_tokens=True),
            first.info["reward"][0].item(),
        ]
        logger.info(f"Sample: {sample0}")

        experiences = self.experience_maker.build_experiences(experiences)
        real_experiences = [
            exp
            for exp in experiences
            if exp.dp_padding is None or not bool(exp.dp_padding.any().item())
        ]
        make_experience_time = time.time() - t0

        actor_frozen = global_step < self.freezing_actor_steps
        strict_zero_signal_grpo = (
            self.args.train.force_on_policy
            and getattr(self.args.train, "force_sync_mode", False)
            and getattr(self.args.train, "async_queue_size", 1) == 1
            and not getattr(self.args.train, "partial_rollout_enable", False)
            and self.args.algo.advantage.estimator == "grpo"
            and self.critic_model_group is None
            and self.reference_model_group is None
            and self.args.algo.kl.init_coef == 0
            and not self.args.algo.kl.use_loss
            and not self.args.algo.kl.target
            and not self.args.actor.entropy_coef
            and float(self.args.actor.aux_loss_coef or 0.0) == 0.0
        )
        action_tokens = sum(
            int(exp.action_mask.sum().item())
            for exp in real_experiences
            if exp.action_mask is not None
        )
        skip_zero_advantage_update = (
            strict_zero_signal_grpo
            and not actor_frozen
            and action_tokens > 0
            and all(
                exp.advantages is not None
                and exp.action_mask is not None
                and torch.all(exp.advantages[exp.action_mask.bool()] == 0).item()
                for exp in real_experiences
            )
        )

        if os.environ.get("MOLT_DEBUG_ROLLOUT") == "1":
            debug_rows = []
            for exp in real_experiences:
                info = exp.info
                debug_rows.append(
                    {
                        "index": int(exp.index[0]) if exp.index else None,
                        "reward": info["reward"][0].item() if "reward" in info else None,
                        "return": info["return"][0].item() if "return" in info else None,
                        "group_reward_std": info["group_reward_std"][0].item() if "group_reward_std" in info else None,
                        "text": self.tokenizer.decode(exp.reload().sequences[0], skip_special_tokens=True),
                    }
                )
            logger.info(f"RolloutDebug: {debug_rows}")

        # Ground-truth rollout stats over the FULL generated set — from the lightweight fields present
        # on every rollout sample, and computed on `rollout_samples` (before balance_experiences drops
        # the trailing remainder), so num_samples and the means reflect everything we generated.
        all_rewards = torch.cat([s.info["reward"] for s in rollout_samples if "reward" in s.info])
        all_response_lengths = torch.cat([s.response_length for s in rollout_samples if s.response_length is not None])
        all_truncated = torch.cat([s.truncated for s in rollout_samples if s.truncated is not None])
        rollout_stats = {
            "rollout/reward_mean": all_rewards.float().mean().item(),
            "rollout/reward_std": all_rewards.float().std().item() if len(all_rewards) > 1 else 0.0,
            "rollout/response_length_mean": all_response_lengths.float().mean().item(),
            "rollout/truncated_rate": all_truncated.float().mean().item(),
            "rollout/num_samples": float(len(all_rewards)),
            "train/dp_padding_samples": float(padding_count),
        }

        if skip_zero_advantage_update:
            # Equal-reward GRPO groups have no policy-gradient signal. Leave the
            # actor, optimizer, scheduler, and live vLLM policy unchanged.
            status = {}
            for key in set().union(*(exp.info for exp in real_experiences)):
                values = [exp.info[key] for exp in real_experiences if isinstance(exp.info.get(key), torch.Tensor)]
                if values:
                    status[key] = torch.cat([value.float().reshape(-1) for value in values]).mean().item()
            for key in ("response_length", "total_length", "truncated"):
                values = [getattr(exp, key) for exp in real_experiences if isinstance(getattr(exp, key), torch.Tensor)]
                if values:
                    status[key] = torch.cat([value.float().reshape(-1) for value in values]).mean().item()
            policy_train_time = 0.0
        else:
            # Push experiences before optimization. Each rank fetches its heavy
            # tensors directly from the producing runner via Experience.reload().
            refs = self.actor_model_group.async_run_method_batch(method_name="append", experience=experiences)
            if self.critic_model_group is not None:
                refs += self.critic_model_group.async_run_method_batch(method_name="append", experience=experiences)
            ray.get(refs)

            t0 = time.time()
            entropy_kwargs = {"global_step": global_step} if getattr(self.args.actor, "log_entropy", False) else {}
            status = self.policy_train(train_actor=not actor_frozen, **entropy_kwargs)
            policy_train_time = time.time() - t0

        status["actor_frozen"] = float(actor_frozen)
        status["actor_update_skipped_zero_advantages"] = float(skip_zero_advantage_update)
        skip_is_filter_update = bool(status.get("actor_update_skipped_is_filter", 0.0))
        if actor_frozen or skip_zero_advantage_update or skip_is_filter_update:
            for key in ("generation_entropy", "generation_entropy_tokens", "generation_entropy_temperature"):
                status.pop(key, None)

        # Reset per-step so a frozen/skipped broadcast reports 0 instead of a
        # stale value from the previous update.
        self._broadcast_lock_wait_s = 0.0
        self._broadcast_transfer_s = 0.0
        if (
            self.vllm_engines is not None
            and not actor_frozen
            and not skip_zero_advantage_update
            and not skip_is_filter_update
        ):
            t0 = time.time()
            self.broadcast_to_vllm()
            broadcast_time = time.time() - t0
        else:
            broadcast_time = 0.0

        # Log the KL coefficient applied to this step's loss (the value passed into
        # `fit`), captured before the update below mutates it. Without this, adaptive-KL
        # runs (--algo.kl.target set) surface the measured `kl` but not the coefficient
        # the AdaptiveKLController is driving in response — the feedback loop is invisible.
        status["kl_coef"] = self.kl_ctl.value

        # Refresh KL controller with the latest measurement (no-op for FixedKLController).
        if "kl" in status:
            self.kl_ctl.update(status["kl"], self.args.rollout.batch_size * self.args.rollout.n_samples_per_prompt)

        # Per-phase timing breakdown. timing/broadcast is the TOTAL; it splits into
        # broadcast_lock_wait (trainer blocked on the vllm_lock held by the overlapping
        # rollout generation — overlaps wall-clock, NOT a transfer cost) and
        # broadcast_transfer (the actual NCCL weight sync). Keep all three so the
        # total stays comparable while the lock-wait is no longer mistaken for transfer.
        status["timing/make_experience"] = make_experience_time
        status["timing/policy_train"] = policy_train_time
        status["timing/broadcast"] = broadcast_time
        status["timing/broadcast_lock_wait"] = self._broadcast_lock_wait_s
        status["timing/broadcast_transfer"] = self._broadcast_transfer_s

        # Merge rollout stats (ground-truth, pre-dynamic-batch)
        status.update(rollout_stats)

        status["generated_samples"] = sample0
        if frog:
            updated = not (actor_frozen or skip_zero_advantage_update or skip_is_filter_update)
            status.update(frog_metrics)
            status["frognano/batches_consumed"] = self.batches_consumed
            status["frognano/optimizer_updates"] = global_step + int(updated)
            status["frognano/skipped_updates"] = float(not updated)
            return status, global_step + int(updated)
        return status, global_step + 1

    def policy_train(self, train_actor: bool = True, global_step: int | None = None) -> Dict:
        """Run one actor optimization step (then the critic) and return merged status.

        Sequential, not concurrent: colocated actor and critic share GPUs, so running
        both trainings at once would double resident memory. Disaggregated setups pay
        a small no-overlap cost here. ``train_actor=False`` (critic warmup) skips the
        policy update but still drains the actor replay buffer.
        """
        entropy_kwargs = {"global_step": global_step} if getattr(self.args.actor, "log_entropy", False) else {}
        refs = self.actor_model_group.async_run_method(method_name="fit", kl_ctl=self.kl_ctl.value, train=train_actor, **entropy_kwargs)
        status: dict = {}
        for result in ray.get(refs):
            status.update(result)
        # Fail loudly when the vLLM-IS filter dropped every sequence: the policy
        # gradient is exactly zero and the run silently optimizes nothing. The
        # usual cause is rollout-vs-train forward mismatch, for MoE models most
        # often unreplayed expert routing — enable --train.routing_replay.
        if status.get("is_filter_ratio", 0.0) >= 0.999:
            logger.warning(
                f"is_filter_ratio={status['is_filter_ratio']:.3f}: the vLLM importance-sampling filter dropped "
                f"(nearly) every sequence — zero policy gradient this step (vllm_kl={status.get('vllm_kl')}). "
                "Rollout and training forwards disagree; for MoE models enable --train.routing_replay."
            )
        if self.critic_model_group is not None:
            # Colocated actor and critic are separate processes sharing the same GPUs.
            # Release the actor's cached GPU blocks back to the driver before the critic
            # trains so the critic's activation / cuDNN-attn-workspace allocations have
            # headroom (the per-fit empty_cache does this too; this makes the release
            # deterministic at the actor->critic boundary).
            ray.get(self.actor_model_group.async_run_method(method_name="empty_cache"))
            critic_refs = self.critic_model_group.async_run_method(method_name="fit")
            for result in ray.get(critic_refs):
                status.update(result)
            ray.get(self.critic_model_group.async_run_method(method_name="empty_cache"))
        return status

    def broadcast_to_vllm(self) -> None:
        """Broadcast actor weights to vLLM engines."""
        ray.get(self.actor_model_group.async_run_method(method_name="broadcast_to_vllm"))

        # NOTE: We keep vLLM in weights-only state after weight sync.
        # KV cache will be woken up before generation in SamplesGenerator.

    def save_best_checkpoint(self, eval_metrics, global_step, client_states=None):
        """Save checkpoint if eval metric is the best so far.

        When best_metric_key is 'none' or no eval_*_pass1 metric is present,
        this is a no-op — regular save_steps checkpoints still save the most recent.
        """
        if async_eval_enabled(self.args) or not eval_metrics or self.best_eval_metric_key == "none":
            return

        if self.best_eval_metric_key:
            metric_key = self.best_eval_metric_key if self.best_eval_metric_key in eval_metrics else None
        else:
            # Auto-detect: prefer eval_*_pass1 metric.
            metric_key = next((k for k in sorted(eval_metrics)
                               if k.endswith('_pass1') and not k.startswith('eval_seed_')), None)
            if metric_key is not None:
                self.best_eval_metric_key = metric_key
        if metric_key is None:
            return

        current_value = eval_metrics[metric_key]
        self._latest_eval_metric_value = current_value
        prev_best = self.best_eval_metric_value

        if current_value > self.best_eval_metric_value:
            self.best_eval_metric_value = current_value
            logger.info(
                f"New best eval metric: {metric_key}={current_value:.4f} at step {global_step} "
                f"(previous best: {prev_best if prev_best > float('-inf') else 'N/A'})"
            )

            client_states = client_states or {}
            client_states["best_eval_metric_key"] = metric_key
            client_states["best_eval_metric_value"] = current_value
            client_states["checkpoint_metric_key"] = metric_key

            tag = f"best_global_step{global_step}"
            refs = self.actor_model_group.async_run_method(
                method_name="save_checkpoint",
                tag=tag,
                client_states=client_states,
                metric_value=current_value,
                metric_key=metric_key,
            )
            if self.critic_model_group is not None:
                refs += self.critic_model_group.async_run_method(
                    method_name="save_checkpoint", tag=tag, metric_value=current_value, metric_key=metric_key
                )
            ray.get(refs)
            logger.info(f"Saved best checkpoint: {tag} ({metric_key}={current_value:.4f})")

    def save_logs_and_checkpoints(self, global_step: int, logs_dict=None, client_states=None) -> None:
        logs_dict = logs_dict or {}
        if global_step % self.args.logger.logging_steps == 0:
            if self.wandb_logger:
                self.wandb_logger.log_train(global_step, logs_dict)
            if self.tensorboard_logger:
                self.tensorboard_logger.log_train(global_step, logs_dict)

        # save ckpt
        client_states = client_states or {}
        if global_step % self.args.ckpt.save_steps == 0:
            tag = f"global_step{global_step}"
            # Persist best-metric tracker on every rolling save so chain
            # successors can `restore_best_metric_tracker` from the latest
            # rolling DCP — not just from the `best_*` ckpt (which gets
            # rotated out by max_num cleanup).
            client_states["best_eval_metric_key"] = self.best_eval_metric_key
            client_states["best_eval_metric_value"] = self.best_eval_metric_value
            metric_value = None if async_eval_enabled(self.args) else self._latest_eval_metric_value
            metric_key = client_states.get("checkpoint_metric_key") or self.best_eval_metric_key or None
            refs = self.actor_model_group.async_run_method(
                method_name="save_checkpoint",
                tag=tag,
                client_states=client_states,
                metric_value=metric_value,
                metric_key=metric_key,
            )
            if self.critic_model_group is not None:
                refs += self.critic_model_group.async_run_method(
                    method_name="save_checkpoint", tag=tag, metric_value=metric_value, metric_key=metric_key
                )
            ray.get(refs)

        hf_steps = getattr(self.args.ckpt, "hf_save_steps", -1)
        async_due = (async_eval_enabled(self.args) and global_step > 0
                     and global_step % self.args.eval.steps == 0)
        if async_due or (hf_steps > 0 and global_step > 0 and global_step % hf_steps == 0):
            extra = {'eval_pin': True} if async_due else {}
            ray.get(self.actor_model_group.async_run_method(
                method_name="export_hf_model", checkpoint_tag=f"global_step{global_step}", **extra))
            if async_due:
                self.submit_async_evaluation(global_step)

    def submit_async_evaluation(self, global_step, *, stage='periodic'):
        from molt.trainer.async_eval import EvalQueue, eval_recipe
        path = Path(self.args.ckpt.path) / '_hf' / f'global_step{global_step}'
        job = EvalQueue(self.args.eval.async_dir).submit(
            path, global_step, eval_recipe(self.args), stage=stage,
            max_pending=self.args.eval.async_max_pending, poll_seconds=self.args.eval.async_poll_seconds)
        logger.info('Async eval queued: %s -> %s', job['job_id'], path)
        return job

    def load_checkpoint_states_or_default(self) -> Dict:
        load_root = getattr(self.args.ckpt, "load_path", None) or self.args.ckpt.path
        ckpt_path = os.path.join(load_root, "_actor")
        if self.args.ckpt.load_enable and os.path.exists(ckpt_path):
            checkpoint_states = ray.get(self.actor_model_group.async_run_method(method_name="get_checkpoint_states"))[
                0
            ]
            # Log scalars only; never f-string the whole dict (a legacy checkpoint
            # can carry a multi-MB sub-dict that would OOM the driver on resume).
            logger.info(
                "checkpoint_states: %s",
                {k: v for k, v in checkpoint_states.items() if not isinstance(v, (dict, list))},
            )
            return checkpoint_states
        return {
            "episode": 0,
            "global_step": 0,
            "total_consumed_prompts": 0,
            "data_loader_state_dict": {},
        }


@ray.remote(num_cpus=0)
class VLLMLock:
    """Cross-actor mutex for vLLM critical sections."""

    def __init__(self):
        self._lock = asyncio.Lock()

    async def acquire(self):
        await self._lock.acquire()

    async def release(self):
        self._lock.release()


@ray.remote
class GenerateSamplesActor:
    def __init__(
        self,
        pretrain,
        strategy,
        *,
        vllm_lock,
        rollout_queue,
        rollout_slots,
        router_url=None,
        **generate_kwargs,
    ):
        # No vllm_engines here: generation runs through the vllm-router via the runner
        # actors below; only the TrainingActor touches the engines (pause/refit/resume).
        self.args = strategy.args

        tokenizer_path = getattr(strategy.args.data, "tokenizer_name_or_path", None) or pretrain
        tokenizer = get_tokenizer(
            tokenizer_path,
            None,
            "left",
            use_fast=not strategy.args.data.disable_fast_tokenizer,
        )
        self.prompts_dataloader, self.eval_dataloader, self.max_steps = prepare_datasets(strategy, tokenizer)
        self.generate_kwargs = generate_kwargs

        # Rollout runs on a list of runner actors -> the shared vllm-router (generation),
        # grading in-process. Weight sync goes straight to the engines (bypasses the router).
        from molt.trainer.rollout.router import AgentRunnerActor

        num_runners = max(1, getattr(strategy.args.rollout, "num_runners", 2))
        advantage_args = strategy.args.algo.advantage
        topk_repetition_min_tokens = getattr(advantage_args, "opd_topk_repetition_min_tokens", 0)
        exact_opd_mode = getattr(advantage_args, "opd_mode", "sampled") in (
            "topk",
            "full_vocab_reverse_kl",
        )
        repetition_ngram_size = (
            advantage_args.opd_repetition_ngram_size
            if (
                advantage_args.opd_repetition_coef > 0
                or getattr(advantage_args, "repetition_reward_coef", 0) > 0
                or topk_repetition_min_tokens > 0
                or advantage_args.opd_top_k > 0
                or getattr(advantage_args, "opd_mode", "sampled") == "full_vocab_reverse_kl"
            )
            else None
        )
        # Some deployments keep Docker on the runner host and resolve prepared images locally.
        runner = AgentRunnerActor.options(**generator_actor_options("MOLT_RUNNER_NODE_IP"))
        agent_runners = [
            runner.remote(
                strategy.args.train.agent_path,
                router_url,
                model_path=tokenizer_path,
                reasoning_effort=getattr(strategy.args.data, "reasoning_effort", None),
                opd_repetition_ngram_size=repetition_ngram_size,
                opd_topk_repetition_min_tokens=topk_repetition_min_tokens,
                enable_repetition_loss_mask=exact_opd_mode,
                dppo_enabled=getattr(getattr(strategy.args, "actor", None), "loss_mode", "ppo") == "dppo",
            )
            for _ in range(num_runners)
        ]
        ray.get([r.ready.remote() for r in agent_runners])
        self.samples_generator = SamplesGenerator(
            strategy=strategy,
            prompts_dataloader=self.prompts_dataloader,
            eval_dataloader=self.eval_dataloader,
            tokenizer=tokenizer,
            agent_runners=agent_runners,
        )

        self.vllm_lock = vllm_lock
        self._partial_rollout = getattr(strategy.args.train, "partial_rollout_enable", False)
        self.rollout_queue = rollout_queue
        self.rollout_slots = rollout_slots
        self._eval_barrier = (Queue(maxsize=1) if rollout_queue is not None
                              and (getattr(self.args.eval, 'seeds', None)
                                   or getattr(self.args.eval, 'at_episode_end', False)
                                   or getattr(self.args.ckpt, 'save_hf_at_episode_end', False)) else None)
        self._rollout_batch_index = 0
        self._completed_episodes = 0
        self._last_eval_step = -1
        # Eval fires once global_step crosses this threshold, then it advances by
        # eval_steps. Using `>=` (catch-up) instead of `% eval_steps == 0` is
        # robust to the async slot's global_step jumping past an exact multiple,
        # which silently skipped whole eval points (e.g. eval@20 never ran).
        self._next_eval_step = strategy.args.eval.steps
        # Optional baseline eval at global_step 0 (pre-RL model). Fresh runs only:
        # resume starts at a saved global_step > 0, so this never adds a redundant
        # eval on resume.
        self._eval_at_start = getattr(strategy.args.eval, "eval_at_start", False)

    def get_max_steps(self):
        return self.max_steps

    def bind_router_url(self, router_url):
        return ray.get([runner.bind_router_url.remote(router_url)
                        for runner in self.samples_generator.agent_runners])

    def get_startup_state(self):
        resources = [("actor", runner) for runner in self.samples_generator.agent_runners]
        if self._eval_barrier is not None:
            resources.append(("queue", self._eval_barrier))
        return {"max_steps": self.max_steps, "resources": resources}

    def run_initial_evaluation(self):
        """Baseline before training starts; no queue consumer/barrier is needed yet."""
        if not startup_initial_eval_eligible(self.args):
            raise RuntimeError("Early initial evaluation requires a fresh, unchanged HF policy")
        if getattr(self, "_startup_eval_metrics", None) is not None:
            return self._startup_eval_metrics
        if self._last_eval_step != -1 or self._rollout_batch_index or self._completed_episodes:
            raise RuntimeError("Early initial evaluation must precede all rollout/training activity")
        if os.environ.get("SWE_SANDBOX_WORKFLOW"):
            from swe_sandbox.workflow import notify_initial_evaluation
            notify_initial_evaluation()
        # Mark step zero while sampling so fast-eval artifacts retain their usual
        # stage/step metadata. Roll it back on failure; no successful baseline exists.
        ray.get(self.vllm_lock.acquire.remote())
        try:
            self._last_eval_step = 0
            logger.info("Starting early initial evaluation at step 0")
            metrics = self._run_eval()
        except BaseException:
            self._last_eval_step = -1
            raise
        finally:
            ray.get(self.vllm_lock.release.remote())
        self._startup_eval_metrics = metrics
        logger.info("Early initial evaluation completed at step 0: %s", metrics)
        return metrics

    def load_dataloader_state_dict(self, state_dict, rollout_generator_state_dict=None):
        self.prompts_dataloader.load_state_dict(state_dict)
        self._rollout_batch_index = (rollout_generator_state_dict or {}).get("batch_index", 0)
        if (not frognano_enabled(self.args) or getattr(self.args.train, "continuous_prompt_stream", False)
                or "continuous_prompt_stream" in (rollout_generator_state_dict or {})):
            self.samples_generator.load_state_dict(rollout_generator_state_dict)

    def fit(self, episode: int, total_consumed_prompts: int) -> None:
        eval_steps = self.args.eval.steps
        max_steps = getattr(self.args.train, "max_steps", None)
        episode_eval = getattr(self.args.eval, 'at_episode_end', False) and not async_eval_enabled(self.args)
        episode_export = getattr(self.args.ckpt, 'save_hf_at_episode_end', False)
        drop_last = getattr(self.args.train, 'drop_last_rollout_batch', False)
        continuous = getattr(self.args.train, 'continuous_prompt_stream', False)
        if continuous and total_consumed_prompts == 0:
            episode = 0
        self._completed_episodes = episode
        # eval_at_start must fire only on a genuinely FRESH run. The
        # GenerateSamplesActor transiently reads global_step 0 at startup even on
        # resume (the restored step propagates through rollout_slots a beat later),
        # so gating on global_step alone would also eval@0 on resume. The
        # consumed-prompt counter is 0 only on a fresh start (>0 once a checkpoint
        # is loaded), so it's the reliable fresh-run signal.
        fresh_start = total_consumed_prompts == 0
        # On resume, _next_eval_step was re-init to eval_steps (< the restored
        # global_step), so the catch-up `global_step >= _next_eval_step` would fire
        # one off-cadence eval at the resumed step every resubmit. Sync the threshold
        # past the resume point on the first real step so eval lands only on the
        # normal eval_steps multiples a continuous run would hit (no per-resume eval).
        # Fresh runs are already in sync (step-0 baseline + _next_eval_step=eval_steps).
        eval_synced = fresh_start
        for ep in ((episode,) if continuous else range(episode, self.args.train.num_episodes)):
            episode_exhausted = False
            self.samples_generator._dataloader_exhausted = False
            self.samples_generator._prompt_epoch = ep
            # Reshuffle prompts each episode (seed+epoch); without this every
            # episode replays the identical order. The generator rebuilds its
            # iterator at the episode boundary, so the new epoch takes effect on
            # the next iter() — and on resume `ep` matches the saved episode.
            if isinstance(self.prompts_dataloader.sampler, DistributedSampler):
                self.prompts_dataloader.sampler.set_epoch(ep)
            dataset_length = len(self.prompts_dataloader)
            pbar = tqdm(
                None if continuous else range(dataset_length),
                desc="Continuous prompts" if continuous else f"Episode [{ep + 1}/{self.args.train.num_episodes}]",
                initial=total_consumed_prompts if continuous else total_consumed_prompts % max(dataset_length, 1),
            )
            while True:
                # Backpressure: slot token carries trainer's latest global_step for eval
                # timing. Time the block — in this async split, the generator stuck here
                # means the vLLM side is sitting IDLE waiting for the trainer to free a
                # slot (training slower than generation). This is the true vLLM-idle signal,
                # which the wall-clock generation_time alone cannot show.
                _slot_wait_t0 = time.time()
                global_step = self.rollout_slots.get(block=True)
                vllm_idle_wait = time.time() - _slot_wait_t0

                # Resume sync (once): advance the eval threshold to the next eval_steps
                # multiple after the restored step, so a resubmit doesn't trigger an
                # off-cadence eval at the resumed global_step.
                if not eval_synced and global_step > 0 and eval_steps > 0 and eval_steps != float("inf"):
                    self._next_eval_step = (global_step // eval_steps + 1) * eval_steps
                    eval_synced = True

                should_eval = (
                    not async_eval_enabled(self.args)
                    and self.eval_dataloader is not None
                    # The final evaluator owns terminal weights, including when
                    # the step limit coincides with a periodic eval boundary.
                    and not (max_steps is not None and global_step >= max_steps
                             and getattr(self.args.eval, 'eval_at_end', False))
                    and (eval_steps != float("inf") or episode_eval)
                    and global_step != self._last_eval_step
                    and (
                        eval_steps != float("inf") and global_step >= self._next_eval_step
                        if global_step > 0
                        # step-0 baseline (fresh run only): measure the pre-RL model
                        # so later gains are attributable. After it fires, the normal
                        # cadence resumes (_next_eval_step advances to eval_steps).
                        else (self._eval_at_start and self._last_eval_step < 0 and fresh_start)
                    )
                )
                if should_eval:
                    self._evaluate_training(global_step)
                    continue

                if episode_exhausted:
                    # In sync mode this token arrives after the final update and
                    # vLLM refit. Run any due evaluation above before ending the
                    # episode, and preserve the token for the next episode.
                    self.rollout_slots.put(global_step, block=True)
                    break

                if max_steps is not None and global_step >= max_steps:
                    pbar.close()
                    self.rollout_queue.put("done", block=True)
                    return

                # Optimizer steps do not identify batches: filtered batches leave
                # the step unchanged, and async producers can share one step.
                batch_index = getattr(self, "_rollout_batch_index", 0)
                dump_name = (
                    f"rollout_batch{batch_index}.pt"
                    if frognano_enabled(self.args) or drop_last
                    else f"rollout_step{global_step}.pt"
                )
                if self.args.train.rollout_replay_dir:
                    # Debug: replay dumped rollout batches (train-only) to iterate on the
                    # training/refit path without regenerating. When the dumps run out, report
                    # exhaustion so the normal end-of-data path (below) stops the run cleanly.
                    replay_path = os.path.join(self.args.train.rollout_replay_dir, dump_name)
                    rollout_metrics, prompts_consumed, generation_time = {}, 0, 0.0
                    is_exhausted = not os.path.exists(replay_path)
                    rollout_samples = None if is_exhausted else torch.load(replay_path, weights_only=False)
                    logger.info(
                        f"[rollout_replay] exhausted at {replay_path}"
                        if is_exhausted
                        else f"[rollout_replay] loaded {len(rollout_samples)} samples from {replay_path}"
                    )
                else:
                    if not self._partial_rollout:
                        ray.get(self.vllm_lock.acquire.remote())
                    try:
                        t0 = time.time()
                        rollout_samples, rollout_metrics, prompts_consumed, is_exhausted = (
                            self.samples_generator.generate_samples(**self.generate_kwargs)
                        )
                        generation_time = time.time() - t0
                        total_consumed_prompts += prompts_consumed
                        if continuous:
                            self._completed_episodes = total_consumed_prompts // dataset_length
                            rollout_metrics["rollout/completed_data_passes"] = self._completed_episodes
                            rollout_metrics["rollout/consumed_prompts"] = total_consumed_prompts
                    finally:
                        if not self._partial_rollout:
                            ray.get(self.vllm_lock.release.remote())
                    if self.args.train.rollout_dump_dir and rollout_samples:
                        os.makedirs(self.args.train.rollout_dump_dir, exist_ok=True)
                        dump_path = os.path.join(self.args.train.rollout_dump_dir, dump_name)
                        # Ray ObjectRefs expire with the run. Persist materialized
                        # copies while retaining lazy tensors in the live queue.
                        dump_samples = (
                            [copy.copy(sample).reload() for sample in rollout_samples]
                            if frognano_enabled(self.args)
                            else rollout_samples
                        )
                        torch.save(dump_samples, dump_path)
                        logger.info(f"[rollout_dump] wrote {len(rollout_samples)} samples to {dump_path}")

                if rollout_samples:
                    self._rollout_batch_index = batch_index + 1
                    if is_exhausted and drop_last:
                        groups = len({_sample_group_key(sample) for sample in rollout_samples})
                        if groups < self.args.rollout.batch_size:
                            logger.info(
                                "[rollout_drop_last] batch=%s episode=%s groups=%s/%s samples=%s",
                                batch_index, ep + 1, groups, self.args.rollout.batch_size, len(rollout_samples),
                            )
                            rollout_samples = None
                if prompts_consumed:
                    pbar.update(prompts_consumed)
                if rollout_samples:
                    generator_state = self.samples_generator.state_dict()
                    if frognano_enabled(self.args):
                        generator_state["batch_index"] = self._rollout_batch_index
                    client_states = {
                        "episode": self.samples_generator._prompt_epoch if continuous else ep,
                        "total_consumed_prompts": total_consumed_prompts,
                        "data_loader_state_dict": self.prompts_dataloader.state_dict(),
                        "rollout_generator_state_dict": generator_state,
                    }
                    self.rollout_queue.put(
                        (rollout_samples, client_states, rollout_metrics, generation_time, vllm_idle_wait),
                        block=True,
                    )
                else:
                    # Nothing enqueued => trainer will never consume this slot.
                    self.rollout_slots.put(global_step, block=True)

                if is_exhausted:
                    if episode_eval or episode_export:
                        break
                    elif rollout_samples and getattr(self.args.train, "force_sync_mode", False):
                        episode_exhausted = True
                    else:
                        break

            pbar.close()
            self._completed_episodes = ep + 1
            if episode_export:
                # FIFO acknowledgement follows every queued update and refit.
                # Do not start the next pass (or final eval) before export completes.
                self.rollout_queue.put(('episode_export', ep + 1, self._eval_barrier), block=True)
                self._eval_barrier.get(block=True)
            if episode_eval:
                # Final eval runs after HF export; do not evaluate these weights twice.
                final_pass = ep + 1 == self.args.train.num_episodes
                if not (final_pass and getattr(self.args.eval, 'eval_at_end', False)):
                    # Reserve one slot for the eval result, just like a normal batch.
                    # The FIFO barrier waits for EVERY queued update/refit, including
                    # the short last batch, regardless of skipped optimizer updates.
                    global_step = self.rollout_slots.get(block=True)
                    self._evaluate_training(global_step, completed_episode=ep + 1)

        self.rollout_queue.put("done", block=True)

    def _evaluate_training(self, global_step, *, completed_episode=None):
        if os.environ.get("SWE_SANDBOX_WORKFLOW"):
            from swe_sandbox.workflow import notify_initial_evaluation
            notify_initial_evaluation()
        # A barrier owns no refit lock. In partial mode, acquiring that lock while
        # waiting for an update would deadlock its broadcast_to_vllm call.
        if (getattr(self.args.eval, 'seeds', None)
                or getattr(self.args.eval, 'at_episode_end', False)):
            self.rollout_queue.put(('eval_barrier', self._eval_barrier), block=True)
            global_step = self._eval_barrier.get(block=True)
        self._last_eval_step = global_step
        eval_steps = self.args.eval.steps
        if 0 < eval_steps < float('inf'):
            self._next_eval_step = (global_step // eval_steps + 1) * eval_steps
        logger.info('Starting evaluation at step %s (completed episode: %s)', global_step, completed_episode)
        if not self._partial_rollout:
            ray.get(self.vllm_lock.acquire.remote())
        try:
            eval_metrics = self._run_eval()
        finally:
            if not self._partial_rollout:
                ray.get(self.vllm_lock.release.remote())
        if completed_episode is not None:
            eval_metrics = {**eval_metrics, 'eval_episode': float(completed_episode), 'eval_episode_end': 1.0}
        logger.info('Evaluation completed at step %s: %s', global_step, eval_metrics)
        self.rollout_queue.put(('eval', global_step, eval_metrics), block=True)

    def _run_parallel_seed_eval(self, seeds, eval_kwargs, samples_path):
        from contextlib import closing
        from molt.trainer.final_eval import write_json, write_samples
        from molt.utils.evaluation import aggregate_seed_metrics

        self.last_eval_results = [dict(seed=seed, status='running', metrics={}, scheduling=None,
                                       coverage_complete=None) for seed in seeds]
        rows = {row['seed']: row for row in self.last_eval_results}
        outputs = {}
        if samples_path is not None:
            for seed in seeds:
                output = samples_path.parent / f'seed-{seed}'
                output.mkdir(exist_ok=False)
                os.chown(output, -1, grp.getgrnam('users').gr_gid)
                output.chmod(0o2775)
                outputs[seed] = output
        self.samples_generator.last_eval_summary = None
        try:
            with closing(self.samples_generator.generate_eval_seed_samples(seeds, **eval_kwargs)) as results:
                for seed, samples, summary in results:
                    if os.environ.get('SWE_SANDBOX_EVAL_CATALOG'):
                        summary = dict(summary, offline_images=self.last_offline_eval_report)
                    row = rows[seed]
                    row['scheduling'] = summary
                    # Each partition is one attempt per prompt, not pass@len(seeds).
                    metrics = compute_eval_metrics(self.eval_dataloader, samples, 1)
                    if not metrics:
                        raise RuntimeError(f'Evaluation seed {seed} produced no usable samples')
                    row.update(metrics=metrics, coverage_complete=(
                        summary['completed'] == summary['valid_groups'] == len(self.eval_dataloader)
                        and not summary.get('offline_images', {}).get('skipped_prompts', 0)))
                    if seed in outputs:
                        write_samples(outputs[seed] / 'samples.pt', samples)
                    del samples
                    if seed in outputs:
                        write_json(outputs[seed] / 'metrics.json', {**row, 'status': 'completed'})
                    row['status'] = 'completed'
                    logger.info('Evaluation seed %s completed: %s', seed, metrics)
            if any(row['status'] != 'completed' for row in self.last_eval_results):
                raise RuntimeError('Parallel evaluation ended before all seeds completed')
        except BaseException as exc:
            for row in self.last_eval_results:
                if row['status'] == 'completed':
                    continue
                row.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
                summary = getattr(self.samples_generator, 'last_eval_seed_summaries', {}).get(row['seed'])
                if summary is not None:
                    row['scheduling'] = {**summary, 'drops': dict(summary['drops'])}
                if row['seed'] in outputs:
                    try:
                        write_json(outputs[row['seed']] / 'metrics.json', row)
                    except Exception:
                        logger.exception('Failed to persist seed evaluation failure')
            raise
        return aggregate_seed_metrics(self.last_eval_results)

    def _run_passk_eval(self, seeds, k, eval_kwargs, samples_path, *, fast=False):
        from contextlib import closing
        from uuid import uuid4
        from molt.trainer.final_eval import write_json, write_samples
        from molt.utils.evaluation import aggregate_seed_metrics

        pass_k = getattr(self.args.eval, 'pass_k', None)
        avg_k = getattr(self.args.eval, 'avg_k', None)
        self.last_eval_results = [dict(seed=seed, pass_k=pass_k, avg_k=avg_k, attempts_per_prompt=k, status='running', metrics={},
            scheduling=None, coverage_complete=None) for seed in seeds]
        rows = {row['seed']: row for row in self.last_eval_results}
        outputs = {}
        if samples_path is not None:
            for seed in seeds:
                output = samples_path.parent / f'seed-{seed}'
                output.mkdir(exist_ok=False)
                os.chown(output, -1, grp.getgrnam('users').gr_gid)
                output.chmod(0o2775)
                outputs[seed] = output
        try:
            with closing(self.samples_generator.generate_eval_passk_samples(
                    seeds, k, fast=fast, **eval_kwargs)) as results:
                for seed, samples, summary in results:
                    row = rows[seed]
                    if os.environ.get('SWE_SANDBOX_EVAL_CATALOG'):
                        summary = dict(summary, offline_images=self.last_offline_eval_report)
                    row['scheduling'] = summary
                    if seed in outputs:
                        write_samples(outputs[seed] / 'samples.pt', samples)
                    metrics = compute_passk_metrics(self.eval_dataloader, samples, k, summary, pass_k=pass_k, avg_k=avg_k)
                    if not metrics:
                        metric_name = f'pass@{k}' if avg_k is None else f'avg@{avg_k}/pass@{pass_k}'
                        raise RuntimeError(f'Evaluation seed {seed} produced no complete {metric_name} groups')
                    row.update(metrics=metrics, coverage_complete=(
                        summary['completed'] == summary['valid_groups'] == summary['expected_prompts'] * k
                        and not summary.get('offline_images', {}).get('skipped_prompts', 0)))
                    if seed in outputs:
                        write_json(outputs[seed] / 'metrics.json', {**row, 'status': 'completed'})
                    row['status'] = 'completed'
            if any(row['status'] != 'completed' for row in self.last_eval_results):
                raise RuntimeError('Evaluation ended before all seeds completed')
        except BaseException as exc:
            for row in self.last_eval_results:
                if row['status'] == 'completed':
                    continue
                row.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
                row['scheduling'] = getattr(self.samples_generator, 'last_eval_seed_summaries', {}).get(row['seed'])
                if row['seed'] in outputs:
                    try:
                        write_json(outputs[row['seed']] / 'metrics.json', row)
                    except Exception:
                        logger.exception('Failed to persist pass@k evaluation failure')
            raise
        report = aggregate_seed_metrics(self.last_eval_results)
        if fast:
            summary = self.samples_generator.last_eval_summary
            report.update(eval_fast_eval=1., eval_fast_expected=float(summary['expected_prompts']),
                eval_fast_completed=float(summary['completed']),
                eval_fast_background_pending=float(summary['background_pending']))
            dump = getattr(getattr(self.args, 'train', None), 'rollout_dump_dir', None)
            if dump:
                output = Path(dump).parent / 'eval' / 'fast'
                output.mkdir(parents=True, exist_ok=True)
                step, episodes = getattr(self, '_last_eval_step', None), getattr(self, '_completed_episodes', None)
                write_json(output / f'{uuid4().hex}.json', dict(
                    stage='initial' if step == 0 and episodes == 0 else 'intermediate',
                    global_step=step, completed_episodes=episodes,
                    frozen_at=datetime.now(timezone.utc).isoformat(),
                    sampling={**eval_kwargs, 'pass_k': pass_k, 'avg_k': avg_k, 'seeds': seeds, 'n_samples_per_prompt': k},
                    metrics=report, seed_results=self.last_eval_results, late_results_ignored=True))
        return report

    def _run_fast_eval(self, eval_kwargs, samples_path):
        from uuid import uuid4
        from molt.trainer.final_eval import write_json, write_samples
        from molt.utils.evaluation import aggregate_seed_metrics

        kwargs = {**eval_kwargs, 'n_samples_per_prompt': 1, 'eval_seed': 42}
        samples = self.samples_generator.generate_fast_eval_samples(**kwargs)
        summary = self.samples_generator.last_eval_summary
        if os.environ.get('SWE_SANDBOX_EVAL_CATALOG'):
            summary = dict(summary, offline_images=self.last_offline_eval_report)
        metrics = compute_eval_metrics(self.eval_dataloader, samples, 1,
            zero_scored_datasources=[row['datasource'] for row in summary['zero_scored']])
        if not metrics:
            raise RuntimeError('Fast evaluation produced no usable samples')
        row = dict(seed=42, status='completed', metrics=metrics, scheduling=summary,
                   coverage_complete=(summary['completed'] == summary['valid_groups'] == summary['expected_prompts']
                                      and not summary.get('offline_images', {}).get('skipped_prompts', 0)))
        self.last_eval_results = [row]
        if samples_path is not None:
            write_samples(samples_path, samples)
        report = aggregate_seed_metrics([row])
        report.update(eval_fast_eval=1.0, eval_fast_expected=float(summary['expected_prompts']),
                      eval_fast_completed=float(summary['completed']),
                      eval_fast_background_pending=float(summary['background_pending']))
        # Preserve cutoff identities alongside the raw late archives, without
        # replacing their real outcomes or letting them change frozen metrics.
        dump = getattr(getattr(self.args, 'train', None), 'rollout_dump_dir', None)
        if dump:
            output = Path(dump).parent / 'eval' / 'fast'
            output.mkdir(parents=True, exist_ok=True)
            step = getattr(self, '_last_eval_step', None)
            episodes = getattr(self, '_completed_episodes', None)
            write_json(output / f'{uuid4().hex}.json', dict(
                stage='initial' if step == 0 and episodes == 0 else 'intermediate',
                global_step=step, completed_episodes=episodes,
                frozen_at=datetime.now(timezone.utc).isoformat(),
                sampling={key: kwargs.get(key) for key in
                          ('eval_seed', 'n_samples_per_prompt', 'max_len', 'max_turns',
                           'temperature', 'top_p', 'max_new_tokens')},
                metrics=report, seed_results=[row], late_results_ignored=True))
        return report

    def _run_eval(self, *, samples_path=None, fast_eval=None) -> dict:
        if not os.environ.get('SWE_SANDBOX_EVAL_CATALOG'):
            return self._run_eval_available(samples_path=samples_path, fast_eval=fast_eval)
        from uuid import uuid4
        from swe_sandbox.offline_eval import select_eval_batches
        from molt.trainer.final_eval import write_json

        original = self.eval_dataloader
        available, report = select_eval_batches(list(original))
        self.last_offline_eval_report = report
        counts = dict(eval_offline_requested_prompts=float(report['requested_prompts']),
                      eval_offline_available_prompts=float(report['available_prompts']),
                      eval_offline_skipped_prompts=float(report['skipped_prompts']))
        dump = getattr(getattr(self.args, 'train', None), 'rollout_dump_dir', None)
        output = (samples_path.parent if samples_path is not None else
                  Path(dump).parent / 'eval' / 'offline-images' if dump else
                  Path(os.environ['SWE_ROLLOUT_ARTIFACT_ROOT']) / 'offline-images')
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / f'{uuid4().hex}.json', report)
        logger.info('Offline eval images: %s available / %s requested; %s skipped',
                    report['available_prompts'], report['requested_prompts'], report['skipped_prompts'])
        self.eval_dataloader = self.samples_generator.eval_dataloader = available
        self.samples_generator._eval_dataloader_iter = None
        try:
            if not available:
                use_fast = getattr(self.args.eval, 'fast_eval', False) if fast_eval is None else fast_eval
                seeds = ((getattr(self.args.eval, 'seeds', None) or [42])
                         if (getattr(self.args.eval, 'pass_k', None) is not None or getattr(self.args.eval, 'avg_k', None) is not None) else
                         ([42] if use_fast else (getattr(self.args.eval, 'seeds', None) or [None])))
                self.last_eval_results = [dict(seed=seed, status='skipped', metrics={},
                    coverage_complete=False, offline_images=report) for seed in seeds]
                self.samples_generator.last_eval_summary = dict(dispatched=0, completed=0, valid_groups=0,
                    dropped_groups=0, usable_samples=0, drops={}, offline_images=report)
                return dict(counts, eval_num_samples=0.0, eval_num_seeds=float(len(seeds)))
            return {**self._run_eval_available(samples_path=samples_path, fast_eval=fast_eval), **counts}
        finally:
            self.eval_dataloader = self.samples_generator.eval_dataloader = original
            self.samples_generator._eval_dataloader_iter = None

    def _run_eval_available(self, *, samples_path=None, fast_eval=None) -> dict:
        # Independent eval sampling: each knob left unset (None) falls back to the rollout value in
        # generate_kwargs; override only what's set for eval. Shared by the in-training eval cadence
        # (fit) and the standalone --eval.eval_only run.
        eval_n = self.args.eval.n_samples_per_prompt
        if eval_n is None:
            eval_n = self.args.rollout.n_samples_per_prompt
        eval_kwargs = {**self.generate_kwargs, "n_samples_per_prompt": eval_n}
        if getattr(self.args.eval, "presence_penalty", None) is not None:
            eval_kwargs["presence_penalty"] = self.args.eval.presence_penalty
        for key in ("temperature", "top_p", "max_new_tokens"):
            override = getattr(self.args.eval, key)
            if override is not None:
                eval_kwargs[key] = override
        for key in ('max_len', 'max_turns'):
            value = getattr(self.args.eval, key, None)
            if value is not None:
                eval_kwargs[key] = value
        use_fast = getattr(self.args.eval, 'fast_eval', False) if fast_eval is None else fast_eval
        from molt.utils.evaluation import eval_attempt_count
        k = eval_attempt_count(self.args.eval)
        if k is not None:
            return self._run_passk_eval(getattr(self.args.eval, 'seeds', None) or [42], k,
                                       eval_kwargs, samples_path, fast=use_fast)
        if use_fast:
            return self._run_fast_eval(eval_kwargs, samples_path)
        seeds = getattr(self.args.eval, 'seeds', None)
        if seeds and eval_n == len(seeds) and eval_n > 1:
            return self._run_parallel_seed_eval(seeds, eval_kwargs, samples_path)
        if seeds:
            from molt.trainer.final_eval import write_json, write_samples
            from molt.utils.evaluation import aggregate_seed_metrics

            self.last_eval_results = []
            summaries = []
            for seed in seeds:
                row = {'seed': seed, 'status': 'running', 'metrics': {}, 'scheduling': None,
                       'coverage_complete': None}
                self.last_eval_results.append(row)
                output = samples_path.parent / f'seed-{seed}' if samples_path is not None else None
                if output is not None:
                    output.mkdir(exist_ok=False)
                    os.chown(output, -1, grp.getgrnam('users').gr_gid)
                    output.chmod(0o2775)
                self.samples_generator.last_eval_summary = None
                try:
                    samples = self.samples_generator.generate_eval_samples(**eval_kwargs, eval_seed=seed)
                    metrics = compute_eval_metrics(self.eval_dataloader, samples, eval_n)
                    if not metrics:
                        raise RuntimeError(f'Evaluation seed {seed} produced no usable samples')
                    row.update(metrics=metrics, scheduling=self.samples_generator.last_eval_summary)
                    summary = row['scheduling']
                    if summary is not None:
                        if os.environ.get('SWE_SANDBOX_EVAL_CATALOG'):
                            summary = row['scheduling'] = dict(summary, offline_images=self.last_offline_eval_report)
                        row['coverage_complete'] = (summary['completed'] == summary['valid_groups'] ==
                                                    len(self.eval_dataloader)
                                                    and not summary.get('offline_images', {}).get('skipped_prompts', 0))
                    if output is not None:
                        write_samples(output / 'samples.pt', samples)
                    del samples
                    row['status'] = 'completed'
                    summaries.append(row['scheduling'])
                    logger.info('Evaluation seed %s completed: %s', seed, metrics)
                except BaseException as exc:
                    row.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
                    row['scheduling'] = self.samples_generator.last_eval_summary
                    if output is not None:
                        try:
                            write_json(output / 'metrics.json', row)
                        except Exception:
                            logger.exception('Failed to persist seed evaluation failure')
                    raise
                if output is not None:
                    write_json(output / 'metrics.json', row)
            if all(summary is not None for summary in summaries):
                total = {key: sum(summary[key] for summary in summaries) for key in
                         ('dispatched', 'completed', 'valid_groups', 'dropped_groups', 'usable_samples')}
                total['drops'] = {}
                for summary in summaries:
                    for key, value in summary['drops'].items():
                        total['drops'][key] = total['drops'].get(key, 0) + value
                self.samples_generator.last_eval_summary = total
            else:
                self.samples_generator.last_eval_summary = None
            return aggregate_seed_metrics(self.last_eval_results)
        self.samples_generator.last_eval_summary = None
        samples_list = self.samples_generator.generate_eval_samples(**eval_kwargs)
        if samples_path is not None:
            from molt.trainer.final_eval import write_samples

            write_samples(samples_path, samples_list)
        return compute_eval_metrics(self.eval_dataloader, samples_list, eval_n)

    def drain_training_rollouts(self):
        # A max_steps cutoff can leave partial-rollout tasks from a prefetched
        # batch running. Do not dispatch replacements or cancel Hermes requests.
        pending = list(getattr(self.samples_generator, '_inflight_rollouts', []))
        drained = len(pending)
        errors = 0
        while pending:
            ready, pending = ray.wait(pending, num_returns=1)
            for ref in ready:
                try:
                    ray.get(ref)
                except Exception:
                    errors += 1
                    logger.warning('Unused training rollout failed while draining final eval', exc_info=True)
        self.samples_generator._inflight_rollouts = []
        self.samples_generator._finished_samples = []
        return {'drained_groups': drained, 'failed_groups': errors}

    def run_final_eval(self, global_step: int) -> dict:
        """Called only after training drains and the final HF export succeeds."""
        from molt.trainer.final_eval import write_json

        assert self.eval_dataloader is not None, 'Final evaluation requires eval.dataset'
        configured = getattr(self.args.eval, 'final_output_dir', None)
        output = Path(configured) if configured else Path(self.args.ckpt.output_dir) / 'final-eval'
        output.mkdir(parents=True, exist_ok=False)
        os.chown(output, -1, grp.getgrnam('users').gr_gid)
        output.chmod(0o2775)
        document = {
            'schema_version': 1, 'stage': 'final', 'status': 'running', 'global_step': global_step,
            'model_path': str(Path(self.args.ckpt.output_dir).resolve()),
            'dataset': self.args.eval.dataset, 'expected_prompts': len(self.eval_dataloader),
            'sampling': {
                key: getattr(self.args.eval, key, None)
                if getattr(self.args.eval, key, None) is not None else self.generate_kwargs.get(key)
                for key in ('n_samples_per_prompt', 'temperature', 'top_p', 'max_new_tokens', 'presence_penalty')
            },
            'started_at': datetime.now(timezone.utc).isoformat(), 'metrics': {},
            'samples_file': 'samples.pt',
        }
        if getattr(self.args.eval, 'at_episode_end', False):
            document['completed_episodes'] = self._completed_episodes
        seeds = getattr(self.args.eval, 'seeds', None)
        from molt.utils.evaluation import eval_attempt_count
        k = eval_attempt_count(self.args.eval)
        if k is not None:
            seeds = seeds or [42]
            document['sampling'].update(pass_k=getattr(self.args.eval, 'pass_k', None),
                                        avg_k=getattr(self.args.eval, 'avg_k', None), n_samples_per_prompt=k)
            document['expected_prompts'] = sum(len(batch[1]) for batch in self.eval_dataloader)
        if seeds:
            document.update(seeds=seeds, aggregation='equal_seed_mean', samples_file=None,
                            expected_evaluations=document['expected_prompts'] * len(seeds) * (k or 1),
                            samples_files={str(seed): f'seed-{seed}/samples.pt' for seed in seeds})
        for key in ('max_len', 'max_turns'):
            value = getattr(self.args.eval, key, None)
            if value is not None:
                document['sampling'][key] = value
        write_json(output / 'metrics.json', document)
        try:
            metrics = self._run_eval(samples_path=output / 'samples.pt', fast_eval=False)
            if not metrics:
                raise RuntimeError('Final evaluation produced no usable samples')
            summary = getattr(self.samples_generator, 'last_eval_summary', None)
            document.update(status='completed', metrics=metrics, scheduling=summary,
                            coverage_complete=(summary['completed'] == summary['valid_groups'] ==
                                               document['expected_prompts'] * len(seeds or [None]) * (k or 1))
                                               if summary is not None else None,
                            finished_at=datetime.now(timezone.utc).isoformat())
            if os.environ.get('SWE_SANDBOX_EVAL_CATALOG'):
                document['offline_images'] = self.last_offline_eval_report
                if not self.last_offline_eval_report['available_prompts']:
                    document.update(status='skipped', coverage_complete=False, samples_file=None, samples_files={})
            if seeds:
                document['seed_results'] = self.last_eval_results
            write_json(output / 'metrics.json', document)
            logger.info('Final evaluation at step %s saved to %s: %s', global_step, output, metrics)
            return metrics
        except BaseException as exc:
            if seeds:
                document['seed_results'] = getattr(self, 'last_eval_results', [])
            document.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)},
                            scheduling=getattr(self.samples_generator, 'last_eval_summary', None),
                            finished_at=datetime.now(timezone.utc).isoformat())
            try:
                write_json(output / 'metrics.json', document)
            except Exception:
                logger.exception('Failed to persist final evaluation failure')
            raise

    def run_eval_only(self) -> dict:
        # eval-only entrypoint: one eval pass, no vllm_lock/queue (no training runs alongside).
        assert self.eval_dataloader is not None, "--eval.eval_only needs --eval.dataset."
        metrics = self._run_eval(fast_eval=False)
        logger.info(f"Eval-only completed: {metrics}")
        return metrics

    def prepare_async_eval_job(self, job_id):
        self._async_eval_job = job_id
        self.samples_generator._async_eval_job = job_id
        return ray.get([runner.prepare_eval_job.remote(job_id,
                        remote_clean_available=bool(self.args.eval.async_cleanup_hook))
                        for runner in self.samples_generator.agent_runners])

    def evaluate_async_eval_job(self, job, output_dir):
        from molt.trainer.async_eval import atomic_json
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
        os.chown(output, -1, grp.getgrnam('users').gr_gid)
        output.chmod(0o2775)
        self._last_eval_step = job['step']
        metrics = self._run_eval(samples_path=output / 'samples.pt')
        details = dict(metrics=metrics, scheduling=getattr(self.samples_generator, 'last_eval_summary', None),
                       seed_results=getattr(self, 'last_eval_results', []))
        atomic_json(output / 'evaluation.json', details)
        return details

    def cancel_async_eval_job(self, job, *, remote_clean=False):
        replies = ray.get([runner.cancel_eval_job.remote(job['request_version'], remote_clean=remote_clean)
                           for runner in self.samples_generator.agent_runners])
        pending = getattr(self.samples_generator, '_eval_background', [])
        if pending:
            ray.wait(pending, num_returns=len(pending), timeout=self.args.eval.async_drain_timeout)
        self.samples_generator._reap_eval_background()
        if getattr(self.samples_generator, '_eval_background', []):
            raise RuntimeError('Eval RPCs still active after cancellation')
        return replies


@ray.remote
class TrainingActor(BaseRLTrainer):
    def __init__(
        self,
        pretrain,
        strategy,
        actor_model_group,
        reference_model_group,
        vllm_engines,
        *,
        vllm_lock,
        rollout_queue,
        rollout_slots,
        critic_model_group=None,
    ):
        tokenizer_path = getattr(strategy.args.data, "tokenizer_name_or_path", None) or pretrain
        tokenizer = get_tokenizer(
            tokenizer_path,
            None,
            "left",
            use_fast=not strategy.args.data.disable_fast_tokenizer,
        )

        super().__init__(
            strategy,
            actor_model_group,
            reference_model_group,
            vllm_engines,
            tokenizer,
            critic_model_group=critic_model_group,
        )

        self.vllm_lock = vllm_lock
        self._prefix_caching_enabled = getattr(strategy.args.vllm, "enable_prefix_caching", False)
        self.rollout_queue = rollout_queue
        self.rollout_slots = rollout_slots

    def ready(self):
        return True

    def record_evaluation(self, eval_step, eval_metrics, client_states):
        logger.info(f"Eval at step {eval_step}: {eval_metrics}")
        if self.wandb_logger:
            self.wandb_logger.log_eval(eval_step, eval_metrics)
        if self.tensorboard_logger:
            self.tensorboard_logger.log_eval(eval_step, eval_metrics)
        self.save_best_checkpoint(eval_metrics, eval_step, client_states)

    def submit_async_initial_evaluation(self, global_step):
        # All model restore/fake-quant validation has finished; export the actual
        # starting policy before the first update, including model-only loads.
        ray.get(self.actor_model_group.async_run_method(
            method_name='export_hf_model', checkpoint_tag=f'global_step{global_step}', eval_pin=True))
        return self.submit_async_evaluation(global_step, stage='initial')

    def fit(self, global_step: int = 0) -> int:
        step_start_time = time.time()
        self._latest_client_states = {}
        last_saved_step = global_step
        while True:
            # Time the block — in this async split, the trainer stuck here means the
            # actor side is sitting IDLE waiting for a rollout to be produced (e.g. during
            # a long eval, or if generation becomes the bottleneck). True actor-idle signal.
            _queue_wait_t0 = time.time()
            payload = self.rollout_queue.get(block=True)
            actor_idle_wait = time.time() - _queue_wait_t0
            if payload == "done":
                break

            if payload[0] == 'episode_export':
                _, completed_episode, acknowledgement = payload
                output_dir = os.path.join(self.args.ckpt.output_dir, f"episode{completed_episode}")
                ray.get(self.actor_model_group.async_run_method(
                    method_name="export_hf_model", output_dir=output_dir))
                logger.info("HF export completed for episode %s: %s", completed_episode, output_dir)
                acknowledgement.put(global_step, block=True)
                continue

            if payload[0] == 'eval_barrier':
                payload[1].put(global_step, block=True)
                continue

            if payload[0] == "eval":
                _, eval_step, eval_metrics = payload
                self.rollout_slots.put(global_step, block=True)
                client_states = dict(self._latest_client_states)
                client_states["global_step"] = global_step
                self.record_evaluation(eval_step, eval_metrics, client_states)
                step_start_time = time.time()
                continue

            rollout_samples, client_states, rollout_metrics, generation_time, vllm_idle_wait = payload
            if (getattr(self.args.train, "continuous_prompt_stream", False)
                    and global_step >= self.args.train.max_steps):
                # Async producers may have queued extra batches with stale step
                # tokens. Drain them without updating or advancing checkpoint state.
                self.rollout_slots.put(global_step, block=True)
                continue
            # Batch consumed => free one token to allow generator to produce next batch.
            # --train.force_sync_mode defers this until AFTER train_step (which updates the
            # actor and refits vLLM), so the generator waits for the fresh weights before
            # producing the next batch -> the next rollout is generated with the same
            # weights the trainer recomputes it under (strictly on-policy). This removes the
            # 1-step-stale rollout that inflates vllm_kl on routing-sensitive MoE
            # checkpoints, at the cost of the generate/train overlap. Default off.
            force_sync = getattr(self.args.train, "force_sync_mode", False)
            # Publish the terminal step even if all subsequent prefetched groups
            # are filtered and never reach this consumer to refresh their tokens.
            release_after_update = force_sync or (
                getattr(self.args.train, "continuous_prompt_stream", False)
                and global_step + 1 >= self.args.train.max_steps
            )
            if not release_after_update:
                self.rollout_slots.put(global_step, block=True)

            status, global_step = self.train_step(rollout_samples, global_step)
            if release_after_update:
                self.rollout_slots.put(global_step, block=True)
            status["timing/generation"] = generation_time
            # Async idle accounting (the real "which side is wasted" signal): in the split
            # actor/vLLM topology these directly attribute the idle the reaper sees.
            #   vllm_idle_wait  = generator blocked for a train slot  -> vLLM GPUs idle
            #   actor_idle_wait = trainer blocked for a rollout       -> actor GPUs idle
            # gen<<train => vllm_idle_wait large (vLLM wasted); long eval => actor_idle_wait large.
            status["timing/vllm_idle_wait"] = vllm_idle_wait
            status["timing/actor_idle_wait"] = actor_idle_wait
            status["timing/step_total"] = time.time() - step_start_time
            step_start_time = time.time()

            # rollout/dropped/<reason> counts + dynamic_filtering_pass_rate (when enabled).
            status.update(rollout_metrics)

            log_status = {k: v for k, v in status.items() if k not in ["generated_samples"]}
            logger.info(f"Global step {global_step}: {log_status}")

            client_states.update(
                {
                    "global_step": global_step,
                    "batches_consumed": self.batches_consumed,
                }
            )
            if frognano_enabled(self.args):
                client_states["frognano_recipe"] = recipe_state(self.args)
            self._latest_client_states = client_states
            if not frognano_enabled(self.args) or status.get("frognano/optimizer_updates", 0) > last_saved_step:
                self.save_logs_and_checkpoints(global_step, status, client_states)
                last_saved_step = global_step

        # The controller keeps these loggers alive through HF export and final eval.
        return global_step

    def log_final_eval(self, global_step, metrics):
        for backend in (self.wandb_logger, self.tensorboard_logger):
            if backend is not None:
                backend.log_eval(global_step, {**metrics, 'final': 1.0})

    def close_loggers(self):
        errors = []
        for name in ('wandb_logger', 'tensorboard_logger'):
            backend = getattr(self, name, None)
            setattr(self, name, None)
            if backend is not None:
                try:
                    backend.close()
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]

    def broadcast_to_vllm(self):
        # Keep new generation calls out while existing requests are paused and
        # refitted. Report lock wait separately from the weight transfer. The lock
        # release sits in finally so a failed refit (NCCL errors do happen mid-run)
        # crashes cleanly instead of leaving vllm_lock held, which would silently
        # hang the trainer and eval (both acquire it).
        _t0 = time.time()
        ray.get(self.vllm_lock.acquire.remote())
        self._broadcast_lock_wait_s = time.time() - _t0
        _t0 = time.time()
        try:
            # Keep requests across refit; native cache reset invalidates their
            # old state so resume recomputes the context with the new weights.
            batch_vllm_engine_call(self.vllm_engines, "pause_generation")
            super().broadcast_to_vllm()
            if self._prefix_caching_enabled:
                batch_vllm_engine_call(self.vllm_engines, "reset_prefix_cache")
            batch_vllm_engine_call(self.vllm_engines, "resume_generation")
        finally:
            ray.get(self.vllm_lock.release.remote())
            self._broadcast_transfer_s = time.time() - _t0


@ray.remote
class RLTrainer:
    """Ray RL controller supporting synchronous and asynchronous rollout scheduling."""

    def __init__(
        self,
        pretrain: str,
        strategy: FsdpStrategy,
        actor_model_group: RayActorGroup,
        reference_model_group: RayActorGroup,
        vllm_engines,
        critic_model_group: RayActorGroup = None,
        router_url: str = None,
        defer_training_actor: bool = False,
        **generate_kwargs,
    ) -> None:
        if defer_training_actor and actor_model_group is not None:
            raise ValueError("Deferred training must bind model groups after CPU preparation")
        self.args = strategy.args
        if strategy.args.eval.steps == -1:
            strategy.args.eval.steps = float("inf")
        if strategy.args.ckpt.save_steps == -1:
            strategy.args.ckpt.save_steps = float("inf")

        queue_size = getattr(strategy.args.train, "async_queue_size", 1)
        if queue_size <= 0:
            raise ValueError(f"async_queue_size must be positive, got {queue_size}")
        logger.info(f"async_queue_size={queue_size}")

        self.rollout_queue = Queue(maxsize=queue_size)
        self.rollout_slots = Queue(maxsize=queue_size)
        for _ in range(queue_size):
            self.rollout_slots.put(0, block=True)

        vllm_lock = self.vllm_lock = VLLMLock.remote()
        self._startup_eval_metrics = None

        self.generator_actor = GenerateSamplesActor.options(**generator_actor_options()).remote(
            pretrain=pretrain,
            strategy=strategy,
            vllm_lock=vllm_lock,
            rollout_queue=self.rollout_queue,
            rollout_slots=self.rollout_slots,
            router_url=router_url,
            **generate_kwargs,
        )

        # Eval-only runs pass actor_model_group=None: keep only the generator actor (vLLM + env) and
        # never build the training side, so no policy/ref/critic FSDP model is loaded.
        self.trainer_actor = None
        self._deferred_training_actor = defer_training_actor
        self._training_pretrain = pretrain
        self._training_strategy = strategy
        if actor_model_group is not None:
            self._create_training_actor(actor_model_group, reference_model_group,
                                        vllm_engines, critic_model_group)

    def _create_training_actor(self, actor_model_group, reference_model_group,
                               vllm_engines, critic_model_group):
        self.trainer_actor = TrainingActor.options(**generator_actor_options("MOLT_TRAINER_NODE_IP")).remote(
            pretrain=self._training_pretrain,
            strategy=self._training_strategy,
            actor_model_group=actor_model_group,
            reference_model_group=reference_model_group,
            vllm_engines=vllm_engines,
            vllm_lock=self.vllm_lock,
            rollout_queue=self.rollout_queue,
            rollout_slots=self.rollout_slots,
            critic_model_group=critic_model_group,
        )

    def bind_training_models(self, actor_model_group, reference_model_group,
                             vllm_engines, critic_model_group=None):
        if not self._deferred_training_actor or self.trainer_actor is not None:
            raise RuntimeError("Training models may only be bound once to a deferred controller")
        if actor_model_group is None:
            raise ValueError("Training requires an actor model group")
        self._create_training_actor(actor_model_group, reference_model_group,
                                    vllm_engines, critic_model_group)
        self._deferred_training_actor = False
        return True

    def bind_router_url(self, router_url):
        return ray.get(self.generator_actor.bind_router_url.remote(router_url))

    def run_eval_only(self) -> dict:
        return ray.get(self.generator_actor.run_eval_only.remote())

    def prepare_async_eval_job(self, job_id):
        return ray.get(self.generator_actor.prepare_async_eval_job.remote(job_id))

    def evaluate_async_eval_job(self, job, output_dir):
        return ray.get(self.generator_actor.evaluate_async_eval_job.remote(job, output_dir))

    def cancel_async_eval_job(self, job, *, remote_clean=False):
        return ray.get(self.generator_actor.cancel_async_eval_job.remote(job, remote_clean=remote_clean))

    def get_startup_state(self):
        if self._deferred_training_actor:
            raise RuntimeError("Training models must be bound before startup state handoff")
        trainer_ready = self.trainer_actor.ready.remote() if self.trainer_actor is not None else None
        state = ray.get(self.generator_actor.get_startup_state.remote())
        # Let the coordinator observe training-controller initialization separately.
        # Its tokenizer/logger startup is not a prerequisite for baseline inference.
        state["trainer_ready"] = trainer_ready
        state["resources"].extend([
            ("queue", self.rollout_queue), ("queue", self.rollout_slots),
            ("actor", self.vllm_lock), ("actor", self.generator_actor),
        ])
        if self.trainer_actor is not None:
            state["resources"].append(("actor", self.trainer_actor))
        return state

    def run_initial_evaluation(self):
        if not startup_initial_eval_eligible(self.args):
            raise RuntimeError("Early initial evaluation requires a fresh, unchanged HF policy")
        if self._startup_eval_metrics is None:
            self._startup_eval_metrics = ray.get(self.generator_actor.run_initial_evaluation.remote())
        return self._startup_eval_metrics

    def fit(self) -> None:
        checkpoint_states = ray.get(self.trainer_actor.load_checkpoint_states_or_default.remote())
        ray.get(self.trainer_actor.restore_best_metric_tracker.remote(checkpoint_states))
        if frognano_enabled(self.args):
            ray.get(self.trainer_actor.restore_frognano_state.remote(checkpoint_states))

        # .get with defaults: an interrupted save can leave model/ without extra_state.pt, so
        # load_ckpt returns states={} (weights load, scalars empty) — resume at 0, not KeyError.
        start_episode = checkpoint_states.get("episode", 0)
        global_step = checkpoint_states.get("global_step", 0)
        if (async_eval_enabled(self.args) and getattr(self.args.eval, 'eval_at_start', False)
                and not getattr(self.args.ckpt, 'load_enable', False)):
            ray.get(self.trainer_actor.submit_async_initial_evaluation.remote(global_step))
        reset_dataloader = getattr(getattr(self.args, "ckpt", None), "reset_dataloader_state", False)
        total_consumed_prompts = 0 if reset_dataloader else checkpoint_states.get("total_consumed_prompts", 0)
        startup_metrics = getattr(self, "_startup_eval_metrics", None)
        if startup_metrics is not None:
            if (not startup_initial_eval_eligible(self.args) or global_step != 0
                    or start_episode != 0 or total_consumed_prompts != 0):
                raise RuntimeError("Early initial evaluation cannot be attached to a restored policy")
            # Unlike a queued eval this did not consume a rollout slot. Record it
            # directly, after checkpoint validation and before either training loop.
            ray.get(self.trainer_actor.record_evaluation.remote(0, startup_metrics, {"global_step": 0}))
            self._startup_eval_metrics = None
        if frognano_enabled(self.args):
            for _ in range(self.rollout_slots.qsize()):
                self.rollout_slots.get(block=True)
                self.rollout_slots.put(global_step, block=True)
        startup_refs = []
        if global_step > 0 and not reset_dataloader:
            startup_refs.append(
                self.generator_actor.load_dataloader_state_dict.remote(
                    checkpoint_states["data_loader_state_dict"],
                    checkpoint_states.get("rollout_generator_state_dict"),
                )
            )
        if global_step > 0 or getattr(self.args.ckpt, "load_weights_only", False):
            startup_refs.append(self.trainer_actor.broadcast_to_vllm.remote())
        if startup_refs:
            ray.get(startup_refs)

        results = ray.get(
            [
                self.generator_actor.fit.remote(episode=start_episode, total_consumed_prompts=total_consumed_prompts),
                self.trainer_actor.fit.remote(global_step=global_step),
            ]
        )
        self._final_global_step = results[1]
        if getattr(getattr(self.args, 'eval', None), 'eval_at_end', False):
            self._final_rollout_drain = ray.get(self.generator_actor.drain_training_rollouts.remote())

    def run_final_eval(self):
        step = getattr(self, '_final_global_step', None)
        if type(step) is not int or step < 0:
            raise RuntimeError('Final evaluation requires successfully drained training')
        metrics = ray.get(self.generator_actor.run_final_eval.remote(step))
        ray.get(self.trainer_actor.log_final_eval.remote(step, metrics))
        return metrics

    def close_loggers(self):
        if self.trainer_actor is not None:
            ray.get(self.trainer_actor.close_loggers.remote())

    def get_max_steps(self):
        return ray.get(self.generator_actor.get_max_steps.remote())
