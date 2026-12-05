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
#
# Adapted from OpenRLHF (https://github.com/OpenRLHF/OpenRLHF),
# Copyright (c) OpenRLHF contributors, licensed under the Apache License, Version 2.0.

import os
import socket
import time
from contextlib import ExitStack, nullcontext
from dataclasses import fields
from functools import partial
from typing import Dict, List

import ray
import torch
import torch.distributed
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from molt.models import Actor, PolicyLoss, agg_loss
from molt.models.utils import (
    compute_approx_kl,
    fused_full_vocab_reverse_kl,
    masked_mean,
    split_moe_aux_loss,
)
from molt.trainer.algorithm.experience import Experience, get_model_parallel_size
from molt.trainer.fsdp import FsdpStrategy
from molt.trainer.fsdp.refit import gather_full_param
from molt.utils import get_tokenizer
from molt.utils.distributed_util import stateless_init_process_group, torch_dist_barrier_and_cuda_sync
from molt.utils.logging_utils import init_logger
from molt.utils.vlm_utils import merge_mm_train_inputs

from ..algorithm import NaiveReplayBuffer
from .actor_group import BaseModelActor

logger = init_logger(__name__)


def _skip_tied_lm_head(config, name: str) -> bool:
    """Whether to skip broadcasting this weight to vLLM as a redundant tied lm_head.

    Tied-embedding models share lm_head with embed_tokens; vLLM receives the shared
    weight through embed_tokens, so a separate lm_head.weight update is redundant and
    would form an empty "loaded 0 of N" refit batch. Exact-match only (``lm_head.weight``)
    so nested/auxiliary heads like ``mtp.lm_head.weight`` are still sent.
    """
    return bool(getattr(config, "tie_word_embeddings", False)) and name == "lm_head.weight"


class PolicyTrainer:
    """Owns actor-side policy optimization on each Ray/FSDP worker."""

    def __init__(
        self,
        strategy,
        actor: Actor,
        actor_optim: Optimizer,
        actor_scheduler,
        micro_train_batch_size: int = 8,
        buffer_limit: int = 0,
        buffer_cpu_offload: bool = True,
        tokenizer=None,
        dataloader_pin_memory: bool = True,
        vllm_engines: List = None,
        defer_vllm_sync: bool = False,
        **kwargs,
    ):
        """Policy trainer for Ray actor workers.

        Args:
            vllm_engines (List, optional): vllm engines for text generation, if not specified, generate text by actor model directly. Defaults to None.
        """
        self.strategy = strategy
        self.args = strategy.args
        # MOLT_DEFER_GRAD_SYNC=1 → defer the FSDP grad reduce-scatter to the last
        # microbatch of the accumulation window (AutoModel's get_sync_ctx /
        # defer_fsdp_grad_sync default: ~1 reduce-scatter/step instead of one per
        # microbatch). Mathematically identical (reduce-scatter is linear over the
        # accumulated grad). Default ON to align with AutoModel's default; it trades
        # comm for higher peak memory, so set =0 for memory-bound runs that OOM.
        self._defer_grad_sync = os.environ.get("MOLT_DEFER_GRAD_SYNC", "1") == "1"
        self.tokenizer = tokenizer
        self.dataloader_pin_memory = dataloader_pin_memory

        self.actor = actor
        self.actor_optim = actor_optim
        self.actor_scheduler = actor_scheduler
        self.vllm_engines = vllm_engines
        self.max_epochs = self.args.train.max_epochs
        self._policy_update_step = 0
        self._log_entropy_this_step = False

        self.actor_loss_fn = PolicyLoss(
            clip_eps_low=self.args.actor.eps_clip_low_high[0],
            clip_eps_high=self.args.actor.eps_clip_low_high[1],
            dual_clip=self.args.actor.dual_clip,
            loss_mode=self.args.actor.loss_mode,
            dppo_delta=getattr(getattr(self.args.actor, "dppo", None), "delta", 0.2),
            dppo_clip_ratio_c=getattr(getattr(self.args.actor, "dppo", None), "clip_ratio_c", 3.0),
            is_correction_level=self.args.algo.advantage.is_correction_level,
            is_correction_mode=self.args.algo.advantage.is_correction_mode,
            is_correction_threshold=(
                self.args.algo.advantage.is_correction_threshold
                if self.args.algo.advantage.is_correction_level != "off"
                else None
            ),
        )

        # Add the MoE router load-balancing aux loss only when its coefficient is set.
        self.aux_loss = self.args.actor.aux_loss_coef > 1e-8

        self.replay_buffer = NaiveReplayBuffer(
            micro_train_batch_size,
            buffer_limit,
            buffer_cpu_offload,
            dynamic_batch=self.args.train.dynamic_batch_enable,
        )

        # Init torch group for weights sync (NCCL only — async-split topology
        # has actor and vLLM on different nodes, so CUDA IPC is not applicable).
        backend = getattr(self.strategy.args.vllm, "sync_backend", "nccl")
        self._vllm_sync_initialized = False
        if not defer_vllm_sync and self.vllm_engines is not None and torch.distributed.get_rank() == 0:
            self._init_vllm_sync_group(backend)
            self._vllm_sync_initialized = True

        # AutoModel's MFU calculator (owns the per-arch FLOP model + device-peak
        # table); None if AutoModel/arch unsupported -> we then report memory only.
        self._mfu = None
        try:
            from nemo_automodel._transformers.mfu import AutoMFU

            self._mfu = AutoMFU.from_config(self.actor.model, device=torch.cuda.get_device_name())
        except Exception as exc:
            logger.warning(f"perf: MFU unavailable ({exc!r}); reporting memory only.")

        torch_dist_barrier_and_cuda_sync()

    def _init_vllm_sync_group(self, backend: str):
        """Create a torch process group between trainer rank 0 and all vLLM engine ranks.

        Layout example (3 engines, TP=4):
            [    0,      1, 2, 3, 4,  5, 6, 7, 8,  9, 10, 11, 12]
            |train rank|  engine-0  |  engine-1  |   engine-2   |

        One rank per vLLM worker GPU, so an engine occupies
        `tensor_parallel_size * pipeline_parallel_size` consecutive ranks; a
        TP/PP group spanning nodes still contributes one rank per GPU. The packed
        broadcast reaches every worker; each loads only the shards/experts/PP-stage
        layers it owns (vLLM's name-based load_weights skips the rest). FSDP2/TP
        params are materialized before broadcasting.
        """
        master_address = ray._private.services.get_node_ip_address()
        with socket.socket() as sock:
            sock.bind(("", 0))
            master_port = sock.getsockname()[1]

        vllm_num_engines = self.strategy.args.vllm.num_engines
        vllm_tensor_parallel_size = self.strategy.args.vllm.tensor_parallel_size
        vllm_pipeline_parallel_size = getattr(self.strategy.args.vllm, "pipeline_parallel_size", 1)
        vllm_data_parallel_size = getattr(self.strategy.args.vllm, "data_parallel_size", 1)
        # One rank per vLLM worker GPU. DP replicates the full (EP-sharded) model,
        # so every replica's TP*PP workers take the weight broadcast too.
        engine_world = vllm_tensor_parallel_size * vllm_pipeline_parallel_size * vllm_data_parallel_size
        world_size = vllm_num_engines * engine_world + 1

        group_name = "molt"
        refs = [
            engine.init_process_group.remote(
                master_address,
                master_port,
                i * engine_world + 1,
                world_size,
                group_name,
                backend=backend,
            )
            for i, engine in enumerate(self.vllm_engines)
        ]
        self._model_update_group = stateless_init_process_group(
            master_address, master_port, 0, world_size, torch.cuda.current_device()
        )

        ray.get(refs)

    def connect_vllm(self):
        """Collectively connect only after both model families have finished startup."""
        if self.vllm_engines is None:
            raise RuntimeError("Cannot connect without vLLM engine handles")
        if torch.distributed.get_rank() == 0 and not self._vllm_sync_initialized:
            self._init_vllm_sync_group(getattr(self.args.vllm, "sync_backend", "nccl"))
            self._vllm_sync_initialized = True
        torch_dist_barrier_and_cuda_sync()

    def _record_status(self, status, status_list, pbar):
        metrics = status["metrics"]
        weights = status["weights"]
        n_tokens = status["num_action_tokens"]
        n_samples = status["num_samples"]

        # Each metric carries its own denominator because source-specific logs
        # may be absent on some samples, and padding contributes no samples.
        counts = {"token": n_tokens, "sample": n_samples}
        weighted_sums = {}
        metric_counts = {}
        last_metrics = {}
        for k, value in metrics.items():
            weight = weights[k]
            if weight is None:
                last_metrics[k] = value
                continue
            scale = counts[weight]
            if weight == "sample" and isinstance(value, torch.Tensor) and value.dim() > 0:
                scale = value.shape[0]
            metric_counts[k] = scale
            if not scale:
                weighted_sums[k] = 0.0
            else:
                weighted_sums[k] = (
                    value.float().mean().item() * scale if isinstance(value, torch.Tensor) else value * scale
                )

        reduced_status = self.strategy.all_reduce(
            {
                "weighted_sums": weighted_sums,
                "metric_counts": metric_counts,
                "num_action_tokens": n_tokens,
                "num_samples": n_samples,
            }
        )

        total_tokens = reduced_status["num_action_tokens"]
        total_samples = reduced_status["num_samples"]
        merged_status = {
            k: value / reduced_status["metric_counts"][k]
            if reduced_status["metric_counts"][k]
            else 0.0
            for k, value in reduced_status["weighted_sums"].items()
        }

        merged_status.update(last_metrics)
        merged_status["_num_samples"] = total_samples
        merged_status["_num_action_tokens"] = total_tokens
        merged_status["_metric_counts"] = reduced_status["metric_counts"]
        merged_status["_weights"] = weights

        short_status = {
            "act_loss": merged_status["policy_loss"],
            "reward": merged_status.get("reward", 0),
            "return": merged_status.get("return", 0),
            "gen_len": merged_status.get("response_length", 0),
            "tot_len": merged_status.get("total_length", 0),
            "kl": merged_status.get("kl", 0),
            "act_lr": merged_status.get("actor_lr", 0),
            "grad_norm": merged_status.get("actor_grad_norm", 0),
        }
        if "entropy_loss" in merged_status:
            short_status["ent_loss"] = merged_status["entropy_loss"]

        status_list.append(merged_status)
        pbar.set_postfix(short_status)
        return merged_status

    def policy_train(self, kl_ctl: float):
        # replay buffer may be empty at first, we should rebuild at each training
        if self.args.train.dynamic_batch_enable:
            self.replay_buffer.setup_dynamic_batch(self.strategy)

        should_shuffle = get_model_parallel_size(self.args) <= 1 and not self.args.train.dynamic_batch_enable
        dataloader = DataLoader(
            self.replay_buffer,
            batch_size=self.replay_buffer.sample_batch_size,
            shuffle=should_shuffle,
            drop_last=self.args.actor.loss_mode != "dppo",
            pin_memory=self.dataloader_pin_memory,
            collate_fn=self.replay_buffer.collate_fn,
        )
        device = torch.cuda.current_device()

        # Perf accounting: peak memory + FLOPs/MFU for this optimization phase.
        torch.cuda.reset_peak_memory_stats(device)
        perf_t0 = time.time()
        local_seq_count = 0.0
        local_token_sum = 0.0

        status_list = []
        self._entropy_totals = torch.zeros(2, dtype=torch.float64, device=device) if getattr(self, "_log_entropy_this_step", False) else None
        status_mean = {}
        optimizer_update = 0
        dppo_mode = self.actor_loss_fn.loss_mode == "dppo"
        dppo_totals = {}
        filter_guard_enabled = dppo_mode or (
            getattr(self.args.algo.advantage, "estimator", None) == "on_policy_distill"
            and getattr(self.args.algo.advantage, "opd_mode", None) == "sampled"
            and getattr(self.args.algo.advantage, "opd_top_k", 0) == 0
            and self.actor_loss_fn.is_correction_level != "off"
            and self.actor_loss_fn.is_correction_mode == "mask"
            and not self.args.algo.kl.use_loss
            and not self.aux_loss
            and not bool(self.args.actor.entropy_coef)
        )
        filter_guard_windows = 0
        filter_guard_skipped_windows = 0
        for epoch in range(self.max_epochs):
            pbar = tqdm(
                dataloader,
                desc=f"Train epoch [{epoch + 1}/{self.max_epochs}]",
                disable=not self.strategy.is_rank_0(),
            )
            dynamic = self.args.train.dynamic_batch_enable
            force_on_policy = self.args.train.force_on_policy
            accum_steps = self.strategy.accumulated_gradient
            max_steps = len(dataloader)
            if (force_on_policy or dppo_mode) and not dynamic:
                # On-policy: the whole rollout is ONE accumulation window —
                # accumulate every microbatch and step once at the end, so the
                # update is computed from exactly the data the current weights
                # generated. max_epochs is asserted == 1, so this is one step.
                accum_steps = max(max_steps, 1)
            elif not dynamic:
                # Only run complete accumulation windows; partial windows leave
                # gradients live because optimizer_step() has not stepped yet.
                remainder = max_steps % accum_steps
                if remainder:
                    max_steps -= remainder
                    self.strategy.print(
                        f"[PolicyRL] dropping {remainder} trailing actor microbatches "
                        f"(< grad_accum={accum_steps}) to avoid partial gradients."
                    )
            # slime global token-mean: every microbatch of one optimizer-step
            # batch ("window") shares a single token denominator summed over all
            # its microbatches and all DP ranks. Buffer the window, count its
            # action tokens on the full pre-CP mask, then run its microbatches.
            window = []
            for step, experience in enumerate(pbar):
                if step >= max_steps:
                    break
                window.append(experience)
                if dynamic:
                    window_end = bool(self.replay_buffer.dynamic_optimizer_step[step])
                else:
                    window_end = len(window) == accum_steps
                if not window_end:
                    continue
                if self.args.algo.advantage.opd_top_k > 0:
                    local_tokens = sum(
                        (
                            exp.opd_topk_loss_mask
                            if exp.opd_topk_loss_mask is not None
                            else exp.action_mask
                        ).sum()
                        for exp in window
                    )
                else:
                    local_tokens = sum(exp.action_mask.sum() for exp in window)
                batch_num_tokens = self.strategy.global_token_count(local_tokens)
                window_statuses = []
                filter_state = (
                    {"counts": torch.zeros(2, device=device), "skipped": False, "dppo_stats": {}}
                    if filter_guard_enabled
                    else None
                )
                for idx, exp in enumerate(window):
                    exp.to_device(device)
                    # Full per-sequence lengths drive the FLOP estimate (forward
                    # processes the whole sequence, not just action tokens).
                    seqlens = exp.attention_mask.sum(dim=-1)
                    local_seq_count += float(seqlens.numel())
                    local_token_sum += float(seqlens.sum())
                    is_optimizer_step = idx == len(window) - 1
                    status = self.training_step(
                        exp,
                        kl_ctl,
                        batch_num_tokens,
                        len(window),
                        is_optimizer_step,
                        filter_state=filter_state,
                    )
                    window_statuses.append(self._record_status(status, status_list, pbar))
                    if (force_on_policy or dppo_mode) and self.replay_buffer.cpu_offload:
                        # The window spans the whole rollout; offload each
                        # microbatch back to CPU after use so peak GPU holds one
                        # microbatch, not the entire buffer (matters for VLM).
                        exp.to_device(torch.device("cpu"))
                if dppo_mode:
                    for key, value in filter_state["dppo_stats"].items():
                        dppo_totals[key] = dppo_totals.get(key, 0) + value
                if filter_guard_enabled:
                    filter_guard_windows += 1
                    if filter_state["skipped"]:
                        filter_guard_skipped_windows += 1
                if self.max_epochs > 1:
                    optimizer_update += 1
                    fields = {}
                    for key in (
                        "policy_loss",
                        "replay/current_kl",
                        "replay/current_logprobs_diff",
                        "policy_kl",
                        "policy_clip_ratio",
                    ):
                        denominator = sum(status["_metric_counts"].get(key, 0) for status in window_statuses)
                        if denominator:
                            fields[key] = sum(
                                status.get(key, 0) * status["_metric_counts"].get(key, 0)
                                for status in window_statuses
                            ) / denominator
                    self.strategy.print(
                        "[PolicyReplay] "
                        f"update={optimizer_update} epoch={epoch + 1}/{self.max_epochs} "
                        f"pre_update_policy_loss={fields.get('policy_loss', 0.0):.12g} "
                        f"current_kl={fields.get('replay/current_kl', 0.0):.12g} "
                        f"current_logprobs_diff={fields.get('replay/current_logprobs_diff', 0.0):.12g} "
                        f"behavior_kl={fields.get('policy_kl', 0.0):.12g} "
                        f"clip_ratio={fields.get('policy_clip_ratio', 0.0):.12g} "
                        f"action_tokens={sum(status['_num_action_tokens'] for status in window_statuses):.0f} "
                        f"samples={sum(status['_num_samples'] for status in window_statuses):.0f}"
                    )
                window = []
            assert not window, "actor train window not flushed at epoch end"

        if status_list:
            total_tokens = sum(s["_num_action_tokens"] for s in status_list)
            total_samples = sum(s["_num_samples"] for s in status_list)
            for k in set().union(*(s.keys() for s in status_list)):
                if k in ("_num_samples", "_num_action_tokens", "_metric_counts", "_weights"):
                    continue
                if k == "actor_grad_norm":
                    vals = [s[k] for s in status_list if k in s]
                    status_mean[k] = sum(vals) / len(vals) if vals else 0.0
                elif k == "actor_lr":
                    vals = [s[k] for s in status_list if k in s]
                    status_mean[k] = vals[-1] if vals else 0.0
                elif (
                    k in status_list[0].get("_weights", {})
                    and status_list[0]["_weights"][k] is None
                ):
                    vals = [s[k] for s in status_list if k in s]
                    status_mean[k] = vals[-1] if vals else 0.0
                else:
                    denom = sum(s.get("_metric_counts", {}).get(k, 0) for s in status_list)
                    status_mean[k] = (
                        sum(s.get(k, 0) * s.get("_metric_counts", {}).get(k, 0) for s in status_list) / denom
                        if denom
                        else 0.0
                    )

        status_mean.update(
            self.strategy.compute_perf_metrics(self._mfu, local_seq_count, local_token_sum, time.time() - perf_t0)
        )
        status_mean["actor_update_skipped_is_filter"] = float(
            filter_guard_enabled
            and filter_guard_windows > 0
            and filter_guard_skipped_windows == filter_guard_windows
        )
        if dppo_mode and dppo_totals:
            names = list(dppo_totals)
            packed = torch.stack([dppo_totals[name].double() for name in names])
            reduced = self.strategy.all_reduce(packed, op="sum").tolist()
            totals = dict(zip(names, reduced))
            # Dense action outputs are replicated over model-parallel ranks.
            # Remove those replicas from counts; gradients already use DP-only D.
            replicas = get_model_parallel_size(self.args)
            totals = {key: value / replicas for key, value in totals.items()}
            n = max(float(totals["action_tokens"]), 1.0)
            status_mean.update({f"dppo/{key}": float(value) for key, value in totals.items()})
            for name, numerator, denominator in (
                ("mask_fraction", "masked_tokens", "action_tokens"),
                ("positive_mask_fraction", "positive_masked_tokens", "positive_tokens"),
                ("negative_mask_fraction", "negative_masked_tokens", "negative_tokens"),
                ("ratio_cap_fraction", "ratio_capped_tokens", "action_tokens"),
                ("log_ratio_saturation_fraction", "log_ratio_saturated_tokens", "action_tokens"),
            ):
                status_mean[f"dppo/{name}"] = float(totals[numerator]) / max(float(totals[denominator]), 1.0)
            status_mean["dppo/behavior_logprob_gap"] = float(totals["behavior_gap_sum"]) / n
        if self._entropy_totals is not None:
            entropy_sum, entropy_count = self.strategy.all_reduce(self._entropy_totals, op="sum").tolist()
            if entropy_count > 0:
                status_mean["generation_entropy"] = entropy_sum / entropy_count
                status_mean["generation_entropy_tokens"] = entropy_count / get_model_parallel_size(self.args)
                status_mean["generation_entropy_temperature"] = self.args.rollout.temperature
        return status_mean

    def training_step(
        self,
        experience: Experience,
        kl_ctl: float,
        batch_num_tokens: torch.Tensor,
        num_microbatches: int,
        is_optimizer_step: bool,
        filter_state: dict | None = None,
    ) -> dict[str, object]:
        offloader = getattr(self.actor, "_activation_offloader", None)
        with offloader.microbatch() if offloader is not None else nullcontext():
            return self._training_step(
                experience, kl_ctl, batch_num_tokens, num_microbatches, is_optimizer_step, filter_state
            )

    def _training_step(
        self,
        experience: Experience,
        kl_ctl: float,
        batch_num_tokens: torch.Tensor,
        num_microbatches: int,
        is_optimizer_step: bool,
        filter_state: dict | None = None,
    ) -> dict[str, object]:
        self.actor.train()
        device = experience.sequences.device

        sequences = experience.sequences
        action_mask = experience.action_mask
        attention_mask = experience.attention_mask
        old_action_log_probs = experience.action_log_probs
        advantages = experience.advantages
        base_action_log_probs = experience.base_action_log_probs
        rollout_log_probs = experience.rollout_log_probs
        candidate_mode = experience.opd_topk_ids is not None or experience.opd_topk_advantages is not None
        full_vocab_mode = experience.opd_ref_action_hidden is not None
        if full_vocab_mode:
            advantages = torch.zeros_like(action_mask, dtype=torch.float32)
        if candidate_mode and full_vocab_mode:
            raise ValueError("top-k and full-vocab OPD fields are mutually exclusive")
        loss_mask = action_mask
        if candidate_mode:
            if experience.opd_topk_ids is None or experience.opd_topk_advantages is None:
                raise ValueError("top-k OPD training requires both candidate IDs and advantages")
            if self.args.algo.kl.use_loss or self.aux_loss or bool(self.args.actor.entropy_coef):
                raise ValueError("top-k OPD training requires KL loss, auxiliary loss, and entropy loss off")
            advantages = experience.opd_topk_advantages.permute(0, 2, 1).contiguous()
            if experience.opd_topk_loss_mask is not None:
                loss_mask = experience.opd_topk_loss_mask
                if loss_mask.dtype != torch.bool or loss_mask.shape != action_mask.shape:
                    raise ValueError("top-k OPD loss mask must be boolean and match action_mask")
                if torch.any(loss_mask & ~action_mask):
                    raise ValueError("top-k OPD loss mask must be a subset of action_mask")

        # Stage 1: prepare tensors and optional multimodal inputs.
        multimodal_inputs = {}
        if experience.mm_train_inputs and getattr(self.actor, "is_vlm", False):
            multimodal_inputs = merge_mm_train_inputs(experience.mm_train_inputs, sequences.device)

        # AutoModel CP train context must cover both forward and backward.
        cp_context_stack = ExitStack()

        # Stage 2: forward actor. CP is only an implementation detail here:
        # log-probs are restored to the dense token axis before losses run.
        # The loss uses slime's global token-mean: batch_num_tokens is the action
        # token count of the whole optimizer-step batch (all microbatches, all DP
        # ranks), so FSDP's dp_cp reduce-scatter cannot bias gradients toward DP
        # shards with fewer action tokens. The dp_size scale stays DP-only (CP
        # ranks share the sample); the CP gradient compensation for FSDP's extra
        # dp_cp averaging is applied in FsdpStrategy.backward (loss *= cp_size).
        loss_data_parallel_size = self.strategy.dp_size
        presence_kwargs = {}
        if getattr(self.args.actor, "loss_mode", "ppo") == "dppo":
            penalty = getattr(self.args.rollout, "presence_penalty", 0.0)
            if penalty:
                if experience.presence_turn_ids is None:
                    raise ValueError("DPPO presence penalty requires generation request boundaries from the rollout")
                presence_kwargs = dict(presence_penalty=penalty, presence_turn_ids=experience.presence_turn_ids)
        model_output = self.actor(
            sequences,
            action_mask,
            attention_mask=attention_mask,
            cp_context_stack=cp_context_stack,
            # entropy_coef=0.0 disables the entropy term in loss. Skip the
            # entropy forward path entirely in that case.
            return_entropy=bool(self.args.actor.entropy_coef),
            return_entropy_for_logging=getattr(self, "_log_entropy_this_step", False),
            **presence_kwargs,
            # R3: replay the rollout's expert selection (None when routing replay off).
            routed_experts=experience.routed_experts,
            opd_topk_ids=experience.opd_topk_ids if candidate_mode else None,
            return_action_hidden=full_vocab_mode,
            **multimodal_inputs,
        )
        routing_replay_diagnostics = model_output.get("routing_replay_diagnostics")
        routing_replay_layer_ids = model_output.get("routing_replay_layer_ids")
        if routing_replay_diagnostics is not None:
            routing_replay_diagnostics = self.strategy.all_reduce(routing_replay_diagnostics, op="sum")
        if full_vocab_mode:
            teacher_hidden = experience.opd_ref_action_hidden.to(device)
            teacher_head = getattr(self, "_opd_teacher_lm_head", None)
            if teacher_head is None:
                raise RuntimeError("full-vocab OPD teacher LM head is not initialized")
            teacher_head = teacher_head.to(device)
            student_hidden = model_output["action_hidden_states"]
            student_head = model_output["action_lm_head_weight"]
            if teacher_hidden.shape != student_hidden.shape:
                raise ValueError(
                    f"teacher/student action hidden shapes differ: {teacher_hidden.shape} vs {student_hidden.shape}"
                )
            token_kl = fused_full_vocab_reverse_kl(
                student_hidden,
                student_head,
                teacher_hidden,
                teacher_head,
                student_bias=model_output["action_lm_head_bias"],
                temperature=self.args.rollout.temperature,
            )
            loss_mask = action_mask
            actor_loss = agg_loss(
                token_kl,
                loss_mask,
                "token-mean",
                dp_size=loss_data_parallel_size,
                batch_num_tokens=batch_num_tokens,
            )
            reported_actor_loss = masked_mean(token_kl, loss_mask)
            clip_ratio = torch.zeros((), device=device)
            policy_kl = reported_actor_loss.detach()
            is_filter_counts = None
            vllm_kl = None
            is_filter_ratio = None
            old_action_log_probs = None
            action_log_probs = token_kl.detach()
        elif candidate_mode:
            action_log_probs = model_output["opd_topk_log_probs"].permute(0, 2, 1).contiguous()
            old_action_log_probs = action_log_probs.detach()
        else:
            action_log_probs = model_output["action_log_probs"]
            if old_action_log_probs is None:
                # force_on_policy: experience_maker skipped the redundant old-logprob forward.
                # The batch is trained for one on-policy step, so old == this forward -> PPO
                # ratio 1 -> REINFORCE gradient; the IS correction still runs vs rollout_log_probs.
                # Taking old FROM this forward also guarantees old and action share the exact
                # R3-replayed routing (they are the same forward) — the importance ratio needs
                # both log-probs computed under the rollout's expert selection.
                old_action_log_probs = action_log_probs.detach()

        # Dump one rank-0 sequence from a selected policy update. Update 2 is the
        # first rollout generated after refit 1, which separates initial forward
        # mismatch from post-refit divergence.
        dump_path = os.environ.get("MOLT_DUMP_ROLLOUT_LOGPROBS")
        dump_step = int(os.environ.get("MOLT_DUMP_ROLLOUT_LOGPROBS_POLICY_STEP", "1"))
        if dump_step < 1:
            raise ValueError("MOLT_DUMP_ROLLOUT_LOGPROBS_POLICY_STEP must be positive")
        if (
            not candidate_mode
            and dump_path
            and rollout_log_probs is not None
            and self._policy_update_step == dump_step
            and not getattr(self, "_rollout_logprob_dumped", False)
        ):
            self._rollout_logprob_dumped = True
            if torch.distributed.get_rank() == 0:
                with open(dump_path, "w") as f:
                    f.write("pos\ttoken_id\tvllm_logp\tactor_logp\tmask\n")
                    rows = zip(
                        sequences[0, 1:].tolist(),
                        rollout_log_probs[0].float().tolist(),
                        action_log_probs[0].detach().float().tolist(),
                        action_mask[0].long().tolist(),
                    )
                    for j, (t, v, a, m) in enumerate(rows):
                        f.write(f"{j}\t{t}\t{v:.6f}\t{a:.6f}\t{m}\n")
                logger.info(f"MOLT_DUMP_ROLLOUT_LOGPROBS: wrote token-level logprob dump to {dump_path}")

        replay_current_kl = None
        replay_current_logprobs_diff = None
        if (
            self.max_epochs > 1
            and not candidate_mode
            and not full_vocab_mode
            and base_action_log_probs is not None
        ):
            current_log_probs = action_log_probs.detach().float()
            teacher_log_probs = base_action_log_probs.detach().float()
            replay_current_logprobs_diff = torch.nan_to_num(
                current_log_probs - teacher_log_probs,
                nan=0.0,
                posinf=30.0,
                neginf=-30.0,
            )
            replay_current_kl = compute_approx_kl(
                current_log_probs,
                teacher_log_probs,
                kl_estimator=self.args.algo.kl.estimator,
            )

        # Stage 3: compute policy loss and metric-only policy diagnostics.
        # Exact top-k OPD sums K first, then uses the optimizer window's global
        # active-token mean, matching the direct top-k OPD objective.
        if not full_vocab_mode:
            (
                actor_loss,
                reported_actor_loss,
                clip_ratio,
                policy_kl,
                is_filter_counts,
                vllm_kl,
                is_filter_ratio,
            ) = self.actor_loss_fn(
                action_log_probs,
                old_action_log_probs,
                advantages,
                action_mask=loss_mask,
                rollout_log_probs=None if candidate_mode else rollout_log_probs,
                dp_size=loss_data_parallel_size,
                batch_num_tokens=batch_num_tokens,
                return_is_filter_counts=True,
            )
        if self.actor_loss_fn.loss_mode == "dppo" and filter_state is not None:
            for key, value in self.actor_loss_fn.last_dppo_stats.items():
                stats = filter_state["dppo_stats"]
                stats[key] = stats.get(key, 0) + value
        experience.info["policy_clip_ratio"] = clip_ratio.detach()
        experience.info["policy_kl"] = policy_kl.detach()
        if vllm_kl is not None:
            experience.info["vllm_kl"] = vllm_kl.detach()
        if is_filter_ratio is not None:
            experience.info["is_filter_ratio"] = is_filter_ratio.detach()
        if filter_state is not None and is_filter_counts is not None:
            if experience.dp_padding is None:
                filter_state["counts"].add_(is_filter_counts.sum(dim=0))
            else:
                real_rows = ~experience.dp_padding.bool().reshape(-1)
                if real_rows.numel() != is_filter_counts.shape[0]:
                    raise ValueError("dp_padding must contain one marker per batch row")
                filter_state["counts"].add_(is_filter_counts[real_rows].sum(dim=0))

        # Stage 4: add optional KL-as-loss, MoE aux loss, and entropy regularization.
        if self.args.algo.kl.use_loss:
            if self.args.algo.kl.init_coef > 0:
                approx_kl = compute_approx_kl(
                    action_log_probs,
                    base_action_log_probs,
                    kl_estimator=self.args.algo.kl.estimator,
                )
                logprob_diff = torch.nan_to_num(
                    action_log_probs.float() - base_action_log_probs.float(),
                    nan=0.0,
                    posinf=30.0,
                    neginf=-30.0,
                )
            else:
                approx_kl = torch.zeros_like(action_log_probs)
                logprob_diff = torch.zeros_like(action_log_probs)
            kl_loss = agg_loss(
                approx_kl,
                action_mask,
                "token-mean",
                dp_size=loss_data_parallel_size,
                batch_num_tokens=batch_num_tokens,
            )
            mean_logprob_diff = masked_mean(logprob_diff, action_mask)
            # Report a plain per-token mean (kl_loss itself is global-token-mean
            # normalized for the gradient, i.e. a fraction-of-window, not a mean).
            experience.info["kl"] = masked_mean(approx_kl, action_mask).detach()
            experience.info["logprobs_diff"] = mean_logprob_diff.detach()
        else:
            kl_loss = 0

        total_loss = actor_loss + kl_loss * kl_ctl
        # MoE balancing loss. It is a per-microbatch mean, so divide by the
        # window's microbatch count to average it over the optimizer-step batch
        # (the token-level terms above are already whole-batch normalized).
        if full_vocab_mode and (self.args.algo.kl.use_loss or self.aux_loss or bool(self.args.actor.entropy_coef)):
            raise ValueError("full-vocab OPD requires separate KL, auxiliary, and entropy losses off")
        if self.aux_loss:
            aux_loss, _ = split_moe_aux_loss(model_output, self.aux_loss)
            total_loss += aux_loss * self.args.actor.aux_loss_coef / num_microbatches
        # entropy loss — only computed when entropy is actually wanted; matches
        # the return_entropy gating on the forward call above. With coef=0/None,
        # model_output.entropy was never materialized. entropy_loss is the plain
        # per-token mean reported in metrics; the gradient term uses the same
        # global token-mean as the policy loss.
        if bool(self.args.actor.entropy_coef):
            entropy = model_output.entropy[:, -experience.action_mask.shape[1] :]
            entropy_loss = masked_mean(entropy, action_mask)
            entropy_term = agg_loss(
                entropy,
                action_mask,
                "token-mean",
                dp_size=loss_data_parallel_size,
                batch_num_tokens=batch_num_tokens,
            )
            total_loss -= entropy_term * self.args.actor.entropy_coef
        else:
            entropy_loss = None

        # Stage 5: backward and optimizer step. Policy losses already use their
        # whole-window token denominator, so accumulation must not divide them a
        # second time.
        if os.environ.get("MOLT_QAT_MEMORY_DIAGNOSTICS") == "1" and self.strategy.is_rank_0():
            free, total = torch.cuda.mem_get_info(device)
            print(
                f"[QATMemory] actor_pre_backward "
                f"allocated_gib={torch.cuda.memory_allocated(device) / 1024**3:.3f} "
                f"reserved_gib={torch.cuda.memory_reserved(device) / 1024**3:.3f} "
                f"peak_gib={torch.cuda.max_memory_allocated(device) / 1024**3:.3f} "
                f"free_gib={free / 1024**3:.3f} total_gib={total / 1024**3:.3f}",
                flush=True,
            )
        try:
            self.strategy.backward(
                total_loss,
                self.actor,
                self.actor_optim,
                name="actor",
                accumulate=not self.args.train.dynamic_batch_enable,
                scale_loss_by_accumulation=False,
                # Defer the grad reduce-scatter to the optimizer-step microbatch when
                # enabled; otherwise sync every microbatch (default). See _defer_grad_sync.
                sync_gradients=(is_optimizer_step if self._defer_grad_sync else True),
            )
        finally:
            cp_context_stack.close()

        # The window loop owns the optimizer-step boundary (is_optimizer_step) for
        # every batching mode — grad-accum, dynamic token-budget, and
        # force-on-policy alike. Accumulate until then; step on the final
        # microbatch, where .grad is the fully reduced batch gradient.
        if is_optimizer_step:
            skip_optimizer = False
            if filter_state is not None:
                global_counts = self.strategy.all_reduce(filter_state["counts"], op="sum")
                skip_optimizer = bool(
                    (self.actor_loss_fn.loss_mode == "dppo" or global_counts[0].item() > 0)
                    and global_counts[0].item() == global_counts[1].item()
                )
                filter_state["skipped"] = skip_optimizer
            self.strategy.optimizer_step(
                self.actor_optim,
                self.actor,
                self.actor_scheduler,
                name="actor",
                accumulate=False,
                skip=skip_optimizer,
            )

        # Stage 6: collect weighted metrics from this microbatch. DP padding still executes the
        # forward/backward collectives, but its all-false row must not enter sample-weighted means.
        if experience.dp_padding is None:
            real_sample_mask = torch.ones(action_mask.shape[0], dtype=torch.bool, device=device)
        else:
            real_sample_mask = ~experience.dp_padding.bool().reshape(-1)
            if real_sample_mask.numel() != action_mask.shape[0]:
                raise ValueError("dp_padding must contain one marker per batch row")
        metrics = {"policy_loss": reported_actor_loss.detach()}
        if replay_current_kl is not None:
            metrics["replay/current_kl"] = masked_mean(replay_current_kl, action_mask).detach()
            metrics["replay/current_logprobs_diff"] = masked_mean(
                replay_current_logprobs_diff, action_mask
            ).detach()
        if full_vocab_mode:
            metrics["opd/full_vocab_kl"] = reported_actor_loss.detach()
            metrics["opd/full_vocab_size"] = float(self.actor.model.lm_head.weight.shape[0])
        weights = {"policy_loss": "token"}
        if replay_current_kl is not None:
            weights["replay/current_kl"] = "token"
            weights["replay/current_logprobs_diff"] = "token"
        if full_vocab_mode:
            weights["opd/full_vocab_kl"] = "token"
            weights["opd/full_vocab_size"] = None
        if routing_replay_diagnostics is not None:
            for layer_id, target_count, applied_count in zip(
                routing_replay_layer_ids.tolist(),
                routing_replay_diagnostics[0].tolist(),
                routing_replay_diagnostics[1].tolist(),
            ):
                prefix = f"routing_replay/layer_{layer_id}"
                metrics[f"{prefix}/target_tokens"] = target_count
                metrics[f"{prefix}/applied_tokens"] = applied_count
                weights[f"{prefix}/target_tokens"] = None
                weights[f"{prefix}/applied_tokens"] = None
        if entropy_loss is not None:
            metrics["entropy_loss"] = entropy_loss.detach()
            weights["entropy_loss"] = "token"

        # Action-token-weighted mean of the policy advantages. The aggregate is
        # near zero when batch whitening is enabled; otherwise it is the raw
        # policy-signal mean.
        metric_advantages = advantages.sum(dim=-1) if candidate_mode else advantages
        metrics["advantage_mean"] = masked_mean(metric_advantages, loss_mask).detach()
        weights["advantage_mean"] = "token"

        metrics["actor_lr"] = self.actor_scheduler.get_last_lr()[0]
        weights["actor_lr"] = None
        # grad_norm is meaningful only on the optimizer-step microbatch, where
        # .grad is the fully reduced batch gradient.
        if is_optimizer_step:
            # True clip-time norm of the accumulated gradient. Normalization now
            # comes from the global token denominator (whole optimizer-step
            # batch), not a /accum factor, so after accumulation .grad is already
            # the correctly normalized batch gradient. This matches the value
            # clipped against max_norm and the grad_norm convention on wandb.
            metrics["actor_grad_norm"] = self.strategy.get_grad_norm(self.actor)
            weights["actor_grad_norm"] = None

        for k, v in experience.info.items():
            if isinstance(v, torch.Tensor):
                if v.dim() > 0 and v.shape[0] == action_mask.shape[0]:
                    v = v[real_sample_mask]
                metrics[k] = v
                weights[k] = "token" if v.dim() == 0 else "sample"
            elif isinstance(v, list):
                metrics[k] = torch.tensor(v, dtype=torch.float)[real_sample_mask.cpu()]
                weights[k] = "sample"

        for f in fields(Experience):
            if f.name in {"rewards", "scores", "dp_padding"} or not Experience.is_episode_tensor_field(f.name):
                continue
            value = getattr(experience, f.name)
            if isinstance(value, torch.Tensor) and f.name not in metrics:
                metrics[f.name] = value[real_sample_mask]
                weights[f.name] = "sample"

        if getattr(self, "_entropy_totals", None) is not None:
            entropy = model_output.generation_entropy[:, -action_mask.shape[1] :]
            entropy_mask = action_mask.bool() & real_sample_mask[:, None]
            self._entropy_totals[0].add_(torch.where(entropy_mask, entropy, 0.0).sum(dtype=torch.float64))
            self._entropy_totals[1].add_(entropy_mask.sum())

        return {
            "metrics": metrics,
            "weights": weights,
            "num_samples": float(real_sample_mask.sum().item()),
            "num_action_tokens": float(loss_mask.sum().item()),
        }

    def broadcast_to_vllm(self):
        torch.cuda.empty_cache()
        # FSDP2/AutoModel: `actor.model` is the FSDP2-wrapped HF model directly
        # (no DS-engine `.module` indirection); params are DTensors when sharded.
        model = self.actor.model

        from torch.distributed.tensor import DTensor

        ep_size = getattr(self.strategy.args.fsdp, "ep_size", 1) or 1
        visual_encoder_frozen = bool(
            getattr(self.strategy.args.actor, "freeze_visual_encoder", False)
            or (
                getattr(self.actor, "is_vlm", False)
                and getattr(self.strategy.args.fsdp, "cp_size", 1) > 1
            )
        )
        model_config = getattr(model, "config", None)

        # Pack many small per-tensor broadcasts into large batched broadcasts.
        # Inspired by vLLM's `vllm.distributed.weight_transfer.packed_tensor`
        # — same idea, simplified (no double-buffer streams) since FSDP
        # `gather_full_param` already serializes on the default stream so
        # overlap gain is small. Cuts a 30B+ MoE refit from thousands of
        # RPC+broadcast pairs to ~tens.
        #
        # Only trainer rank 0 holds `_model_update_group`; non-rank-0 ranks
        # still call `gather_full_param` (an FSDP collective) but drop the
        # gathered tensor immediately — no point staging the batch on every rank.
        is_rank0 = torch.distributed.get_rank() == 0
        # --train.check_weight_update_equal: rank 0 arms the check, evaluated after the last flush.
        check_weight_update = is_rank0 and getattr(self.strategy.args.train, "check_weight_update_equal", False)
        if check_weight_update:
            ray.get([engine.reset_weight_update_check.remote() for engine in self.vllm_engines])
        if is_rank0:
            ray.get([engine.begin_layerwise_reload.remote() for engine in self.vllm_engines])
        # 512 MiB flushes, matching slime's `--update-weight-buffer-size` default
        # (512 * 1024**2). vLLM runs at high gpu_memory_utilization (~0.9-0.95) with
        # little free VRAM, and the receiver allocates a contiguous
        # `torch.empty(sum(sizes))` per flush — the old 1 GiB batch OOMed the engine.
        packed_threshold_bytes = 512 * 1024**2  # 512 MiB (slime default)

        pending_metas: list[tuple[str, torch.dtype, tuple[int, ...]]] = []
        pending_tensors: list[torch.Tensor] = []
        pending_bytes = 0

        def _flush():
            nonlocal pending_bytes
            if not pending_metas:
                return
            refs = [engine.update_weights_packed.remote(pending_metas) for engine in self.vllm_engines]
            flat = torch.cat([t.view(torch.uint8).view(-1) for t in pending_tensors], dim=0)
            self._model_update_group.broadcast(flat, src=0, stream=torch.cuda.current_stream())
            # Keep the source buffer alive until NCCL has finished reading it.
            torch.cuda.synchronize()
            ray.get(refs)
            del flat
            pending_metas.clear()
            pending_tensors.clear()
            pending_bytes = 0

        state_items = sorted(
            model.state_dict().items(),
            key=lambda item: (
                int(item[0].split(".layers.", 1)[1].split(".", 1)[0])
                if ".layers." in item[0]
                and item[0].split(".layers.", 1)[1].split(".", 1)[0].isdigit()
                else -1,
                item[0],
            ),
        )
        for name, tensor in state_items:
            # Refit EVERY state_dict entry (each converted to HF names below). vLLM's
            # load_weights matches by name and ignores what it doesn't have, so the
            # "which weights to accept" decision lives on the vLLM side. We deliberately
            # do NOT pre-filter by a named_parameters requires_grad map: its FQNs differ
            # from state_dict's (custom-AutoModel / FSDP naming), so that filter silently
            # skipped ~all trained weights and left vLLM stuck on the base checkpoint
            # (vllm_kl then grew with training as the actor drifted from the stale engine).
            # Skip TE `_extra_state` (fp8 amax bookkeeping — a uint8 tensor in recent
            # TE, a BytesIO in older) and any other non-tensor. It is never a real
            # weight and vLLM has no param for it; the HF adapter drops it via
            # `exclude_key_regex` anyway (NeMo-RL relies on that same regex). Skip it
            # here so a tensor-valued `_extra_state` can't trip the expert guard below.
            if not torch.is_tensor(tensor) or name.endswith("_extra_state"):
                continue

            # EP-sharded experts must be DTensors so `gather_full_param`'s
            # `full_tensor()` collects every expert across the EP mesh. The
            # default torch_mm experts (GroupedExperts + ExpertParallel) are
            # DTensors, so this holds; but the TE GroupedLinear layout
            # (BackendConfig experts="te") keeps only this rank's local experts
            # as plain tensors, which would silently broadcast just rank-0's
            # slice. The train and rollout engines must share this DTensor
            # invariant — enforce it loudly rather than let their policies diverge.
            if ep_size > 1 and "expert" in name and not isinstance(tensor, DTensor):
                raise RuntimeError(
                    f"Refit: expert weight {name!r} is not a DTensor under ep_size={ep_size}; "
                    "EP-sharded experts would not be gathered (only rank-0's experts reach "
                    "vLLM). Build the MoE with BackendConfig experts='torch_mm' (the default)."
                )

            # Collective; every rank participates.
            weight, _ = gather_full_param(tensor)
            if not is_rank0:
                del weight
                continue
            adapter = getattr(model, "state_dict_adapter", None)
            if adapter is None:
                hf_pairs = [(name, weight)]
            elif getattr(adapter, "convert_single_tensor_to_hf", None) is not None:
                hf_pairs = adapter.convert_single_tensor_to_hf(
                    name, weight, exclude_key_regex=r".*_extra_state.*", quantization=False
                )
            elif getattr(adapter, "to_hf", None) is not None:
                hf_pairs = list(adapter.to_hf({name: weight}, exclude_key_regex=r".*_extra_state.*").items())
            else:
                raise RuntimeError(
                    f"{type(model).__name__} uses an AutoModel state_dict_adapter without "
                    "`convert_single_tensor_to_hf`; vLLM refit cannot safely map this custom "
                    "weight layout to HuggingFace/vLLM names."
                )
            for hf_name, hf_weight in hf_pairs:
                if not torch.is_tensor(hf_weight) or not hf_weight.is_floating_point():
                    continue
                if visual_encoder_frozen and hf_name.startswith("model.visual."):
                    continue
                if _skip_tied_lm_head(model_config, hf_name):
                    continue  # redundant: vLLM gets the shared weight via embed_tokens
                # Dtype-faithful refit: keep each param in its native/compute dtype
                # instead of force-casting everything to a single `param_dtype`. vLLM's
                # `load_weights` casts each tensor to *that param's own* target dtype via
                # `param.data.copy_()`, so an fp32-kept weight (e.g. a fp32 MoE
                # router/gate) round-trips as fp32 rather than being silently
                # bf16-downcast (which previously corrupted routing). For bf16-target
                # params the final vLLM value is identical to the old forced-bf16 path
                # (the cast just happens on the receiver); the only cost is ~2x transfer
                # bytes for fp32 masters — negligible next to the broadcast lock-wait.
                hf_weight = hf_weight.to(
                    device=torch.device("cuda", torch.cuda.current_device()),
                    non_blocking=True,
                ).contiguous()
                nbytes = hf_weight.numel() * hf_weight.element_size()
                # slime's `_chunk_by_size`: flush the accumulated batch BEFORE adding a
                # weight that would take it to/over the buffer size, so each broadcast
                # buffer stays bounded (an oversized lone tensor forms its own batch). The
                # old post-append check let a big tensor land on an already-near-threshold
                # batch, ballooning the receiver's contiguous buffer and OOM-ing vLLM. The
                # trailing `_flush()` after the loop sends the final partial batch.
                if pending_bytes and pending_bytes + nbytes >= packed_threshold_bytes:
                    _flush()
                pending_metas.append((hf_name, hf_weight.dtype, tuple(hf_weight.shape)))
                pending_tensors.append(hf_weight)
                pending_bytes += nbytes
            del weight

        if is_rank0:
            _flush()
            ray.get([engine.end_layerwise_reload.remote() for engine in self.vllm_engines])

        if check_weight_update:
            reports = ray.get([engine.weight_update_report.remote() for engine in self.vllm_engines])
            report = {
                "missing": (
                    None
                    if any(item["missing"] is None for item in reports)
                    else [name for item in reports for name in item["missing"]]
                ),
                "workers": [
                    {**worker, "rank": f"engine {index}/rank {worker['rank']}"}
                    for index, item in enumerate(reports)
                    for worker in item["workers"]
                ],
            }
            logger.info(f"[check_weight_update] collected reports from {len(reports)} engines")
            unaddressed = report["missing"]
            if unaddressed is None:
                logger.warning(
                    "[check_weight_update] full name coverage is unavailable for this vLLM loader"
                )
            elif unaddressed:
                logger.warning(
                    f"[check_weight_update] {len(unaddressed)} vLLM weights were not assigned: "
                    f"{unaddressed[:10]}"
                )
            else:
                logger.info("[check_weight_update] the broadcast landed on every vLLM weight")

            unsupported_failures = []
            storage_failures = []
            payload_failures = []
            for worker in report["workers"]:
                unsupported_failures.extend(
                    f"worker {worker['rank']} {message}" for message in worker["unsupported"]
                )
                changed = []
                unchanged = []
                for destination in worker["destinations"]:
                    before = destination["before"]
                    after = destination["after"]
                    stable_fields = (
                        "shape",
                        "stride",
                        "dtype",
                        "storage_offset",
                        "data_ptr",
                        "storage_ptr",
                    )
                    unstable = [field for field in stable_fields if before[field] != after[field]]
                    if unstable:
                        storage_failures.append(
                            f"worker {worker['rank']} {destination['label']} changed {unstable}"
                        )
                    target = changed if before["sample"] != after["sample"] else unchanged
                    target.append(destination["label"])
                    comparison = destination.get("payload_comparison")
                    if comparison is not None:
                        logger.info(
                            f"[check_weight_update] worker {worker['rank']} router payload "
                            f"max_abs_diff={comparison['max_abs_diff']:.6e} "
                            f"exact={comparison['exact']} allclose={comparison['allclose']} "
                            f"payload_dtype={comparison['payload_dtype']} "
                            f"destination_dtype={comparison['destination_dtype']}"
                        )
                        if not comparison["allclose"]:
                            payload_failures.append(
                                f"worker {worker['rank']} max_abs_diff={comparison['max_abs_diff']:.6e}"
                            )
                logger.info(
                    f"[check_weight_update] worker {worker['rank']} stable destinations sampled "
                    f"changed={changed}, unchanged={unchanged}"
                )
            if unsupported_failures:
                raise RuntimeError(
                    "vLLM refit destination audit is unsupported: "
                    + "; ".join(unsupported_failures)
                )
            if payload_failures:
                raise RuntimeError(
                    "vLLM refit router payload differs from its destination: "
                    + "; ".join(payload_failures)
                )
            if storage_failures:
                raise RuntimeError(
                    "CUDA Graph refit replaced or reshaped captured vLLM destination storage: "
                    + "; ".join(storage_failures)
                )
            logger.info("[check_weight_update] audited destinations and payloads verified")

        torch.cuda.empty_cache()
        torch_dist_barrier_and_cuda_sync()


@ray.remote(num_gpus=1)
class PolicyModelActor(BaseModelActor):
    def init_model_from_pretrained(self, strategy: FsdpStrategy, pretrain, max_steps=None, vllm_engines=None,
                                   defer_vllm_sync=False):
        if defer_vllm_sync:
            import time
            print(f"[parallel-model] init_start rank={self._rank} time={time.time()} "
                  f"gpu_ids={ray.get_gpu_ids()}", flush=True)
        args = strategy.args
        self.save_hf_ckpt = args.ckpt.save_hf
        self.vllm_engines = vllm_engines
        self.max_steps = max_steps

        # Only set NCCL_CUMEM_ENABLE=0 on vLLM < 0.16; on >= 0.16 it causes
        # ncclCommInitRank to fail ("unhandled cuda error") under NCCL 2.27+.
        if getattr(args.vllm, "sync_backend", "nccl") == "nccl":
            import vllm
            from packaging import version as pkg_version

            if pkg_version.parse(vllm.__version__) < pkg_version.parse("0.16"):
                os.environ["NCCL_CUMEM_ENABLE"] = "0"

        self._setup_distributed(strategy)

        actor = Actor(
            pretrain,
            attn_implementation=strategy.args.fsdp.attn_implementation,
            param_dtype=strategy.args.fsdp.param_dtype,
            device_mesh=strategy.device_mesh,
            moe_mesh=strategy.moe_mesh,
            distributed_config=strategy.distributed_config,
            moe_config=strategy.moe_config,
            activation_checkpointing=args.actor.gradient_checkpoint,
            activation_offload=getattr(args.fsdp, "activation_offload", False),
            packing_samples=strategy.args.fsdp.packing_samples,
            temperature=strategy.args.rollout.temperature,
            freeze_visual_encoder=getattr(strategy.args.actor, "freeze_visual_encoder", False),
            freeze_moe_router=getattr(strategy.args.actor, "freeze_moe_router", False),
            use_fp32_master_weights=strategy.master_param_dtype == "fp32",
            moe_aux_loss_coef=args.actor.aux_loss_coef,
            routing_replay=getattr(args.train, "routing_replay", False),
            routing_replay_diagnostics=getattr(args.train, "routing_replay_diagnostics", False),
        )
        teacher_head = None
        if getattr(args.algo.advantage, "opd_mode", "sampled") == "full_vocab_reverse_kl":
            ref_path = args.ref.model_name_or_path or pretrain
            if os.path.abspath(ref_path) != os.path.abspath(pretrain):
                raise RuntimeError("full-vocab OPD currently requires actor and reference checkpoints to match")
            teacher_head, _ = gather_full_param(actor.model.lm_head.weight)
            teacher_head = teacher_head.detach().to("cpu", dtype=torch.bfloat16)
            teacher_head.requires_grad_(False)

        if vllm_engines is not None:
            adapter = getattr(actor.model, "state_dict_adapter", None)
            if (
                adapter is not None
                and getattr(adapter, "convert_single_tensor_to_hf", None) is None
                and getattr(adapter, "to_hf", None) is None
            ):
                raise RuntimeError(
                    f"{type(actor.model).__name__} uses an AutoModel state_dict_adapter without "
                    "`convert_single_tensor_to_hf`; vLLM refit cannot safely map this custom "
                    "weight layout to HuggingFace/vLLM names."
                )
        strategy.print(actor)

        # configure tokenizer
        tokenizer_path = getattr(strategy.args.data, "tokenizer_name_or_path", None) or pretrain
        self.tokenizer = get_tokenizer(
            tokenizer_path,
            actor.model,
            "left",
            use_fast=not strategy.args.data.disable_fast_tokenizer,
        )

        actor_cfg = {
            "optim": args.actor.optim,
            "muon": vars(args.actor.muon),
            "adam": vars(args.actor.adam),
            "lr_scheduler": args.actor.lr_scheduler,
            "lr_warmup_ratio": args.actor.lr_warmup_ratio,
            "min_lr_ratio": args.actor.min_lr_ratio,
            "max_norm": args.actor.max_norm,
            "scheduler_steps": max_steps,
        }
        self.actor, self.actor_optim, self.actor_scheduler = strategy.prepare((actor, actor_cfg))
        self._opd_teacher_lm_head = teacher_head.to("cpu", dtype=torch.bfloat16) if teacher_head is not None else None

        # load checkpoint
        self.checkpoint_states = {}
        load_root = getattr(args.ckpt, "load_path", None) or args.ckpt.path
        ckpt_path = os.path.join(load_root, "_actor")
        if args.ckpt.load_enable and args.actor.loss_mode == "dppo" and not os.path.exists(ckpt_path):
            raise ValueError(f"FrogNano checkpoint path does not exist: {ckpt_path}")
        if args.ckpt.load_enable and os.path.exists(ckpt_path):
            strategy.print(f"Loading the checkpoint: {ckpt_path}")
            # LOAD_MODEL_ONLY=1: skip optim/scheduler state to allow switching optimizer kinds
            # (e.g. Adam ckpt → Muon resume). LambdaLR's strict-zip on get_lr breaks when
            # base_lrs (loaded, 1 entry for Adam) mismatches lr_lambdas (fresh, 4 entries for Muon).
            new_climb = getattr(args.ckpt, "load_weights_only", False)
            model_only = new_climb or os.environ.get("LOAD_MODEL_ONLY", "0") == "1"
            if new_climb:
                from molt.trainer.algorithm.frognano import capture_rng_state, restore_rng_state

                fresh_rng = capture_rng_state()
            loaded_path, states = strategy.load_ckpt(
                self.actor.model,
                ckpt_path,
                optimizer=None if model_only else self.actor_optim,
                scheduler=None if model_only else self.actor_scheduler,
            )
            if getattr(args.actor, "loss_mode", "ppo") == "dppo" and loaded_path is None:
                raise ValueError("No complete FrogNano checkpoint found at the requested load path")
            if new_climb:
                restore_rng_state(fresh_rng)
                states = {}
            self.checkpoint_states = states

        # configure Trainer
        self.trainer = PolicyTrainer(
            strategy,
            self.actor,
            actor_optim=self.actor_optim,
            actor_scheduler=self.actor_scheduler,
            micro_train_batch_size=args.train.micro_batch_size,
            tokenizer=self.tokenizer,
            vllm_engines=self.vllm_engines,
            defer_vllm_sync=defer_vllm_sync,
        )
        self.trainer._opd_teacher_lm_head = self._opd_teacher_lm_head
        self._offload_enabled = bool(getattr(args.actor, "offload", False))
        self._offloaded = False
        if defer_vllm_sync:
            print(f"[parallel-model] init_end rank={self._rank} time={time.time()}", flush=True)

    def connect_vllm(self):
        self.trainer.connect_vllm()

    @torch.no_grad()
    def offload(self) -> None:
        if not self._offload_enabled or self._offloaded:
            return
        torch.cuda.synchronize()
        self.actor.model.cpu()
        self._offloaded = True
        torch.cuda.empty_cache()

    @torch.no_grad()
    def backload(self) -> None:
        if not self._offload_enabled or not self._offloaded:
            return
        torch.cuda.empty_cache()
        self.actor.model.to(torch.cuda.current_device())
        self._offloaded = False
        torch.cuda.synchronize()

    def fit(self, kl_ctl: float = 0, train: bool = True, global_step: int | None = None):
        """Train actor model with the replay buffer.

        ``train=False`` (critic warmup / actor freeze) skips the policy update but
        still drains the replay buffer, so it does not accumulate across the frozen
        steps while the critic keeps training on the same rollouts.
        """
        self.backload()
        torch.cuda.empty_cache()
        status = {}
        entropy_enabled = bool(getattr(self.strategy.args.actor, "log_entropy", False))
        if entropy_enabled and global_step is None:
            raise ValueError("Entropy logging requires the controller's restored global_step")
        self.trainer._log_entropy_this_step = bool(
            train and entropy_enabled and (global_step + 1) % self.strategy.args.actor.entropy_log_steps == 0
        )
        if train:
            self.actor.train()
            self.trainer._policy_update_step += 1
            status = self.trainer.policy_train(kl_ctl)
        self.trainer.replay_buffer.clear()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        return status

    def export_hf_model(self, output_dir=None, checkpoint_tag=None, eval_pin=False):
        """Export HF safetensors to a final/explicit directory or a versioned step.

        This is NOT a resumable checkpoint — for that, see ``save_checkpoint``
        (DCP rolling save). Versioned exports use HF checkpoint retention.
        """
        self.backload()
        args = self.strategy.args
        if checkpoint_tag is not None:
            hf_root = os.path.join(args.ckpt.path, "_hf")
            output_dir = os.path.join(hf_root, checkpoint_tag)
            from molt.trainer.async_eval import checkpoint_pinned
            blocked = [(checkpoint_pinned(output_dir) or
                        (eval_pin and os.path.isfile(os.path.join(output_dir, 'config.json'))))
                       if self.strategy.is_rank_0() else False]
            if torch.distributed.is_initialized():
                torch.distributed.broadcast_object_list(blocked, src=0)
            if blocked[0]:
                raise RuntimeError(f'Refusing to overwrite an eval-owned HF snapshot: {output_dir}')

        self.strategy.save_model(
            self.actor,
            self.tokenizer,
            output_dir if output_dir is not None else args.ckpt.output_dir,
        )
        if checkpoint_tag is not None:
            if eval_pin and self.strategy.is_rank_0():
                from molt.trainer.async_eval import pin_checkpoint
                pin_checkpoint(output_dir, args.eval.async_dir)
            self.strategy.prune_checkpoints(hf_root, checkpoint_tag, args.ckpt.max_num, args.ckpt.max_mem)

    def forward(self, experience) -> torch.Tensor:
        """Old actor action log-probs for one rollout Experience — the old log-probs used off-policy
        and the student side of the KL-as-reward path (on_policy_distill / reinforce-KL). reload()
        first fetches the sample's heavy tensors (token ids / images / routing) from the producing
        runner's shared-memory store — they reach this rank straight from the runner, never through
        the controller. Called per sample by execute_batch; the controller attaches the result as
        action_log_probs."""
        self.backload()
        experience = experience.reload()
        device = torch.cuda.current_device()

        # VLM: merge pre-processed multimodal inputs.
        mm_inputs = {}
        if experience.mm_train_inputs and getattr(self.actor, "is_vlm", False):
            mm_inputs = merge_mm_train_inputs(experience.mm_train_inputs, device)

        routed_experts = experience.routed_experts
        self.actor.eval()
        with torch.no_grad():
            output = self.actor(
                experience.sequences.to(device),
                experience.action_mask.to(device),
                experience.attention_mask.to(device),
                # R3: replay rollout routing so old picks the same experts as training.
                routed_experts=routed_experts.to(device) if routed_experts is not None else None,
                **mm_inputs,
            )
        self.actor.train()  # reset model state
        return output["action_log_probs"].to("cpu")

    def collect_opd_support(self, experience) -> Experience | None:
        """Attach the student's exact action-only top-k support without returning K-wide tensors."""
        self.backload()
        experience = experience.reload()
        device = torch.cuda.current_device()
        mm_inputs = {}
        if experience.mm_train_inputs and getattr(self.actor, "is_vlm", False):
            mm_inputs = merge_mm_train_inputs(experience.mm_train_inputs, device)

        self.actor.eval()
        try:
            with torch.no_grad():
                output = self.actor(
                    experience.sequences.to(device),
                    experience.action_mask.to(device),
                    experience.attention_mask.to(device),
                    routed_experts=(
                        experience.routed_experts.to(device)
                        if experience.routed_experts is not None
                        else None
                    ),
                    opd_top_k=self.strategy.args.algo.advantage.opd_top_k,
                    **mm_inputs,
                )
        finally:
            self.actor.train()

        experience.opd_topk_ids = output["opd_topk_ids"].to("cpu")
        experience.opd_topk_log_probs = output["opd_topk_log_probs"].to("cpu")
        if self._rank % get_model_parallel_size(self.strategy.args) == 0:
            return experience.offload()
        return None

    def broadcast_to_vllm(self):
        self.backload()
        self.trainer.broadcast_to_vllm()
        self.offload()

    def get_checkpoint_states(self):
        return self.checkpoint_states

    def append(self, experience: Experience):
        # reload() fetches the sample's heavy tensors (images / token ids / routing) from the
        # producing runner's shared-memory store — they reach this rank straight from the runner,
        # never through the controller. A no-op for an already-local experience.
        self.trainer.replay_buffer.append(experience.reload())

    def save_checkpoint(self, tag, client_states=None, metric_value=None, metric_key=None):
        self.backload()
        args = self.strategy.args
        client_states = client_states or {}
        self.strategy.save_ckpt(
            self.actor.model,
            os.path.join(args.ckpt.path, "_actor"),
            tag,
            args.ckpt.dcp_max_num,
            args.ckpt.max_mem,
            client_states,
            metric_value=metric_value,
            metric_key=metric_key,
            optimizer=self.actor_optim,
            scheduler=self.actor_scheduler,
        )
        if self.save_hf_ckpt:
            # Versioned HF export mirrors the DCP layout (_actor/<tag>) and gets its own
            # recency pruning, so save_hf can run every step without unbounded disk growth.
            hf_root = os.path.join(args.ckpt.path, "_hf")
            self.strategy.save_model(self.actor, self.tokenizer, os.path.join(hf_root, tag))
            self.strategy.prune_checkpoints(hf_root, tag, args.ckpt.max_num, args.ckpt.max_mem)
        torch_dist_barrier_and_cuda_sync()
