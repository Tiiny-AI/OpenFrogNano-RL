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

from typing import Optional, Union

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor


def resolve_ac_mode(value: Union[bool, str, None]) -> Union[bool, str]:
    """Normalize the gradient_checkpoint CLI value into AutoModel's
    ActivationCheckpointingMode (``bool | "selective"``).

    The flag is ``nargs="?"`` with ``const="full"``: a bare
    ``--…gradient_checkpoint`` -> ``"full"``, or an explicit mode string.
    ``"full"``/``"true"`` -> ``True`` (full-block AC, the value every
    AutoModel MoE/deepep recipe uses), ``"selective"`` -> per-op AC, and
    falsy words -> ``False``. Used by BOTH the MoE path (actor.py ->
    DistributedSetup) and the dense/HF path (strategy.py -> FSDP2Config) so they
    never disagree on the AC mode.
    """
    if isinstance(value, str):
        v = value.strip().lower()
        if v == "selective":
            return "selective"
        return v not in ("", "false", "none", "off", "0")
    return bool(value)


def compute_approx_kl(
    log_probs: torch.Tensor,
    log_probs_base: torch.Tensor,
    kl_estimator: str = "k1",
) -> torch.Tensor:
    """
    Compute the approximate KL divergence between two distributions.
    Schulman blog: http://joschu.net/blog/kl-approx.html

    Args:
        log_probs: Log probabilities of the new distribution.
        log_probs_base: Log probabilities of the base distribution.
    """

    log_ratio = torch.nan_to_num(
        log_probs.float() - log_probs_base.float(),
        nan=0.0,
        posinf=30.0,
        neginf=-30.0,
    )

    if kl_estimator == "k1":
        # Keep the signed p - q log-ratio objective-neutral. Consumers decide whether
        # and how to clip it; sampled OPD clips the negated reward after collection.
        return log_ratio

    if kl_estimator == "k2":
        # Non-negative KL approximation: (p - q)^2 / 2
        # http://joschu.net/blog/kl-approx.html
        # Approximately equivalent to one-step KL penalty with k1
        # used in https://arxiv.org/pdf/2310.10505.
        log_ratio = log_ratio**2 / 2.0
    elif kl_estimator == "k3":
        # Non-negative KL approximation: exp(q - p) - 1 - (q - p)
        # http://joschu.net/blog/kl-approx.html
        log_ratio = (-log_ratio).exp() - 1 + log_ratio
    else:
        raise ValueError(f"Unknown kl_estimator: {kl_estimator}")

    return log_ratio.clamp(min=-10, max=10)


def log_probs_from_logits(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    batch_dim = logits.shape[:-1]
    last_dim = logits.shape[-1]
    flat_logits = logits.reshape(-1, last_dim)
    flat_labels = labels.reshape(-1)

    # Both paths below scale at fp32, never on a bf16 input: rounding the quotient back to bf16
    # costs ~1 ULP per logit on top of the logits' own quantization. Non-inplace — callers keep
    # the tensor in `output["logits"]` for the entropy path.
    #
    # Fast path: fused triton CE kernel only supports fp32/fp64.
    # https://github.com/OpenRLHF/OpenRLHF/pull/718#issuecomment-2641081881
    if logits.dtype in [torch.float32, torch.float64]:
        try:
            from flash_attn.ops.triton.cross_entropy import cross_entropy_loss

            scaled = flat_logits / temperature if temperature != 1.0 else flat_logits
            output = cross_entropy_loss(scaled, flat_labels)
            return (-output[0]).view(*batch_dim)
        except ImportError:
            pass

    # Chunked fp32 logsumexp+gather. Bounds peak memory at
    # chunk_size * vocab * 4 bytes (256 * 152K * 4 ≈ 156 MiB) and avoids the
    # [B*S, V] fp32 spike that OOMs at long sequences with large vocab models
    # like Qwen3.6 (152K vocab) when callers pass bf16 logits. Empirically a
    # 1024 chunk OOMs on 80GB H100 once optimizer+activations are loaded.
    n_rows = flat_logits.shape[0]
    out = torch.empty(n_rows, device=logits.device, dtype=torch.float32)
    chunk_size = 256
    for s_idx in range(0, n_rows, chunk_size):
        end_idx = min(s_idx + chunk_size, n_rows)
        chunk = flat_logits[s_idx:end_idx].float()
        if temperature != 1.0:
            chunk = chunk / temperature
        gathered = chunk.gather(dim=-1, index=flat_labels[s_idx:end_idx].unsqueeze(-1)).squeeze(-1)
        lse = torch.logsumexp(chunk, dim=-1)
        out[s_idx:end_idx] = gathered - lse
    return out.view(*batch_dim)


# Adapted from Liger-Kernel's chunked selective-logprob implementation,
# Copyright 2024 LinkedIn Corporation, BSD-2-Clause; see THIRD_PARTY_NOTICES.md.
@torch.compile(fullgraph=True)
def _entropy_shifted_moment(logits, probabilities, maximum):
    """Fuse the monitoring-only reduction without a tile-sized temporary."""
    return (probabilities * (logits - maximum[:, None])).sum(-1)


def _presence_first_positions(targets, turn_ids, vocab_size):
    batch, length = turn_ids.shape
    # Turn IDs are local to a trajectory. ID zero is reserved for observations
    # and padding and never supplies a generated token to the first-position table.
    offsets = torch.arange(batch, device=turn_ids.device).unsqueeze(1) * length
    keys = (turn_ids.long() + offsets).masked_fill(turn_ids == 0, -1).flatten()
    requests, row_requests = torch.unique(keys, return_inverse=True)
    sentinel = keys.numel()
    positions = torch.arange(sentinel, device=turn_ids.device, dtype=torch.int32)
    positions.masked_fill_(keys < 0, sentinel)
    first = torch.full((requests.numel(), vocab_size), sentinel, device=turn_ids.device, dtype=torch.int32)
    index = row_requests * vocab_size + targets.flatten().long()
    first.flatten().scatter_reduce_(0, index, positions, reduce="amin")
    return first, row_requests


def _apply_presence_penalty(logits, first, requests, seq_start, seq_end, vocab_start, vocab_end, penalty):
    earlier = first[:, vocab_start:vocab_end].index_select(0, requests[seq_start:seq_end])
    positions = torch.arange(seq_start, seq_end, device=logits.device, dtype=earlier.dtype)
    return logits.add_(earlier < positions[:, None], alpha=-penalty)


class _ChunkedSelectiveLogProbs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, bias, temperature, seq_chunk_size, vocab_chunk_size,
                return_entropy=False, presence_penalty=0.0, first=None, requests=None):
        n_rows, n_targets = targets.shape
        vocab_size = weight.shape[0]
        inv_temperature = 1.0 / temperature
        scaled_penalty = presence_penalty * inv_temperature
        log_probs = torch.empty((n_rows, n_targets), device=hidden.device, dtype=torch.float32)
        log_z = torch.empty(n_rows, device=hidden.device, dtype=torch.float32)
        if return_entropy:
            entropy = torch.empty_like(log_z)

        for seq_start in range(0, n_rows, seq_chunk_size):
            seq_end = min(seq_start + seq_chunk_size, n_rows)
            hidden_chunk = hidden[seq_start:seq_end]
            targets_chunk = targets[seq_start:seq_end]
            max_logit = torch.full((seq_end - seq_start,), float("-inf"), device=hidden.device)
            sum_exp = torch.zeros_like(max_logit)
            if return_entropy:
                moment = torch.zeros_like(max_logit)
                entropy_max, entropy_sum = max_logit, sum_exp
            target_logit = torch.zeros_like(targets_chunk, dtype=torch.float32)

            for vocab_start in range(0, vocab_size, vocab_chunk_size):
                vocab_end = min(vocab_start + vocab_chunk_size, vocab_size)
                weight_chunk = weight[vocab_start:vocab_end]
                logits = (hidden_chunk @ weight_chunk.to(hidden.dtype).t()).float()
                if bias is not None:
                    logits.add_(bias[vocab_start:vocab_end].float())
                logits.mul_(inv_temperature)

                if return_entropy:
                    # Entropy monitoring retains the raw policy distribution.
                    new_entropy_max = torch.maximum(entropy_max, logits.amax(dim=-1))
                    scale = torch.exp(entropy_max - new_entropy_max)
                    shift = torch.where(entropy_sum > 0, entropy_max - new_entropy_max, 0.0)
                    moment = scale * (moment + shift * entropy_sum)
                    entropy_sum = entropy_sum * scale
                    probabilities = torch.exp(logits - new_entropy_max.unsqueeze(-1))
                    entropy_sum.add_(probabilities.sum(dim=-1))
                    moment.add_(_entropy_shifted_moment(logits, probabilities, new_entropy_max))
                    del probabilities
                    entropy_max = new_entropy_max
                if first is not None:
                    _apply_presence_penalty(
                        logits, first, requests, seq_start, seq_end, vocab_start, vocab_end, scaled_penalty
                    )
                if not return_entropy or first is not None:
                    new_max = torch.maximum(max_logit, logits.amax(dim=-1))
                    sum_exp = sum_exp * torch.exp(max_logit - new_max)
                    sum_exp.add_(torch.exp(logits - new_max.unsqueeze(-1)).sum(dim=-1))
                    max_logit = new_max
                else:
                    max_logit, sum_exp = entropy_max, entropy_sum

                in_chunk = (targets_chunk >= vocab_start) & (targets_chunk < vocab_end)
                local_targets = (targets_chunk - vocab_start).clamp(0, vocab_end - vocab_start - 1)
                target_logit.add_(logits.gather(1, local_targets) * in_chunk)

            chunk_log_z = max_logit + sum_exp.log()
            if return_entropy:
                entropy[seq_start:seq_end] = entropy_sum.log() - moment / entropy_sum
            log_z[seq_start:seq_end] = chunk_log_z
            log_probs[seq_start:seq_end] = target_logit - chunk_log_z.unsqueeze(-1)

        saved_bias = bias if bias is not None else hidden.new_empty(0)
        ctx.save_for_backward(hidden, weight, targets, saved_bias, log_z, first, requests)
        ctx.has_bias = bias is not None
        ctx.temperature = temperature
        ctx.seq_chunk_size = seq_chunk_size
        ctx.vocab_chunk_size = vocab_chunk_size
        ctx.scaled_presence_penalty = scaled_penalty
        if return_entropy:
            ctx.mark_non_differentiable(entropy)
            return log_probs, entropy
        return log_probs

    @staticmethod
    def backward(ctx, grad_log_probs, grad_entropy=None):
        hidden, weight, targets, bias, log_z, first, requests = ctx.saved_tensors
        inv_temperature = 1.0 / ctx.temperature
        grad_hidden = torch.zeros(hidden.shape, device=hidden.device, dtype=torch.float32)
        grad_weight = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
        grad_bias = torch.zeros(weight.shape[0], device=weight.device, dtype=torch.float32) if ctx.has_bias else None
        grad_log_probs = grad_log_probs.float()

        for seq_start in range(0, hidden.shape[0], ctx.seq_chunk_size):
            seq_end = min(seq_start + ctx.seq_chunk_size, hidden.shape[0])
            hidden_chunk = hidden[seq_start:seq_end]
            targets_chunk = targets[seq_start:seq_end]
            upstream = grad_log_probs[seq_start:seq_end]
            total_upstream = upstream.sum(dim=-1)
            chunk_log_z = log_z[seq_start:seq_end]

            for vocab_start in range(0, weight.shape[0], ctx.vocab_chunk_size):
                vocab_end = min(vocab_start + ctx.vocab_chunk_size, weight.shape[0])
                weight_chunk = weight[vocab_start:vocab_end]
                logits = (hidden_chunk @ weight_chunk.to(hidden.dtype).t()).float()
                if ctx.has_bias:
                    logits.add_(bias[vocab_start:vocab_end].float())
                logits.mul_(inv_temperature)
                if first is not None:
                    _apply_presence_penalty(
                        logits, first, requests, seq_start, seq_end, vocab_start, vocab_end, ctx.scaled_presence_penalty
                    )

                grad_logits = -total_upstream.unsqueeze(-1) * torch.exp(logits - chunk_log_z.unsqueeze(-1))
                in_chunk = (targets_chunk >= vocab_start) & (targets_chunk < vocab_end)
                local_targets = (targets_chunk - vocab_start).clamp(0, vocab_end - vocab_start - 1)
                grad_logits.scatter_add_(1, local_targets, upstream * in_chunk)
                grad_logits.mul_(inv_temperature)

                grad_hidden[seq_start:seq_end].add_(grad_logits @ weight_chunk.float())
                chunk_grad = grad_logits.t() @ hidden_chunk.float()
                grad_weight[vocab_start:vocab_end].add_(chunk_grad.float())
                if ctx.has_bias:
                    grad_bias[vocab_start:vocab_end].add_(grad_logits.sum(dim=0))

        gradients = (
            grad_hidden.to(hidden.dtype),
            grad_weight.to(weight.dtype),
            None,
            grad_bias.to(bias.dtype) if ctx.has_bias else None,
            None,
            None,
            None,
        )
        return gradients + (None,) * (len(ctx.needs_input_grad) - len(gradients))


def fused_selective_log_probs(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    seq_chunk_size: int = 2048,
    vocab_chunk_size: int = 4096,
    return_entropy: bool = False,
    presence_penalty: float = 0.0,
    presence_turn_ids: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Compute selected log-probs without full vocabulary logits.

    ``return_entropy`` additionally returns detached full-distribution entropy
    with shape [B, S], using the original temperature-scaled logits.
    For presence penalty, a positive turn ID identifies the generated tokens
    of one request on the same prediction axis as the realized targets.
    """
    if hidden_states.ndim != 3 or weight.ndim != 2:
        raise ValueError(
            f"expected hidden [B,S,H] and weight [V,H]; got "
            f"{tuple(hidden_states.shape)}, {tuple(weight.shape)}"
        )
    if hidden_states.shape[-1] != weight.shape[-1]:
        raise ValueError(f"hidden size {hidden_states.shape[-1]} != LM-head size {weight.shape[-1]}")
    if bias is not None and bias.numel() == 0:
        bias = None
    if bias is not None and bias.shape != weight.shape[:1]:
        raise ValueError(f"bias shape {tuple(bias.shape)} != {(weight.shape[0],)}")
    if temperature <= 0 or seq_chunk_size <= 0 or vocab_chunk_size <= 0:
        raise ValueError("temperature and chunk sizes must be positive")
    expected_prefix = hidden_states.shape[:-1]
    if targets.shape != expected_prefix and targets.shape[:-1] != expected_prefix:
        raise ValueError(
            f"expected targets {tuple(expected_prefix)} or {tuple(expected_prefix)}+[K]; got "
            f"{tuple(targets.shape)}"
        )
    if targets.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"targets must be integer token ids, got {targets.dtype}")
    if targets.numel() and (targets.min() < 0 or targets.max() >= weight.shape[0]):
        raise ValueError(f"targets must be within [0, {weight.shape[0]})")

    single_target = targets.shape == expected_prefix
    first, requests = None, None
    if presence_penalty:
        if not single_target or presence_turn_ids is None or presence_turn_ids.shape != expected_prefix:
            raise ValueError("Presence penalty requires one realized target and a turn ID per position")
        first, requests = _presence_first_positions(targets, presence_turn_ids, weight.shape[0])
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_targets = targets.reshape(flat_hidden.shape[0], -1)
    flat_log_probs = _ChunkedSelectiveLogProbs.apply(
        flat_hidden,
        weight,
        flat_targets,
        bias,
        float(temperature),
        int(seq_chunk_size),
        int(vocab_chunk_size),
        bool(return_entropy),
        float(presence_penalty),
        first,
        requests,
    )
    if return_entropy:
        flat_log_probs, entropy = flat_log_probs
        return flat_log_probs.reshape(targets.shape), entropy.reshape(expected_prefix)
    return flat_log_probs.reshape(targets.shape if not single_target else expected_prefix)


class _ChunkedFullVocabReverseKL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        student_hidden,
        student_weight,
        teacher_hidden,
        teacher_weight,
        student_bias,
        teacher_bias,
        temperature,
        seq_chunk_size,
        vocab_chunk_size,
    ):
        n_rows = student_hidden.shape[0]
        vocab_size = student_weight.shape[0]
        inv_temperature = 1.0 / float(temperature)
        student_log_z = torch.empty(n_rows, device=student_hidden.device, dtype=torch.float32)
        teacher_log_z = torch.empty_like(student_log_z)

        for seq_start in range(0, n_rows, seq_chunk_size):
            seq_end = min(seq_start + seq_chunk_size, n_rows)
            student_chunk = student_hidden[seq_start:seq_end]
            teacher_chunk = teacher_hidden[seq_start:seq_end]
            student_max = torch.full((seq_end - seq_start,), float("-inf"), device=student_hidden.device)
            teacher_max = torch.full_like(student_max, float("-inf"))
            student_sum = torch.zeros_like(student_max)
            teacher_sum = torch.zeros_like(teacher_max)
            for vocab_start in range(0, vocab_size, vocab_chunk_size):
                vocab_end = min(vocab_start + vocab_chunk_size, vocab_size)
                student_weight_chunk = student_weight[vocab_start:vocab_end]
                student_logits = (student_chunk @ student_weight_chunk.to(student_chunk.dtype).t()).float()
                teacher_logits = (teacher_chunk @ teacher_weight[vocab_start:vocab_end].to(teacher_chunk.dtype).t()).float()
                if student_bias.numel():
                    student_logits.add_(student_bias[vocab_start:vocab_end].float())
                if teacher_bias.numel():
                    teacher_logits.add_(teacher_bias[vocab_start:vocab_end].float())
                student_logits.mul_(inv_temperature)
                teacher_logits.mul_(inv_temperature)
                student_chunk_max = student_logits.amax(dim=-1)
                teacher_chunk_max = teacher_logits.amax(dim=-1)
                new_student_max = torch.maximum(student_max, student_chunk_max)
                new_teacher_max = torch.maximum(teacher_max, teacher_chunk_max)
                student_sum = student_sum * torch.exp(student_max - new_student_max)
                teacher_sum = teacher_sum * torch.exp(teacher_max - new_teacher_max)
                student_sum.add_(torch.exp(student_logits - new_student_max.unsqueeze(-1)).sum(dim=-1))
                teacher_sum.add_(torch.exp(teacher_logits - new_teacher_max.unsqueeze(-1)).sum(dim=-1))
                student_max, teacher_max = new_student_max, new_teacher_max
            student_log_z[seq_start:seq_end] = student_max + student_sum.log()
            teacher_log_z[seq_start:seq_end] = teacher_max + teacher_sum.log()

        kl = torch.zeros(n_rows, device=student_hidden.device, dtype=torch.float32)
        for seq_start in range(0, n_rows, seq_chunk_size):
            seq_end = min(seq_start + seq_chunk_size, n_rows)
            student_chunk = student_hidden[seq_start:seq_end]
            teacher_chunk = teacher_hidden[seq_start:seq_end]
            for vocab_start in range(0, vocab_size, vocab_chunk_size):
                vocab_end = min(vocab_start + vocab_chunk_size, vocab_size)
                student_weight_chunk = student_weight[vocab_start:vocab_end]
                student_logits = (student_chunk @ student_weight_chunk.to(student_chunk.dtype).t()).float()
                teacher_logits = (teacher_chunk @ teacher_weight[vocab_start:vocab_end].to(teacher_chunk.dtype).t()).float()
                if student_bias.numel():
                    student_logits.add_(student_bias[vocab_start:vocab_end].float())
                if teacher_bias.numel():
                    teacher_logits.add_(teacher_bias[vocab_start:vocab_end].float())
                student_logits.mul_(inv_temperature)
                teacher_logits.mul_(inv_temperature)
                student_log_probs = student_logits - student_log_z[seq_start:seq_end].unsqueeze(-1)
                teacher_log_probs = teacher_logits - teacher_log_z[seq_start:seq_end].unsqueeze(-1)
                kl[seq_start:seq_end].add_((student_log_probs.exp() * (student_log_probs - teacher_log_probs)).sum(dim=-1))

        saved_student_bias = student_bias if student_bias.numel() else student_hidden.new_empty(0)
        saved_teacher_bias = teacher_bias if teacher_bias.numel() else teacher_hidden.new_empty(0)
        ctx.save_for_backward(
            student_hidden,
            student_weight,
            teacher_hidden,
            teacher_weight,
            saved_student_bias,
            saved_teacher_bias,
            student_log_z,
            teacher_log_z,
            kl,
        )
        ctx.has_student_bias = student_bias.numel() != 0
        ctx.temperature = float(temperature)
        ctx.seq_chunk_size = int(seq_chunk_size)
        ctx.vocab_chunk_size = int(vocab_chunk_size)
        return kl

    @staticmethod
    def backward(ctx, grad_kl):
        (
            student_hidden,
            student_weight,
            teacher_hidden,
            teacher_weight,
            student_bias,
            teacher_bias,
            student_log_z,
            teacher_log_z,
            kl,
        ) = ctx.saved_tensors
        inv_temperature = 1.0 / ctx.temperature
        grad_kl = grad_kl.float()
        grad_hidden = torch.zeros_like(student_hidden, dtype=torch.float32)
        grad_weight = torch.zeros_like(student_weight, dtype=torch.float32)
        grad_bias = torch.zeros_like(student_bias, dtype=torch.float32) if ctx.has_student_bias else None

        for seq_start in range(0, student_hidden.shape[0], ctx.seq_chunk_size):
            seq_end = min(seq_start + ctx.seq_chunk_size, student_hidden.shape[0])
            student_chunk = student_hidden[seq_start:seq_end]
            teacher_chunk = teacher_hidden[seq_start:seq_end]
            row_kl = kl[seq_start:seq_end]
            row_grad = grad_kl[seq_start:seq_end]
            for vocab_start in range(0, student_weight.shape[0], ctx.vocab_chunk_size):
                vocab_end = min(vocab_start + ctx.vocab_chunk_size, student_weight.shape[0])
                student_weight_chunk = student_weight[vocab_start:vocab_end]
                student_logits = (student_chunk @ student_weight_chunk.to(student_chunk.dtype).t()).float()
                teacher_logits = (teacher_chunk @ teacher_weight[vocab_start:vocab_end].to(teacher_chunk.dtype).t()).float()
                if ctx.has_student_bias:
                    student_logits.add_(student_bias[vocab_start:vocab_end].float())
                if teacher_bias.numel():
                    teacher_logits.add_(teacher_bias[vocab_start:vocab_end].float())
                student_logits.mul_(inv_temperature)
                teacher_logits.mul_(inv_temperature)
                student_log_probs = student_logits - student_log_z[seq_start:seq_end].unsqueeze(-1)
                teacher_log_probs = teacher_logits - teacher_log_z[seq_start:seq_end].unsqueeze(-1)
                probabilities = student_log_probs.exp()
                grad_logits = row_grad.unsqueeze(-1) * probabilities * (
                    student_log_probs - teacher_log_probs - row_kl.unsqueeze(-1)
                ) * inv_temperature
                grad_hidden[seq_start:seq_end].add_(grad_logits @ student_weight_chunk.float())
                chunk_grad = grad_logits.t() @ student_chunk.float()
                grad_weight[vocab_start:vocab_end].add_(chunk_grad.float())
                if ctx.has_student_bias:
                    grad_bias[vocab_start:vocab_end].add_(grad_logits.sum(dim=0))

        return (
            grad_hidden.to(student_hidden.dtype),
            grad_weight.to(student_weight.dtype),
            None,
            None,
            grad_bias.to(student_bias.dtype) if ctx.has_student_bias else None,
            None,
            None,
            None,
            None,
        )


def fused_full_vocab_reverse_kl(
    student_hidden_states: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_hidden_states: torch.Tensor,
    teacher_weight: torch.Tensor,
    student_bias: Optional[torch.Tensor] = None,
    teacher_bias: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    seq_chunk_size: int = 128,
    vocab_chunk_size: int = 4096,
) -> torch.Tensor:
    """Compute exact full-vocabulary reverse KL without retaining vocabulary logits."""
    if student_hidden_states.shape != teacher_hidden_states.shape:
        raise ValueError("student and teacher hidden states must have the same shape")
    if student_hidden_states.ndim not in (2, 3) or student_weight.ndim != 2 or teacher_weight.shape != student_weight.shape:
        raise ValueError("expected matching hidden tensors and student/teacher LM heads")
    if student_hidden_states.shape[-1] != student_weight.shape[-1]:
        raise ValueError("hidden size must match LM-head size")
    if student_bias is None:
        student_bias = student_hidden_states.new_empty(0)
    if teacher_bias is None:
        teacher_bias = teacher_hidden_states.new_empty(0)
    if student_bias.numel() and student_bias.shape != student_weight.shape[:1]:
        raise ValueError("student bias must match student vocabulary size")
    if teacher_bias.numel() and teacher_bias.shape != teacher_weight.shape[:1]:
        raise ValueError("teacher bias must match teacher vocabulary size")
    if temperature <= 0 or seq_chunk_size <= 0 or vocab_chunk_size <= 0:
        raise ValueError("temperature and chunk sizes must be positive")
    shape = student_hidden_states.shape[:-1]
    result = _ChunkedFullVocabReverseKL.apply(
        student_hidden_states.reshape(-1, student_hidden_states.shape[-1]),
        student_weight,
        teacher_hidden_states.reshape(-1, teacher_hidden_states.shape[-1]).detach(),
        teacher_weight.detach(),
        student_bias,
        teacher_bias.detach(),
        float(temperature),
        int(seq_chunk_size),
        int(vocab_chunk_size),
    )
    return result.reshape(shape)


@torch.no_grad()
def fused_topk_log_probs(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    top_k: int,
    bias: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    seq_chunk_size: int = 256,
    vocab_chunk_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact full-vocabulary top-k IDs and normalized log-probabilities."""
    if hidden_states.ndim not in (2, 3) or weight.ndim != 2:
        raise ValueError(
            f"expected hidden [N,H] or [B,S,H] and weight [V,H]; got "
            f"{tuple(hidden_states.shape)}, {tuple(weight.shape)}"
        )
    if hidden_states.shape[-1] != weight.shape[-1]:
        raise ValueError(f"hidden size {hidden_states.shape[-1]} != LM-head size {weight.shape[-1]}")
    if bias is not None and bias.numel() == 0:
        bias = None
    if bias is not None and bias.shape != weight.shape[:1]:
        raise ValueError(f"bias shape {tuple(bias.shape)} != {(weight.shape[0],)}")
    if temperature <= 0 or seq_chunk_size <= 0 or vocab_chunk_size <= 0:
        raise ValueError("temperature and chunk sizes must be positive")
    if top_k <= 0 or top_k > weight.shape[0]:
        raise ValueError(f"top_k must be within [1, {weight.shape[0]}], got {top_k}")

    original_shape = hidden_states.shape[:-1]
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    ids = torch.empty((flat_hidden.shape[0], top_k), device=hidden_states.device, dtype=torch.int64)
    log_probs = torch.empty((flat_hidden.shape[0], top_k), device=hidden_states.device, dtype=torch.float32)
    inv_temperature = 1.0 / temperature

    for seq_start in range(0, flat_hidden.shape[0], seq_chunk_size):
        seq_end = min(seq_start + seq_chunk_size, flat_hidden.shape[0])
        hidden_chunk = flat_hidden[seq_start:seq_end]
        rows = seq_end - seq_start
        max_logit = torch.full((rows,), float("-inf"), device=hidden_states.device)
        sum_exp = torch.zeros_like(max_logit)
        top_values = torch.full((rows, top_k), float("-inf"), device=hidden_states.device)
        top_ids = torch.zeros((rows, top_k), device=hidden_states.device, dtype=torch.int64)

        for vocab_start in range(0, weight.shape[0], vocab_chunk_size):
            vocab_end = min(vocab_start + vocab_chunk_size, weight.shape[0])
            weight_chunk = weight[vocab_start:vocab_end]
            logits = (hidden_chunk @ weight_chunk.to(hidden_chunk.dtype).t()).float()
            if bias is not None:
                logits.add_(bias[vocab_start:vocab_end].float())
            logits.mul_(inv_temperature)

            chunk_max = logits.amax(dim=-1)
            new_max = torch.maximum(max_logit, chunk_max)
            sum_exp = sum_exp * torch.exp(max_logit - new_max)
            sum_exp.add_(torch.exp(logits - new_max.unsqueeze(-1)).sum(dim=-1))
            max_logit = new_max

            local_k = min(top_k, vocab_end - vocab_start)
            local_values, local_ids = logits.topk(local_k, dim=-1)
            local_ids.add_(vocab_start)
            merged_values = torch.cat((top_values, local_values), dim=-1)
            merged_ids = torch.cat((top_ids, local_ids), dim=-1)
            top_values, selected = merged_values.topk(top_k, dim=-1)
            top_ids = merged_ids.gather(1, selected)

        chunk_log_z = max_logit + sum_exp.log()
        ids[seq_start:seq_end] = top_ids
        log_probs[seq_start:seq_end] = top_values - chunk_log_z.unsqueeze(-1)

    return ids.reshape(*original_shape, top_k), log_probs.reshape(*original_shape, top_k)


def masked_mean(tensor: torch.Tensor, mask: Optional[torch.Tensor], dim: int = None) -> torch.Tensor:
    if mask is None:
        return tensor.mean(dim=dim)
    valid = torch.where(mask.bool(), tensor, torch.zeros_like(tensor))
    denom = mask.sum(dim=dim).clamp_min(1)
    return valid.sum(dim=dim) / denom


@torch.compile
def compute_entropy(logits: torch.Tensor):
    pd = torch.nn.functional.softmax(logits, dim=-1)
    return torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)


def split_moe_aux_loss(output, enabled: bool):
    """Return ``(aux_loss_for_optimization, aux_loss_for_logging)``.

    HF MoE models return an unscaled ``output.aux_loss`` that Molt adds to
    the trainer loss. NeMo AutoModel custom MoE injects aux-loss gradients via
    ``MoEAuxLossAutoScaler`` during backward, so those outputs are marked and the
    first element is zeroed (already in the gradient) while logging still sees it.
    """
    if not enabled:
        return 0.0, 0.0

    if isinstance(output, dict):
        aux_loss = output.get("aux_loss", 0.0)
        in_backward = bool(output.get("_molt_aux_loss_in_backward", False))
    else:
        aux_loss = getattr(output, "aux_loss", 0.0)
        in_backward = bool(getattr(output, "_molt_aux_loss_in_backward", False))

    if aux_loss is None:
        aux_loss = 0.0
    return (0.0 if in_backward else aux_loss), aux_loss


def move_model_to_cpu_for_offload(model: nn.Module, distributed_config):
    """Move params + buffers to CPU when FSDP offload is on (else a no-op)."""
    if getattr(distributed_config, "offload_policy", None) is None:
        return model
    for buffer in model.buffers():
        buffer.data = buffer.data.to("cpu")
    return model.to("cpu")


def _iter_nemo_moe_gates(model: nn.Module):
    for module in model.modules():
        cls = type(module)
        if (
            cls.__name__ == "Gate"
            and cls.__module__.startswith("nemo_automodel.components.moe")
            and hasattr(module, "aux_loss_coeff")
        ):
            yield module


def configure_nemo_moe_aux_loss(model: nn.Module, aux_loss_coef: float) -> bool:
    """Use NeMo's MoE aux-loss autograd path with Molt's CLI coefficient."""
    coef = float(aux_loss_coef or 0.0)
    gates = list(_iter_nemo_moe_gates(model))
    if not gates:
        return False

    for gate in gates:
        gate.aux_loss_coeff = coef
        if coef > 0:
            gate._track_load_balance = True

    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "router_aux_loss_coef"):
        config.router_aux_loss_coef = coef
    for module in model.modules():
        moe_config = getattr(module, "moe_config", None)
        if moe_config is not None and hasattr(moe_config, "aux_loss_coeff"):
            moe_config.aux_loss_coeff = coef

    active = coef > 0
    model._molt_aux_loss_in_backward = active
    return active


def attach_nemo_moe_aux_loss(output, model: nn.Module):
    if not model.training or not getattr(model, "_molt_aux_loss_in_backward", False):
        return output

    aux_losses = []
    for gate in _iter_nemo_moe_gates(model):
        aux_loss = getattr(gate, "_last_aux_loss", None)
        if aux_loss is None:
            continue
        if isinstance(aux_loss, DTensor):
            aux_loss = aux_loss.to_local()
        aux_losses.append(aux_loss.detach().float())
    if not aux_losses:
        return output

    aux_loss = torch.stack(aux_losses).sum()
    if isinstance(output, dict):
        output["aux_loss"] = aux_loss
        output["_molt_aux_loss_in_backward"] = True
    else:
        output.aux_loss = aux_loss
        output._molt_aux_loss_in_backward = True
    return output
