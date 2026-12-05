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

from typing import Optional

import torch
from torch.distributed.tensor import DTensor

from molt.trainer.fsdp.packing import log_probs_from_vocab_parallel_logits, unshard_dtensor

from .base import BaseModel, _AttrDict
from .utils import (
    compute_entropy,
    fused_selective_log_probs,
    fused_topk_log_probs,
    log_probs_from_logits,
)


class Actor(BaseModel):
    """Policy model wrapper for RLHF.

    Reuses ``BaseModel`` for construction and the shared ``_forward_backbone``
    (packing / VLM / CP prep + model call); ``forward`` turns the model logits into
    per-token log-probs, optionally entropy, and the action-span log-probs.
    """

    def forward(
        self,
        sequences: torch.LongTensor,
        action_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cp_context_stack=None,
        return_entropy=False,
        return_entropy_for_logging=False,
        presence_penalty: float = 0.0,
        presence_turn_ids: Optional[torch.Tensor] = None,
        routed_experts: Optional[torch.Tensor] = None,
        opd_top_k: int = 0,
        opd_topk_ids: Optional[torch.Tensor] = None,
        return_action_hidden: bool = False,
        **mm_inputs,
    ) -> _AttrDict:
        """Run the policy forward and return one named output dict.

        Always returns an ``_AttrDict`` (key- and attribute-accessible) with:

        - ``logits``:           model logits, or a zero-row tensor on the fused Qwen path.
        - ``fused_log_probs``:  whether full LM-head logits were skipped.
        - ``log_probs``:        ``[B, S-1]`` log-probs of the realized next tokens.
        - ``action_log_probs``: ``[B, num_actions]`` masked to the generated span —
                                only when ``action_mask`` is given (RL / reference).
        - ``entropy``:          ``[B, S-1]`` — only when ``return_entropy`` (RL).
        - ``opd_topk_ids`` / ``opd_topk_log_probs``: ``[B,K,T]`` sequence-last
          candidate support — only for top-k OPD extraction or fixed-ID scoring.
        - ``aux_loss``:         MoE load-balancing loss — only for NeMo custom MoE.
        """
        if opd_top_k < 0:
            raise ValueError("opd_top_k must be nonnegative")
        if opd_top_k > 0 and opd_topk_ids is not None:
            raise ValueError("opd_top_k and opd_topk_ids are mutually exclusive")
        topk_requested = opd_top_k > 0 or opd_topk_ids is not None
        if return_action_hidden and topk_requested:
            raise ValueError("return_action_hidden is mutually exclusive with top-k OPD")
        if return_action_hidden:
            if action_mask is None:
                raise ValueError("return_action_hidden requires action_mask")
            if action_mask.ndim != 2 or action_mask.shape[0] != sequences.shape[0]:
                raise ValueError("return_action_hidden action_mask must be [B,T]")
            if action_mask.shape[1] > sequences.shape[1] - 1:
                raise ValueError("return_action_hidden action_mask is longer than the predictive sequence")
        if topk_requested:
            if action_mask is None:
                raise ValueError("top-k OPD scoring requires action_mask")
            if action_mask.ndim != 2 or action_mask.shape[0] != sequences.shape[0]:
                raise ValueError("top-k OPD action_mask must be [B,T]")
            if action_mask.shape[1] > sequences.shape[1] - 1:
                raise ValueError("top-k OPD action_mask is longer than the predictive sequence")
            if opd_topk_ids is not None:
                expected = (sequences.shape[0], action_mask.shape[1])
                if opd_topk_ids.ndim != 3 or (opd_topk_ids.shape[0], opd_topk_ids.shape[2]) != expected:
                    raise ValueError("opd_topk_ids must be sequence-last [B,K,T] aligned with action_mask")
                if opd_topk_ids.shape[1] == 0:
                    raise ValueError("opd_topk_ids must contain at least one candidate")
                if opd_topk_ids.dtype not in (torch.int32, torch.int64):
                    raise TypeError("opd_topk_ids must contain integer token IDs")

        config = getattr(self.model, "config", None)
        lm_head = getattr(self.model, "lm_head", None)
        head_weight = getattr(lm_head, "weight", None)
        head_bias = getattr(lm_head, "bias", None)
        use_fused_log_probs = (
            not return_entropy
            and not self.packing_samples
            and self.tp_size == 1
            and self._packing_style == "automodel"
            and getattr(config, "model_type", None) in {"qwen3_5", "qwen3_5_moe"}
            and getattr(self.model, "mtp", None) is None
            and isinstance(head_weight, torch.Tensor)
            and head_weight.ndim == 2
            and (head_bias is None or (isinstance(head_bias, torch.Tensor) and head_bias.ndim == 1))
        )
        if (topk_requested or return_action_hidden) and not use_fused_log_probs:
            raise RuntimeError("OPD hidden/support extraction requires the TP1 non-packed Qwen fused LM-head path")
        if return_entropy_for_logging and (topk_requested or return_action_hidden):
            raise ValueError("Generation entropy monitoring is not supported for OPD hidden/support extraction")
        if return_entropy_for_logging and not use_fused_log_probs and not return_entropy:
            raise ValueError("Generation entropy monitoring requires the TP1 non-packed Qwen fused LM-head path")
        if presence_penalty:
            if not use_fused_log_probs or self.cp_size != 1 or topk_requested or return_action_hidden:
                raise ValueError("DPPO presence penalty requires TP1/CP1 non-packed Qwen fused log-probs")
            if presence_turn_ids is None or presence_turn_ids.shape != sequences[:, 1:].shape:
                raise ValueError("Presence turn IDs must align with the next-token axis")
        if opd_top_k > 0 and opd_top_k > head_weight.shape[0]:
            raise ValueError("opd_top_k exceeds the model vocabulary")
        if use_fused_log_probs:
            set_reshard_after_forward = getattr(lm_head, "set_reshard_after_forward", None)
            if callable(set_reshard_after_forward):
                # Keep only the outer Qwen vocab head materialized; MoE blocks and experts
                # retain their memory-saving reshard-after-forward behavior.
                set_reshard_after_forward(False, recurse=False)

        output, rolled_sequences, cp_forward, indices, batch, seqlen = self._forward_backbone(
            sequences,
            attention_mask,
            position_ids,
            cp_context_stack,
            mm_inputs,
            output_hidden_states=use_fused_log_probs,
            routed_experts=routed_experts,
        )
        output["fused_log_probs"] = use_fused_log_probs
        full_logits = None

        if use_fused_log_probs:
            hidden_states = output.get("hidden_states")
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[-1]
            head_weight = self.model.lm_head.weight
            head_bias = getattr(self.model.lm_head, "bias", None)
            if not isinstance(hidden_states, torch.Tensor):
                raise RuntimeError("Qwen fused log-prob path did not return final hidden states")
            if isinstance(head_weight, DTensor) or isinstance(head_bias, DTensor):
                raise RuntimeError("Qwen LM head remained sharded after forward; fused log-probs require TP1")
            if not getattr(self, "_reported_fused_log_probs", False):
                if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                    print("[LM head] Using chunked selected-token log-probs; full logits are disabled.")
                self._reported_fused_log_probs = True

            if return_action_hidden:
                n_steps = action_mask.shape[1]
                full_action_mask = torch.zeros((batch, seqlen), dtype=torch.bool, device=hidden_states.device)
                full_action_mask[:, -(n_steps + 1) : -1] = action_mask.bool()
                if cp_forward:
                    local_action_mask = self._cp_sharder.shard_token_tensor(
                        full_action_mask, seq_dim=1, fill=False
                    )
                else:
                    local_action_mask = full_action_mask
                local_hidden = torch.zeros(
                    (*hidden_states.shape[:2], hidden_states.shape[-1]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                local_hidden[local_action_mask] = hidden_states[local_action_mask]
                full_hidden = self._restore_full_sequence(
                    local_hidden, cp_forward=cp_forward, batch=batch, seqlen=seqlen, indices=indices
                )
                output["action_hidden_states"] = full_hidden[:, -(n_steps + 1) : -1].contiguous()
                output["action_lm_head_weight"] = head_weight
                output["action_lm_head_bias"] = head_bias
            elif topk_requested:
                n_steps = action_mask.shape[1]
                full_action_mask = torch.zeros((batch, seqlen), dtype=torch.bool, device=hidden_states.device)
                full_action_mask[:, -(n_steps + 1) : -1] = action_mask.bool()
                if cp_forward:
                    local_action_mask = self._cp_sharder.shard_token_tensor(
                        full_action_mask, seq_dim=1, fill=False
                    )
                else:
                    local_action_mask = full_action_mask

                local_shape = (*hidden_states.shape[:2], opd_top_k or opd_topk_ids.shape[1])
                local_ids = torch.full(local_shape, -1, dtype=torch.int32, device=hidden_states.device)
                local_log_probs = torch.zeros(local_shape, dtype=torch.float32, device=hidden_states.device)
                selected_hidden = hidden_states[local_action_mask]

                if opd_top_k > 0:
                    if selected_hidden.numel():
                        selected_ids, selected_log_probs = fused_topk_log_probs(
                            selected_hidden,
                            head_weight,
                            opd_top_k,
                            bias=head_bias,
                            temperature=self.temperature,
                        )
                        local_ids[local_action_mask] = selected_ids.to(torch.int32)
                        local_log_probs[local_action_mask] = selected_log_probs
                else:
                    full_ids = torch.full(
                        (batch, seqlen, opd_topk_ids.shape[1]),
                        -1,
                        dtype=opd_topk_ids.dtype,
                        device=hidden_states.device,
                    )
                    full_ids[:, -(n_steps + 1) : -1] = opd_topk_ids.permute(0, 2, 1)
                    if cp_forward:
                        fixed_ids = self._cp_sharder.shard_token_tensor(full_ids, seq_dim=1, fill=-1)
                    else:
                        fixed_ids = full_ids
                    if torch.any(fixed_ids < -1):
                        raise ValueError("top-k OPD uses -1 as its only invalid-ID sentinel")
                    valid_counts = (fixed_ids >= 0).sum(dim=-1)
                    if not torch.all((valid_counts == 0) | (valid_counts == fixed_ids.shape[-1])):
                        raise ValueError("each top-k OPD row must contain either K valid IDs or only -1 sentinels")
                    valid_rows = valid_counts == fixed_ids.shape[-1]
                    if not torch.equal(valid_rows, local_action_mask):
                        raise ValueError("top-k OPD IDs must be valid exactly at action_mask positions")
                    if fixed_ids[valid_rows].numel() and fixed_ids[valid_rows].max() >= head_weight.shape[0]:
                        raise ValueError("top-k OPD token ID exceeds the model vocabulary")
                    if selected_hidden.numel():
                        selected_log_probs = fused_selective_log_probs(
                            selected_hidden.unsqueeze(0),
                            head_weight,
                            fixed_ids[valid_rows].long().unsqueeze(0),
                            bias=head_bias,
                            temperature=self.temperature,
                        ).squeeze(0)
                        local_ids[valid_rows] = fixed_ids[valid_rows].to(torch.int32)
                        local_log_probs[valid_rows] = selected_log_probs
                    else:
                        # Empty CP shards still participate in the distributed backward.
                        # Empty sums attach zero scores to both transformer and LM-head graphs.
                        anchor = selected_hidden.sum() + head_weight.reshape(-1)[:0].sum()
                        if head_bias is not None:
                            anchor = anchor + head_bias[:0].sum()
                        local_log_probs = local_log_probs + anchor

                full_ids = self._restore_full_sequence(
                    local_ids, cp_forward=cp_forward, batch=batch, seqlen=seqlen, indices=indices
                )
                full_topk_log_probs = self._restore_full_sequence(
                    local_log_probs, cp_forward=cp_forward, batch=batch, seqlen=seqlen, indices=indices
                )
                output["opd_topk_ids"] = full_ids[:, -(n_steps + 1) : -1].permute(0, 2, 1).contiguous()
                output["opd_topk_log_probs"] = (
                    full_topk_log_probs[:, -(n_steps + 1) : -1].permute(0, 2, 1).contiguous()
                )
            else:
                log_probs = fused_selective_log_probs(
                    hidden_states,
                    head_weight,
                    rolled_sequences,
                    bias=head_bias,
                    temperature=self.temperature,
                    return_entropy=return_entropy_for_logging,
                    presence_penalty=presence_penalty,
                    presence_turn_ids=(
                        torch.nn.functional.pad(presence_turn_ids, (0, 1)) if presence_penalty else None
                    ),
                )
                if return_entropy_for_logging:
                    log_probs, entropy = log_probs
                    entropy = self._restore_full_sequence(
                        entropy, cp_forward=cp_forward, batch=batch, seqlen=seqlen, indices=indices
                    )
                    output["generation_entropy"] = entropy[:, :-1]
        else:
            logits = output["logits"]
            if return_entropy:
                entropy_logits = unshard_dtensor(logits).to(torch.float32)
                if not cp_forward:
                    full_logits = entropy_logits
                    output["logits"] = full_logits
                # Entropy and policy log-probs must use the same temperature-scaled distribution.
                entropy_src = entropy_logits / self.temperature if self.temperature != 1.0 else entropy_logits
                entropy = compute_entropy(entropy_src)
                entropy = self._restore_full_sequence(
                    entropy, cp_forward=cp_forward, batch=batch, seqlen=seqlen, indices=indices
                )
                output["entropy"] = entropy[:, :-1]
                if return_entropy_for_logging:
                    output["generation_entropy"] = output["entropy"].detach()

            if isinstance(logits, DTensor):
                log_probs = log_probs_from_vocab_parallel_logits(
                    logits,
                    rolled_sequences,
                    temperature=self.temperature,
                )
            else:
                # This fallback still chunks the fp32 reduction, but the model has already
                # materialized its complete BF16 logits tensor.
                log_probs_input = logits if (cp_forward or full_logits is None) else full_logits
                log_probs = log_probs_from_logits(log_probs_input, rolled_sequences, temperature=self.temperature)

        if not topk_requested and not return_action_hidden:
            log_probs = self._restore_full_sequence(
                log_probs, cp_forward=cp_forward, batch=batch, seqlen=seqlen, indices=indices
            )

            # Drop the final column: logits[t] predicts token[t+1], so the last
            # position has no target. log_probs / action_log_probs / entropy are all
            # shifted [:, :-1] and stay mutually aligned.
            output["log_probs"] = log_probs[:, :-1]

            # RL / reference (action_mask given) additionally expose the action-span
            # log-probs, zeroed outside the generated tokens.
            if action_mask is not None:
                output["action_log_probs"] = output["log_probs"][:, -action_mask.shape[1] :] * action_mask.float()

        routing_replay_diagnostics = self.routing_replay_diagnostics()
        if routing_replay_diagnostics is not None:
            output["routing_replay_diagnostics"] = routing_replay_diagnostics
            output["routing_replay_layer_ids"] = torch.tensor(
                self._moe_layer_global_ids, device=routing_replay_diagnostics.device
            )

        return output
