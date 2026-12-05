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

"""Actor.forward returns a single named output dict.

Guards the concern that writing ``output["log_probs"]`` (and ``action_log_probs`` /
``entropy``) could clobber a tensor the underlying model already returned. It
cannot: HF causal-LM outputs and NeMo custom forwards never carry those keys, so
the writes are purely additive, and ``logits`` is the only field Actor.forward
intentionally replaces (with its gathered / chunk-sliced version).
"""

from types import SimpleNamespace

import pytest
import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

import molt.models.actor as actor_module
from molt.models.actor import Actor
from molt.models.base import _AttrDict, _normalize_output
def test_hf_causal_lm_output_has_no_logprob_fields():
    # If any of these pre-existed on the model output, Actor.forward's
    # output[...] = ... assignments would overwrite a model-produced tensor.
    fields = set(CausalLMOutputWithPast.__dataclass_fields__)
    assert {"log_probs", "action_log_probs", "entropy"} & fields == set()


def test_adding_log_probs_to_hf_output_is_additive():
    logits = torch.randn(1, 5, 7)
    pkv = ("past",)
    hf_out = CausalLMOutputWithPast(logits=logits, past_key_values=pkv)

    out = _normalize_output(hf_out)
    assert isinstance(out, _AttrDict)
    assert "log_probs" not in out  # nothing to overwrite

    out["log_probs"] = logits[:, :-1, 0]
    out["action_log_probs"] = logits[:, -2:, 0]

    # Model-produced fields survive untouched; the new keys are additions.
    assert out["logits"] is logits
    assert out["past_key_values"] is pkv
    torch.testing.assert_close(out["log_probs"], logits[:, :-1, 0])
    assert out.log_probs is out["log_probs"]  # attribute access == key access

    # The original HF output object is not mutated (normalize copies into _AttrDict).
    assert not hasattr(hf_out, "log_probs")


def test_nemo_custom_raw_tensor_output_wraps_then_adds():
    # NeMo custom MoE/LLM return a raw logits Tensor (no dict, no log_probs).
    logits = torch.randn(1, 4, 9)
    out = _normalize_output(logits)
    assert isinstance(out, _AttrDict)
    assert out["logits"] is logits
    assert "log_probs" not in out

    out["log_probs"] = logits[:, :-1, 0]
    assert out["logits"] is logits  # logits unchanged by the new key


class _TinyQwen(torch.nn.Module):
    def __init__(self, hidden_size=7, vocab_size=13):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3_5_moe", use_cache=False)
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.mtp = None
        self.last_logits_to_keep = None

    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        output_hidden_states=False,
        logits_to_keep=0,
    ):
        del attention_mask, position_ids
        hidden = self.embed(input_ids)
        self.last_logits_to_keep = logits_to_keep
        if isinstance(logits_to_keep, torch.Tensor):
            projected = hidden[:, logits_to_keep, :]
        else:
            projected = hidden if logits_to_keep == 0 else hidden[:, -logits_to_keep:, :]
        hidden_output = (hidden,) if self.config.model_type == "qwen3_5" else hidden
        return CausalLMOutputWithPast(
            logits=self.lm_head(projected),
            hidden_states=hidden_output if output_hidden_states else None,
        )


def _plain_log_probs(logits, labels, temperature=1.0):
    scaled = logits.float() / temperature
    return scaled.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def test_qwen_fused_path_matches_dense_logits_and_preserves_alignment(monkeypatch):
    monkeypatch.setattr("molt.models.actor.log_probs_from_logits", _plain_log_probs)
    torch.manual_seed(5)
    model = _TinyQwen()
    reshard_calls = []
    model.lm_head.set_reshard_after_forward = lambda *args, **kwargs: reshard_calls.append((args, kwargs))
    actor = Actor(model, temperature=0.8)
    actor._packing_style = "automodel"
    sequences = torch.tensor([[1, 4, 2, 8, 3]])
    attention_mask = torch.ones_like(sequences)
    action_mask = torch.tensor([[1, 0, 1]], dtype=torch.bool)

    fused = actor(sequences, action_mask=action_mask, attention_mask=attention_mask)
    assert reshard_calls == [((False,), {"recurse": False})]
    assert fused.fused_log_probs is True
    assert fused.logits.shape == (1, 0, model.lm_head.out_features)
    assert isinstance(model.last_logits_to_keep, torch.Tensor)
    assert model.last_logits_to_keep.numel() == 0

    dense = actor(
        sequences,
        action_mask=action_mask,
        attention_mask=attention_mask,
        return_entropy=True,
    )
    assert dense.fused_log_probs is False
    assert model.last_logits_to_keep == 0
    torch.testing.assert_close(fused.log_probs, dense.log_probs, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(fused.action_log_probs, dense.action_log_probs, atol=2e-5, rtol=1e-5)
    assert fused.action_log_probs[0, 1].item() == 0


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
def test_qwen_topk_support_and_fixed_id_scoring_are_action_aligned(model_type):
    torch.manual_seed(11)
    model = _TinyQwen()
    model.config.model_type = model_type
    actor = Actor(model, temperature=0.9)
    actor._packing_style = "automodel"
    sequences = torch.tensor([[1, 4, 2, 8, 3]])
    action_mask = torch.tensor([[1, 0, 1]], dtype=torch.bool)

    support = actor(
        sequences,
        action_mask=action_mask,
        attention_mask=torch.ones_like(sequences),
        opd_top_k=4,
    )
    dense = model.lm_head(model.embed(sequences)).float().div(0.9).log_softmax(dim=-1)
    expected_values, expected_ids = dense[:, 1:4].topk(4, dim=-1)

    assert support.opd_topk_ids.shape == (1, 4, 3)
    assert torch.equal(support.opd_topk_ids[:, :, 0], expected_ids[:, 0])
    assert torch.equal(support.opd_topk_ids[:, :, 1], torch.full((1, 4), -1, dtype=torch.int32))
    assert torch.equal(support.opd_topk_ids[:, :, 2], expected_ids[:, 2])
    torch.testing.assert_close(support.opd_topk_log_probs[:, :, 0], expected_values[:, 0])
    assert torch.count_nonzero(support.opd_topk_log_probs[:, :, 1]) == 0
    torch.testing.assert_close(support.opd_topk_log_probs[:, :, 2], expected_values[:, 2])
    assert "log_probs" not in support

    scored = actor(
        sequences,
        action_mask=action_mask,
        attention_mask=torch.ones_like(sequences),
        opd_topk_ids=support.opd_topk_ids,
    )
    torch.testing.assert_close(scored.opd_topk_log_probs, support.opd_topk_log_probs)
    scored.opd_topk_log_probs.sum().backward()
    assert model.embed.weight.grad is not None
    assert model.lm_head.weight.grad is not None


def test_qwen_topk_empty_action_shard_keeps_zero_grad_graph():
    model = _TinyQwen(hidden_size=64, vocab_size=64)
    actor = Actor(model)
    actor._packing_style = "automodel"
    sequences = torch.tensor([[1, 4, 2, 8, 3]])
    action_mask = torch.zeros((1, 3), dtype=torch.bool)
    ids = torch.full((1, 4, 3), -1, dtype=torch.int32)

    output = actor(
        sequences,
        action_mask=action_mask,
        attention_mask=torch.ones_like(sequences),
        opd_topk_ids=ids,
    )

    assert output.opd_topk_log_probs.requires_grad
    assert torch.count_nonzero(output.opd_topk_log_probs) == 0
    output.opd_topk_log_probs.sum().backward()
    assert model.embed.weight.grad is not None
    assert model.lm_head.weight.grad is not None
    assert torch.count_nonzero(model.embed.weight.grad) == 0
    assert torch.count_nonzero(model.lm_head.weight.grad) == 0


def test_qwen_topk_rejects_misaligned_ids_and_unsupported_model():
    model = _TinyQwen()
    actor = Actor(model)
    actor._packing_style = "automodel"
    sequences = torch.tensor([[1, 2, 3, 4]])
    action_mask = torch.tensor([[1, 0]], dtype=torch.bool)
    ids = torch.tensor([[[2, 3], [4, 5]]], dtype=torch.int32)

    with pytest.raises(ValueError, match="exactly at action_mask"):
        actor(
            sequences,
            action_mask=action_mask,
            attention_mask=torch.ones_like(sequences),
            opd_topk_ids=ids,
        )

    model.config.model_type = "other"
    with pytest.raises(RuntimeError, match="TP1 non-packed Qwen"):
        actor(
            sequences,
            action_mask=action_mask,
            attention_mask=torch.ones_like(sequences),
            opd_top_k=2,
        )


def test_qwen_fused_path_falls_back_for_unsupported_model(monkeypatch):
    monkeypatch.setattr("molt.models.actor.log_probs_from_logits", _plain_log_probs)
    model = _TinyQwen()
    model.config.model_type = "other"
    actor = Actor(model)
    actor._packing_style = "automodel"
    sequences = torch.tensor([[1, 2, 3]])

    output = actor(sequences, attention_mask=torch.ones_like(sequences))

    assert output.fused_log_probs is False
    assert model.last_logits_to_keep == 0
