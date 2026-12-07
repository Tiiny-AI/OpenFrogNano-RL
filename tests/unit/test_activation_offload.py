# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from molt.cli.common_args import add_fsdp_args
from molt.models.base import BaseModel
from molt.trainer.sft_trainer import SFTTrainer
from molt.trainer.workers.policy_actor import PolicyTrainer
from molt.utils.config import hierarchize


def test_flag_defaults_off_and_can_be_enabled():
    parser = argparse.ArgumentParser()
    add_fsdp_args(parser)
    assert hierarchize(parser.parse_args([])).fsdp.activation_offload is False
    assert hierarchize(parser.parse_args(["--fsdp.activation_offload"])).fsdp.activation_offload is True


@pytest.mark.parametrize("mode", [False, "none", "selective"])
def test_offload_rejects_incompatible_ac_before_loading(mode):
    with pytest.raises(ValueError, match="requires full"):
        BaseModel(nn.Linear(8, 8), activation_checkpointing=mode, activation_offload=True)


def test_offload_rejects_compile_before_loading():
    with pytest.raises(ValueError, match="eager"):
        BaseModel(
            nn.Linear(8, 8),
            activation_checkpointing=True,
            activation_offload=True,
            distributed_config=SimpleNamespace(enable_compile=True),
        )


def test_offload_reports_no_checkpoint_sites_and_default_does_not_require_new_api():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(8, 8)])

    plain = BaseModel(Model())
    assert plain._activation_offloader is None
    with pytest.raises(ValueError, match="no submodule checkpoints"):
        BaseModel(Model(), activation_checkpointing=True, activation_offload=True)


def test_fsdp_subclass_uses_registered_qwen_decoder_layers():
    from torch.distributed.fsdp import FSDPModule
    from molt.trainer.fsdp.activation_offloading import language_decoder_layers

    class Qwen3_5ForConditionalGeneration(nn.Module):
        pass

    class WrappedQwen(FSDPModule, Qwen3_5ForConditionalGeneration):
        pass

    model = Qwen3_5ForConditionalGeneration()
    model.__class__ = WrappedQwen  # fully_shard changes the class of the existing instance.
    model.model = nn.Module()
    model.model.visual = nn.Module()
    model.model.visual.blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
    model.model.language_model = nn.Module()
    decoder = nn.Identity()
    model.model.language_model.layers = nn.ModuleList([decoder])
    assert language_decoder_layers(model) == [decoder]


def test_actor_real_logprob_forward_backward_with_offloaded_keyword_inputs():
    import copy

    from nemo_automodel.components.distributed.activation_checkpointing import apply_submodule_checkpointing

    from molt.models import Actor

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Linear(8, 8)
            self.mlp = nn.Linear(8, 8)
            self.input_layernorm = nn.LayerNorm(8)
            self.post_attention_layernorm = nn.LayerNorm(8)

        def forward(self, x):
            x = x + self.self_attn(input=self.input_layernorm(x)).sin()
            return x + self.mlp(self.post_attention_layernorm(x)).sin()

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="tiny")
            self.embed = nn.Embedding(17, 8)
            self.layers = nn.ModuleList([Block(), Block(), Block()])
            self.lm_head = nn.Linear(8, 17)

        def forward(self, input_ids, **kwargs):
            x = self.embed(input_ids)
            for layer in self.layers:
                x = layer(x)
            return {"logits": self.lm_head(x)}

    torch.manual_seed(11)
    model = LM()
    reference = copy.deepcopy(model)
    apply_submodule_checkpointing(list(model.layers), has_kv_sharing=False)
    apply_submodule_checkpointing(list(reference.layers), has_kv_sharing=False)
    actor = Actor(model, activation_checkpointing=True, activation_offload=True)
    baseline = Actor(reference, activation_checkpointing=True)
    # Tiny tensors exercise the exact production hooks without large allocations.
    from molt.trainer.fsdp.activation_offloading import ActivationOffloadConfig

    actor._activation_offloader.config = ActivationOffloadConfig(min_tensor_numel=0)
    tokens = torch.randint(0, 17, (2, 6))
    mask = torch.ones_like(tokens)
    expected = baseline(tokens, attention_mask=mask)["log_probs"]
    (-expected.mean()).backward()
    with actor._activation_offloader.microbatch():
        actual = actor(tokens, attention_mask=mask)["log_probs"]
        (-actual.mean()).backward()
    torch.testing.assert_close(actual, expected)
    for a, b in zip(actor.parameters(), baseline.parameters()):
        torch.testing.assert_close(a.grad, b.grad)
    assert actor._activation_offloader.last_offloaded_bytes > 0


class Lifetime:
    def __init__(self):
        self.active = False
        self.exits = 0

    @contextmanager
    def microbatch(self):
        self.active = True
        try:
            yield
        finally:
            self.active = False
            self.exits += 1


@pytest.mark.parametrize("fail", [False, True])
def test_rl_context_covers_entire_step_and_exception_cleanup(fail):
    lifetime = Lifetime()
    trainer = object.__new__(PolicyTrainer)
    trainer.actor = SimpleNamespace(_activation_offloader=lifetime)

    def step(*args):
        assert lifetime.active
        if fail:
            raise RuntimeError("step failed")
        return {"loss": 1.0}

    trainer._training_step = step
    if fail:
        with pytest.raises(RuntimeError, match="step failed"):
            trainer.training_step(None, 0.0, torch.tensor(1), 1, True)
    else:
        assert trainer.training_step(None, 0.0, torch.tensor(1), 1, True) == {"loss": 1.0}
    assert lifetime.exits == 1
    assert not lifetime.active


@pytest.mark.parametrize("fail", [False, True])
def test_sft_context_covers_entire_step_and_exception_cleanup(fail):
    lifetime = Lifetime()
    trainer = object.__new__(SFTTrainer)
    trainer.model = SimpleNamespace(_activation_offloader=lifetime)

    def step(*args):
        assert lifetime.active
        if fail:
            raise RuntimeError("step failed")
        return {"loss": 1.0}

    trainer._run_microbatch_with_context = step
    if fail:
        with pytest.raises(RuntimeError, match="step failed"):
            trainer._run_microbatch(None, torch.tensor(1), 1)
    else:
        assert trainer._run_microbatch(None, torch.tensor(1), 1) == {"loss": 1.0}
    assert lifetime.exits == 1
    assert not lifetime.active
