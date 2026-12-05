# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from types import SimpleNamespace

import pytest
import torch

from molt.cli.common_args import add_fsdp_args
from molt.trainer.fsdp.strategy import FsdpStrategy
from molt.utils.config import hierarchize


def _strategy(
    *,
    master_param_dtype="bf16",
    param_dtype="bf16",
    reduce_dtype="fp32",
    adam_state_dtype="fp32",
    offload="none",
):
    args = SimpleNamespace(
        fsdp=SimpleNamespace(
            tp_size=1,
            cp_size=1,
            ep_size=1,
            pp_size=1,
            sequence_parallel=False,
            param_dtype=param_dtype,
            master_param_dtype=master_param_dtype,
            reduce_dtype=reduce_dtype,
            adam_state_dtype=adam_state_dtype,
            offload=offload,
        )
    )
    return FsdpStrategy(args=args)


def _optimizer_config(kind="adam"):
    return {
        "optim": kind,
        "muon": {},
        "adam": {"lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0},
        "lr_scheduler": "constant",
        "lr_warmup_ratio": 0.0,
        "min_lr_ratio": 0.0,
        "max_norm": 1.0,
        "scheduler_steps": 1,
    }


def test_fsdp_dtype_parsers_default_to_fp32_and_accept_bf16():
    parser = argparse.ArgumentParser()
    add_fsdp_args(parser)

    default_args = hierarchize(parser.parse_args([]))
    bf16_args = hierarchize(
        parser.parse_args(
            [
                "--fsdp.master_param_dtype",
                "bf16",
                "--fsdp.reduce_dtype",
                "bf16",
                "--fsdp.adam_state_dtype",
                "bf16",
            ]
        )
    )

    assert default_args.fsdp.master_param_dtype == "fp32"
    assert default_args.fsdp.reduce_dtype == "fp32"
    assert default_args.fsdp.adam_state_dtype == "fp32"
    assert bf16_args.fsdp.master_param_dtype == "bf16"
    assert bf16_args.fsdp.reduce_dtype == "bf16"
    assert bf16_args.fsdp.adam_state_dtype == "bf16"


@pytest.mark.parametrize(
    ("param_dtype", "offload", "message"),
    [
        ("fp16", "none", "requires --fsdp.param_dtype bf16"),
        ("bf16", "optimizer", "requires --fsdp.offload none"),
        ("bf16", "full", "requires --fsdp.offload none"),
    ],
)
def test_bf16_master_params_reject_unsupported_fsdp_modes(param_dtype, offload, message):
    with pytest.raises(ValueError, match=message):
        _strategy(param_dtype=param_dtype, offload=offload)


def test_fp32_master_params_enable_cpu_adam_without_parameter_offload():
    strategy = _strategy(master_param_dtype="fp32", offload="optimizer")

    assert strategy.offload_optimizer is True
    assert strategy.cpu_offload is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CPU Adam storage restore requires CUDA")
def test_cpu_adam_restores_gpu_parameter_and_keeps_state_on_cpu():
    strategy = _strategy(master_param_dtype="fp32", offload="optimizer")
    model = torch.nn.Linear(2, 1, bias=False, device="cuda", dtype=torch.float32)
    config = _optimizer_config()
    config["max_norm"] = 0.0
    _, optimizer, scheduler = strategy._init_train_model(model, config)
    parameter = next(model.parameters())
    gpu_storage = parameter.data.data_ptr()
    before = parameter.detach().clone()

    model(torch.ones(1, 2, device="cuda")).sum().backward()
    strategy.optimizer_step(optimizer, model, scheduler, accumulate=False)

    assert parameter.device.type == "cuda"
    assert parameter.data.data_ptr() == gpu_storage
    assert not torch.equal(parameter, before)
    assert parameter.grad is None
    assert optimizer.state[parameter]["exp_avg"].device.type == "cpu"
    assert optimizer.state[parameter]["exp_avg_sq"].device.type == "cpu"


def test_bf16_master_params_reject_muon():
    strategy = _strategy()
    model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="supports Adam only"):
        strategy._init_train_model(model, _optimizer_config("muon"))


@pytest.mark.parametrize(
    ("reduce_dtype", "offload", "message"),
    [
        ("fp32", "none", "requires --fsdp.reduce_dtype bf16"),
        ("bf16", "optimizer", "requires --fsdp.offload none"),
    ],
)
def test_bf16_adam_state_rejects_unsupported_fsdp_modes(reduce_dtype, offload, message):
    with pytest.raises(ValueError, match=message):
        _strategy(
            master_param_dtype="fp32",
            reduce_dtype=reduce_dtype,
            adam_state_dtype="bf16",
            offload=offload,
        )


def test_fp32_master_uses_bf16_gradients_and_adam_state():
    strategy = _strategy(
        master_param_dtype="fp32",
        reduce_dtype="bf16",
        adam_state_dtype="bf16",
    )
    model = torch.nn.Linear(2, 1, bias=False, dtype=torch.float32)
    config = _optimizer_config()
    config["max_norm"] = 0.0
    _, optimizer, scheduler = strategy._init_train_model(model, config)
    parameter = next(model.parameters())
    before = parameter.detach().clone()

    model(torch.ones(1, 2)).sum().backward()
    assert parameter.grad.dtype == torch.bfloat16

    strategy.optimizer_step(
        optimizer,
        model,
        scheduler,
        accumulate=False,
    )

    assert parameter.dtype == torch.float32
    assert not torch.equal(parameter, before)
    assert parameter.grad is None
    assert optimizer.state[parameter]["exp_avg"].dtype == torch.bfloat16
    assert optimizer.state[parameter]["exp_avg_sq"].dtype == torch.bfloat16


def test_optimizer_step_skip_clears_grad_without_advancing_optimizer_or_scheduler():
    strategy = _strategy()
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler_calls = []
    scheduler = SimpleNamespace(step=lambda: scheduler_calls.append(True))
    parameter = next(model.parameters())
    before = parameter.detach().clone()
    parameter.grad = torch.ones_like(parameter)
    strategy._last_grad_norm = 123.0

    strategy.optimizer_step(
        optimizer,
        model,
        scheduler,
        accumulate=False,
        skip=True,
    )

    assert torch.equal(parameter, before)
    assert parameter.grad is None
    assert scheduler_calls == []
    assert strategy._last_grad_norm == 0.0
    assert optimizer.state == {}


def test_gpu_adam_state_matches_bf16_trainable_params():
    strategy = _strategy()
    model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
    _, optimizer, _ = strategy._init_train_model(model, _optimizer_config())
    param = next(model.parameters())

    param.grad = torch.ones_like(param)
    optimizer.step()

    assert optimizer.state[param]["exp_avg"].dtype == torch.bfloat16
    assert optimizer.state[param]["exp_avg_sq"].dtype == torch.bfloat16
