# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import pickle

import pytest
import torch
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState

import molt.trainer.fsdp.strategy as strategy


def test_fsdp_ac_recompute_casts_forward_inputs():
    if FSDPState._cast_forward_inputs.__module__ != strategy.__name__:
        pytest.skip("Installed PyTorch already includes the upstream FSDP fix")

    state = object.__new__(FSDPState)
    state._training_state = TrainingState.PRE_BACKWARD
    state._fsdp_param_group = None
    state._mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )
    positional = torch.randn(2, 4, dtype=torch.float16)
    keyword = torch.randn(2, 4, dtype=torch.float32)
    integer = torch.arange(4)

    args, kwargs = state._pre_forward(None, (positional, integer), {"hidden": keyword})

    assert args[0].dtype == torch.bfloat16
    assert kwargs["hidden"].dtype == torch.bfloat16
    assert args[1] is integer


def test_fsdp_ac_recompute_patch_is_idempotent():
    pre_forward = FSDPState._pre_forward

    importlib.reload(strategy)

    assert FSDPState._pre_forward is pre_forward


def test_dcp_wrapped_exception_is_pickle_safe():
    import molt.models.base  # noqa: F401
    import torch.distributed.checkpoint.utils as dcp_utils

    try:
        raise RuntimeError("underlying checkpoint error")
    except RuntimeError as exc:
        restored_exc, restored_trace = pickle.loads(pickle.dumps(dcp_utils._wrap_exception(exc)))

    assert str(restored_exc) == "underlying checkpoint error"
    assert "test_dcp_wrapped_exception_is_pickle_safe" in "".join(restored_trace.format())
