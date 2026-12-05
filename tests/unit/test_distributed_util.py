# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
import types

import pytest

from molt.utils.distributed_util import stateless_init_process_group


class _FakeGroup:
    rank = 0
    world_size = 2


class _FakeCommunicator:
    def __init__(self, group, device, library_path):
        self.group = group
        self.device = device
        self.library_path = library_path
        self.available = True
        self.disabled = False


def _install_fakes(monkeypatch, communicator):
    pynccl = types.ModuleType("vllm.distributed.device_communicators.pynccl")
    pynccl.PyNcclCommunicator = communicator
    pynccl_wrapper = types.ModuleType(
        "vllm.distributed.device_communicators.pynccl_wrapper"
    )
    pynccl_wrapper.NCCLLibrary = types.SimpleNamespace(
        exported_functions=[types.SimpleNamespace(name="ncclCommSuspend")]
    )
    utils = types.ModuleType("vllm.distributed.utils")
    utils.StatelessProcessGroup = types.SimpleNamespace(
        create=lambda **kwargs: _FakeGroup()
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed.device_communicators.pynccl", pynccl)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.device_communicators.pynccl_wrapper",
        pynccl_wrapper,
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed.utils", utils)


def test_external_communicator_uses_explicit_library_path(monkeypatch):
    _install_fakes(monkeypatch, _FakeCommunicator)
    monkeypatch.setenv("VLLM_NCCL_SO_PATH", "/compatible/libnccl.so")

    communicator = stateless_init_process_group("host", 1234, 0, 2, "cuda:0")

    assert communicator.library_path == "/compatible/libnccl.so"


def test_external_communicator_rejects_silent_noop(monkeypatch):
    class DisabledCommunicator(_FakeCommunicator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.available = False
            self.disabled = True

    _install_fakes(monkeypatch, DisabledCommunicator)

    with pytest.raises(RuntimeError, match="silent.*weight-update no-op"):
        stateless_init_process_group("host", 1234, 0, 2, "cuda:0")


def test_external_communicator_retries_without_optional_old_nccl_symbols(monkeypatch):
    calls = 0

    class OlderCommunicator(_FakeCommunicator):
        def __init__(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            super().__init__(*args, **kwargs)
            if calls == 1:
                self.available = False
                self.disabled = True

    _install_fakes(monkeypatch, OlderCommunicator)
    monkeypatch.setenv("VLLM_DISABLE_PYNCCL", "False")

    communicator = stateless_init_process_group("host", 1234, 0, 2, "cuda:0")

    assert communicator.available is True
    assert calls == 2
