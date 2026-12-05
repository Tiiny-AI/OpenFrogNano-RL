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
import inspect
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest


_GDN_INPUT_SIZE = 128
_GDN_WEIGHT_SIZE = 64 * _GDN_INPUT_SIZE
_GDN_COMPUTE_SIZE = _GDN_INPUT_SIZE + 192
_GDN_NORM_INPUT_SIZE = 128
_GDN_RECURRENCE_FACTOR_SIZE = 16
_GDN_STATE_SIZE = 256


def _install_vllm_test_stub():
    vllm = ModuleType("vllm")
    vllm.__version__ = "0.21.0"

    @dataclass
    class AsyncEngineArgs:
        model: str
        dtype: str = "auto"
        enforce_eager: bool = False

    vllm.AsyncEngineArgs = AsyncEngineArgs
    vllm.AsyncLLMEngine = object

    inputs = ModuleType("vllm.inputs")

    class TokensPrompt(dict):
        pass

    inputs.TokensPrompt = TokensPrompt

    utils = ModuleType("vllm.utils")
    utils.random_uuid = lambda: "test-request-id"

    sys.modules["vllm"] = vllm
    sys.modules["vllm.inputs"] = inputs
    sys.modules["vllm.utils"] = utils


try:
    import vllm.inputs  # noqa: F401
except Exception:
    _install_vllm_test_stub()

import molt.trainer.vllm.vllm_engine as vllm_engine  # noqa: E402


def test_vllm_ray_executor_uses_worker_gpu_even_when_actor_is_cpu_only():
    assert vllm_engine._vllm_worker_num_gpus("ray", 0) == 1
    assert vllm_engine._vllm_worker_num_gpus("mp", 8) == 8
    assert vllm_engine._vllm_worker_num_gpus("uni", 1) == 1


def _capture_vllm_bundles(monkeypatch, backend, tensor_parallel_size):
    captured = {}

    class FakePlacementGroup:
        def ready(self):
            return "pg-ready"

    class FakeEngine:
        class _Ready:
            @staticmethod
            def remote():
                return "engine-ready"

        ready = _Ready()

    class FakeActor:
        @classmethod
        def options(cls, **kwargs):
            captured["actor_options"] = kwargs
            return cls

        @classmethod
        def remote(cls, **kwargs):
            captured["actor_kwargs"] = kwargs
            return FakeEngine()

    monkeypatch.setattr(vllm_engine, "_assert_supported_vllm", lambda: None)
    monkeypatch.setattr(vllm_engine, "RolloutRayActor", FakeActor)
    monkeypatch.setattr(vllm_engine, "PlacementGroupSchedulingStrategy", lambda **kwargs: kwargs)
    monkeypatch.setattr(vllm_engine, "placement_group", lambda bundles, strategy: captured.update(bundles=bundles) or FakePlacementGroup())
    monkeypatch.setattr(vllm_engine.ray, "get", lambda _: None)
    if backend == "ray":
        monkeypatch.setattr(vllm_engine, "get_bundle_indices", lambda *_: [0, 1])

    vllm_engine.create_vllm_engines(
        1,
        tensor_parallel_size,
        "model",
        0,
        False,
        False,
        1024,
        distributed_executor_backend=backend,
        role_resource_name="molt_vllm",
    )
    return captured["bundles"]


def test_vllm_mp_bundles_reserve_the_role_resource(monkeypatch):
    assert _capture_vllm_bundles(monkeypatch, "mp", 8) == [{"GPU": 8, "molt_vllm": 8}]


def test_vllm_ray_bundles_reserve_one_role_unit_per_worker(monkeypatch):
    assert _capture_vllm_bundles(monkeypatch, "ray", 2) == [
        {"GPU": 1, "molt_vllm": 1},
        {"GPU": 1, "molt_vllm": 1},
    ]


def test_format_ray_gpu_ids_keeps_all_visible_devices():
    assert vllm_engine._format_ray_gpu_ids([0.0, 2.0]) == "0,2"
    assert vllm_engine._format_ray_gpu_ids(["GPU-abc"]) == "GPU-abc"


def test_filter_vllm_engine_kwargs_drops_unsupported_optional_args(monkeypatch):
    @dataclass
    class FakeAsyncEngineArgs:
        model: str
        dtype: str = "auto"
        enforce_eager: bool = False

    monkeypatch.setattr(vllm_engine.vllm, "AsyncEngineArgs", FakeAsyncEngineArgs)

    filtered = vllm_engine._filter_vllm_engine_kwargs(
        {
            "model": "model-path",
            "dtype": "bfloat16",
            "gdn_prefill_backend": "triton",
        }
    )

    assert filtered == {"model": "model-path", "dtype": "bfloat16"}


def test_filter_vllm_engine_kwargs_keeps_speculative_config(monkeypatch):
    # MTP rollout passes speculative_config; it is a real AsyncEngineArgs field,
    # so it must survive the whitelist filter (not be dropped like unknown kwargs).
    @dataclass
    class FakeAsyncEngineArgs:
        model: str
        dtype: str = "auto"
        speculative_config: object = None

    monkeypatch.setattr(vllm_engine.vllm, "AsyncEngineArgs", FakeAsyncEngineArgs)

    filtered = vllm_engine._filter_vllm_engine_kwargs(
        {"model": "m", "speculative_config": {"num_speculative_tokens": 1}}
    )

    assert filtered == {"model": "m", "speculative_config": {"num_speculative_tokens": 1}}


def test_filter_vllm_engine_kwargs_keeps_disable_custom_all_reduce(monkeypatch):
    # --vllm.disable_custom_all_reduce threads through as this kwarg; it is a real
    # AsyncEngineArgs field, so it must survive the whitelist filter (a rename/typo
    # would otherwise let it be silently dropped -> flag becomes a no-op).
    @dataclass
    class FakeAsyncEngineArgs:
        model: str
        disable_custom_all_reduce: bool = False

    monkeypatch.setattr(vllm_engine.vllm, "AsyncEngineArgs", FakeAsyncEngineArgs)

    filtered = vllm_engine._filter_vllm_engine_kwargs({"model": "m", "disable_custom_all_reduce": True})

    assert filtered == {"model": "m", "disable_custom_all_reduce": True}


def test_filter_vllm_engine_kwargs_keeps_compilation_config(monkeypatch):
    @dataclass
    class FakeAsyncEngineArgs:
        model: str
        compilation_config: object = None

    monkeypatch.setattr(vllm_engine.vllm, "AsyncEngineArgs", FakeAsyncEngineArgs)

    compilation_config = {"mode": "none", "cudagraph_mode": "full"}
    filtered = vllm_engine._filter_vllm_engine_kwargs(
        {"model": "m", "compilation_config": compilation_config}
    )

    assert filtered == {"model": "m", "compilation_config": compilation_config}


def test_ray_visible_device_flag_is_cuda_only():
    assert vllm_engine.ray_noset_visible_devices({"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"})
    assert not vllm_engine.ray_noset_visible_devices({"RAY_EXPERIMENTAL_NOSET_OTHER_VISIBLE_DEVICES": "1"})


def test_rollout_ray_actor_init_is_synchronous():
    """Ray actor constructors are synchronous; an async __init__ would not be awaited."""
    actor_cls = getattr(vllm_engine.RolloutRayActor, "__ray_actor_class__", vllm_engine.RolloutRayActor)
    assert not inspect.iscoroutinefunction(actor_cls.__init__)


def _rollout_actor():
    actor_cls = getattr(vllm_engine.RolloutRayActor, "__ray_actor_class__", vllm_engine.RolloutRayActor)
    return actor_cls.__new__(actor_cls)


def test_layerwise_reload_calls_workers():
    calls = []

    class FakeLlm:
        async def collective_rpc(self, name):
            calls.append(name)

    actor = _rollout_actor()
    actor.llm = FakeLlm()

    asyncio.run(actor.begin_layerwise_reload())
    asyncio.run(actor.end_layerwise_reload())

    assert calls == ["begin_layerwise_reload", "end_layerwise_reload"]


def test_reset_weight_update_check_calls_workers():
    calls = []

    class FakeLlm:
        async def collective_rpc(self, name):
            calls.append(name)

    actor = _rollout_actor()
    actor.llm = FakeLlm()

    asyncio.run(actor.reset_weight_update_check())

    assert calls == ["reset_weight_update_check"]


def test_weight_update_report_preserves_worker_local_destinations():
    reports = [
        {
            "rank": 0,
            "missing": ["shared", "rank0_only"],
            "unsupported": [],
            "destinations": [{"label": "experts_w13"}],
        },
        {
            "rank": 1,
            "missing": ["shared", "rank1_only"],
            "unsupported": [],
            "destinations": [{"label": "experts_w2"}],
        },
    ]

    class FakeLlm:
        async def collective_rpc(self, name):
            assert name == "weight_update_report"
            return reports

    actor = _rollout_actor()
    actor.llm = FakeLlm()

    assert asyncio.run(actor.weight_update_report()) == {
        "missing": ["shared"],
        "workers": reports,
    }


def test_weight_update_report_keeps_storage_evidence_when_names_are_unverifiable():
    reports = [
        {
            "rank": 0,
            "missing": None,
            "unsupported": [],
            "destinations": [{"label": "gdn_qkvz"}],
        }
    ]

    class FakeLlm:
        async def collective_rpc(self, name):
            assert name == "weight_update_report"
            return reports

    actor = _rollout_actor()
    actor.llm = FakeLlm()

    assert asyncio.run(actor.weight_update_report()) == {
        "missing": None,
        "workers": reports,
    }


@pytest.mark.parametrize('clear_cache', [None, False])
def test_pause_keeps_requests_and_preserves_refit_cache_clear_default(clear_cache):
    import asyncio
    from types import SimpleNamespace

    cls = vllm_engine.RolloutRayActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    calls = []

    async def pause_generation(*, mode, clear_cache=True):
        calls.append((mode, clear_cache))

    actor.llm = SimpleNamespace(pause_generation=pause_generation)
    kwargs = {} if clear_cache is None else {'clear_cache': clear_cache}
    asyncio.run(actor.pause_generation(**kwargs))
    assert calls == [("keep", True if clear_cache is None else clear_cache)]


def test_refused_prefix_reset_raises():
    import asyncio
    from types import SimpleNamespace

    cls = vllm_engine.RolloutRayActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)

    async def reset_prefix_cache(reset_running_requests=False, reset_connector=False):
        assert reset_running_requests and reset_connector
        return False

    actor.llm = SimpleNamespace(reset_prefix_cache=reset_prefix_cache)
    with pytest.raises(RuntimeError, match="refused"):
        asyncio.run(actor.reset_prefix_cache())
