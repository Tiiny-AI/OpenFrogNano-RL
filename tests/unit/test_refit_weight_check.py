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

"""`--train.check_weight_update_equal` finds the weights a refit broadcast never landed on.

vLLM's ``load_weights`` returns the params it assigned; anything it holds and never assigned
kept its old value and makes the rollout stale. The one trap is the namespace: a vLLM model
may report the pre-mapping or the fused name rather than its own parameter's, and then the
set difference accuses the whole model. So the diff is reported only when the reported names
really are its parameters.
"""

import os
import types

import torch

from molt.trainer.vllm.vllm_worker_wrap import WorkerWrap, _weight_sample


def _worker(params, loaded):
    """A WorkerWrap stub holding `params`, whose last broadcast assigned `loaded`."""
    worker = WorkerWrap.__new__(WorkerWrap)
    model = types.SimpleNamespace(named_parameters=lambda: iter(list(params.items())))
    worker.model_runner = types.SimpleNamespace(model=model)
    worker._weight_update_loaded = set(loaded)
    return worker


def test_lists_the_weights_the_broadcast_never_landed_on():
    params = {"model.layers.0.w": torch.zeros(2), "model.layers.0.experts": torch.zeros(2)}
    assert _worker(params, ["model.layers.0.w"]).weight_update_missing() == ["model.layers.0.experts"]


def test_reports_nothing_when_every_weight_was_assigned():
    params = {"model.layers.0.w": torch.zeros(2)}
    assert _worker(params, ["model.layers.0.w"]).weight_update_missing() == []


def test_cannot_verify_an_unrelated_parameter_namespace():
    params = {"model.layers.0.w": torch.zeros(2)}
    assert _worker(params, ["other.layers.0.q"]).weight_update_missing() is None


def test_cannot_verify_when_the_model_reports_nothing():
    assert _worker({"model.layers.0.w": torch.zeros(2)}, []).weight_update_missing() is None


def test_non_float_params_are_not_expected_to_be_assigned():
    params = {"model.layers.0.w": torch.zeros(2), "model.layers.0.idx": torch.tensor([7])}
    assert _worker(params, ["model.layers.0.w"]).weight_update_missing() == []


def _audited_params():
    suffixes = (
        "model.layers.0.linear_attn.in_proj_qkvz.weight",
        "model.layers.0.linear_attn.in_proj_ba.weight",
        "model.layers.3.self_attn.qkv_proj.weight",
        "model.layers.0.mlp.shared_expert.gate_up_proj.weight",
        "model.layers.0.mlp.experts.routed_experts.w13_weight",
        "model.layers.0.mlp.experts.routed_experts.w2_weight",
        "model.layers.0.mlp.gate.weight",
    )
    return {
        f"language_model.{suffix}": torch.nn.Parameter(torch.arange(8, dtype=torch.float32))
        for suffix in suffixes
    }


def _gpt_oss_audited_params():
    suffixes = (
        "model.layers.0.attn.qkv_proj.weight",
        "model.layers.0.attn.o_proj.weight",
        "model.layers.0.mlp.experts.routed_experts.w13_weight",
        "model.layers.0.mlp.experts.routed_experts.w2_weight",
        "model.layers.0.mlp.experts.routed_experts.w13_bias",
        "model.layers.0.mlp.experts.routed_experts.w2_bias",
        "model.layers.0.mlp.router.weight",
    )
    return {
        f"language_model.{suffix}": torch.nn.Parameter(torch.arange(8, dtype=torch.float32))
        for suffix in suffixes
    }


def _dense_qwen_audited_params():
    suffixes = (
        "model.layers.0.linear_attn.in_proj_qkvz.weight",
        "model.layers.0.linear_attn.in_proj_ba.weight",
        "model.layers.3.self_attn.qkv_proj.weight",
    )
    return {
        f"language_model.{suffix}": torch.nn.Parameter(torch.arange(8, dtype=torch.float32))
        for suffix in suffixes
    }


def _audited_worker(params):
    worker = WorkerWrap.__new__(WorkerWrap)
    model = types.SimpleNamespace(named_parameters=lambda: iter(list(params.items())))
    worker.model_runner = types.SimpleNamespace(model=model, get_model=lambda: model)
    return worker


def _capture_router_payload(
    worker,
    params,
    *,
    name="model.layers.0.mlp.router.weight",
    shape=None,
    sample=None,
):
    param = next(param for param_name, param in params.items() if param_name.endswith(name))
    worker._weight_update_payloads["router"] = {
        "name": name,
        "shape": tuple(param.shape) if shape is None else shape,
        "dtype": str(param.dtype),
        "sample": _weight_sample(param) if sample is None else sample,
    }


def test_destination_audit_matches_suffixes_and_detects_in_place_updates():
    params = _audited_params()
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    with torch.no_grad():
        for param in params.values():
            param.add_(1)
    _capture_router_payload(
        worker,
        params,
        name="model.layers.0.mlp.gate.weight",
    )
    worker._weight_update_loaded = set(params)

    report = worker.weight_update_report()

    assert report["unsupported"] == []
    assert report["missing"] == []
    assert len(report["destinations"]) == 7
    for destination in report["destinations"]:
        before, after = destination["before"], destination["after"]
        assert before["data_ptr"] == after["data_ptr"]
        assert before["storage_ptr"] == after["storage_ptr"]
        assert before["sample"] != after["sample"]


def test_qwen_router_payload_audit_matches_exact_destination():
    params = _audited_params()
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    _capture_router_payload(
        worker,
        params,
        name="model.layers.0.mlp.gate.weight",
    )
    worker._weight_update_loaded = set(params)

    router = next(
        destination
        for destination in worker.weight_update_report()["destinations"]
        if destination["label"] == "router"
    )

    assert router["payload_comparison"]["max_abs_diff"] == 0
    assert router["payload_comparison"]["exact"] is True
    assert router["payload_comparison"]["allclose"] is True


def test_qwen_router_payload_audit_accounts_for_destination_dtype_cast():
    params = _audited_params()
    name = "language_model.model.layers.0.mlp.gate.weight"
    source = torch.arange(8, dtype=torch.float32) + 0.1
    params[name] = torch.nn.Parameter(source.to(torch.bfloat16))
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    worker._weight_update_payloads["router"] = {
        "name": "model.layers.0.mlp.gate.weight",
        "shape": tuple(source.shape),
        "dtype": str(source.dtype),
        "sample": _weight_sample(source),
    }
    worker._weight_update_loaded = set(params)

    router = next(
        destination
        for destination in worker.weight_update_report()["destinations"]
        if destination["label"] == "router"
    )

    assert router["payload_comparison"]["payload_dtype"] == "torch.float32"
    assert router["payload_comparison"]["destination_dtype"] == "torch.bfloat16"
    assert router["payload_comparison"]["max_abs_diff"] == 0
    assert router["payload_comparison"]["exact"] is True
    assert router["payload_comparison"]["allclose"] is True


def test_qwen_router_payload_audit_rejects_nonfinite_samples():
    params = _audited_params()
    router_name = "language_model.model.layers.0.mlp.gate.weight"
    params[router_name] = torch.nn.Parameter(torch.full((8,), float("inf")))
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    _capture_router_payload(
        worker,
        params,
        name="model.layers.0.mlp.gate.weight",
        sample=[float("inf")] * 8,
    )
    worker._weight_update_loaded = set(params)

    router = next(
        destination
        for destination in worker.weight_update_report()["destinations"]
        if destination["label"] == "router"
    )
    comparison = router["payload_comparison"]

    assert comparison["payload_nonfinite"] == 8
    assert comparison["destination_nonfinite"] == 8
    assert comparison["max_abs_diff"] == float("inf")
    assert comparison["exact"] is False
    assert comparison["allclose"] is False


def test_qwen_router_payload_audit_detects_numerical_mismatch():
    params = _audited_params()
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    _capture_router_payload(
        worker,
        params,
        name="model.layers.0.mlp.gate.weight",
        sample=[0.0] * 8,
    )
    worker._weight_update_loaded = set(params)

    router = next(
        destination
        for destination in worker.weight_update_report()["destinations"]
        if destination["label"] == "router"
    )

    assert router["payload_comparison"]["max_abs_diff"] == 7
    assert router["payload_comparison"]["exact"] is False
    assert router["payload_comparison"]["allclose"] is False


def test_destination_audit_selects_gpt_oss_fused_attention_and_biased_experts():
    params = _gpt_oss_audited_params()
    worker = _audited_worker(params)

    worker.reset_weight_update_check()
    _capture_router_payload(worker, params)
    worker._weight_update_loaded = set(params)
    report = worker.weight_update_report()

    assert report["unsupported"] == []
    assert report["missing"] == []
    assert {destination["label"] for destination in report["destinations"]} == {
        "gpt_oss_qkv",
        "gpt_oss_o",
        "experts_w13",
        "experts_w2",
        "experts_w13_bias",
        "experts_w2_bias",
        "router",
    }
    comparison = next(
        destination["payload_comparison"]
        for destination in report["destinations"]
        if destination["label"] == "router"
    )
    assert comparison["max_abs_diff"] == 0
    assert comparison["exact"] is True
    assert comparison["allclose"] is True


def test_destination_audit_selects_dense_qwen_boundaries():
    params = _dense_qwen_audited_params()
    worker = _audited_worker(params)

    worker.reset_weight_update_check()
    worker._weight_update_loaded = set(params)
    report = worker.weight_update_report()

    assert report["unsupported"] == []
    assert report["missing"] == []
    assert {destination["label"] for destination in report["destinations"]} == {
        "gdn_qkvz",
        "gdn_ba",
        "full_qkv",
    }


def test_gpt_oss_router_payload_audit_detects_numerical_mismatch():
    params = _gpt_oss_audited_params()
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    _capture_router_payload(worker, params, sample=[0.0] * 8)
    worker._weight_update_loaded = set(params)

    router = next(
        destination
        for destination in worker.weight_update_report()["destinations"]
        if destination["label"] == "router"
    )

    assert router["payload_comparison"]["max_abs_diff"] == 7
    assert router["payload_comparison"]["exact"] is False
    assert router["payload_comparison"]["allclose"] is False


def test_gpt_oss_router_payload_audit_reports_missing_payload():
    params = _gpt_oss_audited_params()
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    worker._weight_update_loaded = set(params)

    report = worker.weight_update_report()

    assert "router: refit payload sample was not captured" in report["unsupported"]


def test_gpt_oss_router_payload_audit_reports_shape_mismatch():
    params = _gpt_oss_audited_params()
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    _capture_router_payload(worker, params, shape=(2, 4))
    worker._weight_update_loaded = set(params)

    report = worker.weight_update_report()

    assert "router: payload shape (2, 4) != destination shape (8,)" in report["unsupported"]


def test_destination_audit_detects_parameter_storage_replacement():
    params = _audited_params()
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    name = "language_model.model.layers.0.linear_attn.in_proj_qkvz.weight"
    params[name] = torch.nn.Parameter(torch.ones(8))
    _capture_router_payload(
        worker,
        params,
        name="model.layers.0.mlp.gate.weight",
    )
    worker._weight_update_loaded = set(params)

    destination = next(
        item for item in worker.weight_update_report()["destinations"] if item["label"] == "gdn_qkvz"
    )

    assert destination["before"]["data_ptr"] != destination["after"]["data_ptr"]
    assert destination["before"]["storage_ptr"] != destination["after"]["storage_ptr"]


def test_destination_audit_reports_unchanged_samples_without_failing():
    params = _audited_params()
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    _capture_router_payload(
        worker,
        params,
        name="model.layers.0.mlp.gate.weight",
    )
    worker._weight_update_loaded = set(params)

    report = worker.weight_update_report()

    assert report["unsupported"] == []
    assert all(
        destination["before"]["sample"] == destination["after"]["sample"]
        for destination in report["destinations"]
    )


def test_destination_audit_reports_missing_required_layout():
    params = _audited_params()
    params.pop("language_model.model.layers.0.mlp.experts.routed_experts.w2_weight")
    worker = _audited_worker(params)
    worker.reset_weight_update_check()
    _capture_router_payload(
        worker,
        params,
        name="model.layers.0.mlp.gate.weight",
    )
    worker._weight_update_loaded = set(params)

    report = worker.weight_update_report()

    assert report["unsupported"] == [
        "experts_w2: expected one '*model.layers.0.mlp.experts.routed_experts.w2_weight', found []"
    ]
    assert len(report["destinations"]) == 6


def test_destination_audit_samples_large_parameters_without_rounding_out_of_bounds():
    name = "language_model.model.layers.0.mlp.gate.weight"
    param = torch.nn.Parameter(torch.zeros(2**24 + 2))
    with torch.no_grad():
        param[-1] = 7
    worker = _audited_worker({name: param})

    worker.reset_weight_update_check()

    assert worker._weight_update_before["router"]["sample"][-1] == 7


