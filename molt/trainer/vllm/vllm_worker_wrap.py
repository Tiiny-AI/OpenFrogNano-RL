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


def _weight_sample(tensor):
    import torch

    flat = tensor.detach().reshape(-1)
    sample_count = min(64, flat.numel())
    indices = torch.arange(sample_count, device=flat.device, dtype=torch.long)
    if sample_count > 1:
        indices.mul_(flat.numel() - 1).floor_divide_(sample_count - 1)
    return flat.index_select(0, indices).float().cpu().tolist()


class WorkerWrap:
    def init_process_group(self, master_address, master_port, rank_offset, world_size, group_name, backend="nccl"):
        """Init torch process group for model weights update"""
        import torch

        from molt.utils.distributed_util import stateless_init_process_group

        assert torch.distributed.is_initialized(), "default torch process group must be initialized"
        assert group_name != "", "group name must not be empty"

        # One rank per vLLM worker GPU. The mp executor places an engine's whole
        # TP*DP worker set in a single torch world (get_rank() is global across the
        # data-parallel replicas), so the plain offset already gives every worker a
        # unique weight-sync rank.
        rank = torch.distributed.get_rank() + rank_offset
        self._model_update_group = stateless_init_process_group(
            master_address,
            master_port,
            rank,
            world_size,
            self.device,
        )
        print(
            f"init_process_group: master_address={master_address}, master_port={master_port}, "
            f"rank={rank}, world_size={world_size}, group_name={group_name}, "
            f"available={self._model_update_group.available}, "
            f"disabled={self._model_update_group.disabled}",
        )

    def begin_layerwise_reload(self):
        """Buffer incoming weights until vLLM can repack each complete layer."""
        from vllm.model_executor.model_loader.reload import initialize_layerwise_reload

        get_model = getattr(self.model_runner, "get_model", None)
        model = get_model() if callable(get_model) else self.model_runner.model
        self._layerwise_reload_enabled = True
        initialize_layerwise_reload(model)

    def end_layerwise_reload(self):
        """Process buffered weights and restore vLLM runtime tensor storage."""
        from vllm.model_executor.model_loader.reload import finalize_layerwise_reload

        if not getattr(self, "_layerwise_reload_enabled", True):
            return
        get_model = getattr(self.model_runner, "get_model", None)
        model = get_model() if callable(get_model) else self.model_runner.model
        finalize_layerwise_reload(model, self.model_config)

    def update_weights_packed(self, metas):
        """Receive ONE packed broadcast carrying many weights.

        ``metas`` is a list of ``(name, dtype, shape)``. Producer (rank 0 in
        the trainer) cats all tensors into a single uint8 buffer in the same
        order; here we split + reinterpret-cast back. Replaces thousands of
        per-tensor RPC+broadcast pairs with a handful of ~1 GiB ones.

        Dtype-faithful: each meta carries the sender's own per-param dtype, which
        may differ from ``model_config.dtype`` (e.g. an fp32-kept MoE router/gate).
        We reconstruct each tensor at its *sent* dtype
        (per-meta ``dtype.itemsize`` / ``view(dtype)``) and hand it to vLLM's
        ``load_weights``, which casts to that param's target dtype via
        ``param.data.copy_()``. We must therefore NOT assert a single uniform dtype
        here — the old assert forced every weight through bf16 and silently
        downcast fp32-kept params, corrupting routing.
        """
        import math

        import torch

        sizes = [math.prod(shape) * dtype.itemsize for _, dtype, shape in metas]

        buf = torch.empty(sum(sizes), dtype=torch.uint8, device="cuda")
        self._model_update_group.broadcast(buf, src=0, stream=torch.cuda.current_stream())

        weights = [
            (name, part.view(dtype).view(*shape)) for (name, dtype, shape), part in zip(metas, buf.split(sizes))
        ]
        if not getattr(self, "_debug_printed", False):
            print(
                f"RECEIVER_SAMPLE name={weights[0][0]} values="
                f"{_weight_sample(weights[0][1])[:8]}",
                flush=True,
            )
            self._debug_printed = True
        payloads = getattr(self, "_weight_update_payloads", None)
        if payloads is not None:
            for name, weight in weights:
                if name.endswith(
                    (
                        "model.layers.0.mlp.router.weight",
                        "model.layers.0.mlp.gate.weight",
                    )
                ):
                    payloads["router"] = {
                        "name": name,
                        "shape": tuple(weight.shape),
                        "dtype": str(weight.dtype),
                        "sample": _weight_sample(weight),
                    }
        get_model = getattr(self.model_runner, "get_model", None)
        model = get_model() if callable(get_model) else self.model_runner.model
        loaded = model.load_weights(weights=weights)
        # Collect the names vLLM says it assigned, for the exact by-name coverage check
        # (--train.check_weight_update_equal). Only armed between reset/report calls.
        if getattr(self, "_weight_update_loaded", None) is not None and loaded:
            self._weight_update_loaded.update(loaded)
        # Warn on EVERY refit flush that vLLM ignored entirely (loaded nothing) -- a real
        # name-format break silently drops those updates -> stale rollout weights.
        # `load_weights` returns the set of *vLLM-internal* param names it assigned, which
        # differ from the HF names we send (vLLM's WeightsMapper strips the outer `model.`
        # prefix and fuses qkv/gate_up), so a per-name diff against our sent names would
        # false-positive on every remapped/fused weight. Keying off "loaded 0 of N" avoids
        # that: a healthy flush maps to >0 params; only a genuine mismatch maps to none.
        # No other refit logging.
        if loaded is not None and len(loaded) == 0 and weights:
            print(
                f"[refit] WARNING: vLLM loaded 0 of {len(weights)} refit weights in a flush "
                f"(names unrecognized -> dropped, rollout stays stale); sample sent: "
                f"{[name for name, _ in weights][:10]}",
                flush=True,
            )
        # The RPC must not return while asynchronous device copies are still in
        # flight; the next flush may reuse the receive buffer before finalization.
        torch.accelerator.synchronize()
        del buf

    def reset_weight_update_check(self):
        """Arm refit coverage and CUDA-Graph destination-storage checks."""
        self._weight_update_loaded = set()
        get_model = getattr(self.model_runner, "get_model", None)
        model = get_model() if callable(get_model) else self.model_runner.model
        params = dict(model.named_parameters())
        if any(name.endswith("model.layers.0.attn.qkv_proj.weight") for name in params):
            suffixes = {
                "gpt_oss_qkv": "model.layers.0.attn.qkv_proj.weight",
                "gpt_oss_o": "model.layers.0.attn.o_proj.weight",
                "experts_w13": "model.layers.0.mlp.experts.routed_experts.w13_weight",
                "experts_w2": "model.layers.0.mlp.experts.routed_experts.w2_weight",
                "experts_w13_bias": "model.layers.0.mlp.experts.routed_experts.w13_bias",
                "experts_w2_bias": "model.layers.0.mlp.experts.routed_experts.w2_bias",
                "router": "model.layers.0.mlp.router.weight",
            }
        elif any(name.endswith("model.layers.0.mlp.gate.weight") for name in params):
            suffixes = {
                "gdn_qkvz": "model.layers.0.linear_attn.in_proj_qkvz.weight",
                "gdn_ba": "model.layers.0.linear_attn.in_proj_ba.weight",
                "full_qkv": "model.layers.3.self_attn.qkv_proj.weight",
                "shared_gate_up": "model.layers.0.mlp.shared_expert.gate_up_proj.weight",
                "experts_w13": "model.layers.0.mlp.experts.routed_experts.w13_weight",
                "experts_w2": "model.layers.0.mlp.experts.routed_experts.w2_weight",
                "router": "model.layers.0.mlp.gate.weight",
            }
        else:
            suffixes = {
                "gdn_qkvz": "model.layers.0.linear_attn.in_proj_qkvz.weight",
                "gdn_ba": "model.layers.0.linear_attn.in_proj_ba.weight",
                "full_qkv": "model.layers.3.self_attn.qkv_proj.weight",
            }
        self._weight_update_before = {}
        self._weight_update_payloads = {}
        self._weight_update_unsupported = []
        for label, suffix in suffixes.items():
            matches = [(name, param) for name, param in params.items() if name.endswith(suffix)]
            if len(matches) != 1:
                self._weight_update_unsupported.append(
                    f"{label}: expected one '*{suffix}', found {[name for name, _ in matches]}"
                )
                continue
            name, param = matches[0]
            self._weight_update_before[label] = {
                "name": name,
                "shape": tuple(param.shape),
                "stride": tuple(param.stride()),
                "dtype": str(param.dtype),
                "storage_offset": param.storage_offset(),
                "data_ptr": param.data_ptr(),
                "storage_ptr": param.untyped_storage().data_ptr(),
                "sample": _weight_sample(param),
            }

    def weight_update_missing(self):
        """This worker's float params that the broadcast never assigned, by exact name.

        ``None`` when the names are not comparable — vLLM custom loaders may report fused
        parameters or buffers that do not share ``named_parameters()`` names.
        """
        loaded, self._weight_update_loaded = getattr(self, "_weight_update_loaded", None), None
        if not loaded:
            return None
        get_model = getattr(self.model_runner, "get_model", None)
        model = get_model() if callable(get_model) else self.model_runner.model
        held = {name for name, param in model.named_parameters() if param.is_floating_point()}
        return sorted(held - loaded) if loaded <= held else None

    def weight_update_report(self):
        """Return refit coverage plus selected destination storage before and after loading."""
        import torch

        missing = self.weight_update_missing()
        before, self._weight_update_before = getattr(self, "_weight_update_before", {}), None
        payloads, self._weight_update_payloads = getattr(self, "_weight_update_payloads", {}), None
        unsupported, self._weight_update_unsupported = getattr(
            self, "_weight_update_unsupported", []
        ), None
        get_model = getattr(self.model_runner, "get_model", None)
        model = get_model() if callable(get_model) else self.model_runner.model
        params = dict(model.named_parameters())
        destinations = []
        for label, old in before.items():
            param = params.get(old["name"])
            if param is None:
                unsupported.append(f"{label}: destination {old['name']!r} disappeared after refit")
                continue
            after = {
                "name": old["name"],
                "shape": tuple(param.shape),
                "stride": tuple(param.stride()),
                "dtype": str(param.dtype),
                "storage_offset": param.storage_offset(),
                "data_ptr": param.data_ptr(),
                "storage_ptr": param.untyped_storage().data_ptr(),
                "sample": _weight_sample(param),
            }
            destination = {"label": label, "before": old, "after": after}
            if label == "router":
                payload = payloads.get("router")
                if payload is None:
                    unsupported.append("router: refit payload sample was not captured")
                elif payload["shape"] != after["shape"]:
                    unsupported.append(
                        f"router: payload shape {payload['shape']} != destination shape {after['shape']}"
                    )
                else:
                    payload_sample = torch.tensor(payload["sample"], dtype=param.dtype).float()
                    destination_sample = torch.tensor(after["sample"], dtype=torch.float32)
                    payload_finite = torch.isfinite(payload_sample)
                    destination_finite = torch.isfinite(destination_sample)
                    both_finite = bool(payload_finite.all().item() and destination_finite.all().item())
                    delta = (payload_sample - destination_sample).abs()
                    destination["payload_comparison"] = {
                        "payload_name": payload["name"],
                        "payload_dtype": payload["dtype"],
                        "destination_dtype": after["dtype"],
                        "payload_nonfinite": int((~payload_finite).sum()),
                        "destination_nonfinite": int((~destination_finite).sum()),
                        "max_abs_diff": delta.max().item() if both_finite and delta.numel() else float("inf"),
                        "exact": bool(both_finite and torch.equal(payload_sample, destination_sample)),
                        "allclose": bool(
                            both_finite
                            and torch.allclose(
                                payload_sample,
                                destination_sample,
                                rtol=1e-6,
                                atol=1e-6,
                            )
                        ),
                    }
            destinations.append(destination)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        return {
            "rank": rank,
            "missing": missing,
            "unsupported": unsupported,
            "destinations": destinations,
        }
