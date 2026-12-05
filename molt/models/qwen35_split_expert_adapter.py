"""Compatibility adapter for Qwen3.5 checkpoints with split expert weights."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch


_DECODER_SPLIT_RE = re.compile(
    r"(?:model\.)?language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<expert>\d+)\.(?P<which>gate_proj|up_proj|down_proj)\.weight$"
)
_DECODER_GROUPED_RE = re.compile(
    r"(?:model\.)?language_model\.layers\.\d+\.mlp\.experts\.(?:gate_and_up_projs|down_projs)$"
)


def checkpoint_has_split_experts(path: str) -> bool:
    """Return whether a local safetensors checkpoint stores decoder experts separately."""
    index_path = Path(path) / "model.safetensors.index.json"
    if not index_path.is_file():
        return False
    keys = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
    return any(_DECODER_SPLIT_RE.fullmatch(key) for key in keys) and not any(
        _DECODER_GROUPED_RE.fullmatch(key) for key in keys
    )


def patch_qwen35_split_expert_adapter(path: str) -> bool:
    """Install the split-expert adapter for a checkpoint that needs it."""
    if not checkpoint_has_split_experts(path):
        return False

    import nemo_automodel.components.models.qwen3_5_moe.model as model_module
    from nemo_automodel.components.models.qwen3_5_moe.state_dict_adapter import (
        Qwen3_5MoeStateDictAdapter,
    )

    if getattr(model_module, "_molt_split_expert_adapter", False):
        return True

    class SplitExpertAdapter(Qwen3_5MoeStateDictAdapter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._molt_split_decoder = checkpoint_has_split_experts(self.pretrained_model_name_or_path or "")

        def to_hf(self, state_dict: dict[str, Any], exclude_key_regex=None, quantization=False, **kwargs):
            result = {}
            for fqn, tensor in state_dict.items():
                if self._molt_split_decoder and _DECODER_GROUPED_RE.fullmatch(fqn):
                    match = re.search(r"layers\.(\d+)\.mlp\.experts\.(gate_and_up_projs|down_projs)$", fqn)
                    assert match is not None
                    layer, kind = match.groups()
                    splits, expert_ids = self._split_experts(tensor)
                    for expert, expert_id in zip(splits, expert_ids):
                        if kind == "gate_and_up_projs":
                            inter = self.moe_config.moe_inter_dim
                            gate = expert[:, :inter].transpose(0, 1)
                            up = expert[:, inter:].transpose(0, 1)
                            pairs = (("gate_proj", gate), ("up_proj", up))
                        else:
                            pairs = (("down_proj", expert.transpose(0, 1)),)
                        for projection, value in pairs:
                            key = f"model.language_model.layers.{layer}.mlp.experts.{expert_id}.{projection}.weight"
                            if exclude_key_regex is None or not re.match(exclude_key_regex, key):
                                result[key] = value
                    continue
                for key, value in super().convert_single_tensor_to_hf(
                    fqn, tensor, exclude_key_regex=exclude_key_regex, quantization=quantization, **kwargs
                ):
                    result[key] = value
            return result

        def _split_experts(self, tensor):
            from nemo_automodel.components.moe import state_dict_utils

            return state_dict_utils.split_experts_weights_dtensor_aware(tensor, self.moe_config.n_routed_experts)

        def from_hf(self, hf_state_dict: dict[str, Any], device_mesh=None, **kwargs):
            split = {}
            remaining = {}
            for key, value in hf_state_dict.items():
                match = _DECODER_SPLIT_RE.fullmatch(key) if self._molt_split_decoder else None
                if match:
                    split.setdefault(match.group("layer"), {}).setdefault(match.group("which"), {})[
                        int(match.group("expert"))
                    ] = value
                else:
                    remaining[key] = value

            native = super().from_hf(remaining, device_mesh=device_mesh, **kwargs)
            for layer, parts in split.items():
                expected = set(parts.get("gate_proj", {})) | set(parts.get("up_proj", {})) | set(
                    parts.get("down_proj", {})
                )
                if not expected:
                    raise RuntimeError(f"No split expert weights at layer {layer}")
                gate_up = []
                down = []
                for expert in sorted(expected):
                    if not {"gate_proj", "up_proj", "down_proj"}.issubset(
                        {kind for kind, values in parts.items() if expert in values}
                    ):
                        raise RuntimeError(f"Missing split expert projection at layer {layer}, expert {expert}")
                    gate = parts["gate_proj"][expert]
                    up = parts["up_proj"][expert]
                    down_weight = parts["down_proj"][expert]
                    if hasattr(gate, "to_local"):
                        gate = gate.to_local()
                        up = up.to_local()
                        down_weight = down_weight.to_local()
                    gate_up.append(torch.cat((gate.transpose(0, 1), up.transpose(0, 1)), dim=1))
                    down.append(down_weight.transpose(0, 1))
                gate_up = torch.stack(gate_up)
                down = torch.stack(down)
                if device_mesh is not None:
                    from nemo_automodel.components.moe import state_dict_utils

                    rank = state_dict_utils.get_submesh(device_mesh, ("ep",)).get_rank()
                    gate_up = state_dict_utils.create_dtensor_from_local(gate_up, device_mesh, rank)
                    down = state_dict_utils.create_dtensor_from_local(down, device_mesh, rank)
                native[f"model.language_model.layers.{layer}.mlp.experts.gate_and_up_projs"] = gate_up
                native[f"model.language_model.layers.{layer}.mlp.experts.down_projs"] = down
            return native

    model_module.Qwen3_5MoeStateDictAdapter = SplitExpertAdapter
    model_module._molt_split_expert_adapter = True
    print(f"[Checkpoint] Qwen3.5 split-expert adapter enabled for {path}", flush=True)
    return True
