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

import os
import ipaddress
import math


def _node_selector(name):
    """Explicit run-scoped placement, without changing a live Ray cluster."""
    if not isinstance(name, str) or not name.startswith('nodes:'):
        return None
    ips = name[len('nodes:'):].split(',')
    if not ips or len(set(ips)) != len(ips):
        raise ValueError('Node selectors require distinct IP addresses')
    for ip in ips:
        ipaddress.ip_address(ip)
    return ['node:' + ip for ip in ips]


_BUILTIN_RAY_RESOURCES = {
    "CPU",
    "GPU",
    "memory",
    "object_store_memory",
}


def validate_role_resource_names(vllm_resource_name, fsdp_resource_name):
    """Validate role placement; one explicit node may host disjoint GPU groups."""
    if (vllm_resource_name is None) != (fsdp_resource_name is None):
        raise ValueError("--ray.vllm_resource_name and --ray.fsdp_resource_name must be set together")
    if vllm_resource_name is None:
        return False

    names = (vllm_resource_name, fsdp_resource_name)
    if any(not isinstance(name, str) or not name.strip() or name != name.strip() for name in names):
        raise ValueError("Ray role resource names must be non-empty strings without surrounding whitespace")
    shared_node = _shared_explicit_node(vllm_resource_name, fsdp_resource_name)
    if vllm_resource_name == fsdp_resource_name and not shared_node:
        raise ValueError("vLLM and FSDP Ray role resource names must be different")
    for name in names:
        _node_selector(name)
    builtin = {name.lower() for name in _BUILTIN_RAY_RESOURCES}
    if any(name.lower() in builtin for name in names):
        raise ValueError("Ray role resources must be custom names, not GPU, CPU, memory, or object_store_memory")
    return True


def _shared_explicit_node(vllm_resource_name, fsdp_resource_name):
    selected = _node_selector(vllm_resource_name)
    return bool(selected and len(selected) == 1 and vllm_resource_name == fsdp_resource_name)


def annotate_resource_bundles(bundles, resource_name, quantity):
    """Add one custom resource requirement to each placement-group bundle."""
    if resource_name is None:
        return bundles
    if quantity <= 0:
        raise ValueError(f"Ray resource quantity must be positive, got {quantity}")
    nodes = _node_selector(resource_name)
    if nodes:
        if len(bundles) < len(nodes):
            raise ValueError('Explicit placement requires at least one bundle per selected node')
        # Keep training ranks node-contiguous. Node resources are affinity tokens;
        # actual CPU/GPU resources in each bundle enforce physical capacity.
        return [dict(bundle, **{nodes[i * len(nodes) // len(bundles)]: 0.001})
                for i, bundle in enumerate(bundles)]
    return [dict(bundle, **{resource_name: quantity}) for bundle in bundles]


def validate_role_resource_cluster(
    nodes,
    vllm_resource_name,
    fsdp_resource_name,
    *,
    vllm_required_gpus,
    vllm_required_units,
    vllm_bundle_gpus,
    vllm_bundle_units,
    fsdp_required_gpus,
    fsdp_required_units,
    fsdp_bundle_gpus=1,
    fsdp_bundle_units=1,
):
    """Fail before placement-group creation when role resources cannot fit."""
    if not validate_role_resource_names(vllm_resource_name, fsdp_resource_name):
        return

    shared_node = _shared_explicit_node(vllm_resource_name, fsdp_resource_name)
    role_nodes = {vllm_resource_name: [], fsdp_resource_name: []}
    def has_role(resources, name):
        selected = _node_selector(name)
        return any(resources.get(key, 0) > 0 for key in selected) if selected else resources.get(name, 0) > 0
    for node in nodes:
        if not node.get("Alive", True):
            continue
        resources = node.get("Resources", {})
        has_vllm = has_role(resources, vllm_resource_name)
        has_fsdp = has_role(resources, fsdp_resource_name)
        if has_vllm and has_fsdp and not shared_node:
            raise RuntimeError(
                f"Ray node {node.get('NodeManagerAddress', '<unknown>')} advertises both "
                f"{vllm_resource_name!r} and {fsdp_resource_name!r}; start role resources on separate nodes."
            )
        if has_vllm:
            role_nodes[vllm_resource_name].append(node)
        if has_fsdp and not (shared_node and has_vllm):
            role_nodes[fsdp_resource_name].append(node)

    if shared_node:
        candidates = role_nodes[vllm_resource_name]
        # Each role fitting alone is insufficient: both placement groups remain
        # resident. Ray's integer GPU reservations assign disjoint physical GPUs.
        needed = (math.ceil(vllm_required_gpus / vllm_bundle_gpus) * vllm_bundle_gpus
                  + math.ceil(fsdp_required_gpus / fsdp_bundle_gpus) * fsdp_bundle_gpus)
        if len(candidates) == 1 and candidates[0].get("Resources", {}).get("GPU", 0) < needed:
            raise RuntimeError(f"Shared explicit node needs {needed} GPUs for both roles together")

    requirements = (
        (vllm_resource_name, vllm_required_gpus, vllm_required_units, vllm_bundle_gpus, vllm_bundle_units),
        (fsdp_resource_name, fsdp_required_gpus, fsdp_required_units, fsdp_bundle_gpus, fsdp_bundle_units),
    )
    for name, required_gpus, required_units, bundle_gpus, bundle_units in requirements:
        candidates = role_nodes[name]
        selected = _node_selector(name)
        if selected:
            if len(candidates) != len(selected):
                raise RuntimeError('Not every explicitly selected Ray node is alive: ' + name)
            per_node_bundles = math.ceil(math.ceil(required_gpus / bundle_gpus) / len(selected))
            if any(node.get('Resources', {}).get('GPU', 0) < per_node_bundles * bundle_gpus for node in candidates):
                raise RuntimeError('Explicit node placement cannot fit its GPU bundles: ' + name)
        if not candidates:
            other = fsdp_resource_name if name == vllm_resource_name else vllm_resource_name
            raise RuntimeError(
                f"No Ray node advertises {name!r}. Start the role node with "
                f"ray start --resources='{{\"{name}\":8}}' (and the other role with "
                f"{{\"{other}\":8}})."
            )
        total_gpus = sum(node.get("Resources", {}).get("GPU", 0) for node in candidates)
        total_units = total_gpus if selected else sum(node.get("Resources", {}).get(name, 0) for node in candidates)
        if total_gpus < required_gpus or total_units < required_units:
            raise RuntimeError(
                f"Ray role {name!r} has insufficient capacity: need {required_gpus} GPUs and "
                f"{required_units} resource units, found {total_gpus} GPUs and {total_units} units. "
                f"Advertise at least {{\"{name}\":8}} alongside the role's GPUs."
            )
        if max(node.get("Resources", {}).get("GPU", 0) for node in candidates) < bundle_gpus or max(
            node.get("Resources", {}).get('GPU' if selected else name, 0) for node in candidates
        ) < bundle_units:
            raise RuntimeError(
                f"No node with Ray role {name!r} can fit one placement bundle requiring "
                f"{bundle_gpus} GPUs and {bundle_units} resource units."
            )


# Address https://github.com/ray-project/ray/issues/51117
# This function is used to get the bundle indices of a placement group
# and ensure that the bundles placed on the same node are grouped together.
def get_bundle_indices(placement_group, index, length):
    import ray

    pg_infos = ray.util.placement_group_table(placement_group)

    node_id_to_bundles = {}
    for bundle, node_id in pg_infos["bundles_to_node_id"].items():
        node_id_to_bundles.setdefault(node_id, []).append(bundle)

    sorted_bundle_indices = sum(node_id_to_bundles.values(), [])
    return sorted_bundle_indices[index * length : (index + 1) * length]


def model_placement_strategy() -> str:
    """PACK the actor's GPUs node-contiguously (rank i -> bundle i is assigned
    directly, without get_bundle_indices re-grouping). SPREAD interleaves bundles
    across nodes, which scatters the EP/CP group across nodes and makes deep_ep's
    intra-node NVLink dispatch hit a cross-node peer (illegal memory access on the
    >1-node actor). PACK keeps EP=8/CP=8 within one node, matching torchrun/SFT."""
    return "PACK"


def ray_noset_visible_devices(env_vars=os.environ):
    # CUDA-only: refer to
    # https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/nvidia_gpu.py#L95-L96
    return bool(env_vars.get("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"))
