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

import dataclasses
import logging
import os
import socket
from typing import Dict, Type

import ray
import torch
from ray.util.placement_group import PlacementGroup, placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from torch.distributed.fsdp import FSDPModule
from tqdm import tqdm

from molt.models import Actor
from molt.models.base import _detect_moe_arch
from molt.models.utils import masked_mean
from molt.trainer.algorithm.experience import Experience, get_model_parallel_size
from molt.trainer.fsdp import FsdpStrategy
from molt.trainer.placement import get_bundle_indices, ray_noset_visible_devices


class BaseDistributedActor:
    def __init__(self, world_size, rank, master_addr, master_port):
        logging.basicConfig(
            format="%(asctime)s %(levelname)-8s %(message)s",
            level=logging.INFO,
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self._world_size = world_size
        self._rank = rank
        self._master_addr = master_addr if master_addr else self._get_current_node_ip()
        self._master_port = master_port if master_port else self._get_free_port()
        os.environ["MASTER_ADDR"] = self._master_addr
        os.environ["MASTER_PORT"] = str(self._master_port)
        os.environ["WORLD_SIZE"] = str(self._world_size)
        os.environ["RANK"] = str(self._rank)
        # NOTE: Ray will automatically set CUDA_VISIBLE_DEVICES for each actor,
        # unless RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES is set, so
        # set local rank to 0 when the flag is not applicable.
        os.environ["LOCAL_RANK"] = str(ray.get_gpu_ids()[0]) if ray_noset_visible_devices() else "0"

    @staticmethod
    def _get_current_node_ip():
        address = ray._private.services.get_node_ip_address()
        # strip ipv6 address
        return address.strip("[]")

    @staticmethod
    def _get_free_port():
        with socket.socket() as sock:
            sock.bind(("", 0))
            return sock.getsockname()[1]

    def get_master_addr_port(self):
        return self._master_addr, self._master_port


class BaseModelActor(BaseDistributedActor):
    def _setup_distributed(self, strategy: FsdpStrategy):
        # configure strategy
        self.strategy = strategy
        strategy.setup_distributed()

    def init_model_from_pretrained(self, *args, **kwargs):
        raise NotImplementedError()

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def execute_batch(self, method_name: str, all_data, start_idx, end_idx):
        """Call ``self.<method_name>`` once per item in a slice of the batched data.

        Args:
            method_name (str): name of the per-sample method to call.
            all_data (dict): dict of equal-length lists; each is sliced to
                ``[start_idx:end_idx]`` and zipped into per-item kwargs.
            start_idx (int): start of this worker's slice (inclusive).
            end_idx (int): end of this worker's slice (exclusive).

        Returns:
            List[Any]: one result per item in the slice.
        """

        # Get the first parameter to determine list length
        kwargs = {key: value[start_idx:end_idx] for key, value in all_data.items()}
        first_param = next(iter(kwargs.values()))
        list_length = len(first_param)

        # Verify all parameters have same length
        for param_name, param_value in kwargs.items():
            if len(param_value) != list_length:
                raise ValueError(f"Parameter {param_name} has length {len(param_value)}, expected {list_length}")

        # Get the function to execute
        func = getattr(self, method_name)
        if not callable(func):
            raise ValueError(f"Function {method_name} is not callable")

        results = []
        for i in tqdm(range(list_length), desc=f"{method_name}", disable=not self.strategy.is_rank_0()):
            # Create kwargs for single item
            sample_kwargs = {param_name: param_value[i] for param_name, param_value in kwargs.items()}

            result = func(**sample_kwargs)
            results.append(result)

        return results


@ray.remote(num_gpus=1)
class ReferenceModelActor(BaseModelActor):
    def init_model_from_pretrained(self, strategy: FsdpStrategy, pretrain):
        self._setup_distributed(strategy)
        reference_moe_config = (
            dataclasses.replace(strategy.moe_config, reshard_after_forward=True)
            if strategy.moe_config is not None
            else None
        )
        model = Actor(
            pretrain,
            attn_implementation=strategy.args.fsdp.attn_implementation,
            param_dtype=strategy.args.fsdp.param_dtype,
            device_mesh=strategy.device_mesh,
            moe_mesh=strategy.moe_mesh,
            distributed_config=strategy.distributed_config,
            moe_config=reference_moe_config,
            activation_checkpointing=False,
            packing_samples=strategy.args.fsdp.packing_samples,
            temperature=strategy.args.rollout.temperature,
            routing_replay=(
                getattr(getattr(strategy.args, "train", None), "routing_replay", False)
                and _detect_moe_arch(pretrain)
            ),
            # The reference never updates, so a second fp32 master copy only inflates
            # load-time memory. Store BF16 weights directly; forward compute is already BF16.
            use_fp32_master_weights=False,
        )
        strategy.print(model)

        self.model = self.strategy.prepare(model)
        self.model.eval()
        self._offload_enabled = bool(getattr(getattr(strategy.args, "ref", None), "offload", False))
        self._offloaded = False
        if self._offload_enabled:
            self.offload()

    @torch.no_grad()
    def offload(self) -> None:
        if not self._offload_enabled or self._offloaded:
            return
        torch.cuda.synchronize()
        # FSDP reshard is non-recursive, so release nested full parameters before
        # moving the reference's local shards to CPU.
        for module in reversed(list(self.model.modules())):
            if isinstance(module, FSDPModule):
                module.reshard()
        self.model.cpu()
        self._offloaded = True
        torch.cuda.empty_cache()
        if os.environ.get("MOLT_QAT_MEMORY_DIAGNOSTICS") == "1" and getattr(self, "_rank", 0) == 0:
            cuda_tensors = 0
            cuda_bytes = 0
            for tensors in (self.model.parameters(), self.model.buffers()):
                for tensor in tensors:
                    if tensor.is_cuda:
                        cuda_tensors += 1
                        cuda_bytes += tensor.numel() * tensor.element_size()
            device = torch.cuda.current_device()
            free, total = torch.cuda.mem_get_info(device)
            print(
                f"[QATMemory] reference_offloaded cuda_tensors={cuda_tensors} "
                f"cuda_tensor_gib={cuda_bytes / 1024**3:.3f} "
                f"allocated_gib={torch.cuda.memory_allocated(device) / 1024**3:.3f} "
                f"reserved_gib={torch.cuda.memory_reserved(device) / 1024**3:.3f} "
                f"free_gib={free / 1024**3:.3f} total_gib={total / 1024**3:.3f}",
                flush=True,
            )

    @torch.no_grad()
    def backload(self) -> None:
        if not self._offload_enabled or not self._offloaded:
            return
        torch.cuda.empty_cache()
        self.model.to(torch.cuda.current_device())
        self._offloaded = False
        torch.cuda.synchronize()

    def forward(self, experience) -> torch.Tensor:
        """Reference log-probs for one rollout Experience. reload() first fetches the sample's heavy
        tensors (token ids / images) from the producing runner's shared-memory store — they reach
        this rank straight from the runner, never through the controller. Called per sample by
        execute_batch; the controller attaches the result as base_action_log_probs."""
        experience = experience.reload()
        device = torch.cuda.current_device()

        # VLM: merge pre-processed multimodal inputs.
        mm_inputs = {}
        if experience.mm_train_inputs and getattr(self.model, "is_vlm", False):
            from molt.utils.vlm_utils import merge_mm_train_inputs

            mm_inputs = merge_mm_train_inputs(experience.mm_train_inputs, device)

        with torch.no_grad():
            output = self.model(
                experience.sequences.to(device),
                experience.action_mask.to(device),
                experience.attention_mask.to(device),
                **mm_inputs,
            )
        return output["action_log_probs"].to("cpu")

    def collect_opd_action_hidden(self, experience) -> Experience | None:
        """Collect detached BF16 teacher states at the dense action-token positions."""
        experience = experience.reload()
        device = torch.cuda.current_device()
        mm_inputs = {}
        if experience.mm_train_inputs and getattr(self.model, "is_vlm", False):
            from molt.utils.vlm_utils import merge_mm_train_inputs

            mm_inputs = merge_mm_train_inputs(experience.mm_train_inputs, device)
        with torch.no_grad():
            output = self.model(
                experience.sequences.to(device),
                experience.action_mask.to(device),
                experience.attention_mask.to(device),
                return_action_hidden=True,
                routed_experts=experience.routed_experts.to(device)
                if experience.routed_experts is not None
                else None,
                **mm_inputs,
            )
        experience.opd_ref_action_hidden = output["action_hidden_states"].to("cpu", dtype=torch.bfloat16)
        experience.info["opd/full_vocab"] = torch.ones(experience.action_mask.shape[0])
        if self._rank % get_model_parallel_size(self.strategy.args) == 0:
            return experience.offload()
        return None

    def score_opd_support(self, experience) -> Experience | None:
        """Score the student's fixed support and attach the direct candidate advantages."""
        experience = experience.reload()
        device = torch.cuda.current_device()
        mm_inputs = {}
        if experience.mm_train_inputs and getattr(self.model, "is_vlm", False):
            from molt.utils.vlm_utils import merge_mm_train_inputs

            mm_inputs = merge_mm_train_inputs(experience.mm_train_inputs, device)

        with torch.no_grad():
            output = self.model(
                experience.sequences.to(device),
                experience.action_mask.to(device),
                experience.attention_mask.to(device),
                opd_topk_ids=experience.opd_topk_ids.to(device),
                **mm_inputs,
            )
            student = experience.opd_topk_log_probs.to(device).float()
            teacher = output["opd_topk_log_probs"].float()
            weights = torch.softmax(student, dim=1)
            action_mask = experience.action_mask.to(device)
            candidate_kl = (student - teacher) * weights
            advantages = -candidate_kl * action_mask.unsqueeze(1)
            token_kl = candidate_kl.sum(dim=1)

            student_log_mass = torch.logsumexp(student, dim=1)
            teacher_log_mass = torch.logsumexp(teacher, dim=1)
            support_mass = student_log_mass.exp()
            teacher_support_mass = teacher_log_mass.exp()
            conditional_kl = (
                weights
                * (
                    student
                    - student_log_mass.unsqueeze(1)
                    - teacher
                    + teacher_log_mass.unsqueeze(1)
                )
            ).sum(dim=1)
            support_log_mass_gap = student_log_mass - teacher_log_mass
            surrogate_sum = conditional_kl + support_log_mass_gap
            outside_gradient_scale = -torch.expm1(student_log_mass) * surrogate_sum

            mean_kl = masked_mean(token_kl, action_mask, dim=-1)
            experience.info["kl"] = mean_kl.to("cpu")
            experience.info["logprobs_diff"] = mean_kl.to("cpu")
            experience.info["return"] = (-mean_kl).to("cpu")
            diagnostics = {
                "support_mass": support_mass,
                "teacher_support_mass": teacher_support_mass,
                "conditional_kl": conditional_kl,
                "support_log_mass_gap": support_log_mass_gap,
                "surrogate_sum": surrogate_sum,
                "outside_gradient_scale": outside_gradient_scale,
            }
            for name, value in diagnostics.items():
                metric = "opd/topk_support_mass" if name == "support_mass" else f"opd/topk_{name}"
                experience.info[metric] = masked_mean(value, action_mask, dim=-1).to("cpu")

            onset = experience.info.get("opd/repetition_first_onset")
            detected = experience.info.get("opd/repetition_onset_detected")
            if onset is None or detected is None:
                onset = torch.zeros(action_mask.shape[0], device=device, dtype=torch.long)
                detected = torch.zeros(action_mask.shape[0], device=device, dtype=torch.bool)
            else:
                onset = onset.to(device).reshape(-1).long()
                detected = detected.to(device).reshape(-1).bool()
            action_ordinal = action_mask.long().cumsum(dim=-1) - 1
            relative_position = action_ordinal - onset.unsqueeze(-1)
            onset_windows = (
                ("m256_to_m1", -256, -1),
                ("p0_to_p127", 0, 127),
                ("p128_to_p255", 128, 255),
                ("p256_to_p511", 256, 511),
                ("p512_to_p1024", 512, 1024),
            )
            for window_name, lower, upper in onset_windows:
                window_mask = (
                    action_mask.bool()
                    & detected.unsqueeze(-1)
                    & (relative_position >= lower)
                    & (relative_position <= upper)
                )
                prefix = f"opd/onset/{window_name}"
                experience.info[f"{prefix}/token_count"] = window_mask.sum(dim=-1).to("cpu")
                for name, value in diagnostics.items():
                    experience.info[f"{prefix}/{name}_sum"] = (value * window_mask).sum(dim=-1).to(
                        "cpu"
                    )

            experience.info["opd/topk_k"] = torch.full_like(mean_kl, student.shape[1]).to("cpu")
            experience.opd_topk_advantages = advantages.to("cpu")
            experience.opd_topk_log_probs = None

        if self._rank % get_model_parallel_size(self.strategy.args) == 0:
            return experience.offload()
        return None


class RayActorGroup:
    """
    A group of ray actors
    Functions start with 'async' should return list of object refs

    Args:
        num_nodes (int): Number of nodes for this actor group.
        num_gpus_per_node (int): Number of gpus for this actor group.
        ray_actor_type (Type[BaseModelActor]): model actor type served by this group.
        pg (PlacementGroup, optional): Placement group to schedule actor on.
            If none, create new placement group automatically. Defaults to None.
        num_gpus_per_actor (float, optional): Number of gpus allocated for each actor.
            If < 1.0, multiple models can share same gpu. Defaults to 1.
    """

    def __init__(
        self,
        num_nodes,
        num_gpus_per_node,
        ray_actor_type: Type[BaseModelActor],
        pg: PlacementGroup = None,
        num_gpus_per_actor=1,
        duplicate_actors: int = 1,
        resources: Dict[str, float] = None,
        num_resources_per_node: int = None,
        startup_timeout: float | None = None,
        startup_resources: list | None = None,
    ) -> None:
        self._num_nodes = num_nodes
        self._num_gpus_per_node = num_gpus_per_node
        self.ray_actor_type = ray_actor_type
        # CP/TP ranks share data; EP ranks do not.
        self.duplicate_actors = duplicate_actors

        # custom resources, see https://docs.ray.io/en/latest/ray-core/scheduling/resources.html
        self._resources = resources
        self._num_resources_per_node = num_resources_per_node
        self._startup_timeout = startup_timeout

        self._initiate_actors(pg, num_gpus_per_actor, startup_resources)

    @property
    def effective_num_actors(self) -> int:
        """Number of independent data/forward workers in this model group."""
        return len(self._actor_handlers) // self.duplicate_actors

    def _initiate_actors(self, pg, num_gpus_per_actor, startup_resources=None):
        world_size = self._num_nodes * self._num_gpus_per_node

        # Use placement group to lock resources for models of same type
        if self._num_gpus_per_node > 1 and pg is None:
            bundles = [{"GPU": 1, "CPU": 1} for _ in range(self._num_nodes * self._num_gpus_per_node)]
            if self._resources:
                resources_name = list(self._resources.keys())[0]
                for i in range(len(bundles)):
                    bundles[i][resources_name] = self._num_resources_per_node

            # PACK (not SPREAD) packs the actor's GPUs onto as few nodes as possible.
            pg = placement_group(bundles, strategy="PACK")
            if startup_resources is not None:
                startup_resources.append(("placement_group", pg))

        # Ray PACK does NOT guarantee bundle index == node order (ray #51117): at
        # >2 nodes Ray can interleave bundle indices across nodes, so rank i -> bundle i
        # scatters the EP=8/CP=8 group across a node boundary and deep_ep's intra-node
        # NVLink dispatch hits a cross-node peer (illegal memory access, deep_ep.cpp:278;
        # 2 nodes happened to pack contiguously, 4 nodes did not). Map rank i -> the i-th
        # bundle in NODE-SORTED order so each EP/CP group stays within one node.
        bundle_order = list(range(world_size))
        if pg is not None:
            ray.get(pg.ready(), **({"timeout": self._startup_timeout} if self._startup_timeout is not None else {}))
            bundle_order = get_bundle_indices(pg, 0, world_size)

        def _spawn(rank, master_addr, master_port):
            options = {
                "num_cpus": num_gpus_per_actor,
                "num_gpus": num_gpus_per_actor,
                "resources": self._resources,
            }
            if pg:
                options["scheduling_strategy"] = PlacementGroupSchedulingStrategy(
                    placement_group=pg, placement_group_bundle_index=bundle_order[rank]
                )
            actor = self.ray_actor_type.options(**options).remote(world_size, rank, master_addr, master_port)
            if startup_resources is not None and pg is None:
                startup_resources.append(("actor", actor))
            return actor

        master_actor = _spawn(0, None, None)
        self._actor_handlers = [master_actor]
        if world_size > 1:
            master_addr, master_port = ray.get(master_actor.get_master_addr_port.remote(),
                                              **({"timeout": self._startup_timeout} if self._startup_timeout is not None else {}))
            for rank in range(1, world_size):
                self._actor_handlers.append(_spawn(rank, master_addr, master_port))

    def async_init_model_from_pretrained(
        self,
        *args,
        **kwargs,
    ):
        """Init model from pretrained checkpoint.

        Returns:
            List: list of remote object refs.
        """
        return [actor.init_model_from_pretrained.remote(*args, **kwargs) for actor in self._actor_handlers]

    def async_export_hf_model(self):
        """Export HF safetensors snapshot from each actor (rank 0 writes).

        Returns:
            List: list of remote object refs.
        """
        return [actor.export_hf_model.remote() for actor in self._actor_handlers]

    def async_run_method(self, method_name, *args, **kwargs):
        refs = []
        for actor in self._actor_handlers:
            method = getattr(actor, method_name)
            refs.append(method.remote(*args, **kwargs))
        return refs

    def async_run_method_batch(self, method_name, **kwargs):
        """Run method on all actors with batched input data asynchronously using round-robin scheduling.
        Each actor processes one chunk of data at a time. Actors in the same ring / tensor parallel group process the same chunk.

        Args:
            method_name (str): Name of the method to run
            **kwargs: Keyword arguments for the method. Each value should be a list/tensor of the same length.

        Returns:
            List[ray.ObjectRef]: List of remote object references to the results
        """
        # Check if all kwargs parameters are iterable
        for key, value in kwargs.items():
            if not hasattr(value, "__len__"):
                raise ValueError(f"Parameter {key} must be iterable")

        # Get the length of the first parameter as reference
        first_param = next(iter(kwargs.values()))
        total_length = len(first_param)

        # Verify all parameters have the same length
        for key, value in kwargs.items():
            if len(value) != total_length:
                raise ValueError(
                    f"All parameters must have the same length. {key} has length {len(value)}, expected {total_length}"
                )

        # Calculate chunk size based on number of effective actors (considering ring groups)
        num_actors = len(self._actor_handlers)
        effective_actors = num_actors // self.duplicate_actors
        if total_length == 0 or total_length < effective_actors:
            raise ValueError(
                f"Insufficient batch size for async_run_method_batch: total_length={total_length}, "
                f"effective_actors={effective_actors}"
            )
        base_chunk_size, remainder = divmod(total_length, effective_actors)
        # Each forward is an FSDP all-gather (a collective over the DP group), so every DP rank must run
        # the same number of forwards; an uneven split would deadlock the rank with an extra item. The
        # batch is built to divide evenly (samples_generator hands back complete groups => a multiple of
        # n_samples), so fail loud here if that invariant is ever broken rather than silently hang.
        if remainder != 0:
            raise ValueError(
                f"async_run_method_batch: batch of {total_length} is not divisible across "
                f"{effective_actors} DP ranks (remainder {remainder}); an uneven per-rank forward count "
                "deadlocks the FSDP all-gather. Ensure the rollout batch is a multiple of the DP-rank "
                "count (complete groups: rollout.batch_size * n_samples_per_prompt)."
            )

        # Pre-slice data before ray.put so each worker only receives its chunk.
        # This avoids transferring the full batch to every node (critical at scale).
        refs = []
        for chunk_idx in range(effective_actors):
            start_idx = chunk_idx * base_chunk_size
            end_idx = start_idx + base_chunk_size

            chunk_data = {key: value[start_idx:end_idx] for key, value in kwargs.items()}
            chunk_ref = ray.put(chunk_data)

            for j in range(self.duplicate_actors):
                actor_idx = chunk_idx * self.duplicate_actors + j
                actor = self._actor_handlers[actor_idx]
                refs.append(actor.execute_batch.remote(method_name, chunk_ref, 0, base_chunk_size))

        return refs
