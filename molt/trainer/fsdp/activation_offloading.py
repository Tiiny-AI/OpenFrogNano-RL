# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offload submodule checkpoint inputs, with one-group backward lookahead.

This is an independent PP=1 adaptation of Megatron's fine-grained offloading
schedule: commit each submodule separately and keep the last site of each name
on device. It does not import Megatron, change parameters, or resize storages.
Only checkpoint inputs are intercepted; the checkpoint's own hooks rematerialize
intermediates. Inputs must remain immutable, as with ordinary checkpointing.
CUDA copies use two streams; CPU execution uses real synchronous copies for
small numerical tests. CUDA graphs, compile and tensor-parallel DTensor inputs
are outside this eager-only contract.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.autograd.graph import saved_tensors_hooks
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, CheckpointWrapper
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.utils.checkpoint import checkpoint


def language_decoder_layers(model: nn.Module) -> list[nn.Module]:
    """Resolve language blocks after FSDP2 has wrapped the root model."""
    from nemo_automodel.components.distributed import parallelizer
    from torch.distributed.fsdp import FSDPModule

    if isinstance(model, FSDPModule):
        # The pinned AutoModel registry uses pre-sharding classes and class names.
        specs = parallelizer._get_model_layer_group_specs()
        for cls in type(model).__mro__:
            spec = specs.get(cls, specs.get(cls.__name__))
            if spec is None:
                continue
            layers = []
            for path in spec.get("language", ()):
                parallelizer._extend_layers(layers, parallelizer._reduce_attrs(model, [path]))
                if layers:
                    return layers
            raise ValueError("Activation offload found no language decoder layers for the registered model")

    layers = parallelizer.get_model_layer_groups(model).get("language")
    if not layers:
        raise ValueError("Activation offload requires an explicit language decoder layer group")
    return layers


@dataclass(frozen=True)
class ActivationOffloadConfig:
    """Configure eager checkpoint-input offloading; disabled by not building it.

    The first floating tensor leaf in args/kwargs is the primary local
    ``[..., hidden]`` activation. Shared auxiliary inputs stay on device.
    Restored inputs preserve shape, dtype and strides; overlapping or ambiguous
    strided views stay on device. Copies do not preserve storage alias identity.

    Args:
        min_tensor_numel: Skip primary activations smaller than this element count.
        max_inflight_groups: Optional D2H join limit. None inserts no forward
            joins; zero joins every copy.
    """

    min_tensor_numel: int = 1024 * 1024
    max_inflight_groups: int | None = None

    def build(self, *, layers: Sequence[nn.Module]) -> ActivationOffloader:
        """Attach to existing non-reentrant submodule AC without replacing modules.

        Args:
            layers: Decoder layers in forward order, after AC/FSDP construction.

        Returns:
            A model-owned controller. Enter ``microbatch()`` across forward,
            loss construction and backward. Only one live microbatch is allowed.
        """
        if self.min_tensor_numel < 0 or (self.max_inflight_groups is not None and self.max_inflight_groups < 0):
            raise ValueError("Activation offload thresholds must be non-negative")
        sites = []
        for layer in layers:
            if isinstance(layer, CheckpointWrapper):
                raise ValueError("Activation offload requires submodule AC, not whole-layer AC")
            for name, child in layer.named_children():
                if isinstance(child, CheckpointWrapper):
                    if child.checkpoint_impl != CheckpointImpl.NO_REENTRANT:
                        raise ValueError("Activation offload requires non-reentrant AC")
                    if any(isinstance(m, CheckpointWrapper) for m in child._checkpoint_wrapped_module.modules()):
                        raise ValueError("Nested activation checkpoints are not supported by activation offload")
                    if not isinstance(child.checkpoint_fn, partial) or child.checkpoint_fn.func is not checkpoint:
                        raise ValueError("Activation offload requires the standard PyTorch checkpoint function")
                    sites.append((name, child))
        if not sites:
            raise ValueError("Activation offload found no submodule checkpoints in the decoder layers")
        if len({id(module) for _, module in sites}) != len(sites):
            raise ValueError("Activation offload requires distinct checkpoint sites")
        if any(getattr(module.checkpoint_fn, "_activation_offload", False) for _, module in sites):
            raise ValueError("Activation offload is already installed on these checkpoints")
        return ActivationOffloader(self, sites)


@dataclass
class _SavedInput:
    """One local [..., hidden] activation and its independent host/device copies.

    ``source`` and ``restored`` use the original strides; ``cpu`` is contiguous.
    References are cleared as ownership passes from forward to backward.
    """

    source: torch.Tensor | None
    stride: tuple[int, ...]
    cpu: torch.Tensor | None = None
    restored: torch.Tensor | None = None
    readers: int = 1


class _Group:
    def __init__(self, batch: _Microbatch, site: int, *, keep: bool) -> None:
        self.batch = batch
        self.site = site
        self.keep = keep
        self.saved: list[_SavedInput] = []
        self.offload_done: torch.cuda.Event | None = None
        self.reload_done: torch.cuda.Event | None = None
        self.reloaded = False

    def unpack(self, value: torch.Tensor | _SavedInput) -> torch.Tensor:
        """Restore a checkpoint input, waiting for its H2D event before consumption.

        Args:
            value: Saved local [..., hidden] activation handle, or an auxiliary
                tensor of arbitrary rank to pass through unchanged.

        Returns:
            A tensor with the original shape, dtype and strides. Restored
            activations own storage independently of the original input.
        """
        if isinstance(value, torch.Tensor):
            return value
        if self.batch.closed:
            raise RuntimeError("Activation offload graph outlived its microbatch context")
        self.batch.owner._reload(self)
        owner = self.batch.owner
        if self.reload_done is not None:
            torch.cuda.current_stream(owner.device).wait_event(self.reload_done)
        tensor = value.restored
        if tensor is None:
            raise RuntimeError("An offloaded checkpoint input was requested more than once")
        if tensor.is_cuda:
            tensor.record_stream(torch.cuda.current_stream(tensor.device))
        value.readers -= 1
        if value.readers == 0:
            value.restored = None
        return tensor

    def backward(self, grad: torch.Tensor) -> torch.Tensor:
        """Prepare this group's inputs and prefetch its predecessor.

        Args:
            grad: Gradient matching a submodule output's arbitrary shape/layout.

        Returns:
            The same gradient, without mutation or scaling.
        """
        if self.batch.closed:
            raise RuntimeError("Activation offload graph outlived its microbatch context")
        self.batch.owner._reload(self)
        index = self.batch.groups.index(self)
        for previous in reversed(self.batch.groups[:index]):
            if previous.saved:
                # A resident group must not walk past an already-prefetched group.
                self.batch.owner._reload(previous)
                break
        return grad


class _Microbatch:
    def __init__(self, owner: ActivationOffloader) -> None:
        self.owner = owner
        self.groups: list[_Group] = []
        self.hooks: list[torch.utils.hooks.RemovableHandle] = []
        self.pending: deque[torch.cuda.Event] = deque()
        self.closed = False
        self.bytes = 0
        self.reloaded_bytes = 0
        self.used_sites: set[int] = set()

    def close(self) -> None:
        """Drain owned DMA before any pinned buffers can be reused, including failures."""
        try:
            self.owner._synchronize()
        except BaseException:
            # A failed DMA fence cannot establish safe buffer reuse.
            self.owner._failed = True
            raise
        finally:
            self.closed = True
            for hook in self.hooks:
                hook.remove()
            for group in self.groups:
                for saved in group.saved:
                    saved.source = saved.cpu = saved.restored = None
            self.hooks.clear()
            self.pending.clear()


class ActivationOffloader:
    """Own checkpoint-input DMA and reusable host buffers for one model.

    Construct through ``ActivationOffloadConfig.build``. The existing checkpoint
    wrappers and all parameters keep their identities and state-dict paths.
    Retained graphs cannot be reused after their microbatch context closes.
    """

    def __init__(self, config: ActivationOffloadConfig, sites: list[tuple[str, CheckpointWrapper]]) -> None:
        self.config = config
        self.device: torch.device | None = None
        self._d2h: torch.cuda.Stream | None = None
        self._h2d: torch.cuda.Stream | None = None
        self._active: _Microbatch | None = None
        self._failed = False
        self._buffers: dict[tuple[int, int], torch.Tensor] = {}
        self.last_offloaded_bytes: int = 0
        self.last_reloaded_bytes: int = 0
        last = {name: index for index, (name, _) in enumerate(sites)}
        self.resident_sites = tuple(index for index, (name, _) in enumerate(sites) if last[name] == index)
        for index, (_, module) in enumerate(sites):
            wrapped = partial(self._checkpoint, index, module.checkpoint_fn)
            wrapped._activation_offload = True
            module.checkpoint_fn = wrapped

    @contextmanager
    def microbatch(self) -> Iterator[None]:
        """Own forward/backward saved inputs and release resources on every exit."""
        if self._failed:
            raise RuntimeError("Activation offload cannot reuse buffers after a failed transfer fence")
        if self._active is not None:
            raise RuntimeError("Activation offload does not support overlapping microbatch contexts")
        batch = _Microbatch(self)
        self._active = batch
        try:
            yield
        finally:
            try:
                batch.close()
            finally:
                self.last_offloaded_bytes = batch.bytes
                self.last_reloaded_bytes = batch.reloaded_bytes
                self._active = None

    def _synchronize(self) -> None:
        try:
            if self._d2h is not None:
                self._d2h.synchronize()
        finally:
            if self._h2d is not None:
                self._h2d.synchronize()

    def _checkpoint(
        self,
        site: int,
        original: partial,
        fn: Callable,
        *args: object,
        **kwargs: object,
    ) -> object:
        """Checkpoint a submodule while making keyword tensors visible to save hooks.

        Args:
            site: Stable checkpoint site index.
            original: Standard PyTorch checkpoint partial, including its RNG and
                recomputation-context options.
            fn: Original submodule callable.
            args: Positional input tree; the primary floating tensor is local
                [..., hidden], with arbitrary leading dimensions.
            kwargs: Keyword input tree; auxiliary tensors retain their original
                arbitrary shapes and remain on their original devices.

        Returns:
            The original output tensor tree with shapes and dtypes unchanged.
        """
        if not torch.is_grad_enabled():
            return original(fn, *args, **kwargs)
        batch = self._active
        if batch is None:
            raise RuntimeError("Enter ActivationOffloader.microbatch() across forward and backward")
        if torch.compiler.is_compiling():
            raise RuntimeError("Activation offload supports eager execution only")
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Activation offload does not support CUDA graph capture")
        if site in batch.used_sites:
            raise RuntimeError("A checkpoint site executed twice in one activation-offload microbatch")
        batch.used_sites.add(site)
        group = _Group(batch, site, keep=site in self.resident_sites)
        batch.groups.append(group)
        leaves, spec = tree_flatten((args, kwargs))
        # Only the primary floating-point activation is offloaded. Shared RoPE,
        # masks and other metadata remain on device and are not copied per layer.
        primary = next((x for x in leaves if isinstance(x, torch.Tensor) and x.is_floating_point()), None)
        if isinstance(primary, DTensor):
            raise ValueError("Activation offload requires local tensor inputs, not DTensor")
        eligible_id = (
            id(primary)
            if primary is not None
            and not isinstance(primary, nn.Parameter)
            and primary.numel() >= self.config.min_tensor_numel
            and torch._debug_has_internal_overlap(primary) == 0
            and not group.keep
            else None
        )
        saved_by_id: dict[int, _SavedInput] = {}

        def pack(tensor: torch.Tensor) -> torch.Tensor | _SavedInput:
            """Intercept the primary input without retaining its GPU Tensor object.

            Args:
                tensor: Local [..., hidden] activation or arbitrary-rank auxiliary.

            Returns:
                A saved-input handle or the unchanged auxiliary tensor.
            """
            if id(tensor) != eligible_id:
                return tensor
            if id(tensor) not in saved_by_id:
                saved = _SavedInput(tensor.detach(), tensor.stride())
                saved_by_id[id(tensor)] = saved
                group.saved.append(saved)
            else:
                saved_by_id[id(tensor)].readers += 1
            return saved_by_id[id(tensor)]

        def run(*flat_inputs: object) -> object:
            """Restore argument structure without capturing original GPU inputs.

            Args:
                flat_inputs: Tensor leaves with their original arbitrary shapes,
                    plus non-tensor metadata leaves.

            Returns:
                The original callable's tensor tree, with unchanged layouts.
            """
            call_args, call_kwargs = tree_unflatten(flat_inputs, spec)
            return fn(*call_args, **call_kwargs)

        with saved_tensors_hooks(pack, group.unpack):
            output = checkpoint(run, *leaves, **original.keywords)
        self._commit(group)
        outputs, _ = tree_flatten(output)
        for tensor in outputs:
            if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
                batch.hooks.append(tensor.register_hook(group.backward))
        return output

    def _commit(self, group: _Group) -> None:
        """Submit this submodule's input copies after its forward consumers finish."""
        if not group.saved:
            return
        source = group.saved[0].source
        if self.device is None:
            self.device = source.device
            if source.is_cuda:
                self._d2h = torch.cuda.Stream(device=self.device)
                self._h2d = torch.cuda.Stream(device=self.device)
        if source.device != self.device:
            raise ValueError("One activation offloader must operate on a single device")
        if self._d2h is not None:
            self._d2h.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._d2h):
                self._copy_to_host(group)
                group.offload_done = self._d2h.record_event()
            if self.config.max_inflight_groups is not None:
                group.batch.pending.append(group.offload_done)
                while len(group.batch.pending) > self.config.max_inflight_groups:
                    torch.cuda.current_stream(self.device).wait_event(group.batch.pending.popleft())
        else:
            self._copy_to_host(group)

    def _copy_to_host(self, group: _Group) -> None:
        for index, saved in enumerate(group.saved):
            source = saved.source
            slot = (group.site, index)
            buffer = self._buffers.get(slot)
            # One high-water buffer per site, rather than an unbounded shape cache.
            if buffer is None or buffer.dtype != source.dtype or buffer.numel() < source.numel():
                buffer = torch.empty(source.numel(), dtype=source.dtype, device="cpu", pin_memory=source.is_cuda)
                self._buffers[slot] = buffer
            saved.cpu = buffer[: source.numel()].view(source.shape)
            saved.cpu.copy_(source, non_blocking=source.is_cuda)
            if source.is_cuda:
                source.record_stream(self._d2h)
            saved.source = None
            group.batch.bytes += source.numel() * source.element_size()

    def _reload(self, group: _Group) -> None:
        """Prefetch all inputs of a group once, in reverse forward execution order."""
        if group.reloaded or not group.saved:
            return
        if self._h2d is not None:
            self._h2d.wait_event(group.offload_done)
            with torch.cuda.stream(self._h2d):
                for saved in group.saved:
                    saved.restored = torch.empty_strided(
                        saved.cpu.shape, saved.stride, dtype=saved.cpu.dtype, device=self.device
                    )
                    saved.restored.copy_(saved.cpu, non_blocking=True)
                group.reload_done = self._h2d.record_event()
        else:
            for saved in group.saved:
                saved.restored = torch.empty_strided(
                    saved.cpu.shape, saved.stride, dtype=saved.cpu.dtype, device=self.device
                )
                saved.restored.copy_(saved.cpu)
        group.reloaded = True
        group.batch.reloaded_bytes += sum(s.cpu.numel() * s.cpu.element_size() for s in group.saved)
