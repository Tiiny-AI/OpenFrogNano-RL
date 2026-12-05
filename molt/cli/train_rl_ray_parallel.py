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

"""Experimental parallel model startup; original CLI and training semantics are retained.

Only this entry opts into deferred vLLM readiness and deferred weight-sync setup.
GPU reservation remains ordered (vLLM first). Use explicit role/node placement.
"""
import argparse
import copy
import json
import math
import os
import time

from molt.cli.train_rl_ray import main, run_training_and_finalize
from molt.trainer.algorithm.frognano import needs_behavior_logprobs
from molt.trainer.algorithm.experience import get_model_parallel_size


def _prepare_max_steps(strategy):
    from molt.trainer.rl_trainer import prepare_datasets
    from molt.utils import get_tokenizer
    args = strategy.args
    tokenizer = get_tokenizer(args.data.tokenizer_name_or_path or args.actor.model_name_or_path,
                              None, "left", use_fast=not args.data.disable_fast_tokenizer)
    return prepare_datasets(strategy, tokenizer)[2]


class StartupClock:
    def __init__(self, timeout):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("parallel.startup_timeout must be positive")
        self.started = time.monotonic()
        self.deadline = self.started + timeout

    def mark(self, stage, **extra):
        print("[startup] " + json.dumps(dict(stage=stage, elapsed=time.monotonic()-self.started,
                                            unix_time=time.time(), **extra)), flush=True)

    def remaining(self):
        value = self.deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("Parallel model startup exceeded its deadline")
        return value

    def wait_named(self, ray, pending, *, on_stage=None, independent_deadlines=None):
        """Observe all branches, allowing readiness events to submit dependent work.

        An initial evaluation has its own deadline. Once it is the only pending
        work, its wait does not consume the remaining model-startup budget.
        """
        pending = dict(pending)
        results = {}
        independent_deadlines = independent_deadlines if independent_deadlines is not None else {}
        while pending:
            started = time.monotonic()
            timeout = min(independent_deadlines.get(stage, self.deadline) - started
                          for stage in pending.values())
            if timeout <= 0:
                raise TimeoutError("Startup timed out waiting for " + str(sorted(set(pending.values()))))
            independent_only = all(stage in independent_deadlines for stage in pending.values())
            try:
                ready, _ = ray.wait(list(pending), num_returns=1, timeout=timeout)
            finally:
                if independent_only:
                    self.deadline += time.monotonic() - started
            if not ready:
                raise TimeoutError("Startup timed out waiting for " + str(sorted(set(pending.values()))))
            for ref in ready:
                results[ref] = ray.get(ref)
                stage = pending.pop(ref)
                if stage not in pending.values():
                    self.mark(stage)
                    if on_stage is not None:
                        pending.update(on_stage(stage, results) or {})
        return results

    def wait(self, ray, refs, stage):
        refs = list(refs)
        values = self.wait_named(ray, dict.fromkeys(refs, stage))
        return [values[r] for r in refs]


def cleanup_resources(resources):
    import logging
    import ray
    from ray.util.placement_group import remove_placement_group
    # Only handles/groups created by this invocation. Removing a PG also kills
    # actors whose constructors failed before handles could be returned.
    failures = []
    for kind, handle in reversed(resources):
        try:
            if kind == "router":
                try:
                    ray.get(handle.shutdown.remote(), timeout=10)
                finally:
                    ray.kill(handle, no_restart=True)
            elif kind == "actor":
                ray.kill(handle, no_restart=True)
            elif kind == "task":
                ray.cancel(handle, force=True)
            elif kind == "queue":
                handle.shutdown(force=True)
            else:
                remove_placement_group(handle)
        except Exception as exc:
            failures.append(f"{kind}: {exc}")
            logging.getLogger(__name__).exception("Failed to release startup resource %s", kind)
    return failures


def configure_parser(parser):
    parser.add_argument("--parallel.startup_timeout", type=float, default=1800,
                        help="Deadline in seconds for model/controller startup")
    parser.add_argument("--parallel.serial_startup", action="store_true",
                        help="A/B control: wait for vLLM before creating FSDP actors")
    parser.add_argument("--parallel.early_cpu_init", action=argparse.BooleanOptionalAction, default=True,
                        help="Prepare controller, datasets and runners while GPU engines initialize")
    parser.add_argument("--parallel.early_initial_eval", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate unchanged initial HF weights as soon as inference is ready; "
                             "checkpoint/serial-startup runs retain the ordinary baseline path")
    parser.add_argument("--parallel.initial_eval_timeout", type=float, default=14400,
                        help="Separate deadline in seconds for early initial evaluation (default: 4 hours)")


def _prepare_controller(args, strategy, actor_model, ref_model, critic_model, vllm_engines,
                        vllm_ready, fsdp_ready, max_steps, gen_kwargs, resources, clock,
                        deferred_models=None, prepared_controller=None):
    """Start the inference branch on vLLM readiness, while observing FSDP failures."""
    import ray
    from molt.trainer.rl_trainer import RLTrainer, generator_actor_options, startup_initial_eval_eligible
    from molt.trainer.rollout.router import VllmRouterActor

    early_eval = (args.parallel.early_initial_eval and not args.parallel.serial_startup
                  and startup_initial_eval_eligible(args))
    clock.mark("early_initial_eval_policy", enabled=early_eval)
    controller = prepared_controller
    openai_refs = []
    independent_deadlines = {}
    models_pending = {"vllm_ready", "fsdp_ready"} if fsdp_ready else set()
    controller_ready = False
    router_bound = False
    eval_submitted = False

    def maybe_evaluate():
        nonlocal eval_submitted
        if early_eval and controller_ready and router_bound and not eval_submitted:
            eval_submitted = True
            independent_deadlines["initial_eval_ready"] = time.monotonic() + args.parallel.initial_eval_timeout
            clock.mark("initial_eval_submitted")
            return {controller.run_initial_evaluation.remote(): "initial_eval_ready"}
        return {}

    def advance(stage, results):
        nonlocal controller, openai_refs, controller_ready, router_bound
        models_pending.discard(stage)
        if stage in ("vllm_ready", "fsdp_ready") and not models_pending and fsdp_ready:
            clock.mark("models_ready")
        if stage == "vllm_ready":
            openai_refs = [engine.serve_openai.remote() for engine in vllm_engines]
            return dict.fromkeys(openai_refs, "openai_ready")
        if stage == "reference_offloaded":
            # Only the training branch depends on reference memory being freed.
            # Inference and initial evaluation can already be running.
            return dict.fromkeys(deferred_models(), "fsdp_ready")
        if stage == "openai_ready":
            urls = [results[ref] for ref in openai_refs]
            # Keep shutdown runnable while ready() is polling a failed backend.
            # Otherwise cleanup queues behind that blocking RPC and may kill the
            # supervisor before it can reap its router child.
            router = VllmRouterActor.options(max_concurrency=2, **generator_actor_options()).remote(
                urls, policy=getattr(args.vllm, "router_policy", "consistent_hash"))
            resources.append(("router", router))
            return {router.ready.remote(): "router_ready"}
        if stage == "router_ready":
            router_url = results[phase_refs["router_ready"]]
            if controller is not None:
                return {controller.bind_router_url.remote(router_url): "router_bound"}
            controller = RLTrainer.options(**generator_actor_options()).remote(
                args.actor.model_name_or_path, strategy, actor_model, ref_model, vllm_engines,
                critic_model_group=critic_model, router_url=router_url, **gen_kwargs)
            resources.append(("actor", controller))
            router_bound = True  # The ordinary constructor passes the ready URL to its runners.
            return {controller.get_startup_state.remote(): "controller_ready"}
        if stage == "controller_ready":
            controller_ready = True
            state = results[phase_refs["controller_ready"]]
            resources.extend(state["resources"])
            if state["max_steps"] != max_steps:
                raise RuntimeError(f"Dataset step count changed during startup: {max_steps} != {state['max_steps']}")
            submitted = {}
            if state.get("trainer_ready") is not None:
                submitted[state["trainer_ready"]] = "trainer_ready"
            submitted.update(maybe_evaluate())
            return submitted
        if stage == "router_bound":
            router_bound = True
            return maybe_evaluate()
        return {}

    # Resolve single-result phases without assuming Ray's completion order.
    phase_refs = {}

    def on_stage(stage, results):
        submitted = advance(stage, results)
        phase_refs.update({name: ref for ref, name in submitted.items()
                           if name in ("router_ready", "controller_ready")})
        return submitted

    fsdp_stage = "reference_offloaded" if deferred_models is not None else "fsdp_ready"
    pending = {**dict.fromkeys(vllm_ready, "vllm_ready"), **dict.fromkeys(fsdp_ready, fsdp_stage)}
    if prepared_controller is not None:
        # Submission order on the same controller ensures training handles are
        # attached before its resource/ready handoff, without waiting in the driver.
        pending[controller.bind_training_models.remote(
            actor_model, ref_model, vllm_engines, critic_model)] = "training_models_bound"
        state_ref = controller.get_startup_state.remote()
        pending[state_ref] = "controller_ready"
        phase_refs["controller_ready"] = state_ref
    if not vllm_ready:
        pending.update(on_stage("vllm_ready", {}))
    clock.wait_named(ray, pending, on_stage=on_stage, independent_deadlines=independent_deadlines)
    return controller, early_eval


def _connect_vllm(actor_model, vllm_engines, clock, *, pause=False):
    import ray
    if pause:
        # Fast eval may have frozen metrics with late requests still running.
        # Keep those requests/KV intact while worker collective RPCs establish the
        # sync group; neither drain the tail nor change the frozen metric policy.
        clock.wait(ray, [engine.pause_generation.remote(clear_cache=False) for engine in vllm_engines],
                   "inference_paused")
    clock.wait(ray, actor_model.async_run_method("connect_vllm"), "weight_sync_ready")
    if pause:
        clock.wait(ray, [engine.resume_generation.remote() for engine in vllm_engines], "inference_resumed")


def train(args):
    if args.eval.eval_only:
        from molt.cli.train_rl_ray import train as serial_train
        return serial_train(args)
    clock = StartupClock(args.parallel.startup_timeout)
    timeout = args.parallel.initial_eval_timeout
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("parallel.initial_eval_timeout must be positive")
    resources = []
    failed = False
    clock.mark("start", serial=args.parallel.serial_startup)
    try:
        return _train(args, resources, clock)
    except BaseException:
        failed = True
        raise
    finally:
        failures = cleanup_resources(resources)
        clock.mark("resources_cleanup_requested", failures=failures or [])
        if failures and not failed:
            raise RuntimeError("Resource cleanup failed: " + "; ".join(failures))


def _train(args, resources, clock):
    import ray
    from ray.util.placement_group import placement_group

    from molt.trainer.placement import (
        annotate_resource_bundles,
        model_placement_strategy,
        validate_role_resource_cluster,
        validate_role_resource_names,
    )
    from molt.trainer.vllm import create_vllm_engines
    from molt.trainer.workers.actor_group import RayActorGroup, ReferenceModelActor
    from molt.trainer.workers.policy_actor import PolicyModelActor
    from molt.utils import get_strategy

    # initialize ray if not initialized
    if not ray.is_initialized():
        # Defaults respect user overrides (e.g. NCCL_DEBUG=INFO via
        # `ray job submit --runtime-env-json`); the listed names are
        # cache/workspace knobs vLLM and HF read inside Ray actors.
        env_vars = {
            "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM", "true"),
            "NCCL_DEBUG": os.environ.get("NCCL_DEBUG", "WARN"),
            "RAY_ENABLE_ZERO_COPY_TORCH_TENSORS": os.environ.get("RAY_ENABLE_ZERO_COPY_TORCH_TENSORS", "1"),
        }
        for name in (
            "WANDB_API_KEY",
            "WANDB_MODE",
            "WANDB_DIR",
            "WANDB_BASE_URL",
            "WANDB_HTTP_PROXY",
            "WANDB_HTTPS_PROXY",
            "WANDB_RUN_ID",
            "WANDB_ENTITY",
            "WANDB_PROJECT",
            "MOLT_WEAVE_ENABLE",
            "MOLT_WEAVE_SERVER_URL",
            "MOLT_REPO",
            "PYTHONPATH",
            "CUDA_HOME",
            "CUDNN_HOME",
            "CUDNN_PATH",
            "LD_LIBRARY_PATH",
            "PATH",
            "FLASHINFER_WORKSPACE_BASE",
            "FLASHINFER_WORKSPACE_DIR",
            "HF_HOME",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
            "TRANSFORMERS_CACHE",
            "MOLT_DUMP_ROLLOUT_LOGPROBS",
            "MOLT_DUMP_ROLLOUT_LOGPROBS_POLICY_STEP",
            "TORCH_COMPILE_DISABLE",
            "PYTORCH_CUDA_ALLOC_CONF",
            "VLLM_WORKER_MULTIPROC_METHOD",
            "VLLM_GDN_DECODE_KERNEL",
            "HERMES_TRAJECTORY_SERVER_URL",
            "HERMES_TRAIN_SERVER_URL",
            "HERMES_EVAL_SERVER_URL",
            "MOLT_EVAL_CONTROL_TOKEN",
            "HERMES_TRAJECTORY_SERVER_TOKEN",
            "HERMES_TRAJECTORY_CLIENT_TIMEOUT",
            "HERMES_REQUEST_TIMEOUT",
            "HERMES_COMMAND_TIMEOUT",
            "HERMES_TOOL_CALL_TIMEOUT",
            "HERMES_TRAJECTORY_MAX_TURNS",
            "HERMES_TRAJECTORY_TOOL_CALL_REPAIR_ATTEMPTS",
            "HERMES_TRAJECTORY_REWARD_MODE",
            "SWE_REWARD_SERVER_URL",
            "SWE_TRAIN_REWARD_SERVER_URL",
            "SWE_REWARD_TIMEOUT",
            "SYNTHESISED_GRADER_EXEC_TIMEOUT",
            "SWE_ROLLOUT_ARTIFACT_ROOT",
            "SYNTHESISED_TASKS_ROOT",
            "SYNTHESISED_GRADER_URL",
            "SYNTHESISED_DATASET",
            "SWE_SANDBOX_WORKFLOW",
            "SWE_SANDBOX_TRAIN_TARGET",
            "SWE_SANDBOX_EVAL_TARGET",
            "MOLT_GENERATOR_NODE_IP",
            "MOLT_TRAINER_NODE_IP",
            "SWE_SANDBOX_EVAL_CATALOG",
            "SWE_SANDBOX_TRAIN_CATALOG",
            "SWE_SANDBOX_ROLLOUT_POLICY",
            "SYNTHESISED_CONTAINER_CPUS",
            "SYNTHESISED_CONTAINER_MEMORY_MB",
            "SYNTHESISED_GRADER_CPUS",
            "SYNTHESISED_GRADER_MEMORY_MB",
            "MOLT_TRAJECTORY_DIR",
            "MOLT_CHAT_SERVER_EXTERNAL",
            "MOLT_JUDGE_BASE_URL",
            "MOLT_JUDGE_API_KEY",
            "MOLT_JUDGE_MODEL",
            "MOLT_JUDGE_TIMEOUT",
            "MOLT_JUDGE_QUALITY_COEF",
            "MOLT_JUDGE_SYSTEM_PROMPT",
            # Backend/dispatch knobs: actor workers read these directly, so a
            # driver that was not started through `ray job submit` still passes them.
            "MOLT_MOE_DISPATCHER",
            "MOLT_LINEAR_BACKEND",
            "MOLT_MOE_EXPERTS",
            "MOLT_RMS_NORM",
            "MOLT_GATE_PRECISION",
            "MOLT_MOE_RESHARD_AFTER_FWD",
            "MOLT_DEFER_GRAD_SYNC",
        ):
            if os.environ.get(name):
                env_vars[name] = os.environ[name]
        runtime_env = {"env_vars": env_vars}
        if worker_python := os.environ.get("MOLT_RAY_PY_EXECUTABLE"):
            runtime_env["py_executable"] = worker_python
        ray.init(runtime_env=runtime_env)

    from molt.trainer.async_eval_launcher import start_worker
    async_eval_process = start_worker(args, ray)

    ray_args = getattr(args, "ray", None)
    vllm_role_resource = getattr(ray_args, "vllm_resource_name", None)
    fsdp_role_resource = getattr(ray_args, "fsdp_resource_name", None)
    role_mode = validate_role_resource_names(vllm_role_resource, fsdp_role_resource)
    if role_mode:
        if args.fsdp.offload == "full":
            raise ValueError(
                "Deterministic Ray role placement does not support --fsdp.offload full "
                "because it enables FSDP2 CPU parameter offload; "
                "--fsdp.offload optimizer is supported."
            )
        if not args.train.colocate_fsdp_models:
            raise ValueError("Deterministic Ray role placement requires --train.colocate_fsdp_models")

        vllm_pp = getattr(args.vllm, "pipeline_parallel_size", 1)
        vllm_dp = getattr(args.vllm, "data_parallel_size", 1)
        vllm_world = args.vllm.tensor_parallel_size * vllm_pp * vllm_dp
        vllm_backend = args.vllm.distributed_executor_backend
        if vllm_backend is None:
            if vllm_world == 1:
                vllm_backend = "uni"
            elif vllm_dp > 1:
                vllm_backend = "mp"
            else:
                vllm_backend = "ray"
        vllm_bundle_gpus = (
            args.vllm.tensor_parallel_size * getattr(args.vllm, "data_parallel_size", 1)
            if vllm_backend == "mp"
            else 1
        )
        vllm_required_gpus = args.vllm.num_engines * (
            vllm_bundle_gpus if vllm_backend == "mp" else vllm_world
        )
        validate_role_resource_cluster(
            [node for node in ray.nodes() if node.get("Alive", True)],
            vllm_role_resource,
            fsdp_role_resource,
            vllm_required_gpus=vllm_required_gpus,
            vllm_required_units=vllm_required_gpus,
            vllm_bundle_gpus=vllm_bundle_gpus,
            vllm_bundle_units=vllm_bundle_gpus,
            fsdp_required_gpus=args.actor.num_nodes * args.actor.num_gpus_per_node,
            fsdp_required_units=args.actor.num_nodes * args.actor.num_gpus_per_node,
        )

    if not role_mode:
        raise ValueError("Parallel startup requires explicit FSDP/vLLM role resources or nodes: selectors")
    if not args.vllm.num_engines or args.vllm.num_engines < 1:
        raise ValueError("Parallel startup requires at least one vLLM engine")

    # configure strategy
    strategy = get_strategy(args)
    strategy.print(args)

    # init actor / reference / critic models
    # Colocating only affects FSDP models (actor + reference + critic); they
    # time-slice one shared placement group sized to the actor. vLLM rollout
    # engines keep their own placement group.
    pg = None
    has_ref = (
        args.algo.advantage.opd_top_k > 0
        or args.algo.advantage.opd_mode == "full_vocab_reverse_kl"
        or args.algo.kl.init_coef > 0
    )
    has_critic = args.algo.advantage.estimator == "gae"
    colocate_fsdp_models = args.train.colocate_fsdp_models and (has_ref or has_critic)

    ref_strategy = strategy
    if has_ref:
        ref_cp_size = args.ref.cp_size if args.ref.cp_size is not None else args.fsdp.cp_size
        ref_ep_size = args.ref.ep_size if args.ref.ep_size is not None else args.fsdp.ep_size
        if ref_cp_size != args.fsdp.cp_size or ref_ep_size != args.fsdp.ep_size:
            ref_args = copy.deepcopy(args)
            ref_args.fsdp.cp_size = ref_cp_size
            ref_args.fsdp.ep_size = ref_ep_size
            ref_strategy = get_strategy(ref_args)
            print(
                f"[Reference] using TP{ref_args.fsdp.tp_size}/CP{ref_cp_size}/EP{ref_ep_size}; "
                f"actor remains TP{args.fsdp.tp_size}/CP{args.fsdp.cp_size}/EP{args.fsdp.ep_size}.",
                flush=True,
            )

    # Fail-fast on GPU over-subscription (covers BOTH paths). vLLM holds num_engines*TP GPUs.
    # Colocated FSDP models time-slice ONE actor-sized group; otherwise the actor, ref and critic
    # each claim their own GPUs. If the total exceeds the cluster, placement deadlocks FOREVER
    # (ray.get(pg.ready()) when colocating, else the actor-group creation) — e.g. a 6-node run left
    # at the 8-node VLLM_NUM_ENGINES=24 (24*2=48 GPUs leaves 0 for the actor). Error, don't hang.
    actor_gpus = args.actor.num_nodes * args.actor.num_gpus_per_node
    model_gpus = (
        actor_gpus
        if colocate_fsdp_models
        else (
            actor_gpus
            + (args.ref.num_nodes * args.ref.num_gpus_per_node if has_ref else 0)
            + (actor_gpus if has_critic else 0)
        )
    )
    vllm_pp = getattr(args.vllm, "pipeline_parallel_size", 1)
    vllm_dp = getattr(args.vllm, "data_parallel_size", 1)
    vllm_gpus = args.vllm.num_engines * args.vllm.tensor_parallel_size * vllm_pp * vllm_dp
    total_gpus = int(ray.cluster_resources().get("GPU", 0))
    if total_gpus and model_gpus + vllm_gpus > total_gpus:
        raise RuntimeError(
            f"GPU over-subscription: FSDP models need {model_gpus} GPUs + vLLM "
            f"({args.vllm.num_engines} engines x TP{args.vllm.tensor_parallel_size} x PP{vllm_pp} x DP{vllm_dp}) = {vllm_gpus} GPUs = "
            f"{model_gpus + vllm_gpus} > {total_gpus} cluster GPUs. Lower --vllm.num_engines or add nodes. "
            f"(Otherwise placement deadlocks forever.)"
        )


    clock.mark("preflight_complete")
    steps_ref = None
    if args.train.max_steps is None:
        from molt.trainer.rl_trainer import generator_actor_options
        steps_ref = ray.remote(num_cpus=1)(_prepare_max_steps).options(
            **generator_actor_options()
        ).remote(strategy)
        resources.append(("task", steps_ref))

    # Init vLLM before actor/ref placement. vLLM's mp backend asks Ray for
    # whole-node bundles (for example 8 GPUs); if actor/ref one-GPU bundles are
    # spread first, they fragment every node and the vLLM placement group can
    # remain pending forever.
    vllm_engines = None
    # Engine capacity covers both budgets; FSDP/training sessions retain data.max_len.
    from molt.utils.evaluation import engine_context_length

    max_len = args.data.max_len
    if args.vllm.num_engines is not None and args.vllm.num_engines > 0:
        vllm_engines = create_vllm_engines(
            args.vllm.num_engines,
            args.vllm.tensor_parallel_size,
            args.actor.model_name_or_path,
            args.train.seed,
            args.train.full_determinism_enable,
            args.vllm.enforce_eager,
            engine_context_length(args),
            args.vllm.gpu_memory_utilization,
            "processed_logprobs" if needs_behavior_logprobs(args) else None,
            max_images_per_prompt=getattr(args.data, "max_images_per_prompt", 0),
            mm_encoder_attn_backend=args.vllm.mm_encoder_attn_backend,
            gdn_prefill_backend=args.vllm.gdn_prefill_backend,
            attention_backend=args.vllm.attention_backend,
            mamba_ssm_cache_dtype=args.vllm.mamba_ssm_cache_dtype,
            compilation_config=(
                json.loads(args.vllm.compilation_config) if args.vllm.compilation_config is not None else None
            ),
            distributed_executor_backend=args.vllm.distributed_executor_backend,
            enable_expert_parallel=args.vllm.enable_expert_parallel,
            disable_custom_all_reduce=args.vllm.disable_custom_all_reduce,
            enable_prefix_caching=args.vllm.enable_prefix_caching,
            enable_chunked_prefill=args.vllm.enable_chunked_prefill,
            max_num_batched_tokens=args.vllm.max_num_batched_tokens,
            async_scheduling=args.vllm.async_scheduling,
            decode_context_parallel_size=args.vllm.decode_context_parallel_size,
            dtype=args.vllm.dtype,
            block_size=args.vllm.block_size,
            mtp_num_speculative_tokens=args.vllm.mtp_num_speculative_tokens,
            enable_return_routed_experts=args.train.routing_replay,
            pipeline_parallel_size=getattr(args.vllm, "pipeline_parallel_size", 1),
            data_parallel_size=getattr(args.vllm, "data_parallel_size", 1),
            role_resource_name=vllm_role_resource,
            wait_for_ready=False,
            startup_resources=resources,
            placement_timeout=clock.remaining(),
        )

    clock.mark("vllm_submitted")
    vllm_ready = [engine.ready.remote() for engine in vllm_engines]
    if args.parallel.serial_startup:
        clock.wait(ray, vllm_ready, "vllm_ready")

    from molt.trainer.rl_trainer import generator_actor_options

    # Rollout sampling kwargs shared by the eval-only and training controllers.
    gen_kwargs = {
        "do_sample": True,
        "max_len": max_len,
        "max_new_tokens": args.rollout.max_new_tokens,
        "temperature": args.rollout.temperature,
        "top_p": args.rollout.top_p,
        "presence_penalty": args.rollout.presence_penalty,
    }

    prepared_controller = None
    if getattr(args.parallel, "early_cpu_init", True) and not args.parallel.serial_startup:
        from molt.trainer.rl_trainer import RLTrainer
        # No GPU model handles or live endpoint are needed to load dependencies,
        # prepare the datasets, and construct the rollout runners. The training
        # side is attached once FSDP actor handles exist; generation remains gated
        # on binding a ready router below.
        prepared_controller = RLTrainer.options(**generator_actor_options()).remote(
            args.actor.model_name_or_path, strategy, None, None, vllm_engines,
            router_url=None, defer_training_actor=True, **gen_kwargs)
        resources.append(("actor", prepared_controller))
        clock.mark("cpu_preparation_submitted")

    # Role placement also applies to actor-only recipes (GRPO with KL=0).
    # Otherwise RayActorGroup creates an unlabelled GPU placement group.
    if colocate_fsdp_models or role_mode:
        if has_ref:
            assert (
                args.actor.num_nodes == args.ref.num_nodes
                and args.actor.num_gpus_per_node == args.ref.num_gpus_per_node
            ), "num_nodes and num_gpus_per_node must match when colocating the actor and ref model."

        bundles = annotate_resource_bundles(
            [{"GPU": 1, "CPU": 1} for _ in range(args.actor.num_nodes * args.actor.num_gpus_per_node)],
            fsdp_role_resource,
            1,
        )
        pg = placement_group(bundles, strategy=model_placement_strategy())
        resources.append(("placement_group", pg))
        clock.wait(ray, [pg.ready()], "fsdp_placement_ready")

    actor_mp_size = get_model_parallel_size(args)
    ref_mp_size = get_model_parallel_size(ref_strategy.args) if has_ref else None

    actor_model = RayActorGroup(
        args.actor.num_nodes,
        args.actor.num_gpus_per_node,
        PolicyModelActor,
        pg=pg,
        num_gpus_per_actor=0.2 if colocate_fsdp_models else 1,
        duplicate_actors=actor_mp_size,
        startup_timeout=clock.remaining(),
    )

    if has_ref:
        ref_model = RayActorGroup(
            args.ref.num_nodes,
            args.ref.num_gpus_per_node,
            ReferenceModelActor,
            pg=pg,
            num_gpus_per_actor=0.2 if pg else 1,
            duplicate_actors=ref_mp_size,
            startup_timeout=clock.remaining(),
        )
    else:
        ref_model = None

    # PPO critic: its own group, colocated on the actor's GPUs via the shared
    # placement group (same world size / mesh as the actor). Only for gae.
    if has_critic:
        from molt.trainer.workers.critic_actor import CriticModelActor

        critic_model = RayActorGroup(
            args.actor.num_nodes,
            args.actor.num_gpus_per_node,
            CriticModelActor,
            pg=pg,
            num_gpus_per_actor=0.2 if pg else 1,
            duplicate_actors=actor_mp_size,
            startup_timeout=clock.remaining(),
        )
    else:
        critic_model = None

    clock.mark("fsdp_actors_created")
    max_steps = args.train.max_steps
    if steps_ref is not None:
        max_steps = clock.wait(ray, [steps_ref], "dataset_steps_ready")[0]
    # The actor's LR scheduler must be sized to the optimizer steps it ACTUALLY takes.
    # With a PPO critic, the actor is frozen for the first `freezing_steps` (critic
    # warmup) and never advances its scheduler then, so sizing it to the full
    # `max_steps` would shift its warmup/decay and never reach min_lr. The critic
    # trains every step, so it keeps the full `max_steps`.
    actor_max_steps = max(1, max_steps - (args.actor.freezing_steps if has_critic else 0))

    def initialize_policy():
        policy_refs = actor_model.async_init_model_from_pretrained(
            strategy, args.actor.model_name_or_path, actor_max_steps, vllm_engines, defer_vllm_sync=True)
        if critic_model is not None:
            policy_refs.extend(critic_model.async_init_model_from_pretrained(
                strategy, args.actor.model_name_or_path, max_steps))
        clock.mark("fsdp_init_submitted")
        return policy_refs

    refs, deferred_models = [], None
    if ref_model is not None:
        ref_path = args.ref.model_name_or_path or args.actor.model_name_or_path
        ref_init_refs = ref_model.async_init_model_from_pretrained(ref_strategy, ref_path)
        if args.ref.offload:
            # The colocated reference must release GPU memory before Muon creates actor state.
            if args.parallel.serial_startup:
                clock.wait(ray, ref_init_refs, "reference_offloaded")
            else:
                refs.extend(ref_init_refs)
                deferred_models = initialize_policy
        else:
            refs.extend(ref_init_refs)
    if deferred_models is None:
        refs.extend(initialize_policy())
    if args.parallel.serial_startup:
        clock.wait(ray, refs, "fsdp_ready")
        clock.mark("models_ready")
        clock.wait(ray, actor_model.async_run_method("connect_vllm"), "weight_sync_ready")
    policy_trainer, early_eval = _prepare_controller(
        args, strategy, actor_model, ref_model, critic_model, vllm_engines,
        [] if args.parallel.serial_startup else vllm_ready,
        [] if args.parallel.serial_startup else refs,
        max_steps, gen_kwargs, resources, clock, deferred_models=deferred_models,
        prepared_controller=prepared_controller)
    if not args.parallel.serial_startup:
        # Neither collective RPCs nor refits may interrupt the early evaluation.
        _connect_vllm(actor_model, vllm_engines, clock, pause=early_eval)
    clock.mark("startup_complete")

    run_training_and_finalize(policy_trainer, actor_model, args)


if __name__ == "__main__":
    main(train_fn=train, configure_parser=configure_parser)
