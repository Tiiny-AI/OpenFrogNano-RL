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

import argparse
import copy
import json
import math
import os
import time

from molt.trainer.algorithm.frognano import needs_behavior_logprobs
from molt.trainer.algorithm.frognano import validate_frognano_config

from molt.trainer.algorithm.experience import get_model_parallel_size
from molt.trainer.async_eval import DEFAULT_ASYNC_STARTUP_TIMEOUT


def _presence_penalty(value: str) -> float:
    penalty = float(value)
    if not -2.0 <= penalty <= 2.0:
        raise argparse.ArgumentTypeError("presence_penalty must be in [-2, 2]")
    return penalty


def run_training_and_finalize(policy_trainer, actor_model, args):
    """Keep logging alive through HF export and the optional final evaluation."""
    import logging
    import ray

    try:
        ray.get(policy_trainer.fit.remote())
        if not args.ckpt.disable_final_save:
            ray.get(actor_model.async_export_hf_model())
        if getattr(args.eval, "eval_at_end", False):
            ray.get(policy_trainer.run_final_eval.remote())
    except BaseException:
        try:
            # A failed producer can leave the trainer blocked on its queue;
            # bound cleanup so it cannot hide the original failure indefinitely.
            ray.get(policy_trainer.close_loggers.remote(), timeout=30)
        except Exception:
            logging.getLogger(__name__).exception("Logger cleanup failed after RL failure")
        raise
    else:
        ray.get(policy_trainer.close_loggers.remote())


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


def _prepare_controller(args, strategy, actor_model, ref_model, critic_model, vllm_engines,
                        vllm_ready, fsdp_ready, max_steps, gen_kwargs, resources, clock,
                        deferred_models=None, prepared_controller=None):
    """Start the inference branch on vLLM readiness, while observing FSDP failures."""
    import ray
    from molt.trainer.rl_trainer import RLTrainer, generator_actor_options, startup_initial_eval_eligible
    from molt.trainer.rollout.router import VllmRouterActor

    early_eval = args.parallel.early_initial_eval and startup_initial_eval_eligible(args)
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
    if not getattr(args, "parallel_startup", False) or args.eval.eval_only:
        return _train(args)
    clock = StartupClock(args.parallel.startup_timeout)
    timeout = args.parallel.initial_eval_timeout
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("parallel.initial_eval_timeout must be positive")
    resources = []
    failed = False
    clock.mark("start")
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


def _train(args, resources=None, clock=None):
    parallel = clock is not None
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
            "MOLT_RUNNER_NODE_IP",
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
    start_worker(args, ray)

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

    # configure strategy
    strategy = get_strategy(args)
    strategy.print(args)

    if parallel and (args.vllm.num_engines or 0) < 1:
        raise ValueError("--parallel-startup requires at least one vLLM engine")
    if not args.eval.eval_only:
        # Configure training model groups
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

    # Init vLLM before actor/ref placement. vLLM's mp backend asks Ray for
    # whole-node bundles (for example 8 GPUs); if actor/ref one-GPU bundles are
    # spread first, they fragment every node and the vLLM placement group can
    # remain pending forever.
    vllm_engines = None
    from molt.trainer.async_eval_worker import owned_resources
    eval_owned = owned_resources()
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
            startup_resources=resources if parallel else eval_owned,
            wait_for_ready=not parallel,
            placement_timeout=clock.remaining() if parallel else None,
        )
        if eval_owned is not None:
            eval_owned.extend(('eval_engine', engine) for engine in vllm_engines)

    # Rollout gateway: serve each engine's OpenAI API + the real vllm-router in front of them.
    # Rollouts run through a runner pool -> gateway (generation); weight sync still goes straight to
    # the engine workers (bypasses the gateway). Built before the FSDP models so --eval.eval_only can
    # score a checkpoint and return here without ever creating a policy actor.
    router_url = None
    vllm_router = None  # MUST stay in scope for the whole run — the router actor dies if GC'd
    if parallel:
        clock.mark("vllm_submitted")
        vllm_ready = [engine.ready.remote() for engine in vllm_engines]
    elif vllm_engines:
        from molt.trainer.rollout.router import create_vllm_router

        vllm_router, router_url = create_vllm_router(
            vllm_engines, policy=getattr(args.vllm, "router_policy", "consistent_hash")
        )
        if eval_owned is not None:
            eval_owned.append(('router', vllm_router))
        print(f"[rollout] gateway up at {router_url} fronting {len(vllm_engines)} engines", flush=True)

    from molt.trainer.rl_trainer import RLTrainer

    # Rollout sampling kwargs shared by the eval-only and training controllers.
    gen_kwargs = {
        "do_sample": True,
        "max_len": max_len,
        "max_new_tokens": args.rollout.max_new_tokens,
        "temperature": args.rollout.temperature,
        "top_p": args.rollout.top_p,
        "presence_penalty": args.rollout.presence_penalty,
    }

    # Eval-only: score --eval.dataset once and exit, with NO training. vLLM already holds the HF
    # weights, so passing None actors keeps the whole training side unbuilt inside RLTrainer — the
    # policy/ref/critic FSDP models never load and their GPUs go to the eval.
    if args.eval.eval_only:
        assert args.eval.dataset, "--eval.eval_only requires --eval.dataset."
        eval_trainer = RLTrainer.remote(
            args.actor.model_name_or_path, strategy, None, None, vllm_engines, router_url=router_url, **gen_kwargs
        )
        if eval_owned is not None:
            eval_owned.append(('actor', eval_trainer))
        if getattr(args.eval, 'async_worker', False):
            from molt.trainer.async_eval_worker import run_worker
            return run_worker(args, vllm_engines, eval_trainer)
        print(f"[eval-only] {ray.get(eval_trainer.run_eval_only.remote())}", flush=True)
        return

    steps_ref = None
    if parallel and args.train.max_steps is None:
        from molt.trainer.rl_trainer import generator_actor_options
        steps_ref = ray.remote(num_cpus=1)(_prepare_max_steps).options(**generator_actor_options()).remote(strategy)
        resources.append(("task", steps_ref))

    prepared_controller = None
    if parallel and args.parallel.early_cpu_init:
        from molt.trainer.rl_trainer import generator_actor_options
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
        if parallel:
            resources.append(("placement_group", pg))
            clock.wait(ray, [pg.ready()], "fsdp_placement_ready")
        else:
            ray.get(pg.ready())

    actor_mp_size = get_model_parallel_size(args)
    ref_mp_size = get_model_parallel_size(ref_strategy.args) if has_ref else None

    actor_model = RayActorGroup(
        args.actor.num_nodes,
        args.actor.num_gpus_per_node,
        PolicyModelActor,
        pg=pg,
        num_gpus_per_actor=0.2 if colocate_fsdp_models else 1,
        duplicate_actors=actor_mp_size,
        startup_timeout=clock.remaining() if parallel else None,
        startup_resources=resources,
    )

    if has_ref:
        ref_model = RayActorGroup(
            args.ref.num_nodes,
            args.ref.num_gpus_per_node,
            ReferenceModelActor,
            pg=pg,
            num_gpus_per_actor=0.2 if pg else 1,
            duplicate_actors=ref_mp_size,
            startup_timeout=clock.remaining() if parallel else None,
            startup_resources=resources,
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
            startup_timeout=clock.remaining() if parallel else None,
            startup_resources=resources,
        )
    else:
        critic_model = None

    if parallel:
        clock.mark("fsdp_actors_created")
        max_steps = args.train.max_steps if steps_ref is None else clock.wait(ray, [steps_ref], "dataset_steps_ready")[0]
    else:
        policy_trainer = RLTrainer.remote(
            args.actor.model_name_or_path,
            strategy,
            actor_model,
            ref_model,
            vllm_engines,
            critic_model_group=critic_model,
            router_url=router_url,
            **gen_kwargs,
        )

        # training update steps
        max_steps = ray.get(policy_trainer.get_max_steps.remote())
    # The actor's LR scheduler must be sized to the optimizer steps it ACTUALLY takes.
    # With a PPO critic, the actor is frozen for the first `freezing_steps` (critic
    # warmup) and never advances its scheduler then, so sizing it to the full
    # `max_steps` would shift its warmup/decay and never reach min_lr. The critic
    # trains every step, so it keeps the full `max_steps`.
    actor_max_steps = max(1, max_steps - (args.actor.freezing_steps if has_critic else 0))

    def initialize_policy():
        policy_refs = actor_model.async_init_model_from_pretrained(
            strategy, args.actor.model_name_or_path, actor_max_steps, vllm_engines, defer_vllm_sync=parallel)
        if critic_model is not None:
            policy_refs.extend(critic_model.async_init_model_from_pretrained(
                strategy, args.actor.model_name_or_path, max_steps))
        return policy_refs

    refs = []
    deferred_models = None
    if ref_model is not None:
        ref_path = args.ref.model_name_or_path or args.actor.model_name_or_path
        ref_refs = ref_model.async_init_model_from_pretrained(ref_strategy, ref_path)
        if args.ref.offload and not parallel:
            ray.get(ref_refs)
        else:
            refs.extend(ref_refs)
            if args.ref.offload:
                deferred_models = initialize_policy
    if deferred_models is None:
        refs.extend(initialize_policy())
    if parallel:
        policy_trainer, early_eval = _prepare_controller(
            args, strategy, actor_model, ref_model, critic_model, vllm_engines,
            vllm_ready, refs, max_steps, gen_kwargs, resources, clock,
            deferred_models=deferred_models, prepared_controller=prepared_controller)
        _connect_vllm(actor_model, vllm_engines, clock, pause=early_eval)
        clock.mark("startup_complete")
    else:
        ray.get(refs)

    run_training_and_finalize(policy_trainer, actor_model, args)


def main(train_fn=None):
    parser = argparse.ArgumentParser()
    from molt.cli.common_args import (
        add_ckpt_args,
        add_fsdp_args,
        add_logger_args,
        add_optimizer_args,
        resolve_ckpt_retention,
    )

    # ====================== Shared blocks (same surface as train_sft) ======================
    # FSDP2 / AutoModel backend.
    add_fsdp_args(parser)
    # Optimizer + scheduler + grad clip for the actor ("actor." prefix + lr default 1e-6).
    add_optimizer_args(parser, prefix="actor.", default_adam_lr=1e-6)
    parser.set_defaults(**{"actor.adam.betas": (0.9, 0.98), "actor.adam.weight_decay": 0.1})
    # Checkpoints; RL separates step cadence from explicit episode/final eval.
    add_ckpt_args(parser, default_ckpt_path="./ckpt/checkpoints_rl_ray")
    parser.add_argument(
        "--ckpt.hf_save_steps", type=int, default=-1,
        help="Export HF weights every N optimizer steps independently of ckpt.save_steps; "
        "-1 disables this schedule. Incompatible with ckpt.save_hf.",
    )
    parser.add_argument(
        "--ckpt.best_metric_key",
        type=str,
        default="",
        help="Eval metric key for best checkpoint saving (e.g., eval_default_pass1). "
        "Empty string auto-detects first pass1 metric. Set to 'none' to disable best checkpoint saving.",
    )
    parser.add_argument(
        "--ckpt.warm_resume_rollouts",
        action="store_true",
        help="At each train step, save the rollout groups that finished but were not trained yet, "
        "so a resumed async run trains them immediately instead of idling ~one generation while "
        "the pipeline refills. Opt-in/experimental; best-effort — a failed save or missing file "
        "falls back to a normal resume.",
    )
    # wandb + TensorBoard + logging cadence.
    add_logger_args(parser, default_wandb_project="molt_train_rl", run_name_prefix="rl")

    # ====================== RL-specific arguments ======================
    # Model
    parser.add_argument("--actor.model_name_or_path", type=str, default=None, help="HF model name or path")
    parser.add_argument(
        "--actor.gradient_checkpoint",
        nargs="?",
        const="full",
        default="full",
        help="Activation-checkpointing mode (string): 'full' = full-block AC (AutoModel "
        "recipe default), 'selective' = TorchTitan per-op AC, 'none'/'off'/'' = disable.",
    )
    parser.add_argument("--actor.aux_loss_coef", type=float, default=0, help="MoE balancing loss")
    parser.add_argument(
        "--actor.offload",
        action="store_true",
        default=False,
        help="Explicitly page only trainable actor model parameters to CPU between training phases. "
        "Optimizer, scheduler, and Muon state remain on GPU.",
    )
    parser.add_argument(
        "--actor.freezing_steps",
        type=int,
        default=0,
        help="Critic warmup: freeze the actor's policy update for the first N optimizer steps so "
        "the value model fits the initial rollouts before its early, high-variance advantages move "
        "the policy. The critic keeps training while frozen. 0 disables; only applies with "
        "--algo.advantage.estimator gae.",
    )
    parser.add_argument(
        "--actor.freeze_visual_encoder",
        action="store_true",
        default=False,
        help="Freeze vision encoder weights (only train language model). Reduces memory and weight sync overhead.",
    )
    parser.add_argument(
        "--actor.freeze_moe_router",
        action="store_true",
        default=False,
        help="Freeze the MoE router/gate weights so routing is held fixed during training, which "
        "stabilizes MoE training and keeps the vLLM-vs-actor routing identical.",
    )
    parser.add_argument(
        "--ref.model_name_or_path",
        type=str,
        default=None,
        help="Reference/teacher checkpoint. Defaults to the actor checkpoint (standard KL-to-init RL). "
        "Set to a different (e.g. larger, same-tokenizer) model for on-policy distillation.",
    )
    parser.add_argument(
        "--ref.ep_size",
        type=int,
        default=None,
        help="Reference-model expert-parallel size. Defaults to --fsdp.ep_size; set 1 for a dense teacher "
        "while keeping a MoE actor expert-parallel.",
    )
    parser.add_argument(
        "--ref.cp_size",
        type=int,
        default=None,
        help="Reference-model context-parallel size. Defaults to --fsdp.cp_size; set 1 to use a "
        "full data/FSDP shard across the reference world.",
    )
    parser.add_argument(
        "--ref.offload",
        action="store_true",
        default=False,
        help="Explicitly move only the reference model to CPU between forwards. This is separate "
        "from --fsdp.offload full and does not offload the trainable actor.",
    )
    # Critic (PPO value model; used only when --algo.advantage.estimator gae). It is
    # colocated in the actor workers and reuses the actor's optimizer/parallelism config.
    parser.add_argument(
        "--critic.model_name_or_path",
        type=str,
        default=None,
        help="Critic init checkpoint (a reward model or the policy). Defaults to the actor checkpoint.",
    )
    parser.add_argument(
        "--critic.value_clip",
        type=float,
        default=0.2,
        help="PPO value-clip range for the value loss.",
    )
    parser.add_argument(
        "--critic.freeze_moe_router",
        action="store_true",
        default=False,
        help="Freeze the critic's MoE router/gate weights, independently of --actor.freeze_moe_router "
        "(also inherited when the actor's flag is set).",
    )
    parser.add_argument(
        "--critic.max_epochs",
        type=int,
        default=None,
        help="Optimization epochs the critic runs per RL step; defaults to --train.max_epochs. Set "
        "higher to fit the value function harder each step (a PPO critic often wants more passes).",
    )
    # Independent critic optimizer + scheduler + grad-clip ("critic." prefix), so the
    # value model can use its own LR/optimizer (PPO critics often want a higher LR).
    add_optimizer_args(parser, prefix="critic.", default_adam_lr=5e-6)

    # Data
    parser.add_argument("--data.prompt_dataset", type=str, default=None, help="HF dataset name or path")
    parser.add_argument(
        "--data.tokenizer_name_or_path",
        type=str,
        default=None,
        help="Optional tokenizer/chat-template source; defaults to the actor model path.",
    )
    parser.add_argument(
        "--data.prompt_probs",
        type=str,
        default=None,
        help="sampling probs for datasets",
    )
    parser.add_argument("--data.prompt_split", type=str, default="train")
    parser.add_argument("--data.max_samples", type=int, default=int(1e8), help="Max number of samples")
    parser.add_argument("--data.max_len", type=int, default=2048, help="Max total sequence length (prompt + response)")
    parser.add_argument("--data.input_key", type=str, default="input", help="JSON dataset key")
    parser.add_argument(
        "--data.label_key",
        type=str,
        default=None,
        help="Dataset column holding the ground-truth answer/label used for reward scoring.",
    )
    parser.add_argument(
        "--data.label_full_record",
        action="store_true",
        default=False,
        help="Pass each complete source record as the agent label instead of selecting --data.label_key.",
    )
    parser.add_argument(
        "--data.tools_key",
        type=str,
        default=None,
        help="Dataset key whose value is a list of OpenAI function-call schemas; rendered "
        "into the chat template (see Qwen `tools=`) so the model is taught the native "
        "<tool_call>{...}</tool_call> emission format without manual prompt engineering.",
    )
    parser.add_argument(
        "--data.apply_chat_template",
        action="store_true",
        default=False,
        help="Dataset rows are chat messages. Step runners render them here with the HF chat "
        "template; chat agents require this flag and hand the raw messages to the chat server, "
        "which renders them once with the model's own template.",
    )
    parser.add_argument(
        "--data.reasoning_effort",
        choices=["xhigh", "medium", "low"],
        default=None,
        help="Optional reasoning_effort kwarg for HF chat-template rendering in step or chat runners; "
        "this controls prompt rendering, not rollout sampling.",
    )
    parser.add_argument(
        "--data.reasoning_effort_key",
        type=str,
        default=None,
        help="Optional dataset column whose non-null value overrides --data.reasoning_effort per row.",
    )
    parser.add_argument("--data.image_key", type=str, default="images", help="Dataset key for image paths/URLs")
    parser.add_argument(
        "--data.max_images_per_prompt", type=int, default=0, help="Max images per prompt for vLLM (0 = text-only)"
    )
    parser.add_argument("--data.disable_fast_tokenizer", action="store_true", default=False)
    parser.add_argument(
        "--data.dataloader_num_workers",
        type=int,
        default=0,
        help="Number of dataloader workers for IO (for Ray training, ensure sufficient CPU resources per actor)",
    )

    # Algorithm: advantage estimation, KL, policy clipping, reward shaping
    parser.add_argument(
        "--algo.advantage.estimator",
        type=str,
        choices=["reinforce", "rloo", "reinforce_baseline", "grpo", "dr_grpo", "on_policy_distill", "gae"],
        default="reinforce",
        help="Advantage estimation method: reinforce, rloo, reinforce_baseline, grpo, dr_grpo, "
        "on_policy_distill (per-token reverse KL to the --ref.model_name_or_path teacher), or gae "
        "(PPO value baseline — builds a colocated critic; see --critic.*)",
    )
    parser.add_argument("--algo.advantage.gamma", type=float, default=1, help="discount factor")
    parser.add_argument(
        "--algo.advantage.lam",
        type=float,
        default=1.0,
        help="GAE lambda (PPO only). 1.0 = Monte-Carlo return minus the value baseline.",
    )
    parser.add_argument(
        "--algo.advantage.no_whiten",
        action="store_true",
        default=False,
        help="skip cross-batch advantage whitening — use raw returns (no mean-center, no std). "
        "Affects the whitening estimators (reinforce / reinforce_baseline / gae); for a no-std GRPO "
        "use --algo.advantage.estimator dr_grpo. Useful in single-rollout / async where the batch "
        "mean/std couple samples and are a noisy moving target.",
    )
    parser.add_argument(
        "--algo.advantage.opd_mode",
        choices=("auto", "sampled", "topk", "full_vocab_reverse_kl"),
        default="auto",
        help="OPD objective: auto preserves legacy opd_top_k behavior; full_vocab_reverse_kl scans the entire vocabulary.",
    )
    parser.add_argument(
        "--algo.advantage.opd_top_k",
        type=int,
        default=0,
        help="Student-selected support size for exact top-k OPD (0 keeps sampled-token OPD).",
    )
    parser.add_argument(
        "--algo.advantage.opd_topk_repetition_min_tokens",
        type=int,
        default=0,
        help="Minimum later exact-repeat run used for rollout group dropping; exact OPD also masks it from loss (0 disables it).",
    )
    parser.add_argument(
        "--algo.advantage.opd_topk_drop_repetitive_groups",
        action="store_true",
        default=False,
        help="Drop a training prompt group when any rollout has a confirmed repeat run above the threshold.",
    )
    parser.add_argument(
        "--algo.advantage.opd_repetition_coef",
        type=float,
        default=0.0,
        help="Sequence-level repeated n-gram penalty coefficient for on_policy_distill (0 disables it).",
    )
    parser.add_argument(
        "--algo.advantage.opd_repetition_ngram_size",
        type=int,
        default=8,
        help="N-gram size used by the OPD sequence repetition penalty.",
    )
    parser.add_argument(
        "--algo.advantage.opd_repetition_free_threshold",
        type=float,
        default=0.1,
        help="Repeated n-gram rate allowed before the OPD sequence penalty activates.",
    )
    parser.add_argument(
        "--algo.advantage.repetition_reward_coef",
        type=float,
        default=0.0,
        help="GRPO repetition reward coefficient; positive rewards low repetition and negative rewards high repetition.",
    )
    parser.add_argument(
        "--algo.advantage.repetition_reward_threshold",
        type=float,
        default=0.1,
        help="GRPO repetition-rate threshold where the additive repetition reward is zero.",
    )
    # Train/rollout (FSDP-actor vs vLLM) logprob-mismatch importance-sampling correction.
    parser.add_argument(
        "--algo.advantage.is_correction_level",
        type=str,
        default="off",
        choices=["off", "token", "seq", "geo"],
        help="Granularity of the gated ratio: off (correction disabled), token (each token), "
        "seq (product = exp(sum), unbiased/high-variance), geo (per-seq geometric mean = exp(mean), "
        "balanced). seq/geo are rejection filters and require --is_correction_mode mask.",
    )
    parser.add_argument(
        "--algo.advantage.is_correction_mode",
        type=str,
        default="mask",
        choices=["mask", "clip", "trunc"],
        help="Bound treatment (token level only for clip/trunc): mask (drop out-of-band units, zero "
        "gradient), clip (clamp the weight into [low, high]), trunc (clamp only the upper tail).",
    )
    parser.add_argument(
        "--algo.advantage.is_correction_threshold",
        type=float,
        nargs=2,
        default=[0.5, 5.0],
        help="Low and high bounds [low, high] for the off-policy IS ratio pi_train/pi_rollout.",
    )
    parser.add_argument(
        "--algo.kl.use_loss", action="store_true", default=False, help="whether to use KL loss from GRPO"
    )
    parser.add_argument(
        "--algo.kl.estimator",
        type=str,
        default="k1",
        choices=["k1", "k2", "k3"],
        help=(
            "In GRPO, k3 is utilized as the loss function, while k2, when used as the loss, is nearly equivalent to k1."
        ),
    )
    parser.add_argument(
        "--algo.kl.init_coef",
        type=float,
        default=None,
        help="KL coefficient. Defaults to 0.01 (KL-to-init RL) or 1.0 (on_policy_distill reverse-KL reward).",
    )
    parser.add_argument(
        "--algo.kl.target",
        type=float,
        default=None,
        help=(
            "Target KL for adaptive control. Set to a positive value to adjust the "
            "KL coefficient so measured KL moves toward this target; leave unset "
            "to keep the coefficient fixed at --algo.kl.init_coef."
        ),
    )
    parser.add_argument(
        "--algo.kl.horizon",
        type=int,
        default=10000,
        help=(
            "Adaptive-KL horizon in rollout samples; larger values produce slower "
            "coefficient updates. Used only when --algo.kl.target is set."
        ),
    )
    parser.add_argument(
        "--algo.dynamic_filtering_enable", action="store_true", default=False, help="Enable dynamic filtering"
    )
    parser.add_argument(
        "--algo.dynamic_filtering_range", nargs=2, default=(0, 1), type=float, help="Dynamic filtering rewards range"
    )
    parser.add_argument(
        "--actor.eps_clip_low_high", type=float, nargs=2, default=None, help="policy clip low and high"
    )
    parser.add_argument("--actor.dual_clip", type=float, default=None, help="Dual-clip policy objective")
    parser.add_argument(
        "--actor.loss_mode",
        type=str,
        default="ppo",
        choices=["ppo", "cispo", "dppo"],
        help="Policy-gradient surrogate: ppo (clipped min(surr1,surr2), optionally --actor.dual_clip) or "
        "cispo (https://arxiv.org/abs/2506.13585 — clips only the upper side of the IS ratio, "
        "stop-gradient through that weight, gradient flows through log-probs only; pass "
        "--actor.eps_clip_low_high's high value as the absolute ratio ceiling, e.g. 1.2, not a +offset; "
        "--actor.dual_clip is unused in this mode).",
    )
    parser.add_argument(
        "--actor.entropy_coef",
        type=float,
        default=None,
        help=(
            "Entropy coefficient. Any nonzero value enables entropy computation and "
            "logs entropy_loss; positive values encourage higher entropy. "
            "0 or unset skips entropy regularization; --actor.log_entropy is independent."
        ),
    )
    parser.add_argument("--actor.log_entropy", action="store_true", help="Monitor full-vocabulary generation entropy without entropy regularization (Qwen TP1 fused head).")
    parser.add_argument("--actor.entropy_log_steps", type=int, default=1, help="Record entropy every N successful global updates; default 1, requires --actor.log_entropy.")
    parser.add_argument(
        "--reward.clip_range",
        type=float,
        nargs=2,
        default=None,
        help="Clip scalar environment rewards and sampled OPD teacher-minus-student token rewards",
    )

    # Rollout / generation
    parser.add_argument("--train.agent_path", type=str, default=None, help="Agent script path")
    # -- vLLM engine --
    parser.add_argument(
        "--vllm.num_engines", type=int, default=None, help="number of vLLM Engines, set to 0 to disable vLLM"
    )
    parser.add_argument(
        "--vllm.tensor_parallel_size",
        type=int,
        default=1,
        help="tensor parallel size of vLLM Engine for multi-GPU inference",
    )
    parser.add_argument(
        "--vllm.pipeline_parallel_size",
        type=int,
        default=1,
        help="pipeline parallel size per vLLM engine. For a giant MoE that overflows a "
        "node, set TP to the node GPU count and PP to the node span (TP*PP GPUs/engine, "
        "ray executor): PP hands off between stages point-to-point across nodes instead "
        "of a cross-node TP all-reduce every layer.",
    )
    parser.add_argument(
        "--vllm.data_parallel_size",
        type=int,
        default=1,
        help="data parallel size per vLLM engine (ray DP backend). vLLM has no standalone "
        "expert-parallel size: EP = TP * DP, so raise DP to decouple EP from TP "
        "(DeepSeek-V3-style TP8+DP4 attention -> EP32 experts). An engine spans "
        "TP*PP*DP GPUs; requires --vllm.enable_expert_parallel and the ray executor.",
    )
    parser.add_argument("--vllm.sync_backend", type=str, default="nccl", help="trainer -> vLLM weight sync backend")
    parser.add_argument(
        "--vllm.enforce_eager",
        action="store_true",
        default=False,
        help="Disable vLLM torch.compile and CUDA Graphs.",
    )
    parser.add_argument(
        "--vllm.compilation_config",
        type=str,
        default=None,
        help="JSON object forwarded to vLLM AsyncEngineArgs.compilation_config.",
    )
    parser.add_argument(
        "--vllm.router_policy",
        type=str,
        default="consistent_hash",
        help="vllm-router policy (default consistent_hash: x-session-id affinity pins a rollout's "
        "render+generate to one engine for mm-feature cache; cache_aware | round_robin | power_of_two | random)",
    )
    parser.add_argument(
        "--vllm.mtp_num_speculative_tokens",
        type=int,
        default=0,
        help="MTP speculative-decoding tokens for rollout (0=off). >0 enables multi-token "
        "prediction in vLLM; the draft is auto-detected from the checkpoint's MTP head "
        "(Qwen3.6-MoE). Lossless (target verifies every token). 1 is a good default.",
    )
    parser.add_argument("--vllm.dtype", type=str, default="bfloat16", help="vLLM inference dtype")
    parser.add_argument(
        "--vllm.gpu_memory_utilization",
        type=float,
        default=0.95,
        help="vLLM gpu_memory_utilization",
    )
    parser.add_argument(
        "--vllm.mm_encoder_attn_backend",
        type=str,
        default=None,
        help="Optional vLLM vision encoder attention backend, e.g. TORCH_SDPA.",
    )
    parser.add_argument(
        "--vllm.gdn_prefill_backend",
        type=str,
        choices=("flashinfer", "triton"),
        default=None,
        help="Optional vLLM GDN prefill backend for Qwen3-style linear attention layers.",
    )
    parser.add_argument(
        "--vllm.attention_backend",
        type=str,
        default=None,
        help="Optional vLLM attention backend (FLASH_ATTN/FLASHINFER/TRITON_ATTN/FLEX_ATTENTION). "
        "Pass TRITON_ATTN to bypass AOT-compiled FA2/FlashInfer kernels on older drivers.",
    )
    parser.add_argument(
        "--vllm.block_size",
        type=int,
        default=None,
        help="vLLM KV cache block size (tokens). MiniMax-M3 MSA sparse attention requires 128; "
        "vLLM's default (16) raises 'No common block size' across M3's dense+sparse layers.",
    )
    parser.add_argument(
        "--vllm.mamba_ssm_cache_dtype",
        type=str,
        choices=("auto", "float32", "float16"),
        default=None,
        help="vLLM Mamba SSM state-cache dtype. Force 'float32' for hybrid Mamba2 models "
        "(NemotronH/omni3): vLLM defaults NemotronH to float16, so the recurrent SSM scan "
        "accumulates error over the rollout and rollout log-probs drift from the fp32 training "
        "recompute (inflates vllm_kl / seq-mask-TIS filtering). Matches opd-rl/nemo-rl.",
    )
    parser.add_argument(
        "--vllm.distributed_executor_backend",
        type=str,
        choices=("ray", "mp", "uni"),
        default=None,
        help="Optional vLLM distributed executor backend override.",
    )
    parser.add_argument(
        "--vllm.enable_expert_parallel",
        action="store_true",
        default=False,
        help="Enable vLLM TP+EP hybrid: experts EP-sharded across the TP ranks (Qwen3.5/3.6 MoE).",
    )
    parser.add_argument(
        "--vllm.disable_custom_all_reduce",
        action="store_true",
        default=False,
        help=(
            "Disable vLLM's custom all-reduce kernel and fall back to NCCL. "
            "Useful when custom all-reduce fails because GPU P2P or CUDA IPC "
            "is unavailable or incompatible."
        ),
    )
    # vLLM throughput features. We leave `chunked_prefill` and `async_scheduling`
    # at None so vLLM 0.21's own auto-resolution decides (both default ON for
    # non-encoder-decoder models with mp/uniproc executors). Prefix caching is
    # an explicit opt-in: it changes the rollout→training logprob path because
    # cached prefixes survive across weight updates; the trainer calls
    # reset_prefix_cache after every broadcast (see broadcast_to_vllm) so
    # enabling it is safe, but we keep it off by default until a recipe is
    # validated end-to-end.
    parser.add_argument(
        "--vllm.enable_prefix_caching",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="vLLM prefix KV cache. Multi-turn rollouts re-prefill the growing history each turn; "
        "prefix caching cuts that cost. The trainer invalidates the cache after every weight "
        "broadcast, including the blocks held by requests that straddle it — without that, "
        "rollouts get served KV computed under the previous policy. Off by default: it makes "
        "the rollout/train logprob drift arrive sooner and larger. Incompatible with MTP "
        "speculative decoding.",
    )
    parser.add_argument(
        "--vllm.enable_chunked_prefill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="vLLM chunked prefill (default: vLLM auto — True for non-encoder-decoder models).",
    )
    parser.add_argument(
        "--vllm.max_num_batched_tokens",
        type=int,
        default=None,
        help="vLLM scheduler token budget per iteration (default: vLLM auto, ~2048 with chunked "
        "prefill). Set >= max_model_len so every prefill fits in one chunk and a recurrent-state "
        "model (Mamba2/GDN) never hands its state across chunk boundaries.",
    )
    parser.add_argument(
        "--vllm.async_scheduling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="vLLM async scheduling (default: vLLM auto — True for mp/uniproc executors with no spec-decode).",
    )
    parser.add_argument(
        "--vllm.decode_context_parallel_size",
        type=int,
        default=1,
        help="vLLM decode-context-parallel size; shards KV cache across decode workers for long contexts.",
    )
    # -- sampling & rollout batching --
    parser.add_argument("--rollout.batch_size", type=int, default=1024, help="Batch size for make experience")
    parser.add_argument(
        "--rollout.num_runners",
        type=int,
        default=2,
        help="Router path: number of runner-pool actors (rollouts + in-process reward grading)",
    )
    parser.add_argument(
        "--rollout.vllm_generate_batch_size", type=int, default=None, help="Batch size for vLLM generating samples"
    )
    parser.add_argument("--rollout.micro_batch_size", type=int, default=1)
    parser.add_argument(
        "--rollout.max_new_tokens",
        type=int,
        default=None,
        help="Max tokens to generate per sample. If None, dynamically computed as max_len - prompt_len per sample.",
    )
    parser.add_argument("--rollout.max_tokens_per_gpu", type=int, default=None)
    parser.add_argument(
        "--rollout.n_samples_per_prompt", type=int, default=1, help="number of responses for each prompt in generation"
    )
    parser.add_argument("--rollout.top_p", type=float, default=1.0)
    parser.add_argument("--rollout.temperature", type=float, default=1.0)
    parser.add_argument(
        "--rollout.presence_penalty", type=_presence_penalty, default=None,
        help="Presence penalty for generated tokens (FrogNano default: 1.5; otherwise 0).",
    )

    # Training (loop hyperparameters; optimizer/scheduler/grad-clip are in the shared block above)
    parser.add_argument("--train.batch_size", type=int, default=256, help="Global training batch size")
    parser.add_argument("--train.micro_batch_size", type=int, default=1, help="batch size per GPU")
    parser.add_argument("--train.max_tokens_per_gpu", type=int, default=16192)
    parser.add_argument("--train.max_epochs", type=int, default=1)
    parser.add_argument("--train.num_episodes", type=int, default=1)
    parser.add_argument(
        "--train.continuous_prompt_stream", action=argparse.BooleanOptionalAction, default=False,
        help="Reshuffle and continue across dataset passes to fill rollout batches. "
        "Ignore num_episodes; stop at max_steps. Pending prompts are regenerated on resume.",
    )
    parser.add_argument(
        "--train.drop_last_rollout_batch", action=argparse.BooleanOptionalAction, default=False,
        help="Discard an incomplete final candidate prompt-group batch in each episode.",
    )
    parser.add_argument(
        "--train.max_steps",
        type=int,
        default=None,
        help="Optional absolute optimizer-step limit; allows extra prompts to backfill dropped rollout groups.",
    )
    parser.add_argument("--train.seed", type=int, default=42)
    parser.add_argument(
        "--train.full_determinism_enable",
        action="store_true",
        default=False,
        help="Enable reproducible behavior during distributed training",
    )
    # Dynamic batch changes microbatch grouping; the packed representation
    # still follows the loaded actor model path.
    parser.add_argument(
        "--train.dynamic_batch_enable",
        action="store_true",
        default=False,
        help="Group packed samples by token budget; reuses the loaded model's packed forward path.",
    )
    parser.add_argument(
        "--train.force_on_policy",
        action="store_true",
        default=False,
        help=(
            "Force true on-policy updates: accumulate gradients over the ENTIRE flattened rollout "
            "batch and run a single optimizer step at the final microbatch, instead of splitting "
            "the rollout into several train.batch_size / grad-accum windows. Needed for multi-turn "
            "flatten, where the per-rollout sample count is variable and a fixed train.batch_size "
            "would make every step after the first off-policy and drop the trailing samples. "
            "Requires --train.max_epochs 1."
        ),
    )
    parser.add_argument(
        "--train.pad_partial_rollout_batch",
        action="store_true",
        default=False,
        help="Preserve a final rollout batch that is not divisible by actor DP by adding all-false, "
        "zero-signal rows. Requires --train.force_on_policy.",
    )

    # Distributed: Ray actor/ref placement + async pipelining (FSDP TP/CP/EP sizes are in the shared block above)
    parser.add_argument(
        "--ray.vllm_resource_name",
        type=str,
        default=None,
        help="Custom Ray resource or explicit nodes:IP,IP selector for vLLM; set with the FSDP role resource.",
    )
    parser.add_argument(
        "--ray.fsdp_resource_name",
        type=str,
        default=None,
        help="Custom Ray resource or explicit nodes:IP,IP selector for FSDP; set with the vLLM role resource.",
    )
    parser.add_argument("--actor.num_nodes", type=int, default=1, help="number of nodes for actor")
    parser.add_argument("--actor.num_gpus_per_node", type=int, default=8, help="number of gpus per node for actor")
    parser.add_argument("--ref.num_nodes", type=int, default=1, help="number of nodes for reference")
    parser.add_argument("--ref.num_gpus_per_node", type=int, default=8, help="number of gpus per node for reference")
    parser.add_argument(
        "--train.colocate_fsdp_models",
        action="store_true",
        default=False,
        help="Colocate the FSDP models (actor, reference, critic) on the actor's GPUs (they time-slice the same GPUs).",
    )
    parser.add_argument("--train.async_queue_size", type=int, default=1, help="Queue size for async sampler<->trainer")
    parser.add_argument(
        "--train.partial_rollout_enable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use vLLM pause/resume during weight sync so generation can overlap with training.",
    )
    parser.add_argument(
        "--train.force_sync_mode",
        action="store_true",
        default=False,
        help="Strictly on-policy: free the rollout slot only AFTER train_step refits vLLM, so the "
        "next batch is generated with the same weights the trainer recomputes it under. Removes the "
        "1-step-stale rollout that inflates vllm_kl on routing-sensitive MoE checkpoints, at the "
        "cost of the generate/train overlap.",
    )
    parser.add_argument(
        "--train.routing_replay",
        action="store_true",
        default=False,
        help="R3: capture the rollout router's per-token expert selection (vLLM) and replay it in "
        "the training forward (AutoModel RouterReplay) so MoE training/rollout routing match. "
        "MoE models only; incompatible with --train.partial_rollout_enable (preemption drops routing).",
    )
    parser.add_argument(
        "--train.routing_replay_diagnostics",
        action="store_true",
        default=False,
        help="Report per-MoE-layer routing rows received from vLLM and consumed by the actor replay gate.",
    )
    # Debug / repro: dump a rollout batch and replay it train-only (skip generation) to
    # iterate on the training+refit path in isolation; check_weight_update_equal checks every broadcast.
    parser.add_argument(
        "--train.fixed_rollout_replay",
        action="store_true",
        default=False,
        help="Diagnostic only: generate one rollout batch, then run multiple policy epochs over its frozen records. "
        "Requires max_steps=1, num_episodes=1, max_epochs>1, synchronous rollout, and force_on_policy disabled.",
    )
    parser.add_argument(
        "--train.rollout_dump_dir",
        type=str,
        default=None,
        help="Save each rollout batch to <dir>/rollout_step{N}.pt for later train-only replay.",
    )
    parser.add_argument(
        "--train.rollout_replay_dir",
        type=str,
        default=None,
        help="Load <dir>/rollout_step{N}.pt instead of generating (train-only replay).",
    )
    parser.add_argument(
        "--train.check_weight_update_equal",
        action="store_true",
        default=False,
        help="After each vLLM weight broadcast, warn which params vLLM did NOT refresh (stale rollout weights).",
    )

    # Eval
    parser.add_argument("--eval.dataset", type=str, default=None, help="Path to the evaluation dataset")
    parser.add_argument('--eval.execution', choices=('sync', 'async'), default='sync',
                        help='Async exports weights and queues initial/periodic eval on an independent worker.')
    parser.add_argument('--eval.async_dir', default=None,
                        help='Unique per-run durable queue directory, shared with the independent eval worker.')
    parser.add_argument('--eval.async_worker', action='store_true',
                        help='With eval_only, serve the async queue using this process\'s dedicated inference resources.')
    worker_source = parser.add_mutually_exclusive_group()
    worker_source.add_argument('--eval.async_worker_resource',
                               help='Start one dedicated eval engine on this Ray role using the training evaluation settings.')
    worker_source.add_argument('--eval.async_worker_config', default=None,
                        help='JSON with worker CLI args and env; start its dedicated process concurrently with training startup.')
    parser.add_argument('--eval.async_max_pending', type=int, default=4,
                        help='Bound queued models; producer waits at capacity. Running jobs do not count.')
    parser.add_argument('--eval.async_max_trajectories', type=int, default=600,
                        help='Hard cap across seeds/attempts; derives max_inflight_prompts when unset.')
    parser.add_argument('--eval.async_poll_seconds', type=float, default=2.)
    parser.add_argument('--eval.async_startup_timeout', type=int, default=DEFAULT_ASYNC_STARTUP_TIMEOUT,
                        help='Seconds to wait for the async eval controller and runners to initialize '
                             'after inference engines start (default: %(default)s).')
    parser.add_argument('--eval.async_drain_timeout', type=float, default=120.,
                        help='Maximum cancellation/cleanup time before quarantining the eval worker.')
    parser.add_argument('--eval.async_cleanup_hook', default=None,
                        help='Optional module:function async cleanup callback for remote tools/scorers. '
                             'Receives job metadata; must confirm all owned resources are stopped.')
    parser.add_argument(
        "--eval.fast_eval", action="store_true",
        help="Use configured seeds, pass_k and avg_k for initial/periodic/episode evaluations. "
        "After all prompts are dispatched and 99%% of prompt groups finish, freeze unfinished attempts at zero "
        "and let them finish in the background. Final and eval-only evaluations remain complete.",
    )
    parser.add_argument(
        "--eval.max_inflight_prompts", type=int, default=None,
        help="Continuously refill evaluation up to this many in-flight prompt groups; "
        "all seeds and max(pass_k, avg_k) attempts of a prompt share one slot. "
        "Unset uses rollout.batch_size prompt slots.",
    )
    parser.add_argument("--eval.split", type=str, default="train")
    parser.add_argument(
        "--eval.max_samples",
        type=int,
        default=None,
        help="Evaluate the deterministic first N rows; unset evaluates the full dataset.",
    )
    parser.add_argument("--eval.steps", type=int, default=-1, help="Evaluate every N optimizer steps; -1 disables step-based eval.")
    parser.add_argument(
        "--eval.at_episode_end", action=argparse.BooleanOptionalAction, default=False,
        help="Evaluate after each complete dataset pass and its updates/refits. "
        "The last pass uses final eval instead when eval_at_end is enabled; independent of eval.steps.",
    )
    parser.add_argument('--eval.max_len', type=int, default=None,
                        help='Eval total context budget; defaults to data.max_len.')
    parser.add_argument('--eval.max_turns', type=int, default=None,
                        help='Per-episode eval interaction limit for chat agents.')
    parser.add_argument('--eval.pass_k', type=int, default=3,
                        help='Independent attempts per prompt per seed for pass@k (default: 3); 0 explicitly disables pass@k and requires avg_k.')
    parser.add_argument('--eval.avg_k', type=int, default=None,
                        help='Mean score of the first k attempts per prompt/seed. Shares max(pass_k, avg_k) '
                             'attempts; with avg_k enabled pass@k uses the first pass_k attempts.')
    parser.add_argument('--eval.seeds', type=int, nargs='+', default=[42],
                        help='Independent evaluation seeds; compute pass@k within each seed, then average (default: 42).')
    parser.add_argument(
        "--eval.eval_at_end", action="store_true",
        help="After training drains and final HF export succeeds, evaluate the stable final weights once.",
    )
    parser.add_argument(
        "--eval.final_output_dir", type=str, default=None,
        help="Final eval metrics and materialized samples; defaults to ckpt.output_dir/final-eval. Must not exist.",
    )
    parser.add_argument(
        "--eval.temperature",
        type=float,
        default=None,
        help="Eval temperature; falls back to --rollout.temperature when unset.",
    )
    parser.add_argument(
        "--eval.top_p", type=float, default=None, help="Eval top-p; falls back to --rollout.top_p when unset."
    )
    parser.add_argument(
        "--eval.presence_penalty", type=_presence_penalty, default=None,
        help="Eval presence penalty (FrogNano default: 1.5; otherwise inherit rollout).",
    )
    parser.add_argument(
        "--eval.max_new_tokens",
        type=int,
        default=None,
        help="Eval max new tokens; falls back to --rollout.max_new_tokens when unset.",
    )
    parser.add_argument(
        "--eval.n_samples_per_prompt",
        type=int,
        default=None,
        help="Deprecated explicit sample count; when supplied it must equal max(--eval.pass_k, --eval.avg_k). "
        "It no longer selects serial/parallel seeds.",
    )
    parser.add_argument(
        "--eval.eval_at_start",
        action="store_true",
        help="Run one baseline eval at global_step 0 (before any update) to measure the pre-RL model. "
        "Fresh runs only — gated on the consumed-prompt counter being 0, so a resume (which loads a "
        "non-zero step) does not add a redundant eval.",
    )
    parser.add_argument(
        "--eval.eval_only",
        action="store_true",
        help="Score --eval.dataset once and exit — no training. vLLM already holds the HF weights, so "
        "the policy/ref/critic FSDP actors are never built and their GPUs go to the eval (use all nodes "
        "for vLLM engines / env runners, or fewer nodes). Requires --eval.dataset.",
    )

    # Runtime / misc
    parser.add_argument("--local_rank", type=int, default=-1, help="local_rank from torchrun")
    parser.add_argument("--use_ms", action="store_true", default=False, help="Resolve models from ModelScope hub.")

    parser.add_argument(
        "--ckpt.load_weights_only",
        action="store_true",
        help="Start a fresh FrogNano climb from DCP weights; reset optimizer, RNG and counters.",
    )
    parser.add_argument("--actor.dppo.delta", type=float, default=0.2)
    parser.add_argument("--actor.dppo.clip_ratio_c", type=float, default=3.0)
    parser.add_argument("--algo.frognano.enable", action="store_true")
    parser.add_argument(
        "--algo.frognano.zero_reward_on_truncation", action=argparse.BooleanOptionalAction,
        default=None, help="Give budget-truncated training rollouts zero reward, including passing patches (default: enabled with the FrogNano profile; use --no-algo.frognano.zero_reward_on_truncation for 0.5 on truncated successes).",
    )
    parser.add_argument(
        "--algo.frognano.repeated_think_close_penalty", action=argparse.BooleanOptionalAction,
        default=False, help="Use strict SWE training rewards: failed patches get 0; passing patches start at 1 "
        "and lose 0.5 for budget exhaustion and 0.1 once if any generation contains multiple </think> tokens. "
        "Overrides zero_reward_on_truncation and requires the optional length penalty to be off.",
    )
    parser.add_argument(
        "--algo.frognano.smoke_test", action="store_true", help="Explicit small-batch validation profile"
    )
    parser.add_argument("--algo.frognano.length_penalty_enable", action="store_true")
    parser.add_argument("--algo.frognano.length_alpha", type=float, default=None)
    parser.add_argument("--algo.frognano.length_free_tokens", type=int, default=None)
    parser.add_argument("--algo.advantage.grpo_epsilon", type=float, default=None)

    parser.add_argument("--parallel-startup", action=argparse.BooleanOptionalAction, default=False,
                        help="Overlap vLLM, FSDP and rollout runner initialization during training.")
    parser.add_argument("--parallel.startup_timeout", type=float, default=1800,
                        help="Deadline in seconds for model/controller startup")
    parser.add_argument("--parallel.early_cpu_init", action=argparse.BooleanOptionalAction, default=True,
                        help="Prepare controller, datasets and runners while GPU engines initialize")
    parser.add_argument("--parallel.early_initial_eval", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate unchanged initial HF weights as soon as inference is ready; "
                             "checkpoint/serial-startup runs retain the ordinary baseline path")
    parser.add_argument("--parallel.initial_eval_timeout", type=float, default=14400,
                        help="Separate deadline in seconds for early initial evaluation (default: 4 hours)")
    args = parser.parse_args()
    from molt.utils.config import hierarchize

    args = hierarchize(args)
    frognano = args.algo.frognano.enable
    if args.rollout.presence_penalty is None:
        args.rollout.presence_penalty = 1.5 if frognano else 0.0
    if args.eval.presence_penalty is None:
        args.eval.presence_penalty = 1.5 if frognano else args.rollout.presence_penalty
    if args.actor.entropy_log_steps < 1:
        parser.error("--actor.entropy_log_steps must be positive")
    if args.ckpt.hf_save_steps != -1 and args.ckpt.hf_save_steps <= 0:
        raise ValueError('--ckpt.hf_save_steps must be positive or -1')
    if args.ckpt.hf_save_steps > 0 and args.ckpt.save_hf:
        raise ValueError('--ckpt.hf_save_steps is independent of DCP saves; omit --ckpt.save_hf')
    if args.algo.frognano.zero_reward_on_truncation is None:
        args.algo.frognano.zero_reward_on_truncation = args.algo.frognano.enable
    from molt.utils.evaluation import validate_eval_config

    validate_eval_config(args)
    from molt.trainer.async_eval import validate_config as validate_async_eval_config
    validate_async_eval_config(args)
    if args.eval.at_episode_end and (not args.eval.dataset or args.eval.eval_only):
        raise ValueError('--eval.at_episode_end requires eval.dataset and training mode')
    if args.eval.eval_at_end:
        if not args.eval.dataset or args.eval.eval_only or args.ckpt.disable_final_save:
            raise ValueError('--eval.eval_at_end requires eval.dataset, training mode and final HF export')
        args.eval.final_output_dir = os.path.abspath(
            args.eval.final_output_dir or os.path.join(args.ckpt.output_dir, 'final-eval'))
        if os.path.lexists(args.eval.final_output_dir):
            raise ValueError('--eval.final_output_dir already exists; preserve it and choose a new directory')
    validate_frognano_config(args)
    if args.reward.clip_range is None and args.actor.loss_mode != "dppo":
        args.reward.clip_range = (-10, 10)
    resolve_ckpt_retention(args.ckpt)
    args.ray.vllm_resource_name = args.ray.vllm_resource_name or os.environ.get("MOLT_RAY_VLLM_RESOURCE")
    args.ray.fsdp_resource_name = args.ray.fsdp_resource_name or os.environ.get("MOLT_RAY_FSDP_RESOURCE")

    # ============================ Validate / derive arguments ============================
    # NOTE: ordering matters where a check derives state a later check reads — the
    # on_policy_distill branch fills in agent_path / kl.* before they are validated,
    # and the VLM branch flips fsdp.packing_samples before the FSDP checks read it.

    # --- Required inputs ---
    if not args.actor.model_name_or_path:
        raise ValueError("--actor.model_name_or_path is required")
    if args.data.label_full_record and args.data.label_key:
        raise ValueError("--data.label_full_record cannot be combined with --data.label_key")
    if args.data.reasoning_effort_key and not args.data.apply_chat_template:
        raise ValueError("--data.reasoning_effort_key requires --data.apply_chat_template")

    if not args.vllm.num_engines or args.vllm.num_engines <= 0:
        raise NotImplementedError(
            "RL rollout currently requires vLLM. Set --vllm.num_engines > 0; "
            "actor-side generation fallback is not wired in this AutoModel path."
        )

    # --- Algorithm setup & defaults ---
    if args.ref.ep_size is not None and args.ref.ep_size < 1:
        raise ValueError("--ref.ep_size must be positive")
    if args.ref.cp_size is not None and args.ref.cp_size < 1:
        raise ValueError("--ref.cp_size must be positive")

    if args.actor.eps_clip_low_high is None:
        # Default to the standard symmetric PPO clip; every launch script passes
        # --actor.eps_clip_low_high explicitly, so this is just the bare-CLI default.
        args.actor.eps_clip_low_high = (0.2, 0.2)

    if args.algo.advantage.opd_mode == "auto":
        args.algo.advantage.opd_mode = "topk" if args.algo.advantage.opd_top_k > 0 else "sampled"
    if args.algo.advantage.opd_mode == "topk" and args.algo.advantage.opd_top_k <= 0:
        raise ValueError("--algo.advantage.opd_mode topk requires --algo.advantage.opd_top_k > 0")
    if args.algo.advantage.opd_mode != "topk" and args.algo.advantage.opd_top_k != 0:
        raise ValueError("--algo.advantage.opd_top_k is only valid with --algo.advantage.opd_mode topk")

    if args.algo.advantage.estimator == "on_policy_distill":
        # On-policy distillation is a single switch. The reference model IS the teacher and the
        # per-token reverse KL to it is the whole training signal, so the rest is derived here —
        # no flags needed beyond --ref.model_name_or_path (and optional --algo.kl.init_coef).
        if not args.ref.model_name_or_path:
            raise ValueError("on_policy_distill requires --ref.model_name_or_path (the teacher checkpoint).")
        args.algo.kl.estimator = "k1"  # ctx.kls = log pi_student - log pi_teacher (the reverse-KL reward)
        args.algo.kl.use_loss = False  # KL flows through the advantage, not a separate loss term
        if args.algo.kl.init_coef is None:
            # Sampled OPD scales its KL reward here. Exact top-k OPD already embeds
            # the complete direct distillation signal in candidate advantages.
            args.algo.kl.init_coef = (
                0.0
                if args.algo.advantage.opd_mode in ("topk", "full_vocab_reverse_kl")
                else 1.0
            )
        if not args.train.agent_path:
            # Distillation needs no task agent — default to the built-in generator (which just
            # samples one on-policy completion per prompt, VLM-aware). Override for multi-turn.
            from molt.agents import distill_agent

            args.train.agent_path = distill_agent.__file__

    if args.algo.advantage.opd_mode == "full_vocab_reverse_kl":
        if args.algo.advantage.estimator != "on_policy_distill":
            raise ValueError("full-vocab OPD requires on_policy_distill")
        if args.algo.kl.init_coef != 0 or args.algo.kl.use_loss or args.algo.kl.target is not None:
            raise ValueError("full-vocab OPD requires fixed --algo.kl.init_coef 0 and no separate KL loss/target")
        if args.algo.advantage.is_correction_level != "off":
            raise ValueError("full-vocab OPD requires sampled-action IS correction off")
        if (
            not args.train.force_on_policy
            or not args.train.force_sync_mode
            or args.train.async_queue_size != 1
            or args.train.max_epochs != 1
            or args.train.partial_rollout_enable
        ):
            raise ValueError(
                "full-vocab OPD requires force_on_policy, force_sync_mode, async_queue_size 1, "
                "max_epochs 1, and no partial rollout"
            )
        if args.actor.entropy_coef or args.actor.aux_loss_coef:
            raise ValueError("full-vocab OPD requires zero entropy and MoE auxiliary-loss coefficients")
        if args.fsdp.tp_size != 1 or args.fsdp.packing_samples:
            raise ValueError("full-vocab OPD requires the TP1 non-packed fused Qwen actor path")
        if args.rollout.temperature <= 0:
            raise ValueError("full-vocab OPD requires a positive rollout temperature")

    if args.algo.advantage.opd_top_k < 0:
        raise ValueError("--algo.advantage.opd_top_k must be nonnegative")
    if args.algo.advantage.opd_top_k > 0:
        if args.algo.advantage.estimator != "on_policy_distill":
            raise ValueError("--algo.advantage.opd_top_k requires on_policy_distill")
        if args.algo.kl.init_coef != 0 or args.algo.kl.use_loss or args.algo.kl.target is not None:
            raise ValueError("top-k OPD requires fixed --algo.kl.init_coef 0 and no separate KL loss/target")
        if args.algo.advantage.opd_repetition_coef != 0:
            raise ValueError("top-k OPD uses direct candidate advantages and requires repetition coefficient 0")
        if args.algo.advantage.is_correction_level != "off":
            raise ValueError("top-k OPD requires sampled-action IS correction off")
        if (
            not args.train.force_on_policy
            or not args.train.force_sync_mode
            or args.train.async_queue_size != 1
            or args.train.max_epochs != 1
            or args.train.partial_rollout_enable
        ):
            raise ValueError(
                "top-k OPD requires force_on_policy, force_sync_mode, async_queue_size 1, "
                "max_epochs 1, and no partial rollout"
            )
        if args.actor.loss_mode != "ppo":
            raise ValueError("top-k OPD requires the candidate-wise PPO loss")
        if args.actor.entropy_coef or args.actor.aux_loss_coef:
            raise ValueError("top-k OPD requires zero entropy and MoE auxiliary-loss coefficients")
        if args.fsdp.tp_size != 1 or args.fsdp.packing_samples:
            raise ValueError("top-k OPD requires the TP1 non-packed fused Qwen actor path")
        if args.rollout.temperature <= 0:
            raise ValueError("top-k OPD requires a positive rollout temperature")

    if args.algo.advantage.opd_repetition_coef < 0:
        raise ValueError("--algo.advantage.opd_repetition_coef must be nonnegative")
    if args.algo.advantage.repetition_reward_coef < 0:
        raise ValueError("--algo.advantage.repetition_reward_coef must be nonnegative")
    if not 0 <= args.algo.advantage.repetition_reward_threshold <= 1:
        raise ValueError("--algo.advantage.repetition_reward_threshold must be within [0, 1]")
    if args.algo.advantage.repetition_reward_coef > 0 and args.algo.advantage.estimator != "grpo":
        raise ValueError("GRPO repetition rewards require --algo.advantage.estimator grpo")
    if args.algo.advantage.repetition_reward_coef > 0 and args.algo.advantage.opd_topk_drop_repetitive_groups:
        raise ValueError("GRPO repetition rewards cannot drop repetitive prompt groups")
    if args.algo.advantage.opd_repetition_ngram_size < 2:
        raise ValueError("--algo.advantage.opd_repetition_ngram_size must be at least 2")
    if args.algo.advantage.opd_topk_repetition_min_tokens < 0:
        raise ValueError("--algo.advantage.opd_topk_repetition_min_tokens must be nonnegative")
    if args.algo.advantage.opd_topk_repetition_min_tokens > 0 and (
        args.algo.advantage.opd_topk_repetition_min_tokens
        < args.algo.advantage.opd_repetition_ngram_size
    ):
        raise ValueError(
            "--algo.advantage.opd_topk_repetition_min_tokens must be at least the repetition n-gram size"
        )
    if (
        args.algo.advantage.opd_topk_drop_repetitive_groups
        and args.algo.advantage.opd_topk_repetition_min_tokens == 0
    ):
        raise ValueError(
            "--algo.advantage.opd_topk_drop_repetitive_groups requires a positive "
            "--algo.advantage.opd_topk_repetition_min_tokens"
        )
    if not 0 <= args.algo.advantage.opd_repetition_free_threshold <= 1:
        raise ValueError("--algo.advantage.opd_repetition_free_threshold must be within [0, 1]")
    if (
        args.algo.advantage.opd_repetition_coef > 0
        and args.algo.advantage.estimator != "on_policy_distill"
    ):
        raise ValueError("The OPD repetition penalty requires --algo.advantage.estimator on_policy_distill")

    # Standard KL-to-init RL default (on_policy_distill set its own coefficient above).
    if args.algo.kl.init_coef is None:
        args.algo.kl.init_coef = 0.01

    # --- Agent / rollout ---
    if not args.train.agent_path:
        raise ValueError("--train.agent_path is required for non-critic RL")

    # Set vLLM generate_batch_size to rollout_batch_size if not specified
    if not args.rollout.vllm_generate_batch_size:
        args.rollout.vllm_generate_batch_size = args.rollout.batch_size

    # --- Algorithm checks ---
    # Group-relative estimators need >1 sample per prompt to form a baseline during training;
    # eval-only never trains, so skip that gate (eval uses --eval.n_samples_per_prompt).
    if not args.eval.eval_only and args.algo.advantage.estimator in ["rloo", "reinforce_baseline", "grpo", "dr_grpo"]:
        assert args.rollout.n_samples_per_prompt > 1, (
            f"{args.algo.advantage.estimator} requires n_samples_per_prompt > 1"
        )

    if args.algo.kl.use_loss and args.algo.kl.estimator not in ("k2", "k3"):
        print(f"Recommend setting {args.algo.kl.estimator} to 'k2' or 'k3' when using KL as a loss")
    elif not args.algo.kl.use_loss and args.algo.kl.estimator != "k1":
        print(f"Recommend setting {args.algo.kl.estimator} to 'k1' when not using KL as a loss.")

    if args.algo.dynamic_filtering_enable:
        assert args.algo.dynamic_filtering_range[0] < args.algo.dynamic_filtering_range[1], (
            "dynamic_filtering_range[0] must be less than dynamic_filtering_range[1]"
        )
        assert args.train.agent_path, "--train.agent_path must be specified when using dynamic filtering"
        assert args.rollout.n_samples_per_prompt > 1, (
            "n_samples_per_prompt must be greater than 1 when using dynamic filtering"
        )

    if args.algo.advantage.is_correction_level == "off" and args.actor.loss_mode != "dppo":
        # The HTTP router path can't observe a mid-request weight swap, so off_policy_len is always 0
        # (no slime-style masking of stale-weight tokens). Async rollout (crosses broadcasts between
        # requests) and partial rollout (preempts mid-request at every weight sync) both then feed
        # off-policy tokens into the loss uncorrected AND unmasked -> fail fast instead of silently
        # biasing the update. Per-token IS (is_correction_level != off) is the correction that replaces it.
        if args.train.async_queue_size > 1 or args.train.partial_rollout_enable:
            raise ValueError(
                "Off-policy rollout (--train.async_queue_size > 1 or --train.partial_rollout_enable) "
                "produces tokens across weight broadcasts that the router path does NOT mask "
                "(off_policy_len is always 0 over HTTP). Set --algo.advantage.is_correction_level "
                "(token|seq|geo) to correct them, or run strictly on-policy (--train.async_queue_size 1 "
                "AND --train.force_sync_mode, no --train.partial_rollout_enable). Note: async_queue_size 1 "
                "alone frees the rollout slot before the refit, so the next batch is still 1-step stale."
            )
        if not args.train.force_on_policy:
            print(
                "[Warning] Rollout samples may be off-policy. Set "
                "--algo.advantage.is_correction_level (token|seq|geo) to correct rollout logprobs during training."
            )
    elif args.train.partial_rollout_enable:
        print(
            "[Warning] --train.partial_rollout_enable: slime-style off-policy token MASKING "
            "(off_policy_len) is INACTIVE on the HTTP router path — the transport can't observe a "
            f"mid-request weight swap. IS correction level: {args.algo.advantage.is_correction_level}."
        )

    if args.algo.advantage.is_correction_level != "off" and args.rollout.top_p < 1.0:
        # vLLM computes `processed_logprobs` AFTER the top-p mask, so they are renormalized over the
        # kept nucleus while training recomputes over the full vocabulary. Every rollout log-prob is
        # then offset by -log(kept mass), biasing vllm_kl and the IS ratio on every token.
        raise ValueError(
            f"--rollout.top_p {args.rollout.top_p} biases the rollout log-probs the IS correction "
            "consumes; use --rollout.top_p 1.0, or --algo.advantage.is_correction_level off."
        )

    # --- Data ---
    if args.data.max_images_per_prompt > 0 and args.fsdp.packing_samples:
        print("[Warning] VLM training does not support --fsdp.packing_samples; disabling packing for this run.")
        args.fsdp.packing_samples = False

    # --- Parallelism / FSDP ---
    if args.fsdp.pp_size > 1:
        raise NotImplementedError("Molt trainers are not pipeline-parallel aware yet; set --fsdp.pp_size 1")

    if args.train.routing_replay_diagnostics and not args.train.routing_replay:
        raise ValueError("--train.routing_replay_diagnostics requires --train.routing_replay.")

    if args.train.routing_replay and args.train.partial_rollout_enable:
        # vLLM frees a request's captured routing on preemption, and partial
        # rollout preempts in-flight requests at every weight sync -> the routing
        # for those tokens would be lost. Keep partial rollout off under R3.
        raise ValueError("--train.routing_replay is incompatible with --train.partial_rollout_enable.")

    if args.train.routing_replay and args.vllm.mtp_num_speculative_tokens > 0:
        # The engine's routed-experts capture misaligns under speculative decoding:
        # replaying those rows routes the training forward WRONG, so R3 raises
        # vllm_kl several-fold instead of lowering it (and the seq-mask-tis band
        # then drops the affected data). Refuse the combination until the engine
        # capture is spec-decode aware.
        raise ValueError(
            "--vllm.mtp_num_speculative_tokens is incompatible with --train.routing_replay: "
            "the rollout engine's routed-experts capture misaligns under speculative "
            "decoding. Disable MTP or run without routing replay."
        )

    if args.vllm.enable_prefix_caching and args.vllm.mtp_num_speculative_tokens > 0:
        # Isolation-tested: each feature alone is logprob-clean, together they
        # inflate vllm_kl ~10x (spec-decode KV rollback vs cached-block reuse),
        # and the seq-mask-tis band then drops half the batch. Engine-side issue;
        # refuse the combination.
        raise ValueError(
            "--vllm.mtp_num_speculative_tokens is incompatible with --vllm.enable_prefix_caching: "
            "speculative decoding corrupts rollout logprobs when prefix-cached blocks are "
            "reused. Enable at most one of the two."
        )

    if args.train.routing_replay:
        # Fail in seconds (not 2+ min into vLLM/model init) if the runtime's AutoModel
        # predates Rollout Routing Replay (PR #2797). The vLLM side only needs
        # enable_return_routed_experts; the training side needs this module + the Gate hooks.
        try:
            import nemo_automodel.components.moe.router_replay  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "--train.routing_replay needs AutoModel Rollout Routing Replay "
                "(nemo_automodel.components.moe.router_replay, PR #2797). The installed nemo_automodel "
                "predates it — rebuild the container with nemo-automodel >= 98e772cf0 (the requirements.txt "
                "pin already includes it)."
            ) from exc

    if args.fsdp.packing_samples:
        assert args.vllm.num_engines > 0, "Only support `--fsdp.packing_samples` with vLLM."
        # tilelang joins te/fa2: DSA (glm_moe_dsa) is THD-native and *requires* packing.
        if args.fsdp.attn_implementation not in {"te", "flash_attention_2", "tilelang"}:
            raise ValueError(
                "--fsdp.packing_samples requires --fsdp.attn_implementation te, flash_attention_2, or tilelang."
            )

    # --- Training / rollout sizing ---
    if args.eval.max_inflight_prompts is not None and args.eval.max_inflight_prompts <= 0:
        raise ValueError("--eval.max_inflight_prompts must be positive when set.")
    if args.train.num_episodes <= 0:
        raise ValueError('--train.num_episodes must be positive')
    if args.train.max_steps is not None and args.train.max_steps <= 0:
        raise ValueError("--train.max_steps must be positive when set.")

    if args.train.dynamic_batch_enable:
        if not args.fsdp.packing_samples:
            raise ValueError(
                "--train.dynamic_batch_enable requires packed training batches; "
                "pass --fsdp.packing_samples or disable dynamic batch."
            )
        if args.rollout.max_tokens_per_gpu is None:
            print("[Warning] Set --rollout.max_tokens_per_gpu to --train.max_tokens_per_gpu.")
            args.rollout.max_tokens_per_gpu = args.train.max_tokens_per_gpu

    if args.train.fixed_rollout_replay:
        replay_requirements = {
            "--train.max_steps": (args.train.max_steps, 1),
            "--train.num_episodes": (args.train.num_episodes, 1),
            "--train.async_queue_size": (args.train.async_queue_size, 1),
            "--train.force_sync_mode": (args.train.force_sync_mode, True),
            "--train.force_on_policy": (args.train.force_on_policy, False),
            "--train.partial_rollout_enable": (args.train.partial_rollout_enable, False),
        }
        mismatches = [
            f"{name} must be {expected}, got {actual}"
            for name, (actual, expected) in replay_requirements.items()
            if actual != expected
        ]
        if args.train.max_epochs <= 1:
            mismatches.append(f"--train.max_epochs must be greater than 1, got {args.train.max_epochs}")
        if mismatches:
            raise ValueError("--train.fixed_rollout_replay configuration is invalid:\n- " + "\n- ".join(mismatches))
    if args.train.continuous_prompt_stream:
        if args.train.max_steps is None or args.train.max_steps <= 0:
            raise ValueError("--train.continuous_prompt_stream requires a positive --train.max_steps.")
        conflicts = [name for name, enabled in (
            ("--eval.at_episode_end", args.eval.at_episode_end),
            ("--ckpt.save_hf_at_episode_end", args.ckpt.save_hf_at_episode_end),
            ("--train.drop_last_rollout_batch", args.train.drop_last_rollout_batch),
            ("--train.rollout_replay_dir", args.train.rollout_replay_dir),
            ("--ckpt.warm_resume_rollouts", args.ckpt.warm_resume_rollouts),
        ) if enabled]
        if conflicts:
            raise ValueError("--train.continuous_prompt_stream is incompatible with " + ", ".join(conflicts))
    if args.train.force_on_policy and args.train.max_epochs != 1:
        raise ValueError(
            "--train.force_on_policy requires --train.max_epochs 1: max_epochs is the number of PPO "
            "epochs over each rollout, and on-policy training must take exactly one pass — any epoch "
            "after the first trains on data the (now updated) weights did not generate."
        )
    if args.train.pad_partial_rollout_batch and not args.train.force_on_policy and args.actor.loss_mode != "dppo":
        raise ValueError("--train.pad_partial_rollout_batch requires --train.force_on_policy.")
    if args.train.pad_partial_rollout_batch and args.actor.aux_loss_coef:
        raise ValueError("--train.pad_partial_rollout_batch requires --actor.aux_loss_coef 0.")

    actor_world_size = args.actor.num_nodes * args.actor.num_gpus_per_node
    actor_effective_workers = actor_world_size // get_model_parallel_size(args)
    required_workers = actor_effective_workers
    has_reference = (
        args.algo.advantage.opd_top_k > 0
        or args.algo.advantage.opd_mode == "full_vocab_reverse_kl"
        or args.algo.kl.init_coef > 0
    )
    if has_reference:
        ref_cp_size = args.ref.cp_size if args.ref.cp_size is not None else args.fsdp.cp_size
        ref_tp_size = args.fsdp.tp_size
        ref_world_size = args.ref.num_nodes * args.ref.num_gpus_per_node
        ref_model_parallel_size = ref_cp_size * ref_tp_size
        ref_effective_workers = ref_world_size // ref_model_parallel_size
        required_workers = math.lcm(required_workers, ref_effective_workers)

    sample_batches = args.rollout.n_samples_per_prompt * args.rollout.batch_size // args.rollout.micro_batch_size
    assert sample_batches >= required_workers or args.train.pad_partial_rollout_batch, (
        "The number of sample batches must be greater than or equal to the common effective "
        f"actor/reference worker count ({required_workers}; actor={actor_effective_workers})."
    )

    # --- Eval ---
    if args.eval.dataset:
        assert args.train.agent_path, "`--eval.dataset` requires `--train.agent_path`."

    # --- Runtime ---
    if args.use_ms:
        from modelscope.utils.hf_util import patch_hub

        # Patch hub to download models from modelscope to speed up.
        patch_hub()

    from molt.trainer.async_eval_launcher import producer_scope
    from molt.trainer.async_eval_worker import worker_resource_scope
    with producer_scope(args), worker_resource_scope(args):
        (train_fn or train)(args)


if __name__ == "__main__":
    main()
