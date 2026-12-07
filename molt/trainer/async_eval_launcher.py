"""Start the independent eval process before training allocates model resources."""
import json
import contextlib
import os
from pathlib import Path
import subprocess
from subprocess import Popen
import sys
import time

from molt.trainer.async_eval import EvalQueue, atomic_json, enabled, file_lock

_LAUNCHED_WORKERS = {}


@contextlib.contextmanager
def producer_scope(args):
    if not enabled(args):
        yield
        return
    root = EvalQueue(args.eval.async_dir).root
    with file_lock(root / '.producer.lock', blocking=False):
        if (root / 'producer.json').exists():
            raise RuntimeError('Producer already finished; use a new async queue for a new driver/resume')
        try:
            yield
        except BaseException:
            producer_finished(args, failed=True)
            raise
        else:
            producer_finished(args)
            # Keep an auto-launched child inside its service/cgroup until eval
            # drains. Training updates have already finished; no per-step wait.
            process = _LAUNCHED_WORKERS.pop(str(root), None)
            if process is not None:
                code = process.wait()
                if code:
                    raise RuntimeError(f'Async eval worker exited with status {code}; inspect worker-console.log')


def recipe_worker_args(args, resource):
    """Use the producer's effective scoring settings on one dedicated inference engine."""
    from molt.trainer.async_eval import eval_recipe
    recipe = eval_recipe(args)
    model = args.actor.model_name_or_path
    if not Path(model).is_dir():
        # The resident worker inspects the local safetensors manifest before loading.
        # Resolve Hub identifiers once on the shared cache used by the cluster.
        from huggingface_hub import snapshot_download
        model = snapshot_download(model)
    argv = ['--actor.model_name_or_path', str(Path(model).resolve()), '--actor.num_nodes', '0',
            '--train.agent_path', args.train.agent_path, '--train.seed', str(args.train.seed),
            '--data.prompt_dataset', args.eval.dataset, '--data.max_len', str(recipe['max_len']),
            '--ray.vllm_resource_name', resource, '--ray.fsdp_resource_name', args.ray.fsdp_resource_name,
            '--train.colocate_fsdp_models', '--vllm.num_engines', '1',
            '--vllm.tensor_parallel_size', str(args.vllm.tensor_parallel_size),
            '--vllm.distributed_executor_backend', 'mp', '--vllm.dtype', args.vllm.dtype,
            '--rollout.num_runners', str(args.rollout.num_runners),
            '--eval.async_max_trajectories', str(args.eval.async_max_trajectories),
            '--ckpt.path', args.ckpt.path, '--ckpt.disable_final_save', '--ckpt.best_metric_key', 'none']
    def option(name, value):
        if value is True:
            argv.append('--' + name)
        elif value is not None and value is not False:
            values = value if isinstance(value, (list, tuple)) else [value]
            argv.extend(['--' + name, *map(str, values)])
    option('data.apply_chat_template', recipe['apply_chat_template'])
    option('data.tokenizer_name_or_path', recipe['tokenizer'])
    for name, value in recipe['data_fields'].items():
        option('data.' + name, value)
    for name in ('dataset', 'split', 'max_samples', 'max_len', 'max_turns', 'pass_k', 'avg_k',
                 'seeds', 'n_samples_per_prompt', 'temperature', 'top_p', 'max_new_tokens',
                 'fast_eval', 'max_inflight_prompts'):
        option('eval.' + name, recipe[name])
    option('eval.presence_penalty', args.eval.presence_penalty)
    for name in ('async_poll_seconds', 'async_drain_timeout', 'async_startup_timeout', 'async_cleanup_hook'):
        option('eval.' + name, getattr(args.eval, name, None))
    return argv


def start_worker(args, ray_module):
    config_path = getattr(args.eval, 'async_worker_config', None)
    resource = getattr(args.eval, 'async_worker_resource', None)
    if not enabled(args) or not (config_path or resource):
        return None  # An independently supervised worker may already be running.
    if resource and not args.ray.fsdp_resource_name:
        raise ValueError('An automatic eval worker needs explicit FSDP and rollout resource names')
    config = (json.loads(Path(config_path).read_text()) if config_path
              else {'args': recipe_worker_args(args, resource)})
    argv, env = config.get('args'), config.get('env', {})
    if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
        raise ValueError('async_worker_config requires an args array of CLI strings')
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise ValueError('async_worker_config env must map strings to strings')
    forbidden = ('--eval.execution', '--eval.async_dir', '--eval.async_worker', '--eval.eval_only',
                 '--eval.async_worker_config', '--eval.async_worker_resource')
    if any(arg.split('=')[0] in forbidden for arg in argv):
        raise ValueError('Worker execution/queue flags are supplied by the launcher')
    role = '--ray.vllm_resource_name'
    worker_role = next((arg.split('=', 1)[1] for arg in argv if arg.startswith(role + '=')), None)
    if role in argv:
        worker_role = argv[argv.index(role) + 1]
    worker_role = worker_role or env.get('MOLT_RAY_VLLM_RESOURCE')
    training_roles = {getattr(args.ray, name, None) for name in ('vllm_resource_name', 'fsdp_resource_name')}
    if not worker_role or worker_role in training_roles:
        raise ValueError('Auto-launched async worker requires a distinct dedicated vLLM role resource')
    from molt.trainer.placement import _node_selector
    nodes = [node for node in ray_module.nodes() if node.get('Alive')]
    def matches(node, role_name):
        selectors = _node_selector(role_name)
        resources = node.get('Resources', {})
        return any(resources.get(key, 0) > 0 for key in selectors) if selectors else resources.get(role_name, 0) > 0
    candidates = [node for node in nodes if matches(node, worker_role)]
    if not all(training_roles) or not candidates:
        raise ValueError('Concurrent async startup requires explicit training/rollout roles and a live eval role')
    if any(matches(node, role_name) for node in candidates for role_name in training_roles):
        raise ValueError('Async eval nodes must be disjoint from training and rollout nodes')
    def option(name, default):
        key = '--' + name
        value = next((arg.split('=', 1)[1] for arg in argv if arg.startswith(key + '=')), default)
        return int(argv[argv.index(key) + 1] if key in argv else value)
    required = option('vllm.num_engines', 0) * option('vllm.tensor_parallel_size', 1)
    required *= option('vllm.pipeline_parallel_size', 1) * option('vllm.data_parallel_size', 1)
    if required <= 0 or sum(node['Resources'].get('GPU', 0) for node in candidates) < required:
        raise ValueError('Dedicated eval role cannot fit the configured vLLM GPUs')
    root = EvalQueue(args.eval.async_dir).root
    if (root / 'producer.json').exists():
        raise RuntimeError('Queue producer is already finished; use a new queue for a new run')
    with file_lock(root / '.launch.lock', blocking=False):
        receipt = root / 'worker-launch.json'
        if receipt.exists():
            raise RuntimeError('Worker launch already recorded; attach to its queue without async_worker_config. '
                               'Inspect existing ownership before any explicit worker restart.')
        command = [sys.executable, '-m', 'molt.cli.train_rl_ray', *argv,
                   '--eval.execution', 'sync', '--eval.eval_only', '--eval.async_worker',
                   '--eval.async_dir', str(root)]
        flag = '--eval.presence_penalty'
        worker_flags = {arg.split('=', 1)[0] for arg in argv}
        penalty = getattr(args.eval, 'presence_penalty', 0.0)
        if flag not in worker_flags and (penalty or '--rollout.presence_penalty' in worker_flags):
            command.extend((flag, str(penalty)))
        # Persist intent before spawning so an interrupted launcher cannot start
        # a second GPU process on retry. Never automatically restart or kill it.
        atomic_json(receipt, {'status': 'launch_requested', 'requested_at': time.time()})
        try:
            worker_env = {**os.environ, **env}
            # A submitted training job injects its runtime-env metadata. The
            # independent driver must build its own Ray job/URLs/placement.
            for name in ('RAY_JOB_CONFIG_JSON_ENV_VAR', 'RAY_JOB_SUBMISSION_ID', 'RAY_JOB_ID'):
                worker_env.pop(name, None)
            with (root / 'worker-console.log').open('ab', buffering=0) as output:
                process = Popen(command, env=worker_env,
                                           stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            atomic_json(receipt, {'status': 'started', 'pid': process.pid, 'started_at': time.time(),
                                  'config_path': str(Path(config_path).resolve()) if config_path else None, 'worker_role': worker_role})
            _LAUNCHED_WORKERS[str(root)] = process
            return process
        except BaseException as exc:
            atomic_json(receipt, {'status': 'launch_failed', 'error': repr(exc), 'finished_at': time.time()})
            raise


def producer_finished(args, *, failed=False):
    if enabled(args):
        atomic_json(Path(args.eval.async_dir) / 'producer.json',
                    {'status': 'failed' if failed else 'finished', 'finished_at': time.time()})
