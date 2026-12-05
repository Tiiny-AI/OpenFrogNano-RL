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


def start_worker(args, ray_module):
    config_path = getattr(args.eval, 'async_worker_config', None)
    if not enabled(args) or not config_path:
        return None  # An independently supervised worker may already be running.
    config = json.loads(Path(config_path).read_text())
    argv, env = config.get('args'), config.get('env', {})
    if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
        raise ValueError('async_worker_config requires an args array of CLI strings')
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise ValueError('async_worker_config env must map strings to strings')
    forbidden = ('--eval.execution', '--eval.async_dir', '--eval.async_worker', '--eval.eval_only',
                 '--eval.async_worker_config')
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
                                  'config_path': str(Path(config_path).resolve()), 'worker_role': worker_role})
            _LAUNCHED_WORKERS[str(root)] = process
            return process
        except BaseException as exc:
            atomic_json(receipt, {'status': 'launch_failed', 'error': repr(exc), 'finished_at': time.time()})
            raise


def producer_finished(args, *, failed=False):
    if enabled(args):
        atomic_json(Path(args.eval.async_dir) / 'producer.json',
                    {'status': 'failed' if failed else 'finished', 'finished_at': time.time()})
