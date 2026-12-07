"""Independent resident worker; invoked by train_rl_ray --eval.async_worker.

Never attaches to the training controller, its rollout queue or refit group.
The queue/result files are the entire interface between training and evaluation.
"""
import importlib
import contextlib
from contextvars import ContextVar
import json
from pathlib import Path
import time
from uuid import uuid4

from molt.trainer.async_eval import EvalQueue, atomic_json, eval_recipe, model_manifest, shared_directory

_OWNED_RESOURCES = ContextVar('molt_async_eval_resources', default=None)


def owned_resources():
    return _OWNED_RESOURCES.get()


@contextlib.contextmanager
def worker_resource_scope(args):
    if not getattr(args.eval, 'async_worker', False):
        yield
        return
    import logging
    import ray
    from ray.util.placement_group import remove_placement_group
    resources = []
    token = _OWNED_RESOURCES.set(resources)
    failures = []
    try:
        yield
    finally:
        # Only resources registered by this independent invocation. PG removal
        # also covers an engine constructor failing before returning a handle.
        for kind, handle in reversed(resources):
            try:
                if kind in ('eval_engine', 'router'):
                    try:
                        ray.get(handle.shutdown.remote(), timeout=30)
                    finally:
                        ray.kill(handle, no_restart=True)
                elif kind == 'actor':
                    ray.kill(handle, no_restart=True)
                elif kind == 'queue':
                    handle.shutdown(force=True)
                else:
                    remove_placement_group(handle)
            except Exception as exc:
                failures.append(f'{kind}: {exc!r}')
                logging.getLogger(__name__).exception('Failed to release an owned async eval resource')
        try:
            atomic_json(Path(args.eval.async_dir) / 'worker-resource-cleanup.json',
                        {'passed': not failures, 'errors': failures, 'finished_at': time.time()})
        finally:
            _OWNED_RESOURCES.reset(token)


def _architecture(path):
    config = json.loads((Path(path) / 'config.json').read_text())
    for key in ('_name_or_path', 'transformers_version'):
        config.pop(key, None)
    return config


def prepare_model_view(source, target):
    """Build a vLLM-compatible immutable HF view without changing training files.

    AutoModel exports can include zero-length U8 *_extra_state placeholders. They
    carry no model weights. Only those exact placeholders are removed. All real
    tensors are retained; unchanged shards are hardlinked (copy fallback).
    """
    import os
    import shutil
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, target = Path(source), Path(target)
    if target.exists():
        raise FileExistsError(target)
    shared_directory(target)
    removed = set()
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.name.startswith('.'):
            continue
        dest = target / path.name
        if path.suffix == '.safetensors':
            with safe_open(path, framework='pt', device='cpu') as stream:
                drop = {key for key in stream.keys() if key.endswith('_extra_state')
                        and stream.get_slice(key).get_dtype() == 'U8'
                        and 0 in stream.get_slice(key).get_shape()}
                if drop:
                    tensors = {key: stream.get_tensor(key) for key in stream.keys() if key not in drop}
                    save_file(tensors, dest, metadata=stream.metadata())
                    # Rewritten shards must be readable by the remote GPU workers.
                    os.chown(dest, -1, target.stat().st_gid)
                    dest.chmod(0o664)
                    removed.update(drop)
                    continue
        try:
            os.link(path, dest)
        except OSError:
            shutil.copy2(path, dest)
    index = target / 'model.safetensors.index.json'
    if index.exists() and removed:
        document = json.loads(index.read_text())
        document['weight_map'] = {k: v for k, v in document['weight_map'].items() if k not in removed}
        # Never write through the source index's hardlink.
        atomic_json(index, document)
    model_manifest(target)
    return {'path': str(target), 'removed_empty_extra_state': sorted(removed)}


class ResidentEvalWorker:
    def __init__(self, args, engines, controller, ray_module):
        self.args, self.engines, self.controller, self.ray = args, engines, controller, ray_module
        self.queue = EvalQueue(args.eval.async_dir)
        self.recipe = eval_recipe(args)
        self.architecture = _architecture(args.actor.model_name_or_path)

    def call_engines(self, method, *args, timeout=300):
        return self.ray.get([getattr(engine, method).remote(*args) for engine in self.engines], timeout=timeout)

    def cleanup(self, job):
        deadline = time.monotonic() + self.args.eval.async_drain_timeout
        def remaining():
            value = deadline - time.monotonic()
            if value <= 0:
                raise TimeoutError('Async eval cleanup deadline exceeded; worker is quarantined')
            return value

        # Close admission before aborting vLLM or remote tools. Old session
        # callbacks cannot enter this or any later model generation.
        self.call_engines('eval_admission', timeout=remaining())
        self.call_engines('abort_eval_requests', timeout=remaining())
        remote_clean = False
        hook_path = self.args.eval.async_cleanup_hook
        if hook_path:
            # Hooks run remotely in a Ray task so the coordinator's deadline also
            # bounds a stuck synchronous backend. A timeout does NOT imply clean.
            hook = self.ray.remote(_run_cleanup_hook).remote(hook_path, job)
            report = self.ray.get(hook, timeout=remaining())
            if not isinstance(report, dict) or report.get('clean') is not True:
                raise RuntimeError('Async eval cleanup hook did not acknowledge clean=True')
            remote_clean = True
        self.ray.get(self.controller.cancel_async_eval_job.remote(job, remote_clean=remote_clean), timeout=remaining())
        while True:
            reports = self.call_engines('eval_admission', timeout=remaining())
            if all(row['active_requests'] == 0 for row in reports):
                return reports
            time.sleep(min(.1, remaining()))

    def run_job(self, job):
        job = {**job, 'request_version': job['job_id'] + '-' + uuid4().hex}
        attempt = self.queue.root / 'jobs' / job['job_id'] / ('attempt-' + uuid4().hex)
        shared_directory(attempt)
        self.queue.update(job['job_id'], attempt_dir=str(attempt))
        try:
            if _architecture(job['snapshot']['path']) != self.architecture:
                raise ValueError('Checkpoint architecture/config differs from resident eval model')
            view = prepare_model_view(job['snapshot']['path'], attempt / 'model')
            self.call_engines('eval_admission')
            reloads = self.call_engines('reload_eval_checkpoint', view['path'], job['request_version'])
            if model_manifest(job['snapshot']['path']) != job['snapshot']:
                raise ValueError('Checkpoint changed during loading')
            self.ray.get(self.controller.prepare_async_eval_job.remote(job['request_version']), timeout=300)
            self.call_engines('eval_admission', job['request_version'])
            self.queue.update(job['job_id'], status='running', started_at=time.time())
            details = self.ray.get(self.controller.evaluate_async_eval_job.remote(job, str(attempt / 'evaluation')))
            self.queue.publish(job, details['metrics'], scheduling=details['scheduling'],
                               seed_results=details['seed_results'], reloads=reloads, model_view=view,
                               request_version=job['request_version'])
            self.queue.update(job['job_id'], status='cleaning')
            reports = self.cleanup(job)
            atomic_json(attempt / 'cleanup.json', {'clean': True, 'engines': reports, 'finished_at': time.time()})
            # Model view owns only links/copies; training HF retention is separate.
            import shutil
            shutil.rmtree(attempt / 'model')
            self.queue.finish(job)
        except BaseException as exc:
            # Fence even if a failure happened before normal cutoff cleanup. Keep
            # the pin and evidence; never start another model after uncertain cleanup.
            try:
                self.call_engines('eval_admission', timeout=10)
            except Exception:
                pass
            self.queue.update(job['job_id'], status='failed_dirty', error=repr(exc))
            raise

    def run(self):
        with self.queue.worker_lock():
            self.call_engines('eval_admission')
            while True:
                job = self.queue.next_job(self.recipe)
                if job is None:
                    producer = self.queue.root / 'producer.json'
                    if producer.exists():
                        atomic_json(self.queue.root / 'worker-finished.json',
                                    {'finished_at': time.time(), 'producer': json.loads(producer.read_text())})
                        return
                    time.sleep(self.args.eval.async_poll_seconds)
                    continue
                self.run_job(job)


def _run_cleanup_hook(path, job):
    import asyncio
    import inspect
    module, name = path.rsplit(':', 1)
    result = getattr(importlib.import_module(module), name)(job)
    return asyncio.run(result) if inspect.isawaitable(result) else result


def run_worker(args, engines, controller):
    import ray
    resources = owned_resources()
    if resources is not None:
        state = ray.get(controller.get_startup_state.remote(), timeout=args.eval.async_startup_timeout)
        resources.extend(state['resources'])
    ResidentEvalWorker(args, engines, controller, ray).run()
