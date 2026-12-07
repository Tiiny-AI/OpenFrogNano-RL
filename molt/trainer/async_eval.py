"""Durable, weights-only evaluation handoff. No Ray/CUDA imports.

One training producer and one independent resident worker share a queue directory.
Filesystems must support POSIX flock and atomic rename. A worker lock is held for
its entire lifetime: a timeout never transfers ownership of live remote requests.
"""
import contextlib
import fcntl
import grp
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


PIN_DIR = '.molt-eval-pins'
DEFAULT_ASYNC_STARTUP_TIMEOUT = 1200


def shared_directory(path):
    """Match checkpoint permissions for Ray workers running in the users group."""
    path = Path(path)
    if not path.exists():
        shared_directory(path.parent)
        try:
            path.mkdir()
        except FileExistsError:
            pass
        else:
            try:
                os.chown(path, -1, grp.getgrnam('users').gr_gid)
            except (KeyError, PermissionError):
                pass
            path.chmod(0o2775)
    return path


def enabled(args):
    return getattr(getattr(args, 'eval', None), 'execution', 'sync') == 'async'


def atomic_json(path, value):
    path = Path(path)
    shared_directory(path.parent)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        os.fchmod(fd, 0o664)
        os.fchown(fd, -1, path.parent.stat().st_gid)
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextlib.contextmanager
def file_lock(path, *, blocking=True):
    path = Path(path)
    shared_directory(path.parent)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o664)
    if os.fstat(fd).st_uid == os.getuid():
        os.fchmod(fd, 0o664)
        os.fchown(fd, -1, path.parent.stat().st_gid)
    with os.fdopen(fd, 'r+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def pin_name(queue_dir):
    return hashlib.sha256(str(Path(queue_dir).resolve()).encode()).hexdigest()


def pin_checkpoint(path, queue_dir):
    # Called before export retention, not after the trainer receives export RPCs.
    atomic_json(Path(path) / PIN_DIR / pin_name(queue_dir), {'queue_dir': str(Path(queue_dir).resolve())})


def checkpoint_pinned(path):
    pins = Path(path) / PIN_DIR
    return pins.is_dir() and any(pins.iterdir())


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def model_manifest(path):
    """Identify a completed local HF export; never accept a partially written index.

    Headers and small configuration files are hashed. Weight payloads are kept
    immutable by the producer; size/mtime checks detect subsequent replacement
    without adding a full model read to each training export.
    """
    path = Path(path).resolve()
    if not (path / 'config.json').is_file():
        raise ValueError(f'Not a local HF snapshot: {path}')
    index = path / 'model.safetensors.index.json'
    if index.exists():
        weight_map = json.loads(index.read_text())['weight_map']
        shards = sorted(set(weight_map.values()))
        if not weight_map:
            raise ValueError('Empty safetensors index')
    else:
        shards = ['model.safetensors']
    files = {}
    for name in shards:
        shard = path / name
        if shard.resolve().parent != path:
            raise ValueError(f'Weight shards must be inside snapshot: {name}')
        with shard.open('rb') as stream:
            length_bytes = stream.read(8)
            if len(length_bytes) != 8:
                raise ValueError(f'Incomplete safetensors: {shard}')
            length = int.from_bytes(length_bytes, 'little')
            if length <= 0 or length > 100_000_000:
                raise ValueError(f'Invalid safetensors header: {shard}')
            header = stream.read(length)
        metadata = json.loads(header)
        stat = shard.stat()
        tensors = {k: v for k, v in metadata.items() if k != '__metadata__'}
        if not tensors or any(v['data_offsets'][1] + 8 + length > stat.st_size for v in tensors.values()):
            raise ValueError(f'Incomplete safetensors payload: {shard}')
        if index.exists():
            missing = [key for key, target in weight_map.items() if target == name and key not in tensors]
            if missing:
                raise ValueError(f'Index tensors missing in {shard}: {missing[:3]}')
        files[name] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                           header_sha256=hashlib.sha256(header).hexdigest())
    for item in sorted(path.iterdir()):
        if item.is_file() and item.suffix in ('.json', '.jinja', '.model', '.txt'):
            files[item.name] = {'sha256': hashlib.sha256(item.read_bytes()).hexdigest()}
    return dict(path=str(path), files=files, identity=_digest(files))


def eval_recipe(args):
    """Compare producer/consumer semantics without coupling their GPU placement."""
    config = args.eval
    names = ('dataset', 'split', 'max_samples', 'max_len', 'max_turns', 'pass_k', 'avg_k',
             'seeds', 'n_samples_per_prompt', 'temperature', 'top_p', 'max_new_tokens',
             'fast_eval', 'max_inflight_prompts')
    recipe = {key: getattr(config, key, None) for key in names}
    for key in ('max_len', 'temperature', 'top_p', 'max_new_tokens', 'n_samples_per_prompt'):
        if recipe[key] is None:
            source = args.data if key == 'max_len' else args.rollout
            recipe[key] = getattr(source, key, None)
    # Omit the original zero default so old frozen queues remain readable.
    penalty = getattr(config, 'presence_penalty', 0.0)
    if penalty:
        recipe['presence_penalty'] = penalty
    attempts = [getattr(config, key, None) for key in ('pass_k', 'avg_k')]
    if any(attempts):
        recipe['n_samples_per_prompt'] = max(value for value in attempts if value is not None)
    if recipe['max_inflight_prompts'] is None:
        recipe['max_inflight_prompts'] = args.rollout.batch_size
    recipe['agent_path'] = getattr(args.train, 'agent_path', None)
    recipe['apply_chat_template'] = getattr(args.data, 'apply_chat_template', False)
    recipe['tokenizer'] = getattr(args.data, 'tokenizer_name_or_path', None)
    recipe['data_fields'] = {key: getattr(args.data, key, None) for key in
                             ('prompt_key', 'label_key', 'label_full_record', 'tools_key', 'input_key',
                              'input_template', 'system_prompt', 'image_key', 'reasoning_effort_key')}
    dataset = Path(config.dataset)
    if dataset.is_file():
        recipe['dataset_sha256'] = hashlib.sha256(dataset.read_bytes()).hexdigest()
    return recipe


def validate_config(args):
    config = args.eval
    worker = getattr(config, 'async_worker', False)
    if not enabled(args) and not worker:
        return
    if not config.dataset or not getattr(config, 'async_dir', None):
        raise ValueError('Async eval requires --eval.dataset and --eval.async_dir')
    config.async_dir = str(Path(config.async_dir).resolve())
    if getattr(config, 'async_max_pending', 4) < 1:
        raise ValueError('--eval.async_max_pending must be positive')
    import math
    if getattr(config, 'async_startup_timeout', DEFAULT_ASYNC_STARTUP_TIMEOUT) <= 0:
        raise ValueError('--eval.async_startup_timeout must be positive')
    timeouts = (getattr(config, 'async_poll_seconds', 2.), getattr(config, 'async_drain_timeout', 120.))
    if any(not math.isfinite(value) or value <= 0 for value in timeouts):
        raise ValueError('Async poll/drain timeouts must be positive')
    attempts = max((getattr(config, key, None) or 0 for key in ('pass_k', 'avg_k')), default=0)
    attempts = attempts or getattr(config, 'n_samples_per_prompt', None) or args.rollout.n_samples_per_prompt
    slots = getattr(config, 'async_max_trajectories', 600) // (attempts * len(getattr(config, 'seeds', None) or [42]))
    if slots < 1:
        raise ValueError('Async trajectory limit must fit all attempts/seeds of one prompt')
    if getattr(config, 'max_inflight_prompts', None) is None:
        config.max_inflight_prompts = slots
    elif config.max_inflight_prompts > slots:
        raise ValueError('--eval.max_inflight_prompts exceeds --eval.async_max_trajectories')
    for subdir in ('_hf', '_actor'):
        if Path(config.async_dir).is_relative_to((Path(args.ckpt.path) / subdir).resolve()):
            raise ValueError('Async queue must be outside checkpoint retention directories')
    if worker:
        if enabled(args) or not config.eval_only:
            raise ValueError('--eval.async_worker requires --eval.eval_only and --eval.execution sync')
        if getattr(config, 'eval_at_start', False) or getattr(config, 'eval_at_end', False):
            raise ValueError('The async worker receives initial/periodic jobs from the queue')
        if not getattr(args.vllm, 'num_engines', 0):
            raise ValueError('The async worker requires dedicated vLLM engines')
        model_manifest(args.actor.model_name_or_path)
        return
    if config.eval_only or config.at_episode_end or config.eval_at_end:
        raise ValueError('Async eval v1 supports initial and step-based eval; omit eval_only/at_episode_end/eval_at_end')
    if not isinstance(config.steps, int) or config.steps <= 0:
        raise ValueError('Async eval requires positive --eval.steps')
    # Prevent synchronous legacy code from saving live weights under a delayed score.
    args.ckpt.best_metric_key = 'none'


class EvalQueue:
    def __init__(self, root):
        self.root = Path(root).resolve()
        shared_directory(self.root / 'jobs')

    def jobs(self):
        return [json.loads(path.read_text()) for path in sorted((self.root / 'jobs').glob('*/job.json'))]

    def _path(self, job_id):
        if Path(job_id).name != job_id or job_id in ('', '.', '..'):
            raise ValueError('Invalid job id')
        return self.root / 'jobs' / job_id

    def read(self, job_id):
        return json.loads((self._path(job_id) / 'job.json').read_text())

    def update(self, job_id, **fields):
        with file_lock(self.root / '.queue.lock'):
            job = self.read(job_id)
            job.update(fields, updated_at=time.time())
            atomic_json(self._path(job_id) / 'job.json', job)
        return job

    def submit(self, checkpoint, step, recipe, *, stage='periodic', max_pending=4, poll_seconds=2.):
        manifest = model_manifest(checkpoint)
        job_id = f'{step:012d}-{stage}'
        while True:
            with file_lock(self.root / '.queue.lock'):
                path = self._path(job_id)
                if (path / 'job.json').exists():
                    old = self.read(job_id)
                    if old['snapshot'] != manifest or old['recipe'] != recipe:
                        raise ValueError(f'Conflicting async evaluation at {job_id}; use a new queue for a new run')
                    return old
                jobs = self.jobs()
                if sum(job['status'] == 'queued' for job in jobs) < max_pending:
                    pin_checkpoint(manifest['path'], self.root)
                    job = dict(job_id=job_id, step=step, stage=stage, snapshot=manifest, recipe=recipe,
                               status='queued', submitted_at=time.time(), updated_at=time.time())
                    atomic_json(path / 'job.json', job)
                    return job
            # Explicit bounded FIFO backpressure, never silently discard a model.
            time.sleep(poll_seconds)

    @contextlib.contextmanager
    def worker_lock(self):
        with file_lock(self.root / '.worker.lock', blocking=False):
            dirty = [j['job_id'] for j in self.jobs() if j['status'] not in ('queued', 'done', 'cancelled')]
            if dirty:
                raise RuntimeError(f'Interrupted/failed eval jobs require owned-resource cleanup before recovery: {dirty}')
            yield

    def next_job(self, recipe):
        jobs = [job for job in self.jobs() if job['status'] == 'queued']
        if not jobs:
            return None
        job = jobs[0]
        if job['recipe'] != recipe:
            raise ValueError(f'Worker eval configuration differs from producer for {job["job_id"]}')
        if model_manifest(job['snapshot']['path']) != job['snapshot']:
            raise ValueError(f'Queued checkpoint changed: {job["job_id"]}')
        return self.update(job['job_id'], status='loading')

    def publish(self, job, metrics, **metadata):
        path = self._path(job['job_id']) / 'result.json'
        # Single worker + lifetime lock. Result publication is immutable, including
        # after a crash during cleanup. Late completions never rewrite it.
        if path.exists():
            raise RuntimeError(f'Evaluation already published: {job["job_id"]}')
        atomic_json(path, dict(job_id=job['job_id'], checkpoint_step=job['step'],
                              checkpoint=job['snapshot'], recipe=job['recipe'], metrics=metrics,
                              published_at=time.time(), late_results_ignored=True, **metadata))
        self.update(job['job_id'], status='published')

    def finish(self, job):
        self.update(job['job_id'], status='done', finished_at=time.time())
        self.release_pin(job)

    def release_pin(self, job):
        # A baseline and periodic export may share a snapshot. Do not remove the
        # queue's pin while any other job still owns that directory.
        with file_lock(self.root / '.queue.lock'):
            if any(j['snapshot']['path'] == job['snapshot']['path'] and j['status'] not in ('done', 'cancelled')
                   for j in self.jobs()):
                return
            (Path(job['snapshot']['path']) / PIN_DIR / pin_name(self.root)).unlink(missing_ok=True)

    def recover(self, job_id, *, cleanup_receipt, retry=False):
        """Operator-only recovery after verifying *remote* resource cleanup.

        Never called automatically from a worker timeout. Published results cannot
        be retried/resampled; they can only complete cleanup. Unpublished attempts
        retain their artifacts when explicitly queued again.
        """
        receipt = Path(cleanup_receipt).resolve()
        if not receipt.is_file():
            raise ValueError('A durable owned-resource cleanup receipt is required')
        with file_lock(self.root / '.worker.lock', blocking=False):
            job = self.read(job_id)
            published = (self._path(job_id) / 'result.json').exists()
            if job['status'] in ('queued', 'done', 'cancelled'):
                raise ValueError('Only interrupted/failed jobs can be recovered')
            if retry and published:
                raise ValueError('Published metrics are immutable; do not retry/resample this job')
            job = self.update(job_id, status='queued' if retry else 'done' if published else 'cancelled',
                              cleanup_receipt=str(receipt))
            if not retry:
                self.release_pin(job)
            return job
