"""CPU-only async eval contracts. Never start Ray, models or production services."""
import asyncio
import json
from pathlib import Path
import struct
from types import SimpleNamespace as NS

import pytest

from molt.trainer import async_eval as queue_module
from molt.trainer.async_eval import EvalQueue, checkpoint_pinned, model_manifest
from molt.trainer.eval_guard import EvalAdmissionGuard


def model(path):
    path.mkdir(parents=True)
    (path / 'config.json').write_text('{"model_type":"test"}')
    header = json.dumps({'weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}).encode()
    (path / 'model.safetensors').write_bytes(struct.pack('<Q', len(header)) + header + struct.pack('<f', 1.))
    return path


def test_incomplete_or_changed_weights_never_run(tmp_path):
    path = model(tmp_path / 'model')
    queue = EvalQueue(tmp_path / 'queue')
    job = queue.submit(path, 10, {})
    payload = path / 'model.safetensors'
    payload.write_bytes(payload.read_bytes()[:-1])
    with pytest.raises(ValueError, match='Incomplete'):
        queue.next_job({})
    assert queue.read(job['job_id'])['status'] == 'queued'
    assert checkpoint_pinned(path)


def test_fifo_identity_and_immutable_publication(tmp_path):
    queue = EvalQueue(tmp_path / 'queue')
    later = queue.submit(model(tmp_path / 'step10'), 10, {'seeds': [42]})
    initial = queue.submit(model(tmp_path / 'step0'), 0, {'seeds': [42]}, stage='initial')
    assert queue.submit(tmp_path / 'step0', 0, {'seeds': [42]}, stage='initial') == initial
    with pytest.raises(ValueError, match='Conflicting'):
        queue.submit(tmp_path / 'step0', 0, {'seeds': [43]}, stage='initial')
    with pytest.raises(ValueError, match='differs'):
        queue.next_job({'seeds': [43]})
    with queue.worker_lock():
        first = queue.next_job({'seeds': [42]})
        assert first['job_id'] == initial['job_id']
        queue.publish(first, {'score': .5})
        frozen = (queue._path(first['job_id']) / 'result.json').read_bytes()
        with pytest.raises(RuntimeError, match='already published'):
            queue.publish(first, {'score': 1.})
        assert (queue._path(first['job_id']) / 'result.json').read_bytes() == frozen
        queue.finish(first)
        assert not checkpoint_pinned(tmp_path / 'step0')
        assert queue.next_job({'seeds': [42]})['job_id'] == later['job_id']


def test_queue_full_applies_backpressure_instead_of_dropping(tmp_path, monkeypatch):
    queue = EvalQueue(tmp_path / 'queue')
    first = queue.submit(model(tmp_path / 'first'), 10, {}, max_pending=1)
    waits = []
    def free_slot(seconds):
        waits.append(seconds)
        queue.update(first['job_id'], status='running')
    monkeypatch.setattr(queue_module.time, 'sleep', free_slot)
    queue.submit(model(tmp_path / 'second'), 20, {}, max_pending=1)
    assert waits == [2.]
    assert len(queue.jobs()) == 2
    assert checkpoint_pinned(tmp_path / 'first')


def test_worker_lock_and_interrupted_cleanup_fail_closed(tmp_path):
    queue = EvalQueue(tmp_path / 'queue')
    job = queue.submit(model(tmp_path / 'model'), 10, {})
    with queue.worker_lock():
        with pytest.raises(BlockingIOError):
            with queue.worker_lock():
                pytest.fail('Second worker acquired lifetime ownership')
        queue.next_job({})
        queue.publish(job, {'score': .5})
    with pytest.raises(RuntimeError, match='cleanup'):
        with queue.worker_lock():
            pass
    receipt = tmp_path / 'clean.json'
    receipt.write_text('{"owned_resources_released":true}')
    with pytest.raises(ValueError, match='immutable'):
        queue.recover(job['job_id'], cleanup_receipt=receipt, retry=True)
    assert queue.recover(job['job_id'], cleanup_receipt=receipt)['status'] == 'done'
    assert not checkpoint_pinned(tmp_path / 'model')
    with queue.worker_lock():
        assert queue.next_job({}) is None


def test_shared_snapshot_kept_until_every_owner_finishes(tmp_path):
    path = model(tmp_path / 'model')
    queue = EvalQueue(tmp_path / 'queue')
    first = queue.submit(path, 0, {}, stage='initial')
    second = queue.submit(path, 0, {}, stage='periodic')
    queue.finish(first)
    assert checkpoint_pinned(path)
    queue.finish(second)
    assert not checkpoint_pinned(path)


def test_asgi_guard_fences_late_and_unversioned_requests_through_response_body():
    async def scenario():
        owner = NS(_eval_guard_enabled=True, _eval_job='new', _eval_active=0)
        calls, sent = [], []
        async def send(message):
            sent.append(message)
        async def app(scope, receive, send):
            calls.append(scope)
            assert owner._eval_active == 1
            await send({'type': 'http.response.start', 'status': 200})
            assert owner._eval_active == 1
            await send({'type': 'http.response.body', 'body': b'ok'})
        guard = EvalAdmissionGuard(app, owner)
        for headers in ([], [(b'x-molt-eval-job', b'old')]):
            await guard({'type': 'http', 'path': '/inference/v1/generate', 'headers': headers}, None, send)
            assert sent[-2]['status'] == 409 and not calls
        await guard({'type': 'http', 'path': '/inference/v1/generate',
                     'headers': [(b'x-molt-eval-job', b'new')]}, None, send)
        assert len(calls) == 1 and owner._eval_active == 0
        owner._eval_job = None
        await guard({'type': 'http', 'path': '/inference/v1/generate',
                     'headers': [(b'x-molt-eval-job', b'new')]}, None, send)
        assert sent[-2]['status'] == 409 and len(calls) == 1
    asyncio.run(scenario())


def test_worker_starts_before_training_and_does_not_wait_for_readiness(tmp_path, monkeypatch):
    from molt.trainer import async_eval_launcher as launcher
    config = tmp_path / 'worker.json'
    config.write_text(json.dumps({'args': ['--ray.vllm_resource_name', 'nodes:10.0.0.3',
                                          '--vllm.num_engines', '2', '--vllm.tensor_parallel_size', '4']}))
    args = NS(eval=NS(execution='async', async_dir=str(tmp_path / 'queue'), async_worker_config=str(config)),
              ray=NS(vllm_resource_name='nodes:10.0.0.2', fsdp_resource_name='nodes:10.0.0.1'))
    nodes = [dict(Alive=True, Resources={'GPU': 8, 'node:10.0.0.3': 1})]
    calls = []
    monkeypatch.setenv('RAY_JOB_CONFIG_JSON_ENV_VAR', '{"runtime_env":{"env_vars":{"old":"training"}}}')
    def spawn(command, **kwargs):
        calls.append((command, kwargs))
        return NS(pid=123)
    monkeypatch.setattr(launcher, 'Popen', spawn)
    process = launcher.start_worker(args, NS(nodes=lambda: nodes))
    assert process.pid == 123
    assert '--eval.async_worker' in calls[0][0] and calls[0][1]['start_new_session']
    assert 'RAY_JOB_CONFIG_JSON_ENV_VAR' not in calls[0][1]['env']
    assert json.loads((tmp_path / 'queue/worker-launch.json').read_text())['status'] == 'started'
    with pytest.raises(RuntimeError, match='already recorded'):
        launcher.start_worker(args, NS(nodes=lambda: nodes))
    assert len(calls) == 1


def test_overlapping_eval_nodes_rejected_before_process_creation(tmp_path, monkeypatch):
    from molt.trainer import async_eval_launcher as launcher
    config = tmp_path / 'worker.json'
    config.write_text(json.dumps({'args': ['--ray.vllm_resource_name', 'eval', '--vllm.num_engines', '1']}))
    args = NS(eval=NS(execution='async', async_dir=str(tmp_path / 'queue'), async_worker_config=str(config)),
              ray=NS(vllm_resource_name='rollout', fsdp_resource_name='train'))
    monkeypatch.setattr(launcher, 'Popen', lambda *a, **kw: pytest.fail('Must not spawn'))
    with pytest.raises(ValueError, match='disjoint'):
        launcher.start_worker(args, NS(nodes=lambda: [dict(Alive=True, Resources={'GPU': 8, 'eval': 1, 'train': 1})]))


def test_auto_launcher_waits_only_after_updates_and_queue_close(tmp_path, monkeypatch):
    from molt.trainer import async_eval_launcher as launcher
    args = NS(eval=NS(execution='async', async_dir=str(tmp_path / 'queue')))
    events = []
    def wait():
        assert json.loads((tmp_path / 'queue/producer.json').read_text())['status'] == 'finished'
        events.append('worker-drained')
        return 0
    monkeypatch.setitem(launcher._LAUNCHED_WORKERS, str((tmp_path / 'queue').resolve()), NS(wait=wait))
    with launcher.producer_scope(args):
        events.append('training-updates-finished')
    assert events == ['training-updates-finished', 'worker-drained']
