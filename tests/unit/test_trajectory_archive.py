"""Archive contracts: side effects may fail without changing rollout semantics."""
import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
import torch

from molt.agents._chat_server import ChatServerState
from molt.agents.base import Result, Trajectory
from molt.agents.chat_agent import ChatAgent, ChatAgentRunner
from molt.agents.trajectory_archive import TrajectoryArchive


def sampling(logprobs=None):
    return SimpleNamespace(max_tokens=8, temperature=1., top_p=1., logprobs=logprobs)


def segment():
    return Trajectory(prompt='p', label='label', images=None, observation_text='p',
                      observation_tokens=[10, 11, 12, 20, 30, 31], action_ranges=[(2, 3), (4, 6)],
                      off_policy_action_lens=[0, 1], rollout_log_probs=[0., 0., -.2, 0., -.3, -.4])


def runner_for(behavior):
    class Agent(ChatAgent):
        async def run(self, ctx):
            return await behavior(ctx, runner._state.sessions[ctx.session_id])
    runner = ChatAgentRunner(Agent)
    runner._state = ChatServerState(None, SimpleNamespace(image_token='<image>'), 'policy', 100, sampling())
    runner._server_root = 'http://unused'
    return runner


async def execute(runner, rollout_id='r1', sp=None):
    return await runner.execute('p', {'task_id': 'task'}, sp or sampling(), 100,
                                SimpleNamespace(name_or_path='tokenizer'), None,
                                rollout_context={'group_id': 'g1', 'rollout_id': rollout_id})


async def success(ctx, session):
    session.trajectories.extend([segment(), segment()])
    if ctx.archive:
        ctx.archive.register_task('task', 'task--' + ctx.session_id)
        ctx.archive.capture_body({'results': [{'task_id': 'task--' + ctx.session_id,
                                             'end_reason': 'turn_limit', 'conversations': ['<think>x</think>']}]})
    return Result(reward=1., score=.5, terminated=False, truncated=True, info={'hermes/end_reason': 'turn_limit'})


def test_eval_options_reach_context_and_seed_is_archived(monkeypatch, tmp_path):
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))

    async def behavior(ctx, session):
        assert ctx.max_length == session.max_length == 131072
        assert ctx.max_turns == 150 and ctx.eval_seed == 42
        assert session.sampling_params.seed == 12345
        return await success(ctx, session)

    async def run():
        runner = runner_for(behavior)
        sp = sampling()
        sp.seed = 12345
        await runner.execute('p', {'task_id': 'task'}, sp, 131072,
            SimpleNamespace(name_or_path='tok'), None,
            rollout_context={'group_id': 'g', 'rollout_id': 'eval', 'max_turns': 150, 'eval_seed': 42, 'eval_attempt': 2})
        assert runner._state.max_length == 100
        runner._archive_writer.pool.shutdown()

    asyncio.run(run())
    document = json.loads((tmp_path / 'eval/result.json').read_text())
    assert document['eval_seed'] == 42 and document['sampling']['seed'] == 12345
    assert document['eval_attempt'] == 2


def test_enabled_disabled_equal_and_portable(tmp_path, monkeypatch):
    async def run():
        monkeypatch.delenv('MOLT_TRAJECTORY_DIR', raising=False)
        off = runner_for(success)
        a = await execute(off)
        assert not list(tmp_path.iterdir())
        assert off._archive_writer is None
        monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
        on = runner_for(success)
        b = await execute(on)
        assert a == b
        assert not on._state.sessions
        doc = json.loads((tmp_path/'r1/result.json').read_text())
        tokens = torch.load(tmp_path/'r1/tokens.pt', weights_only=True)
        assert doc['outcome']['reward'] == 1 and doc['outcome']['truncated']
        assert doc['archive']['training_disposition'] == 'unknown'
        assert doc['archive']['capture_complete']
        assert doc['hermes_task_id'] == 'task--' + doc['session_id']
        for i, t in enumerate(tokens['segments']):
            assert t['token_ids'].tolist() == b[i].observation_tokens
            assert t['action_ranges'].tolist() == [list(r) for r in b[i].action_ranges]
            assert t['off_policy_action_lens'].tolist() == [0, 1]
            assert not t['logprobs_available'] and t['rollout_log_probs'] is None
        on._archive_writer.pool.shutdown()
    asyncio.run(run())


def test_group_separation_and_logprobs(tmp_path, monkeypatch):
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
    async def run():
        r = runner_for(success)
        await asyncio.gather(execute(r, 'a', sampling(1)), execute(r, 'b', sampling(1)))
        docs = [json.loads((tmp_path/i/'result.json').read_text()) for i in ('a', 'b')]
        assert docs[0]['group_id'] == docs[1]['group_id'] == 'g1'
        assert docs[0]['session_id'] != docs[1]['session_id']
        t = torch.load(tmp_path/'a/tokens.pt', weights_only=True)['segments'][0]
        assert t['logprobs_available']
        torch.testing.assert_close(t['rollout_log_probs'], torch.tensor(segment().rollout_log_probs))
        r._archive_writer.pool.shutdown()
    asyncio.run(run())


@pytest.mark.parametrize('cancel', [False, True])
def test_original_error_partial_capture_cleanup(tmp_path, monkeypatch, cancel):
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
    original = asyncio.CancelledError('cancel') if cancel else ValueError('original')
    async def fail(ctx, session):
        session.trajectories.append(segment())
        ctx.archive.capture_http(httpx.Response(500, json={'error': 'upstream failed'}))
        raise original
    async def run():
        r = runner_for(fail)
        with pytest.raises(type(original)) as caught:
            await execute(r)
        assert caught.value is original and not r._state.sessions
        doc = json.loads((tmp_path/'r1/result.json').read_text())
        assert doc['outcome']['reward'] is None
        assert doc['outcome']['status'] == ('cancelled' if cancel else 'error')
        assert doc['hermes_http']['status_code'] == 500
        assert doc['hermes_response'] == {'error': 'upstream failed'}
        r._archive_writer.pool.shutdown()
    asyncio.run(run())


@pytest.mark.parametrize('failure', ['permission', 'tokens', 'json'])
def test_archive_failures_do_not_fail_rollout(tmp_path, monkeypatch, failure):
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
    atomic = TrajectoryArchive.atomic
    def broken(self, name, write):
        if failure == 'permission' or name == {'tokens': 'tokens.pt', 'json': 'result.json'}.get(failure):
            raise PermissionError('injected')
        return atomic(self, name, write)
    monkeypatch.setattr(TrajectoryArchive, 'atomic', broken)
    async def run():
        r = runner_for(success)
        assert (await execute(r))[0].reward == 1
        assert not r._state.sessions
        if failure == 'tokens':
            d = json.loads((tmp_path/'r1/result.json').read_text())
            assert not d['archive']['tokens_saved'] and not d['archive']['capture_complete']
        r._archive_writer.pool.shutdown()
    asyncio.run(run())


def test_empty_and_invalid_json_and_collision(tmp_path, monkeypatch):
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
    async def empty(ctx, session):
        ctx.archive.capture_http(httpx.Response(502, text='x'*5000))
        return Result(reward=0.)
    async def run():
        r = runner_for(empty)
        assert await execute(r) == []
        content = (tmp_path/'r1/result.json').read_bytes()
        doc = json.loads(content)
        assert doc['archive']['segment_count'] == 0
        assert not doc['archive']['capture_complete']
        assert len(doc['hermes_http']['response_text_excerpt']) == 4096
        await execute(r)
        assert (tmp_path/'r1/result.json').read_bytes() == content
        r._archive_writer.pool.shutdown()
    asyncio.run(run())


@pytest.mark.parametrize('identifier', ['../escape', 'a/b', '..'])
def test_unsafe_id_disables_only_archive(tmp_path, monkeypatch, identifier):
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
    async def run():
        r = runner_for(success)
        assert (await execute(r, identifier))[0].reward == 1
        assert not list(tmp_path.iterdir())
        r._archive_writer.pool.shutdown()
    asyncio.run(run())


def test_busy_session_omits_tokens_without_racing(tmp_path, monkeypatch):
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
    async def busy(ctx, session):
        await session.lock.acquire()
        raise RuntimeError('request timed out while callback runs')
    async def run():
        r = runner_for(busy)
        with pytest.raises(RuntimeError):
            await execute(r)
        doc = json.loads((tmp_path/'r1/result.json').read_text())
        assert not doc['archive']['tokens_saved'] and not doc['archive']['capture_complete']
        assert not r._state.sessions
        r._archive_writer.pool.shutdown()
    asyncio.run(run())


def test_cancellation_during_write_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
    started, release = threading.Event(), threading.Event()
    original_write = TrajectoryArchive.write
    def slow(self, *args):
        started.set()
        release.wait(5)
        return original_write(self, *args)
    monkeypatch.setattr(TrajectoryArchive, 'write', slow)
    async def run():
        r = runner_for(success)
        task = asyncio.create_task(execute(r))
        try:
            while not started.is_set():
                await asyncio.sleep(.001)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, .5)
            assert not r._state.sessions
            assert r._archive_writer.gate.locked()
        finally:
            release.set()
        while r._archive_writer.gate.locked():
            await asyncio.sleep(.001)
        r._archive_writer.pool.shutdown()
    asyncio.run(run())


def test_serialization_error_preserves_original_exception(tmp_path, monkeypatch):
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
    original = LookupError('business error')
    async def fail(ctx, session):
        ctx.archive.capture_body({'not_json': object()})
        raise original
    async def run():
        r = runner_for(fail)
        with pytest.raises(LookupError) as caught:
            await execute(r)
        assert caught.value is original
        assert not r._state.sessions
        assert not (tmp_path/'r1/result.json').exists()
        assert not list((tmp_path/'r1').glob('*.tmp'))
        assert (tmp_path/'r1/tokens.pt').exists()
        r._archive_writer.pool.shutdown()
    asyncio.run(run())


def test_swe_http_error_captured_before_raise(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('swe_archive_test',
        Path(__file__).resolve().parents[2]/'examples/python/agents/hermes_swe_rebench.py')
    swe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(swe)
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path/'trajectories'))
    monkeypatch.setenv('SWE_ROLLOUT_ARTIFACT_ROOT', str(tmp_path/'patches'))
    monkeypatch.setenv('HERMES_TRAIN_SERVER_URL', 'http://hermes')
    monkeypatch.setenv('SWE_TRAIN_REWARD_SERVER_URL', 'http://train-score')
    calls = []
    class Client:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def post(self, url, **kwargs):
            calls.append(url)
            return httpx.Response(503, json={'error': 'service unavailable'}, request=httpx.Request('POST', url))
    monkeypatch.setattr(swe.httpx, 'AsyncClient', Client)
    async def behavior(ctx, session):
        return await swe.SWERebenchAgent().run(ctx)
    async def run():
        r = runner_for(behavior)
        label = {'task_id': 'iid', 'source': 'SWE-rebench', 'base_commit': 'a'*40,
                 'docker_image': 'test-image', 'docker_init_command': 'true', 'patch_export': {'command': 'true'}}
        with pytest.raises(RuntimeError, match='503'):
            await r.execute('p', label, sampling(), 100, SimpleNamespace(name_or_path='tok'), None,
                            rollout_context={'group_id': 'g', 'rollout_id': 'http-error'})
        doc = json.loads((tmp_path/'trajectories/http-error/result.json').read_text())
        assert doc['hermes_response'] == {'error': 'service unavailable'}
        assert doc['hermes_http']['status_code'] == 503
        assert doc['outcome']['reward'] is None
        assert len(calls) == 1 and not r._state.sessions
        assert 'model_api_key' not in json.dumps(doc)
        r._archive_writer.pool.shutdown()
    asyncio.run(run())
