"""Wait timeouts are scored failures, including first-call failures without actions."""
import asyncio
import base64
import gzip
import hashlib
import json
from types import SimpleNamespace as NS

import httpx
import pytest

from test_hermes_swe_rebench import agent, _run


@pytest.mark.parametrize('stage', ['hermes', 'grading'])
@pytest.mark.parametrize('source', ['SWE-rebench', 'SWE-bench_Verified'])
def test_http_wait_timeout_returns_zero_and_keeps_its_verdict(monkeypatch, tmp_path, stage, source):
    calls = []
    patch = b'patch'
    export = dict(status='passed', output=f'FN_PATCH_BYTES={len(patch)}\n'
        f'FN_PATCH_SHA256={hashlib.sha256(patch).hexdigest()}\n'
        f'FN_PATCH_GZIP_BASE64={base64.b64encode(gzip.compress(patch)).decode()}\n')
    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return False
        async def post(self, url, *, json, **kwargs):
            calls.append((url, json, kwargs))
            if url.endswith('/score') or stage == 'hermes':
                raise httpx.ReadTimeout('waiting for response')
            body = dict(results=[dict(task_id=json['tasks'][0]['task_id'], success=True,
                                     end_reason='natural_finish', metadata=dict(patch_export=export))])
            return NS(raise_for_status=lambda: None, json=lambda: body)
    result, _ = _run(monkeypatch, tmp_path, 'natural_finish', 1., source=source,
                     client_factory=lambda **_: Client())
    assert result.reward == result.score == 0 and result.truncated
    assert result.info['swe/wait_timeout'] and not list(tmp_path.glob('*/error.json'))
    report = json.loads(next(tmp_path.glob('*/reward.json')).read_text())
    assert report['raw_score'] is None and report['wait_timeout']
    assert calls[0][2]['timeout'] == 2700
    payload = calls[0][1]
    assert payload['request_timeout'] == 600 and payload['command_timeout'] == payload['tool_call_timeout'] == 300
    assert payload['timeout_as_failure']
    if source == 'SWE-rebench':
        assert payload['tool_timeout_as_failure'] is False
    else:
        assert 'tool_timeout_as_failure' not in payload
    if stage == 'grading': assert calls[-1][2]['timeout'] == 600


@pytest.mark.parametrize('value', [dict(metadata=dict(wait_timeout=True, timeout_stage='llm')),
    dict(error='APITimeoutError: request timed out'), dict(error=dict(code='execution_timeout')),
    dict(reason='scoring_error', error='scoring deadline exceeded; harness process group stopped')])
def test_structured_timeout_classification(value):
    assert agent._reported_timeout(value)


@pytest.mark.parametrize('value', [dict(error='missing dependency timeout_helpers'),
    dict(error='Docker unavailable'), dict(error='timeout was printed by test'), dict(code='authored_collection')])
def test_non_timeout_errors_remain_infrastructure_failures(value):
    assert not agent._reported_timeout(value)


def test_wrapped_client_deadline_and_unrelated_errors():
    assert agent._wait_timeout_error(NS(code='client_deadline'))
    assert not agent._wait_timeout_error(httpx.ConnectError('connection refused'))
    outer = RuntimeError('client failed')
    outer.__cause__ = TimeoutError('read deadline')
    assert agent._wait_timeout_error(outer)


def test_hermes_reported_llm_timeout_does_not_need_patch_or_grading(monkeypatch, tmp_path):
    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return False
        async def post(self, url, *, json, **kwargs):
            assert not url.endswith('/score')
            return NS(raise_for_status=lambda: None, json=lambda: dict(results=[dict(
                task_id=json['tasks'][0]['task_id'], success=False, error='APITimeoutError: deadline',
                metadata=dict(wait_timeout=True, timeout_stage='llm'))]))
    result, _ = _run(monkeypatch, tmp_path, 'time_limit', 0,
                     client_factory=lambda **_: Client())
    assert result.reward == result.score == 0 and result.info['swe/timeout_stage'] == 'llm'


def test_first_call_timeout_is_counted_without_inventing_actions(monkeypatch, tmp_path):
    import torch
    from test_trajectory_archive import runner_for, sampling
    from molt.agents.base import Result, Trajectory
    from molt.trainer.algorithm.frognano import stamp_rollout_metadata, prepare_frognano_batch, LengthPenalty
    from molt.trainer.rl_trainer import compute_eval_metrics
    from molt.trainer.rollout.samples_generator import SamplesGenerator

    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
    async def behavior(ctx, session):
        return Result(reward=0., score=0., terminated=False, truncated=True,
                      info={'swe/wait_timeout': True, 'hermes/end_reason': 'time_limit'})
    async def run():
        runner = runner_for(behavior)
        tokenizer = NS(name_or_path='tok', encode=lambda text, **kwargs: [10, 11, 12])
        rows = await runner.execute('p', {'task_id': 'task'}, sampling(), 100, tokenizer, None,
            rollout_context={'group_id': 'g', 'rollout_id': 'timeout'})
        runner._archive_writer.pool.shutdown()
        return rows
    rows = asyncio.run(run())
    assert len(rows) == 1 and not rows[0].action_ranges
    assert rows[0].observation_tokens == [10, 11, 12]
    rows[0].group_id, rows[0].rollout_id = 'g', 'timeout'
    trajectories = [rows[0]]
    for i in range(7):
        trajectories.append(Trajectory(prompt='p', label=None, images=None,
            observation_text='p', observation_tokens=[10, 11, 12], action_ranges=[(1, 2)],
            rollout_log_probs=[0., -.2, 0.], reward=1., scores=1., group_id='g', rollout_id=f'good-{i}'))
    experiences = []
    for traj in trajectories:
        stamp_rollout_metadata(traj)
        exp, dropped = SamplesGenerator._process_response_into_experience(traj, set(), 100)
        assert dropped is None
        experiences.append(exp)
    assert experiences[0].action_mask.sum() == 0 and experiences[0].response_length.item() == 0
    kept, stats = prepare_frognano_batch(experiences, group_size=8, length_penalty=LengthPenalty())
    assert len(kept) == 8 and stats['frognano/retained_groups'] == 1
    loader = [(['verified'], ['p'], [None], [None], [None])]
    metrics = compute_eval_metrics(loader, experiences, 1)
    assert metrics['eval_verified_pass1'] == 7/8 and metrics['eval_num_samples'] == 8
    archive = json.loads((tmp_path/'timeout/result.json').read_text())
    assert archive['error'] is None and archive['outcome']['score'] == 0
    assert (tmp_path/'timeout/tokens.pt').exists()


@pytest.mark.parametrize('matching_identity', [True, False])
def test_reported_grading_timeout_requires_matching_identity(monkeypatch, tmp_path, matching_identity):
    patch = b'patch'
    export = dict(status='passed', output=f'FN_PATCH_BYTES={len(patch)}\n'
        f'FN_PATCH_SHA256={hashlib.sha256(patch).hexdigest()}\n'
        f'FN_PATCH_GZIP_BASE64={base64.b64encode(gzip.compress(patch)).decode()}\n')
    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return False
        async def post(self, url, *, json, **kwargs):
            if url.endswith('/score'):
                body = dict(instance_id=json['instance_id'] if matching_identity else 'wrong-task',
                    rollout_id=json['rollout_id'], patch_sha256=json['patch_sha256'],
                    status='infra_error', reason='scoring_error', error='scoring deadline exceeded')
            else:
                body = dict(results=[dict(task_id=json['tasks'][0]['task_id'], success=True,
                    end_reason='natural_finish', metadata=dict(patch_export=export))])
            return NS(raise_for_status=lambda: None, json=lambda: body)
    if matching_identity:
        result, _ = _run(monkeypatch, tmp_path, 'natural_finish', 1.,
                         client_factory=lambda **_: Client())
        assert result.reward == result.score == 0 and result.info['swe/wait_timeout']
    else:
        with pytest.raises(RuntimeError, match='identity/hash mismatch'):
            _run(monkeypatch, tmp_path, 'natural_finish', 1., client_factory=lambda **_: Client())
        assert not list(tmp_path.glob('*/reward.json'))
