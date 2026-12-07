"""Exercise the SWE adapter across both HTTP boundaries without containers."""
import asyncio
import base64
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "hermes_swe_rebench", Path(__file__).parents[2] / "examples/python/agents/hermes_swe_rebench.py"
)
agent = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(agent)


@pytest.mark.parametrize(
    "reason",
    [
        "natural_finish",
        "turn_limit",
        "turn_length_truncation",
        "generation_budget",
        "context_limit",
        "time_limit",
        "max_context_length",
        "max_time",
    ],
)
@pytest.mark.parametrize("raw_score", [0.0, 1.0])
@pytest.mark.parametrize("source", ["SWE-rebench", "SWE-bench_Verified"])
@pytest.mark.parametrize("zero_on_truncation", [False, True])
def test_swe_reward_and_raw_score(monkeypatch, tmp_path, reason, raw_score, source, zero_on_truncation):
    result, calls = _run(monkeypatch, tmp_path, reason, raw_score, source=source,
                         zero_on_truncation=zero_on_truncation)
    truncated = reason != "natural_finish"
    verified = source == "SWE-bench_Verified"
    expected_score = 0.0 if verified and truncated else raw_score
    expected = expected_score if verified else (0.5 if truncated and raw_score == 1 else raw_score)
    if zero_on_truncation and truncated:
        expected = 0.0
    policy = "verified_budget_failure_v1" if verified else "raw_task_score_v1"
    assert (result.reward, result.score, result.truncated) == (expected, expected_score, truncated)
    assert result.terminated == (not truncated)
    assert result.info["swe/raw_score"] == raw_score
    assert result.info["swe/score_policy"] == policy
    assert len(calls) == 2  # Budget exhaustion still runs the external harness.
    assert calls[0]["max_tokens"] == 8192
    assert "max_total_tokens" not in calls[0]
    saved = json.loads(next(tmp_path.glob("*/reward.json")).read_text())
    assert saved["reward"] == expected and saved["raw_score"] == raw_score
    assert saved["score"] == expected_score and saved["score_policy"] == policy
    assert saved["truncated"] == truncated and saved["end_reason"] == reason
    assert saved["truncation_discount_applied"] == (expected != raw_score)
    assert json.loads(next(tmp_path.glob("*/grade.json")).read_text())["reward"] == raw_score


@pytest.mark.parametrize("status,raw_score", [("infra_error", 0), ("ok", 0.5)])
@pytest.mark.parametrize("source", ["SWE-rebench", "SWE-bench_Verified"])
def test_scoring_errors_are_not_partial_credit(monkeypatch, tmp_path, status, raw_score, source):
    with pytest.raises(RuntimeError, match="infra_error"):
        _run(monkeypatch, tmp_path, "turn_limit", raw_score, status, source=source)
    assert not list(tmp_path.glob("*/reward.json"))


@pytest.mark.parametrize('source', ['SWE-rebench', 'SWE-bench_Verified'])
def test_supported_sources_preserved(monkeypatch, tmp_path, source):
    result, calls = _run(monkeypatch, tmp_path, 'natural_finish', 1.0, source=source)
    assert result.score == 1.0
    assert calls[0]['tasks'][0]['source'] == source


@pytest.mark.parametrize('source', ['SWE-rebench', 'SWE-bench_Verified'])
def test_rollout_policy_requires_server_ack_and_never_reaches_grader(monkeypatch, tmp_path, source):
    monkeypatch.setenv('SWE_SANDBOX_ROLLOUT_POLICY', 'frognano-rl')
    _, calls = _run(monkeypatch, tmp_path, 'natural_finish', 1., source=source,
                    policy_ack='frognano-rl')
    assert calls[0]['tasks'][0]['rollout_network_policy'] == 'frognano-rl'
    assert 'rollout_network_policy' not in calls[1]
    assert 'frognano-rl' not in json.dumps(calls[1])
    with pytest.raises(RuntimeError, match='did not apply'):
        _run(monkeypatch, tmp_path, 'natural_finish', 1., source=source)


def test_unsupported_source_rejected(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match='supported source'):
        _run(monkeypatch, tmp_path, 'natural_finish', 1.0, source='unknown')


@pytest.mark.parametrize(
    'reason,raw_score,repeated_turns,expected',
    [
        ('natural_finish', 1.0, 0, 1.0),
        ('natural_finish', 1.0, 2, 0.9),
        ('turn_limit', 1.0, 0, 0.5),
        ('turn_length_truncation', 1.0, 1, 0.4),
        ('natural_finish', 0.0, 2, 0.0),
        ('turn_limit', 0.0, 0, 0.0),
        ('protocol_failure', 0.0, 1, 0.0),
    ],
)
def test_strict_format_reward_matches_training_batch(monkeypatch, tmp_path, reason, raw_score, repeated_turns, expected):
    from molt.agents._chat_server import stitch_session
    from molt.agents.base import Result, Trajectory
    from molt.trainer.algorithm.frognano import LengthPenalty, prepare_frognano_batch, stamp_rollout_metadata
    from molt.trainer.rollout.samples_generator import SamplesGenerator

    result, _ = _run(monkeypatch, tmp_path, reason, raw_score, zero_on_truncation=True,
                     count_repeated_think_close_turns=lambda: repeated_turns)
    saved = json.loads(next(tmp_path.glob("*/reward.json")).read_text())
    assert saved['reward'] == result.reward == expected
    assert saved['raw_score'] == result.score == raw_score
    assert saved['repeated_think_close_turns'] == repeated_turns
    assert saved['format_discount_applied'] == (raw_score == 1 and repeated_turns > 0)
    assert saved['truncation_discount_applied'] == (raw_score == 1 and result.truncated)

    def experience(rollout_id, outcome):
        trajectory = Trajectory(prompt='p', label='l', images=None, observation_text='',
                                observation_tokens=[1], group_id='group', rollout_id=rollout_id)
        trajectory.append_action([2])
        state = SimpleNamespace(sessions={'sid': SimpleNamespace(trajectories=[trajectory])})
        stitch_session(state, 'sid', outcome)
        stamp_rollout_metadata(trajectory)
        sample, drop = SamplesGenerator._process_response_into_experience(trajectory, None, 32)
        assert drop is None
        return sample

    sample = experience('target', result)
    peer_score = 1.0 - raw_score
    peer = experience('peer', Result(reward=peer_score, score=peer_score, terminated=True,
                                    info={'swe/repeated_think_close_turns': 0}))
    kept, _ = prepare_frognano_batch([sample, peer], group_size=2, length_penalty=LengthPenalty(),
                                    repeated_think_close_penalty=True)
    assert len(kept) == 2
    assert kept[0].rewards.item() == pytest.approx(expected)
    assert kept[0].scores.item() == raw_score

    same_score_peer = experience('same', Result(reward=raw_score, score=raw_score, terminated=True,
                                               info={'swe/repeated_think_close_turns': 0}))
    kept, metrics = prepare_frognano_batch([sample, same_score_peer], group_size=2, length_penalty=LengthPenalty(),
                                          repeated_think_close_penalty=True)
    assert not kept and metrics['frognano/zero_variance_groups'] == 1


def test_verified_reward_ignores_strict_training_format(monkeypatch, tmp_path):
    result, _ = _run(monkeypatch, tmp_path, 'natural_finish', 1.0, source='SWE-bench_Verified',
                     count_repeated_think_close_turns=lambda: 2)
    assert result.reward == result.score == 1.0
    assert 'swe/repeated_think_close_turns' not in result.info


def _run(monkeypatch, tmp_path, reason, raw_score, status="ok", source="SWE-rebench",
         hermes_success=True, patch_export=True, label=None, prompt="fix", urls=None,
         endpoints=None, client_factory=None, max_turns=None, zero_on_truncation=False, policy_ack=None,
         count_repeated_think_close_turns=None, local_rollout=None):
    settings = {"SWE_ROLLOUT_ARTIFACT_ROOT": str(tmp_path),
                       "HERMES_TRAIN_SERVER_URL": "http://train-hermes",
                       "HERMES_EVAL_SERVER_URL": "http://eval-hermes",
                       "SWE_TRAIN_REWARD_SERVER_URL": "",
                       "SWE_REWARD_SERVER_URL": "http://score"}
    settings.update(endpoints or {})
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    # Permission setup is unrelated to reward semantics and may require a shared group.
    monkeypatch.setattr(agent.os, "chown", lambda *a: None)
    calls = []
    patch = b"test patch"
    digest = hashlib.sha256(patch).hexdigest()
    export = {"status": "passed", "output": (
        f"FN_PATCH_BYTES={len(patch)}\nFN_PATCH_SHA256={digest}\n"
        f"FN_PATCH_GZIP_BASE64={base64.b64encode(gzip.compress(patch)).decode()}\n")}

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, *, json, **kwargs):
            if urls is not None:
                urls.append(url)
            calls.append(json)
            if url.endswith("/score"):
                body = {"status": status, "reason": "test", "reward": raw_score,
                        "instance_id": json["instance_id"], "rollout_id": json["rollout_id"],
                        "patch_sha256": json["patch_sha256"], "artifact_dir": "/grading/test"}
            elif local_rollout is not None:
                body = local_rollout(json, export)
            else:
                body = {"results": [{"task_id": json["tasks"][0]["task_id"], "success": hermes_success,
                                     "end_reason": reason, "metadata": {"patch_export": export} if patch_export else {}}]}
                if policy_ack:
                    body['results'][0]['metadata']['rollout_network_policy_applied'] = policy_ack
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr(agent.httpx, "AsyncClient", client_factory or (lambda **kwargs: Client()))
    default_label = {"task_id": "repo-1", "environment_id": "fixture-env", "cwd": "/testbed",
                     "source": source, "base_commit": "a" * 40,
                                 "patch_export": {"command": "export"}, "docker_init_command": "activate",
                                 "docker_image": "test-image"}
    ctx = SimpleNamespace(label=default_label if label is None else label, prompt=prompt, session_id="sid", model_name="policy",
                          base_url="http://policy", api_key="EMPTY",
                          sampling_params=SimpleNamespace(max_tokens=8192, temperature=1.0, top_p=1.0),
                          max_turns=max_turns, zero_reward_on_truncation=zero_on_truncation,
                          count_repeated_think_close_turns=count_repeated_think_close_turns)
    return asyncio.run(agent.SWERebenchAgent().run(ctx)), calls


def test_training_request_runs_through_hermes_and_returns_a_scored_patch(monkeypatch, tmp_path):
    api = pytest.importorskip("trajectory_server").service
    replies = iter(['<tool_call>{"name":"terminal","arguments":{"command":"pwd"}}</tool_call>', 'Finished.'])
    def reply(**kwargs):
        message = SimpleNamespace(content=next(replies), tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=reply)))
    registered, dispatched, cleaned = [], [], []
    monkeypatch.setattr(api, "open_client", lambda cfg: client)
    monkeypatch.setattr(api, "register_task", lambda task, key: registered.append(key))
    monkeypatch.setattr(api, "cleanup_task", cleaned.append)
    def dispatch(name, args, *, task_id, **kwargs):
        dispatched.append((name, task_id))
        return '{"output":"/testbed","exit_code":0}'
    monkeypatch.setattr(api, "dispatch_tool", dispatch)

    def rollout(payload, export):
        monkeypatch.setattr(api, "export_patch", lambda *args, **kwargs: export)
        result = api.run_rollouts(payload)
        assert result["success"], result
        return result

    result, calls = _run(monkeypatch, tmp_path, "natural_finish", 1.0, local_rollout=rollout)
    assert registered == cleaned == [calls[0]["tasks"][0]["task_id"]]
    assert dispatched == [("terminal", registered[0])]
    assert calls[1]["patch_sha256"] == hashlib.sha256(b"test patch").hexdigest()
    assert result.reward == result.score == 1.0


def test_eval_turn_budget_overrides_only_current_trajectory(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_TRAJECTORY_MAX_TURNS', '75')
    _, calls = _run(monkeypatch, tmp_path, 'natural_finish', 1., max_turns=150)
    assert calls[0]['max_turns'] == 150
    assert calls[0]['distribution'] == 'terminal_only' and calls[0]['runner'] == 'xml_tool_call'
    _, calls = _run(monkeypatch, tmp_path, 'natural_finish', 1.)
    assert calls[0]['max_turns'] == 75


@pytest.mark.parametrize("patch_export", [False, True])
@pytest.mark.parametrize("source", ["SWE-rebench", "SWE-bench_Verified"])
def test_protocol_failure_is_zero_reward_without_grading(monkeypatch, tmp_path, patch_export, source):
    result, calls = _run(monkeypatch, tmp_path, "protocol_failure", 1.0,
                         patch_export=patch_export, source=source)
    assert result.reward == result.score == 0.0
    assert result.terminated and not result.truncated
    assert result.info["hermes/end_reason"] == "protocol_failure"
    assert len(calls) == 1  # Neither repair nor external grading.
    assert calls[0]["tool_call_repair_attempts"] == 0
    saved = json.loads(next(tmp_path.glob("*/reward.json")).read_text())
    assert saved["reward"] == saved["score"] == saved["raw_score"] == 0.0
    assert saved["score_policy"] == result.info["swe/score_policy"]
    assert not list(tmp_path.glob("*/error.json"))
    # Exercise the same stitching/metadata path used by ChatAgentRunner.
    from molt.agents.base import Trajectory
    from molt.agents._chat_server import stitch_session
    from molt.trainer.algorithm.frognano import stamp_rollout_metadata
    trajectory = Trajectory(prompt="fix", label="task", images=None,
                            observation_text="prompt", observation_tokens=[1], rollout_log_probs=[0.0])
    trajectory.append_action([2, 3], [-0.2, -0.3])
    state = SimpleNamespace(sessions={"sid": SimpleNamespace(trajectories=[trajectory])})
    assert stitch_session(state, "sid", result) == [trajectory]
    stamp_rollout_metadata(trajectory)
    assert trajectory.observation_tokens == [1, 2, 3]
    assert trajectory.action_ranges == [(1, 3)]
    assert trajectory.rollout_log_probs == [0.0, -0.2, -0.3]
    assert trajectory.rollout_metadata["end_reason"] == "protocol_failure"
    assert trajectory.rollout_metadata["task_success"] == 0.0
    assert trajectory.rollout_metadata["budget_truncated"] is False


@pytest.mark.parametrize("reason,success", [("protocol_failure", False), ("infra_error", True)])
@pytest.mark.parametrize("source", ["SWE-rebench", "SWE-bench_Verified"])
def test_service_failures_still_raise(monkeypatch, tmp_path, reason, success, source):
    with pytest.raises(RuntimeError, match="infra_error"):
        _run(monkeypatch, tmp_path, reason, 0.0, hermes_success=success, source=source)
    assert not list(tmp_path.glob("*/reward.json"))


def test_weave_correlation_contains_no_wandb_credential(monkeypatch, tmp_path):
    monkeypatch.setenv('MOLT_WEAVE_ENABLE', '1')
    monkeypatch.setenv('WANDB_RUN_ID', 'run-123')
    monkeypatch.setenv('WANDB_ENTITY', 'team')
    monkeypatch.setenv('WANDB_PROJECT', 'project')
    monkeypatch.setenv('WANDB_API_KEY', 'test-secret-not-for-hermes')
    result, calls = _run(monkeypatch, tmp_path, 'natural_finish', 1.0)
    context = calls[0]['tasks'][0]['metadata']['weave_context']
    assert context['wandb_run_path'] == 'team/project/run-123'
    assert context['rollout_id'] == context['session_id'] == 'sid'
    assert 'test-secret-not-for-hermes' not in json.dumps(calls)
    assert result.score == 1.0


def test_verified_truncation_with_failed_patch_export_remains_infra(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match='infra_error: patch export failed'):
        _run(monkeypatch, tmp_path, 'turn_limit', 1., source='SWE-bench_Verified', patch_export=False)
    assert not list(tmp_path.glob('*/reward.json'))


@pytest.mark.parametrize('mode', ['single', 'serial_seeds', 'parallel_seeds'])
def test_verified_budget_score_survives_archive_and_final_eval(monkeypatch, tmp_path, mode):
    import ray
    import torch
    from molt.agents._chat_server import ChatServerState
    from molt.agents.base import Trajectory
    from molt.agents.chat_agent import ChatAgent, ChatAgentRunner
    from molt.trainer.algorithm.frognano import stamp_rollout_metadata
    from molt.trainer.rl_trainer import GenerateSamplesActor, compute_eval_metrics
    from molt.trainer.rollout.samples_generator import SamplesGenerator

    monkeypatch.setattr(ray, 'init', lambda **_: pytest.fail('Real Ray initialization is forbidden'))
    monkeypatch.setattr(ray, 'get', lambda value, **_: value)
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path / 'trajectories'))
    results = [_run(monkeypatch, tmp_path, reason, 1., source='SWE-bench_Verified')[0]
               for reason in ['natural_finish', 'turn_limit']]

    async def replay():
        samples = []
        for index, result in enumerate(results):
            class LocalAgent(ChatAgent):
                async def run(self, ctx):
                    trajectory = Trajectory(prompt=ctx.prompt, label=ctx.label, images=None,
                        observation_text=ctx.prompt, observation_tokens=[1, 2, 3],
                        action_ranges=[(1, 3)], rollout_log_probs=[0., -.2, -.3],
                        # A segment flag alone must not override the episode outcome.
                        truncated=True, group_id=f'g{index}', rollout_id=f'r{index}')
                    runner._state.sessions[ctx.session_id].trajectories.append(trajectory)
                    ctx.archive.artifact('reward', result.info['swe/artifact_dir'] + '/reward.json')
                    return result

            sp = SimpleNamespace(max_tokens=8192, temperature=.6, top_p=1., logprobs=None)
            runner = ChatAgentRunner(LocalAgent)
            runner._state = ChatServerState(None, SimpleNamespace(image_token='<image>'), 'policy', 131072, sp)
            runner._server_root = 'http://unused'
            try:
                trajectories = await runner.execute('fix', {'task_id': 'repo-1'}, sp, 131072,
                    SimpleNamespace(name_or_path='tokenizer'), None,
                    rollout_context={'group_id': f'g{index}', 'rollout_id': f'r{index}', 'eval_seed': 42})
                trajectory, = trajectories
                stamp_rollout_metadata(trajectory)
                sample, dropped = SamplesGenerator._process_response_into_experience(
                    trajectory, media_ids=None, truncate_length=131072)
                assert dropped is None and sample is not None
                assert sample.scores.item() == sample.rewards.item() == (1. if index == 0 else 0.)
                assert sample.info['swe/raw_score'].item() == 1.
                assert trajectory.rollout_metadata['budget_truncated'] == result.truncated
                samples.append(sample)
            finally:
                if runner._archive_writer is not None:
                    runner._archive_writer.pool.shutdown()
        return samples

    samples = asyncio.run(replay())
    for index in range(2):
        document = json.loads((tmp_path / f'trajectories/r{index}/result.json').read_text())
        assert document['outcome']['score'] == document['outcome']['reward'] == (1. if index == 0 else 0.)
        reward_file = (tmp_path / document['artifacts']['reward']).resolve()
        saved_reward = json.loads(reward_file.read_text())
        assert saved_reward['raw_score'] == 1.
        assert saved_reward['score_policy'] == 'verified_budget_failure_v1'

    cls = GenerateSamplesActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    seeds = None if mode == 'single' else [42, 43, 44]
    actor.args = SimpleNamespace(ckpt=SimpleNamespace(output_dir=str(tmp_path / 'model')),
        eval=SimpleNamespace(dataset='verified.jsonl', final_output_dir=str(tmp_path / 'eval/final'),
            n_samples_per_prompt=3 if mode == 'parallel_seeds' else 1, seeds=seeds,
            temperature=.6, top_p=1., max_new_tokens=8192))
    actor.generate_kwargs = dict(n_samples_per_prompt=8, temperature=1., top_p=1., max_new_tokens=8192)
    actor.eval_dataloader = [(['verified'], ['fix'], [None], [None], [None])] * 2
    summary = dict(dispatched=2, completed=2, valid_groups=2, dropped_groups=0, usable_samples=2, drops={})

    def generate(**kwargs):
        actor.samples_generator.last_eval_summary = dict(summary)
        return samples

    def generate_seeds(configured_seeds, **kwargs):
        for seed in configured_seeds:
            yield seed, samples, dict(summary)
        actor.samples_generator.last_eval_summary = {**summary,
            **{key: summary[key] * len(configured_seeds) for key in summary if key != 'drops'}}

    actor.samples_generator = SimpleNamespace(generate_eval_samples=generate,
        generate_eval_seed_samples=generate_seeds, last_eval_summary=None)
    assert actor._run_eval()['eval_verified_pass1'] == .5  # Baseline/episode/eval-only entrypoint.
    metrics = actor.run_final_eval(28)
    assert metrics['eval_verified_pass1'] == .5  # Both harness results were 1, not both eval successes.
    output = tmp_path / 'eval/final'
    assert json.loads((output / 'metrics.json').read_text())['metrics']['eval_verified_pass1'] == .5
    for seed in seeds or [None]:
        folder = output / f'seed-{seed}' if seed is not None else output
        archived = torch.load(folder / 'samples.pt', weights_only=False)
        assert [sample.scores.item() for sample in archived] == [1., 0.]
        assert [sample.info['swe/raw_score'].item() for sample in archived] == [1., 1.]
        assert compute_eval_metrics(actor.eval_dataloader, archived, 1)['eval_verified_pass1'] == .5


@pytest.mark.parametrize('source,host', [('SWE-rebench', 'train-hermes'),
                                       ('SWE-bench_Verified', 'eval-hermes')])
def test_benchmark_routes_to_its_execution_host(monkeypatch, tmp_path, source, host):
    urls = []
    _run(monkeypatch, tmp_path, 'natural_finish', 1.0, source=source, urls=urls)
    assert urls == [f'http://{host}/v1/trajectory_rollouts', 'http://score/score']


@pytest.mark.parametrize('source,host', [('SWE-rebench', 'train'),
                                       ('SWE-bench_Verified', 'eval')])
def test_benchmark_routes_to_its_scoring_host(monkeypatch, tmp_path, source, host):
    urls = []
    _run(monkeypatch, tmp_path, 'natural_finish', 1.0, source=source, urls=urls,
         endpoints={'SWE_TRAIN_REWARD_SERVER_URL': ' http://train-score/ ',
                    'SWE_REWARD_SERVER_URL': ' http://eval-score/ '})
    assert urls == [f'http://{host}-hermes/v1/trajectory_rollouts',
                    f'http://{host}-score/score']


def test_raw_training_does_not_require_verified_or_synthetic_grader(monkeypatch, tmp_path):
    monkeypatch.delenv('SYNTHESISED_GRADER_URL', raising=False)
    monkeypatch.delenv('SYNTHESISED_TASKS_ROOT', raising=False)
    monkeypatch.setattr(agent, 'synthesised_rows', lambda *_: pytest.fail('synthetic loading'))
    monkeypatch.setattr(agent, 'score_synthesised', lambda *_: pytest.fail('synthetic scoring'))
    result, _ = _run(monkeypatch, tmp_path, 'turn_limit', 1.0,
                    endpoints={'SWE_TRAIN_REWARD_SERVER_URL': 'http://train-score',
                               'SWE_REWARD_SERVER_URL': ''})
    assert (result.score, result.reward) == (1.0, 0.5)


@pytest.mark.parametrize('source', ['SWE-rebench', 'SWE-bench_Verified'])
def test_missing_benchmark_score_host_fails_before_rollout(monkeypatch, tmp_path, source):
    urls = []
    with pytest.raises(RuntimeError, match='SWE_REWARD_SERVER_URL'):
        _run(monkeypatch, tmp_path, 'natural_finish', 1.0, source=source, urls=urls,
             endpoints={'SWE_REWARD_SERVER_URL': ' ', 'SWE_TRAIN_REWARD_SERVER_URL': ''})
    assert urls == []


@pytest.mark.parametrize('source,key', [('SWE-rebench', 'HERMES_TRAIN_SERVER_URL'),
                                      ('SWE-bench_Verified', 'HERMES_EVAL_SERVER_URL')])
def test_missing_execution_host_never_falls_back_to_the_other(monkeypatch, tmp_path, source, key):
    urls = []
    monkeypatch.setenv('HERMES_TRAJECTORY_SERVER_URL', 'http://legacy-host')
    with pytest.raises(RuntimeError, match=key):
        _run(monkeypatch, tmp_path, 'natural_finish', 1.0, source=source,
             urls=urls, endpoints={key: '   '})
    assert urls == []


@pytest.fixture
def synthetic_service(monkeypatch, tmp_path):
    """Real local protocol/client/queue, with only Docker execution replaced."""
    import shlex
    import threading
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'harness/swe-grader/src'))
    from swe_grader.protocol import binding
    from swe_grader.resources import ResourceLoader
    from swe_grader.service import JobManager, Server, failure_report
    root = tmp_path/'checkpoint0'; root.mkdir()
    task = dict(task_id='generated-1', environment_id='env-1', base_commit='a'*40,
                docker_image='registry/image@sha256:'+'b'*64, cwd='/testbed',
                docker_init_command='bash -lc '+shlex.quote('export SETUP_VAR=preserved\ntrue'))
    row = dict(prompt='fix', task=task)
    (root/'train.jsonl').write_text(json.dumps(row)+'\n')
    grading = root/'grading/generated-1'; grading.mkdir(parents=True)
    (grading/'grading.json').write_text(json.dumps(dict(f2p_tests=['tests/new.py::test_new'],
        p2p_tests=['tests/old.py::test_old'], commands=dict(f2p='pytest tests/new.py',p2p='pytest tests/old.py'),
        result_parser='pytest-junit-v1')))
    (grading/'hidden-tests.patch').write_bytes(b'hidden authoritative tests')
    state = dict(executions=0, outcome='tests_complete', success=True)

    class Executor:
        def execute(self, job_id, request, snapshot, **kwargs):
            state['executions'] += 1
            state['request'], state['snapshot'] = request, snapshot
            if state['outcome']=='execution_error':
                return failure_report(job_id, request, 'container_error', 'offline injected failure')
            success=state['success']
            tests=[dict(test_id=t,outcome='pass' if success else 'fail')
                   for t in snapshot.grading['f2p_tests']+snapshot.grading['p2p_tests']]
            if state['outcome']=='patch_rejected': tests=[]
            return dict(schema_version=1,job_id=job_id,binding=binding(request),execution=request['execution'],
                        patch_sha256=request['patch_ref']['sha256'],outcome=state['outcome'],success=success,
                        tests=tests,logs=[],error=None)

    manager=JobManager(ResourceLoader(datasets={'checkpoint0':str(root)},patch_roots=[tmp_path]),
                       Executor(),workers=1)
    server=Server(('127.0.0.1',0),manager)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    monkeypatch.setenv('SYNTHESISED_TASKS_ROOT',str(root))
    monkeypatch.setenv('SYNTHESISED_GRADER_URL',f'http://127.0.0.1:{server.server_port}')
    agent.synthesised_rows.cache_clear()
    try:
        yield row, state
    finally:
        server.shutdown();server.server_close();manager.close();thread.join()
        agent.synthesised_rows.cache_clear()


@pytest.mark.parametrize('reason,success', [('natural_finish',True),('turn_limit',True),('natural_finish',False)])
@pytest.mark.parametrize('zero_on_truncation', [False, True])
def test_synthetic_agent_to_shared_grader_protocol(monkeypatch,tmp_path,synthetic_service,reason,success,zero_on_truncation):
    row,state=synthetic_service;state['success']=success
    monkeypatch.setenv('SYNTHESISED_CONTAINER_CPUS', '4')
    monkeypatch.setenv('SYNTHESISED_CONTAINER_MEMORY_MB', '8192')
    monkeypatch.setenv('SWE_SANDBOX_ROLLOUT_POLICY', 'frognano-rl')
    urls = []
    result,calls=_run(monkeypatch,tmp_path,reason,1.0,label=row['task'],urls=urls,zero_on_truncation=zero_on_truncation,
                      policy_ack='frognano-rl',
                      endpoints={'SWE_REWARD_SERVER_URL': '',
                                 'SWE_TRAIN_REWARD_SERVER_URL': 'http://unused-train-score'})
    assert urls == ['http://train-hermes/v1/trajectory_rollouts']
    raw=float(success);expected=0.5 if success and reason!='natural_finish' else raw
    if zero_on_truncation and reason!='natural_finish':expected=0.0
    assert result.score==raw and result.reward==expected
    assert len(calls)==1 and state['executions']==1  # No call to the benchmark /score service.
    payload=calls[0];task=payload['tasks'][0]
    assert (task['container_cpu'], task['container_memory']) == (4, 8192)
    assert task['task_id']=='generated-1--sid' and 'source' not in task
    assert 'git reset --hard '+'a'*40 in task['docker_init_command']
    assert 'export SETUP_VAR=preserved' in task['docker_init_command']
    assert "bash -lc" not in task['docker_init_command']
    assert task['patch_export']['command'].startswith('python -c ')
    assert 'hidden authoritative' not in json.dumps(payload) and 'grading.json' not in json.dumps(payload)
    assert 'docker_volumes' not in task and 'revision' not in task
    assert payload['reward_mode']=='none' and 'max_context_tokens' not in payload and 'max_time_seconds' not in payload
    request=state['request']
    assert request['task_id']=='generated-1' and request['attempt_id']=='generated-1--sid'
    assert request['dataset']=='checkpoint0' and 'task_revision' not in request
    assert task['rollout_network_policy']=='frognano-rl'
    assert 'frognano-rl' not in json.dumps(request)
    assert state['snapshot'].patch==b'test patch'


def test_synthetic_row_or_prompt_mismatch_is_rejected(monkeypatch,tmp_path,synthetic_service):
    row,state=synthetic_service
    with pytest.raises(RuntimeError,match='differs from'):
        _run(monkeypatch,tmp_path,'natural_finish',1.0,label=row['task'],prompt='different issue')
    changed=dict(row['task'],base_commit='c'*40)
    with pytest.raises(RuntimeError,match='differs from'):
        _run(monkeypatch,tmp_path,'natural_finish',1.0,label=changed)
    assert state['executions']==0


def test_synthetic_protocol_failure_does_not_submit_grading(monkeypatch,tmp_path,synthetic_service):
    row,state=synthetic_service
    result,calls=_run(monkeypatch,tmp_path,'protocol_failure',1.0,label=row['task'],patch_export=False)
    assert result.score==result.reward==0 and state['executions']==0 and len(calls)==1


def test_synthetic_grading_failure_is_not_a_model_zero(monkeypatch,tmp_path,synthetic_service):
    row,state=synthetic_service;state['outcome']='execution_error'
    with pytest.raises(RuntimeError,match='synthetic grading failed'):
        _run(monkeypatch,tmp_path,'natural_finish',1.0,label=row['task'])
    assert state['executions']==1
    assert not list(tmp_path.glob('rollout-*/reward.json'))


def test_synthetic_unapplicable_patch_is_model_zero(monkeypatch,tmp_path,synthetic_service):
    row,state=synthetic_service;state.update(outcome='patch_rejected',success=False)
    result,_=_run(monkeypatch,tmp_path,'natural_finish',1.0,label=row['task'])
    assert result.score==result.reward==0 and state['executions']==1


def test_two_hermes_hosts_over_real_local_http(monkeypatch, tmp_path, synthetic_service):
    """Run both dispatch branches through real HTTP; no model or Docker calls."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    real_client = agent.httpx.AsyncClient
    calls = []
    patch = b'test patch'
    export = dict(status='passed', output=(
        f'FN_PATCH_BYTES={len(patch)}\nFN_PATCH_SHA256={hashlib.sha256(patch).hexdigest()}\n'
        f'FN_PATCH_GZIP_BASE64={base64.b64encode(gzip.compress(patch)).decode()}\n'))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append((self.server.role, self.path))
            if self.path == '/v1/trajectory_rollouts':
                response = dict(results=[dict(task_id=request['tasks'][0]['task_id'],
                    success=True, end_reason='natural_finish', metadata=dict(patch_export=export))])
            else:
                response = dict(status='ok', reason='resolved', reward=1.0,
                    instance_id=request['instance_id'], rollout_id=request['rollout_id'],
                    patch_sha256=request['patch_sha256'], artifact_dir='/offline/score')
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    servers = [ThreadingHTTPServer(('127.0.0.1', 0), Handler) for _ in range(2)]
    threads = []
    for role, server in zip(('train', 'eval'), servers):
        server.role = role
        thread = threading.Thread(target=server.serve_forever,
                                  kwargs=dict(poll_interval=0.02), daemon=True)
        thread.start()
        threads.append(thread)
    endpoints = dict(HERMES_TRAIN_SERVER_URL=f'http://127.0.0.1:{servers[0].server_port}',
                     HERMES_EVAL_SERVER_URL=f'http://127.0.0.1:{servers[1].server_port}',
                     SWE_TRAIN_REWARD_SERVER_URL=f'http://127.0.0.1:{servers[0].server_port}',
                     SWE_REWARD_SERVER_URL=f'http://127.0.0.1:{servers[1].server_port}')
    try:
        row, state = synthetic_service
        training, _ = _run(monkeypatch, tmp_path, 'natural_finish', 1.0,
                           label=row['task'], endpoints=endpoints, client_factory=real_client)
        validation, _ = _run(monkeypatch, tmp_path, 'natural_finish', 1.0,
                             source='SWE-bench_Verified', endpoints=endpoints, client_factory=real_client)
        raw_training, _ = _run(monkeypatch, tmp_path, 'natural_finish', 1.0,
                              source='SWE-rebench', endpoints=endpoints, client_factory=real_client)
        assert training.score == validation.score == raw_training.score == 1.0
        assert state['executions'] == 1
        assert calls == [('train', '/v1/trajectory_rollouts'),
                         ('eval', '/v1/trajectory_rollouts'), ('eval', '/score'),
                         ('train', '/v1/trajectory_rollouts'), ('train', '/score')]
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(timeout=5)


def _large_patch_export():
    patch = b"x" * (8 * 1024 * 1024 + 1)
    export = {
        "status": "passed",
        "output": (
            f"FN_PATCH_BYTES={len(patch)}\n"
            f"FN_PATCH_SHA256={hashlib.sha256(patch).hexdigest()}\n"
            f"FN_PATCH_GZIP_BASE64={base64.b64encode(gzip.compress(patch)).decode()}\n"
        ),
    }
    return patch, export


def test_decode_patch_accepts_more_than_eight_mib():
    patch, export = _large_patch_export()
    assert agent.decode_patch(export) == patch


@pytest.mark.parametrize("field", ["FN_PATCH_BYTES", "FN_PATCH_SHA256"])
def test_large_patch_still_requires_matching_size_and_checksum(field):
    _, export = _large_patch_export()
    lines = export["output"].splitlines()
    replacement = "1" if field == "FN_PATCH_BYTES" else "0" * 64
    export["output"] = "\n".join(
        f"{field}={replacement}" if line.startswith(field + "=") else line
        for line in lines
    ) + "\n"
    with pytest.raises(RuntimeError, match="patch checksum/size mismatch"):
        agent.decode_patch(export)


@pytest.mark.parametrize('state', ['present', 'missing', 'catalog_missing', 'entry_missing', 'daemon'])
def test_offline_training_catalog_binds_original_init_before_adapter_reset(monkeypatch,tmp_path,synthetic_service,state):
    from swe_sandbox import offline_train
    from swe_sandbox.spec import PreparationError, session_script
    from swe_sandbox.training_preparation import source_initialization
    row, service = synthetic_service
    original = dict(row['task'])
    init = source_initialization(original)
    spec = dict(source_image_ref=original['docker_image'], base_commit=original['base_commit'],
        cwd=original['cwd'],prepare_steps=[init],session_start=[],post_patch_steps=['local-build'])
    catalog = offline_train.make_catalog([(spec,init)])
    path=tmp_path/'train-catalog.json';path.write_text(json.dumps(catalog))
    if state=='catalog_missing':
        path.unlink()
    elif state=='entry_missing':
        catalog['bindings']={}
        path.write_text(json.dumps(catalog))
    monkeypatch.setenv('SWE_SANDBOX_TRAIN_CATALOG',str(path))
    monkeypatch.delenv('SWE_SANDBOX_WORKFLOW',raising=False)
    entry=catalog['catalog']['environments'][0]
    class Docker:
        def inspect(self,tag):
            assert tag==entry['tag']
            if state=='missing':raise PreparationError('No such image: '+tag)
            if state=='daemon':raise PreparationError('Cannot connect to the Docker daemon')
            return dict(Id='sha256:'+'c'*64,Config=dict(Labels={'frognano.prepared-key':entry['key']}))
    monkeypatch.setattr(offline_train,'docker_for_target',lambda target:Docker())
    if state=='daemon':
        with pytest.raises(RuntimeError,match='Docker daemon'):
            _run(monkeypatch,tmp_path,'natural_finish',1.,label=original)
        assert service['executions']==0
        return
    result,calls=_run(monkeypatch,tmp_path,'natural_finish',1.,label=original)
    task=calls[0]['tasks'][0]
    assert result.score==1 and service['executions']==1
    if state=='present':
        assert task['prepared_environment']['mode']=='offline_train'
        assert task['docker_init_command']==session_script(entry['spec'])
        assert 'git reset --hard' not in task['docker_init_command']
        assert init in task['prepared_fallback']['docker_init_command']
        assert 'git reset --hard' in task['prepared_fallback']['docker_init_command']
    else:
        assert 'prepared_environment' not in task
        assert 'git reset --hard' in task['docker_init_command']
        assert task['metadata']['prepared_environment']['fallback_reason']=={
            'missing':'prepared_training_image_missing',
            'catalog_missing':'training_catalog_missing',
            'entry_missing':'training_environment_not_prepared'}[state]
    assert row['task']==original
    assert service['snapshot'].environment['initialization'][0]['command']==init


@pytest.mark.parametrize('source', ['SWE-rebench','SWE-bench_Verified'])
def test_existing_jsonl_inline_exporter_gets_utf8_fix_without_rewriting_label(tmp_path,source):
    import shlex
    import subprocess
    task=dict(source=source,base_commit='a'*40,patch_export=dict(command='cd /testbed && python -c '+
        shlex.quote('print("FN_PATCH_GZIP_BASE64=old")')))
    upgraded=agent.refresh_benchmark_export(task)
    assert task['patch_export']['command'].endswith(shlex.quote('print("FN_PATCH_GZIP_BASE64=old")'))
    assert upgraded['patch_export']['command'].startswith('cd /testbed && python -c ')
    code=shlex.split(upgraded['patch_export']['command'])[-1]
    assert 'core.quotePath=true' in code and 'info/attributes' in code
    base='refs/frognano/image-base' if source=='SWE-bench_Verified' else 'a'*40
    assert repr(base)+"+'^{commit}'" in code
    assert agent.refresh_benchmark_export(upgraded)==upgraded


def test_unknown_custom_exporter_is_retained():
    task=dict(source='SWE-rebench',base_commit='a'*40,patch_export=dict(command='custom-export'))
    assert agent.refresh_benchmark_export(task) is task


def test_synthetic_execution_budget_is_independent_from_client_wait(monkeypatch,tmp_path,synthetic_service):
    row,state=synthetic_service
    monkeypatch.setenv('SWE_REWARD_TIMEOUT','600')
    monkeypatch.setenv('SYNTHESISED_GRADER_EXEC_TIMEOUT','360')
    result,_=_run(monkeypatch,tmp_path,'natural_finish',1.,label=row['task'])
    assert result.score==1 and state['request']['execution']['timeout_s']==360
