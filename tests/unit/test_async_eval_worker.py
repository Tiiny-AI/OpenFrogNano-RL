"""Resident orchestration with local RPC substitutes; no Ray or GPU execution."""
import json
from types import SimpleNamespace as NS

import pytest

from molt.trainer.async_eval import checkpoint_pinned, eval_recipe
from molt.trainer import async_eval_worker as worker_module
from tests.unit.test_async_eval import model


def config(tmp_path):
    dataset = tmp_path / 'eval.jsonl'
    dataset.write_text('{"task":"test"}\n')
    return NS(eval=NS(dataset=str(dataset), execution='async', steps=10, async_dir=str(tmp_path / 'queue'),
                      seeds=[42], avg_k=3, pass_k=None, fast_eval=True, max_inflight_prompts=200,
                      async_cleanup_hook=None, async_drain_timeout=2., async_poll_seconds=.01,
                      async_max_pending=4, eval_at_start=True),
              actor=NS(model_name_or_path=str(tmp_path / 'initial')),
              data=NS(max_len=128, apply_chat_template=True),
              rollout=NS(n_samples_per_prompt=8, batch_size=32, max_new_tokens=8, temperature=.6, top_p=1.),
              train=NS(agent_path='test_agent'), logger=NS(logging_steps=1),
              ckpt=NS(path=str(tmp_path / 'checkpoints'), save_steps=30, hf_save_steps=20))


def remote(fn):
    return NS(remote=fn)


def test_frozen_publication_precedes_cancellation_and_next_checkpoint(tmp_path, monkeypatch):
    args = config(tmp_path)
    model(tmp_path / 'initial')
    events = []
    def engine_call(name, result=None):
        def run(*values):
            events.append((name, values))
            return result or {}
        return remote(run)
    engine = NS(eval_admission=engine_call('admission', {'active_requests': 0}),
                abort_eval_requests=engine_call('abort'), reload_eval_checkpoint=engine_call('reload'))
    controller = NS(prepare_async_eval_job=engine_call('prepare'))
    controller.evaluate_async_eval_job = remote(lambda *a: dict(metrics={'score': .5}, scheduling={}, seed_results=[]))
    def cancel(job, **kwargs):
        assert (tmp_path / 'queue/jobs' / job['job_id'] / 'result.json').exists()
        events.append(('cancel', job['request_version']))
    controller.cancel_async_eval_job = remote(cancel)
    ray = NS(get=lambda value, **kwargs: value)
    worker = worker_module.ResidentEvalWorker(args, [engine], controller, ray)
    def view(source, target):
        target.mkdir()
        return {'path': str(target)}
    monkeypatch.setattr(worker_module, 'prepare_model_view', view)
    for step in (10, 20):
        path = model(tmp_path / f'step{step}')
        worker.queue.submit(path, step, worker.recipe)
    with worker.queue.worker_lock():
        for step in (10, 20):
            job = worker.queue.next_job(worker.recipe)
            worker.run_job(job)
            assert worker.queue.read(job['job_id'])['status'] == 'done'
            assert not checkpoint_pinned(tmp_path / f'step{step}')
    names = [row[0] for row in events]
    assert names.index('abort') < names.index('cancel') < names.index('reload', names.index('reload') + 1)
    reloads = [row[1][1] for row in events if row[0] == 'reload']
    assert len(set(reloads)) == 2  # Each attempt gets a new admission fence.


def test_failed_cancel_keeps_frozen_score_pin_and_quarantines_worker(tmp_path, monkeypatch):
    args = config(tmp_path)
    model(tmp_path / 'initial')
    engine = NS(eval_admission=remote(lambda *a: {'active_requests': 0}),
                abort_eval_requests=remote(lambda: {}), reload_eval_checkpoint=remote(lambda *a: {}))
    def fail(*a, **kw):
        raise TimeoutError('remote tools did not stop')
    controller = NS(prepare_async_eval_job=remote(lambda *a: None),
                    evaluate_async_eval_job=remote(lambda *a: dict(metrics={'score': .5}, scheduling={}, seed_results=[])),
                    cancel_async_eval_job=remote(fail))
    worker = worker_module.ResidentEvalWorker(args, [engine], controller, NS(get=lambda value, **kw: value))
    monkeypatch.setattr(worker_module, 'prepare_model_view', lambda source, target: {'path': str(target)})
    path = model(tmp_path / 'step10')
    job = worker.queue.submit(path, 10, worker.recipe)
    with worker.queue.worker_lock():
        job = worker.queue.next_job(worker.recipe)
        with pytest.raises(TimeoutError, match='tools'):
            worker.run_job(job)
    result = json.loads((worker.queue._path(job['job_id']) / 'result.json').read_text())
    assert result['metrics']['score'] == .5
    assert checkpoint_pinned(path)
    assert worker.queue.read(job['job_id'])['status'] == 'failed_dirty'
    with pytest.raises(RuntimeError, match='cleanup'):
        with worker.queue.worker_lock():
            pass


def test_model_view_filters_only_empty_extra_state_and_preserves_source(tmp_path):
    import stat
    import torch
    from safetensors.torch import load_file, save_file
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'config.json').write_text('{"model_type":"test"}')
    weights = {'real': torch.tensor([1., 2.]), 'layer._extra_state': torch.empty(0, dtype=torch.uint8),
               'not_empty._extra_state': torch.tensor([1], dtype=torch.uint8)}
    save_file(weights, source / 'model.safetensors')
    before = (source / 'model.safetensors').read_bytes()
    report = worker_module.prepare_model_view(source, tmp_path / 'view')
    assert report['removed_empty_extra_state'] == ['layer._extra_state']
    shard = tmp_path / 'view/model.safetensors'
    assert shard.stat().st_gid == shard.parent.stat().st_gid
    assert stat.S_IMODE(shard.stat().st_mode) & stat.S_IRGRP
    loaded = load_file(shard)
    assert set(loaded) == {'real', 'not_empty._extra_state'}
    assert torch.equal(loaded['real'], weights['real'])
    assert (source / 'model.safetensors').read_bytes() == before


def test_async_exports_follow_optimizer_steps_and_do_not_save_best(tmp_path, monkeypatch):
    from molt.trainer import rl_trainer as module
    args = config(tmp_path)
    trainer = module.BaseRLTrainer.__new__(module.BaseRLTrainer)
    trainer.args = args
    trainer.wandb_logger = trainer.tensorboard_logger = trainer.critic_model_group = None
    trainer.best_eval_metric_key, trainer.best_eval_metric_value = 'old_score', .9
    trainer._latest_eval_metric_value = .9
    calls = []
    def export(**kwargs):
        calls.append(kwargs)
        if kwargs['method_name'] == 'export_hf_model':
            model(tmp_path / 'checkpoints/_hf' / kwargs['checkpoint_tag'])
        return []
    trainer.actor_model_group = NS(async_run_method=export)
    monkeypatch.setattr(module.ray, 'get', lambda refs: refs)
    for step in range(1, 31):
        trainer.save_logs_and_checkpoints(step)
    exports = [call for call in calls if call['method_name'] == 'export_hf_model']
    assert [call['checkpoint_tag'] for call in exports] == ['global_step10', 'global_step20', 'global_step30']
    assert all(call['eval_pin'] for call in exports)
    saves = [call for call in calls if call['method_name'] == 'save_checkpoint']
    assert len(saves) == 1 and saves[0]['metric_value'] is None
    trainer.save_best_checkpoint({'score': 1.}, 10)
    assert not any(call.get('tag', '').startswith('best') for call in calls)
    assert not module.startup_initial_eval_eligible(args)
    trainer.restore_best_metric_tracker({'best_eval_metric_key': 'old', 'best_eval_metric_value': 1.})
    assert trainer.best_eval_metric_key == 'none' and trainer._latest_eval_metric_value is None


def test_retention_protects_queued_and_running_weights(tmp_path):
    from molt.trainer.fsdp.checkpoint import CheckpointManager
    from molt.trainer.async_eval import pin_checkpoint
    manager = CheckpointManager.__new__(CheckpointManager)
    for name in ('global_step0', 'global_step10', 'global_step20'):
        model(tmp_path / name)
    pin_checkpoint(tmp_path / 'global_step0', tmp_path / 'queue')
    # Hard count cannot evict a model still needed by eval; temporary overage
    # is bounded by the queue capacity, rather than losing a queued snapshot.
    manager._prune_checkpoints(str(tmp_path), 'global_step20', 1, 0, False)
    assert (tmp_path / 'global_step0').exists() and (tmp_path / 'global_step20').exists()
    assert not (tmp_path / 'global_step10').exists()


def test_attempt_count_recipe_independent_of_training_rollout_n(tmp_path):
    args = config(tmp_path)
    original = eval_recipe(args)
    args.rollout.n_samples_per_prompt = 1
    assert eval_recipe(args) == original


def test_async_training_engines_only_reserve_the_training_context_budget(tmp_path):
    from molt.utils.evaluation import engine_context_length
    args = config(tmp_path)
    args.data.max_len, args.eval.max_len = 65536, 131072
    assert engine_context_length(args) == 65536
    args.eval.execution = 'sync'  # Dedicated worker keeps the eval context budget.
    assert engine_context_length(args) == 131072


@pytest.mark.parametrize('resume,weights_only', [(False, False), (False, True), (True, False)])
def test_initial_job_precedes_training_but_never_waits_for_eval(tmp_path, monkeypatch, resume, weights_only):
    from molt.trainer import rl_trainer as module
    args = config(tmp_path)
    args.ckpt.load_enable, args.ckpt.load_weights_only = resume, weights_only
    cls = module.RLTrainer.__ray_metadata__.modified_class
    controller = cls.__new__(cls)
    controller.args, controller._startup_eval_metrics = args, None
    events = []
    state = dict(global_step=10 if resume else 0, data_loader_state_dict={})
    controller.trainer_actor = NS(
        load_checkpoint_states_or_default=remote(lambda: state),
        restore_best_metric_tracker=remote(lambda _: events.append('restore')),
        submit_async_initial_evaluation=remote(lambda step: events.append(('submit', step))),
        broadcast_to_vllm=remote(lambda: events.append('refit')),
        fit=remote(lambda **kw: events.append('train') or 11))
    controller.generator_actor = NS(fit=remote(lambda **kw: events.append('rollout')),
                                    load_dataloader_state_dict=remote(lambda *a: None))
    monkeypatch.setattr(module.ray, 'get', lambda value: value)
    controller.fit()
    if resume:
        assert not any(isinstance(event, tuple) and event[0] == 'submit' for event in events)
    else:
        assert events.index(('submit', 0)) < events.index('train')
        assert events.index(('submit', 0)) < events.index('rollout')
    assert controller._final_global_step == 11


def test_late_runner_rpc_is_rejected_before_agent_execution():
    import asyncio
    from molt.trainer.rollout.router import AgentRunnerActor
    cls = AgentRunnerActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor._client, actor._eval_job, actor._eval_accepting = object(), 'next-job', True
    # No runner/tokenizer exists: rejection must happen before either is used.
    result = asyncio.run(actor.run_group('prompt', {}, None, None, 128, 1,
                                        rollout_options={'eval_job_id': 'old-job'}))
    assert result == [(None, 'eval_cancelled')]


def test_eval_runner_actor_is_ray_serializable():
    from ray import cloudpickle
    from molt.trainer.rollout.router import AgentRunnerActor

    actor_class = AgentRunnerActor.__ray_metadata__.modified_class
    assert cloudpickle.loads(cloudpickle.dumps(actor_class)).run_group is not None


def test_http_session_binding_overrides_listener_inherited_context():
    import asyncio
    from molt.trainer.rollout.router import EVAL_JOB, RouterGenerateClient
    from tests.unit.test_router import _FakeHttp
    client = RouterGenerateClient(_FakeHttp({'/inference/v1/generate': {'ok': True}}))
    client.eval_sessions = {'session': 'new-job'}
    token = EVAL_JOB.set('old-listener-context')
    try:
        asyncio.run(client._post('/inference/v1/generate', {}, 'session'))
    finally:
        EVAL_JOB.reset(token)
    assert client.http.calls[-1][2]['x-molt-eval-job'] == 'new-job'


def test_async_trajectory_archives_the_request_version(tmp_path, monkeypatch):
    import asyncio
    from tests.unit.test_trajectory_archive import runner_for, success, sampling
    monkeypatch.setenv('MOLT_TRAJECTORY_DIR', str(tmp_path))
    async def scenario():
        runner = runner_for(success)
        runner._eval_job = 'job0-attempt1'
        await runner.execute('p', {'task_id': 'task'}, sampling(), 128, NS(name_or_path='tok'),
                             NS(eval_sessions={}), rollout_context={'group_id': 'g', 'rollout_id': 'r',
                                                                  'eval_job_id': 'job0-attempt1'})
        runner._archive_writer.pool.shutdown()
    asyncio.run(scenario())
    assert json.loads((tmp_path / 'r/result.json').read_text())['eval_job_id'] == 'job0-attempt1'


def test_weight_fingerprint_changes_with_parameters_and_roundtrips_on_cpu():
    import torch
    from molt.trainer.vllm.vllm_engine import _eval_parameter_fingerprint
    tensor = torch.tensor([1., 2.])
    worker = NS(rank=0, model_runner=NS(get_model=lambda: NS(named_parameters=lambda: [('weight', tensor)])))
    original = _eval_parameter_fingerprint(worker)
    tensor.add_(1)
    assert _eval_parameter_fingerprint(worker)['sha256'] != original['sha256']
    tensor.sub_(1)
    assert _eval_parameter_fingerprint(worker)['sha256'] == original['sha256']


@pytest.mark.parametrize('parallel', [False, True])
def test_real_entrypoint_starts_eval_without_waiting_before_model_setup(tmp_path, monkeypatch, parallel):
    import sys
    import ray
    import molt.utils as utils
    from molt.cli import train_rl_ray as serial
    from molt.cli import train_rl_ray_parallel as parallel_entry
    from molt.trainer import async_eval_launcher as launcher
    monkeypatch.setattr(sys, 'argv', ['test', '--actor.model_name_or_path', 'fixture',
        '--train.agent_path', 'fixture_agent.py', '--actor.num_nodes', '1', '--actor.num_gpus_per_node', '2',
        '--ray.fsdp_resource_name', 'nodes:192.0.2.1', '--ray.vllm_resource_name', 'nodes:192.0.2.1',
        '--train.colocate_fsdp_models', '--vllm.num_engines', '1', '--vllm.tensor_parallel_size', '4',
        '--vllm.distributed_executor_backend', 'mp', '--train.max_steps', '2'])
    parsed = []
    serial.main(train_fn=parsed.append, configure_parser=parallel_entry.configure_parser)
    args = parsed[0]
    worker_config = tmp_path / 'worker.json'
    worker_config.write_text(json.dumps({'args': ['--ray.vllm_resource_name', 'nodes:192.0.2.3',
                                                 '--vllm.num_engines', '2', '--vllm.tensor_parallel_size', '4']}))
    args.eval.execution, args.eval.async_dir = 'async', str(tmp_path / 'queue')
    args.eval.async_worker_config = str(worker_config)
    monkeypatch.setattr(ray, 'init', lambda **kw: pytest.fail('Never start Ray'))
    monkeypatch.setattr(ray, 'is_initialized', lambda: True)
    monkeypatch.setattr(ray, 'nodes', lambda: [dict(Alive=True, Resources={'GPU': 8, 'node:' + ip: 1})
                                             for ip in ('192.0.2.1', '192.0.2.3')])
    events = []
    class NotReady:
        pid = 123
        def wait(self, *a, **kw):
            pytest.fail('Training waited for eval process readiness')
        def poll(self):
            pytest.fail('Training polled eval process readiness')
    def spawn(*a, **kw):
        events.append('eval-process-started-not-ready')
        return NotReady()
    class BeforeGPU(Exception):
        pass
    def strategy(_):
        events.append('training-model-setup-reached')
        raise BeforeGPU
    monkeypatch.setattr(launcher, 'Popen', spawn)
    monkeypatch.setattr(utils, 'get_strategy', strategy)
    with pytest.raises(BeforeGPU):
        if parallel:
            parallel_entry._train(args, [], parallel_entry.StartupClock(10))
        else:
            serial.train(args)
    assert events == ['eval-process-started-not-ready', 'training-model-setup-reached']
