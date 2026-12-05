"""Startup baseline semantics with local actors only; never connect to Ray."""
import queue
from types import SimpleNamespace as NS

import pytest
import ray

from molt.cli import train_rl_ray_parallel as entry
from molt.trainer import rl_trainer as module


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('RAY_ENABLE_AUTO_CONNECT', '0')
    monkeypatch.delenv('SWE_SANDBOX_WORKFLOW', raising=False)
    monkeypatch.setattr(ray, 'init', lambda *a, **kw: pytest.fail('Live Ray is forbidden'))
    monkeypatch.setattr(ray, 'get', lambda value, **kw: value)


def config():
    return NS(eval=NS(dataset='verified', eval_at_start=True, steps=-1, at_episode_end=True),
              ckpt=NS(load_enable=False, load_weights_only=False, reset_dataloader_state=False),
              actor=NS())


def remote(fn):
    return NS(remote=fn)


def generator():
    cls = module.GenerateSamplesActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor.args = config()
    actor._last_eval_step, actor._rollout_batch_index, actor._completed_episodes = -1, 0, 0
    actor.rollout_queue, actor.rollout_slots = queue.Queue(1), queue.Queue(1)
    actor.rollout_slots.put(0)
    events = []
    actor.vllm_lock = NS(acquire=remote(lambda: events.append('lock')),
                         release=remote(lambda: events.append('unlock')))
    def evaluate():
        assert actor._last_eval_step == actor._completed_episodes == 0
        events.append('evaluate')
        return {'eval_verified_pass1': 0.5}
    actor._run_eval = evaluate
    return actor, events


@pytest.mark.parametrize('section,field,value', [
    ('eval', 'eval_at_start', False), ('eval', 'dataset', None),
    ('ckpt', 'load_enable', True), ('ckpt', 'load_weights_only', True),
    ('eval', 'at_episode_end', False),
])
def test_unsafe_or_unrequested_baselines_keep_original_path(section, field, value):
    args = config()
    setattr(getattr(args, section), field, value)
    assert not module.startup_initial_eval_eligible(args)
    actor, events = generator()
    actor.args = args
    with pytest.raises(RuntimeError, match='fresh'):
        actor.run_initial_evaluation()
    assert not events


def test_periodic_and_episode_only_baselines_are_eligible():
    args = config()
    assert module.startup_initial_eval_eligible(args)
    args.eval.at_episode_end, args.eval.steps = False, 10
    assert module.startup_initial_eval_eligible(args)
    args.eval.steps = float('inf')
    assert not module.startup_initial_eval_eligible(args)


def test_baseline_does_not_require_consumer_or_change_slot_count_and_is_idempotent():
    actor, events = generator()
    assert actor.run_initial_evaluation() == {'eval_verified_pass1': 0.5}
    assert actor.run_initial_evaluation() == {'eval_verified_pass1': 0.5}
    assert events == ['lock', 'evaluate', 'unlock']
    assert actor.rollout_queue.empty() and actor.rollout_slots.qsize() == 1
    assert actor.rollout_slots.get_nowait() == 0
    assert actor._last_eval_step == 0


@pytest.mark.parametrize('field,value', [('_last_eval_step', 0), ('_rollout_batch_index', 1),
                                        ('_completed_episodes', 1)])
def test_early_baseline_rejects_already_started_generator(field, value):
    actor, events = generator()
    setattr(actor, field, value)
    with pytest.raises(RuntimeError, match='precede'):
        actor.run_initial_evaluation()
    assert not events


def test_baseline_failure_releases_lock_and_keeps_failure_state():
    actor, events = generator()
    def fail():
        raise RuntimeError('scoring failed')
    actor._run_eval = fail
    with pytest.raises(RuntimeError, match='scoring failed'):
        actor.run_initial_evaluation()
    assert actor._last_eval_step == -1
    assert not hasattr(actor, '_startup_eval_metrics')
    assert events == ['lock', 'unlock'] and actor.rollout_queue.empty()


def test_controller_records_baseline_before_loops_without_adding_slot():
    cls = module.RLTrainer.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor.args = config()
    producer, events = generator()
    actor._startup_eval_metrics = producer.run_initial_evaluation()
    actor.generator_actor = NS(fit=remote(lambda **kw: events.append(('producer', kw))))
    actor.trainer_actor = NS(
        load_checkpoint_states_or_default=remote(lambda: {}),
        restore_best_metric_tracker=remote(lambda _: events.append('restore')),
        record_evaluation=remote(lambda *a: events.append(('record', a))),
        fit=remote(lambda **kw: events.append(('trainer', kw)) or 0))
    actor.fit()
    assert events[3:5] == ['restore', ('record', (0, {'eval_verified_pass1': 0.5}, {'global_step': 0}))]
    assert events[5:] == [('producer', {'episode': 0, 'total_consumed_prompts': 0}),
                           ('trainer', {'global_step': 0})]
    assert producer.rollout_slots.qsize() == 1 and actor._startup_eval_metrics is None


@pytest.mark.parametrize('state', [{'global_step': 1}, {'episode': 1}, {'total_consumed_prompts': 1}])
def test_controller_rejects_early_result_for_restored_state(state):
    cls = module.RLTrainer.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor.args, actor._startup_eval_metrics = config(), {'eval_verified_pass1': 0.5}
    actor.trainer_actor = NS(load_checkpoint_states_or_default=remote(lambda: state),
                             restore_best_metric_tracker=remote(lambda _: None))
    with pytest.raises(RuntimeError, match='restored policy'):
        actor.fit()


def test_recording_uses_normal_logging_and_best_checkpoint():
    cls = module.TrainingActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    events = []
    actor.wandb_logger = NS(log_eval=lambda *args: events.append(('wandb', args)))
    actor.tensorboard_logger = NS(log_eval=lambda *args: events.append(('tensorboard', args)))
    actor.save_best_checkpoint = lambda *args: events.append(('checkpoint', args))
    metrics, state = {'eval_verified_pass1': 0.5}, {'global_step': 0}
    actor.record_evaluation(0, metrics, state)
    assert events == [('wandb', (0, metrics)), ('tensorboard', (0, metrics)),
                      ('checkpoint', (metrics, 0, state))]


def test_owned_queues_and_cpu_actors_are_cleaned_without_touching_foreign_actors(monkeypatch):
    import importlib
    pg_module = importlib.import_module('ray.util.placement_group')
    events = []
    monkeypatch.setattr(ray, 'kill', lambda actor, **kw: events.append(('kill', actor)))
    monkeypatch.setattr(pg_module, 'remove_placement_group', lambda pg: events.append(('pg', pg)))
    owned_queue = NS(shutdown=lambda **kw: events.append(('queue', kw)))
    resources = [('placement_group', 'owned-gpu'), ('actor', 'owned-controller'),
                 ('queue', owned_queue), ('actor', 'owned-runner')]
    assert entry.cleanup_resources(resources) == []
    assert events == [('kill', 'owned-runner'), ('queue', {'force': True}),
                      ('kill', 'owned-controller'), ('pg', 'owned-gpu')]


@pytest.mark.parametrize('timeout', [0, -1, float('nan'), float('inf')])
def test_invalid_evaluation_timeout_is_rejected_before_resource_creation(timeout):
    with pytest.raises(ValueError, match='initial_eval_timeout'):
        entry.train(NS(eval=NS(eval_only=False), parallel=NS(startup_timeout=10, initial_eval_timeout=timeout)))


def test_eval_wait_has_separate_deadline_and_preserves_budget_for_sync(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(entry.time, 'monotonic', lambda: now[0])
    clock = entry.StartupClock(10)
    calls = []
    def wait(refs, **kw):
        calls.append(kw['timeout'])
        now[0] += 20
        return refs, []
    fake_ray = NS(wait=wait, get=lambda _: 'metrics')
    assert clock.wait_named(fake_ray, {'eval': 'initial_eval'},
                            independent_deadlines={'initial_eval': 100}) == {'eval': 'metrics'}
    assert calls == [100] and clock.remaining() == 10


def test_slow_models_still_obey_startup_deadline_during_eval(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(entry.time, 'monotonic', lambda: now[0])
    clock = entry.StartupClock(10)
    def wait(refs, **kw):
        assert kw['timeout'] == 10
        return [], refs
    with pytest.raises(TimeoutError, match='fsdp'):
        clock.wait_named(NS(wait=wait), {'model': 'fsdp', 'eval': 'initial_eval'},
                         independent_deadlines={'initial_eval': 100})


@pytest.mark.parametrize('order', ['eval_first', 'model_first', 'model_failure', 'eval_failure', 'reference_failure',
                                  'trainer_failure'])
@pytest.mark.parametrize('prepared', [False, True])
@pytest.mark.parametrize('router_first', [False, True])
def test_initial_eval_overlaps_reference_offload_and_observes_branch_failures(monkeypatch, order,
                                                                          prepared, router_first):
    from molt.trainer.rollout import router
    args = config()
    args.parallel = NS(early_initial_eval=True, serial_startup=False, initial_eval_timeout=100)
    args.actor.model_name_or_path = 'fixture'
    args.vllm = NS(router_policy='consistent_hash')
    events, resources = [], []

    class Ref:
        def __init__(self, name, value=None):
            self.name, self.value = name, value

    def submit(name, value=None):
        events.append('submit:' + name)
        return Ref(name, value)

    def get(ref):
        events.append('get:' + ref.name)
        if order == ref.name + '_failure':
            raise RuntimeError('failed ' + ref.name)
        return ref.value

    def wait(refs, **kw):
        # Keep the reference/model pending until evaluation has really started.
        if 'submit:eval' in events and order == 'trainer_failure':
            selected = next((ref for ref in refs if ref.name == 'trainer'), refs[0])
        elif 'submit:eval' in events and order in ('model_first', 'model_failure', 'reference_failure'):
            selected = next((ref for ref in refs if ref.name in ('reference', 'model')), refs[0])
        else:
            excluded = ('reference', 'model', 'trainer') + (('controller',) if router_first
                        and 'get:router_bound' not in events and any(ref.name.startswith(('engine', 'openai', 'router'))
                        for ref in refs) else ())
            selected = next((ref for ref in refs if ref.name not in excluded), refs[0])
        return [selected], [ref for ref in refs if ref is not selected]

    monkeypatch.setattr(ray, 'get', get)
    monkeypatch.setattr(ray, 'wait', wait)
    monkeypatch.setattr(module, 'generator_actor_options', lambda *a: {})
    router_handle = NS(ready=remote(lambda: submit('router', 'http://router')))
    monkeypatch.setattr(router, 'VllmRouterActor', NS(options=lambda **kw: NS(remote=lambda *a, **kw: router_handle)))
    def evaluate():
        assert 'get:model' not in events and 'get:reference' not in events and 'get:trainer' not in events
        if prepared:
            assert 'get:controller' in events and 'get:router_bound' in events
        return submit('eval', {'eval_verified_pass1': 0.5})
    controller = NS(get_startup_state=remote(lambda: submit('controller',
                        {'max_steps': 2, 'resources': [('actor', 'owned-runner')], 'trainer_ready': Ref('trainer')})),
                    run_initial_evaluation=remote(evaluate))
    controller.bind_training_models = remote(lambda *a: submit('training_bound'))
    controller.bind_router_url = remote(lambda *a: submit('router_bound'))
    monkeypatch.setattr(module, 'RLTrainer', NS(options=lambda **kw: NS(remote=lambda *a, **kw: controller)))
    def engine(index):
        def serve():
            assert 'get:engine0' in events and 'get:engine1' in events
            return submit('openai' + str(index), 'http://engine' + str(index))
        return NS(serve_openai=remote(serve))
    def initialize_policy():
        assert 'get:reference' in events
        return [submit('model')]

    def run():
        return entry._prepare_controller(args, NS(args=args), object(), object(), None,
            [engine(0), engine(1)], [Ref('engine0'), Ref('engine1')], [Ref('reference')],
            2, {}, resources, entry.StartupClock(10), deferred_models=initialize_policy,
            prepared_controller=controller if prepared else None)

    if order.endswith('_failure'):
        with pytest.raises(RuntimeError, match='failed'):
            run()
        if 'get:controller' in events and order != 'controller_failure':
            # After handoff children remain available to teardown even during a
            # blocked eval. Before handoff the caller owns the prepared parent.
            assert ('actor', 'owned-runner') in resources
        if order in ('controller_failure', 'training_bound_failure', 'router_bound_failure'):
            assert 'submit:eval' not in events
    else:
        assert run() == (controller, True)
        if order == 'model_first':
            assert events.index('get:model') < events.index('get:eval')
        else:
            assert events.index('get:eval') < events.index('get:model')
    if 'get:reference' in events:
        assert events.index('submit:eval') < events.index('get:reference')


@pytest.mark.parametrize('failure', ['controller_failure', 'training_bound_failure', 'router_bound_failure'])
@pytest.mark.parametrize('router_first', [False, True])
def test_prepared_controller_failure_never_submits_evaluation(monkeypatch, failure, router_first):
    test_initial_eval_overlaps_reference_offload_and_observes_branch_failures(
        monkeypatch, failure, prepared=True, router_first=router_first)


def test_evaluation_deadline_itself_is_enforced(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(entry.time, 'monotonic', lambda: now[0])
    clock = entry.StartupClock(10)
    def wait(refs, **kw):
        assert kw['timeout'] == 3
        return [], refs
    with pytest.raises(TimeoutError, match='initial_eval'):
        clock.wait_named(NS(wait=wait), {'eval': 'initial_eval'},
                          independent_deadlines={'initial_eval': 3})


def test_startup_state_includes_all_owned_cpu_resources():
    cls = module.GenerateSamplesActor.__ray_metadata__.modified_class
    producer = cls.__new__(cls)
    producer.max_steps, producer._eval_barrier = 2, 'barrier'
    producer.samples_generator = NS(agent_runners=['runner0', 'runner1'])
    state = producer.get_startup_state()
    cls = module.RLTrainer.__ray_metadata__.modified_class
    controller = cls.__new__(cls)
    controller.generator_actor = NS(get_startup_state=remote(lambda: state))
    controller._deferred_training_actor = False
    controller.trainer_actor, controller.vllm_lock = NS(ready=remote(lambda: True)), 'lock'
    controller.rollout_queue, controller.rollout_slots = 'rollouts', 'slots'
    result = controller.get_startup_state()
    assert result['max_steps'] == 2
    assert result['resources'] == [('actor', 'runner0'), ('actor', 'runner1'), ('queue', 'barrier'),
        ('queue', 'rollouts'), ('queue', 'slots'), ('actor', 'lock'),
        ('actor', controller.generator_actor), ('actor', controller.trainer_actor)]
