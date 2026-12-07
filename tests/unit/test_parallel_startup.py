"""Startup barriers and failure handling; no live Ray or GPUs."""
from types import SimpleNamespace as NS
import pytest
from molt.cli import train_rl_ray as entry


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import ray
    monkeypatch.setenv('RAY_ENABLE_AUTO_CONNECT', '0')
    monkeypatch.setattr(ray, 'init', lambda *a, **kw: pytest.fail('Real Ray initialization is forbidden'))


def test_wait_observes_failed_branch_without_waiting_for_slow_branch():
    clock = entry.StartupClock(10)
    def get(ref):
        raise RuntimeError('engine failed')
    ray = NS(wait=lambda refs, **kw: (['failed'], ['slow']), get=get)
    with pytest.raises(RuntimeError, match='engine failed'):
        clock.wait_named(ray, {'slow': 'fsdp', 'failed': 'vllm'})


def test_wait_retains_order_and_waits_for_all_ranks():
    clock = entry.StartupClock(10)
    events = []
    clock.mark = lambda stage: events.append(stage)
    ray = NS(wait=lambda refs, **kw: ([refs[-1]], refs[:-1]), get=lambda r: r*10)
    assert clock.wait(ray, [1, 2, 3], 'model_ready') == [10, 20, 30]
    assert events == ['model_ready']


def test_deadline():
    clock = entry.StartupClock(10)
    ray = NS(wait=lambda refs, **kw: ([], refs))
    with pytest.raises(TimeoutError, match='vllm'):
        clock.wait(ray, ['never'], 'vllm')
    clock.deadline = 0
    with pytest.raises(TimeoutError):
        clock.remaining()


@pytest.mark.parametrize('timeout', [0, -1, float('nan'), float('inf')])
def test_bad_timeout(timeout):
    with pytest.raises(ValueError):
        entry.StartupClock(timeout)


@pytest.mark.parametrize('exception', [RuntimeError('init failure'), KeyboardInterrupt()])
def test_entry_cleans_both_branches_on_failure(monkeypatch, exception):
    resources_seen = []
    def run(args, resources, clock):
        resources.extend([('placement_group', 'vllm'), ('placement_group', 'fsdp')])
        raise exception
    monkeypatch.setattr(entry, '_train', run)
    monkeypatch.setattr(entry, 'cleanup_resources', lambda r: resources_seen.extend(r))
    with pytest.raises(type(exception)):
        entry.train(NS(parallel_startup=True, eval=NS(eval_only=False), parallel=NS(
            startup_timeout=10, initial_eval_timeout=20)))
    assert resources_seen == [('placement_group', 'vllm'), ('placement_group', 'fsdp')]


def test_eval_only_retains_original_path(monkeypatch):
    monkeypatch.setattr(entry, '_train', lambda args: 'eval')
    assert entry.train(NS(parallel_startup=True, eval=NS(eval_only=True))) == 'eval'


def test_sync_connect_is_collective_and_rank_zero_only(monkeypatch):
    import molt.trainer.workers.policy_actor as policy
    trainer = policy.PolicyTrainer.__new__(policy.PolicyTrainer)
    trainer.vllm_engines = [object()]
    trainer.args = NS(vllm=NS(sync_backend='nccl'))
    trainer._vllm_sync_initialized = False
    calls = []
    trainer._init_vllm_sync_group = lambda backend: calls.append(backend)
    monkeypatch.setattr(policy.torch.distributed, 'get_rank', lambda: 0)
    monkeypatch.setattr(policy, 'torch_dist_barrier_and_cuda_sync', lambda: calls.append('barrier'))
    trainer.connect_vllm()
    trainer.connect_vllm()
    assert calls == ['nccl', 'barrier', 'barrier']
    calls.clear()
    monkeypatch.setattr(policy.torch.distributed, 'get_rank', lambda: 1)
    trainer.connect_vllm()
    assert calls == ['barrier']


@pytest.mark.parametrize('wait', [True, False])
def test_engine_creation_can_defer_only_model_readiness(monkeypatch, wait):
    import molt.trainer.vllm.vllm_engine as v
    events = []
    pg = NS(ready=lambda: 'pg')
    engine = NS(ready=NS(remote=lambda: 'engine'))
    factory = NS(options=lambda **kw: NS(remote=lambda **kw: engine))
    monkeypatch.setattr(v, '_assert_supported_vllm', lambda: None)
    monkeypatch.setattr(v, 'placement_group', lambda *a, **kw: pg)
    monkeypatch.setattr(v, 'PlacementGroupSchedulingStrategy', lambda **kw: kw)
    monkeypatch.setattr(v, 'RolloutRayActor', factory)
    monkeypatch.setattr(v.ray, 'get', lambda ref, **kw: events.append(ref))
    resources = []
    assert v.create_vllm_engines(1, 1, 'model', 42, False, True, 128,
                               distributed_executor_backend='uni', wait_for_ready=wait,
                               startup_resources=resources) == [engine]
    assert events == (['pg', ['engine']] if wait else ['pg'])
    assert resources == [('placement_group', pg)]


@pytest.mark.parametrize('serial', [False, True])
@pytest.mark.parametrize('fail', [None, 'engine', 'model'])
@pytest.mark.parametrize('implicit_steps', [False, True])
@pytest.mark.parametrize('early', [False, True])
@pytest.mark.parametrize('cpu_early', [False, True])
def test_full_startup_order_and_failure(monkeypatch, serial, fail, implicit_steps, early, cpu_early):
    """Exercise the actual new orchestration with CPU-only RPC stand-ins."""
    import sys
    import ray
    from importlib import import_module
    import molt.utils as utils
    import molt.trainer.vllm as vllm
    import molt.trainer.workers.actor_group as groups
    import molt.trainer.rl_trainer as controller
    import molt.trainer.rollout.router as router
    from molt.cli.train_rl_ray import main

    monkeypatch.setattr(sys, 'argv', ['test', '--actor.model_name_or_path', 'fixture',
        '--train.agent_path', 'fixture_agent.py',
        '--actor.num_nodes', '1', '--actor.num_gpus_per_node', '2',
        '--ray.fsdp_resource_name', 'nodes:192.0.2.1',
        '--ray.vllm_resource_name', 'nodes:192.0.2.1', '--train.colocate_fsdp_models',
        '--vllm.num_engines', '1', '--vllm.tensor_parallel_size', '4',
        '--vllm.distributed_executor_backend', 'mp', '--train.max_steps', '2'])
    parsed = []
    main(train_fn=parsed.append)
    args = parsed[0]
    args.parallel_startup = not serial
    args.parallel.early_initial_eval = early
    args.parallel.early_cpu_init = cpu_early
    args.eval.dataset = 'fixture_eval'
    args.eval.eval_at_start = True
    args.eval.at_episode_end = True
    if implicit_steps:
        args.train.max_steps = None
    args.algo.kl.init_coef = 0
    args.algo.advantage.estimator = 'grpo'
    events = []

    class Ref:
        def __init__(self, name, value=None):
            self.name, self.value = name, value

    def submit(name, value=None):
        events.append('submit:' + name)
        return Ref(name, value)

    def get(ref, **kwargs):
        if isinstance(ref, list):
            return [get(item) for item in ref]
        events.append('get:' + ref.name)
        if ref.name == fail:
            raise RuntimeError('injected ' + fail)
        return ref.value

    monkeypatch.setattr(ray, 'is_initialized', lambda: True)
    monkeypatch.setattr(ray, 'nodes', lambda: [dict(Alive=True, NodeManagerAddress='192.0.2.1',
        Resources={'GPU': 8, 'node:192.0.2.1': 1})])
    monkeypatch.setattr(ray, 'cluster_resources', lambda: {'GPU': 8})
    monkeypatch.setattr(ray, 'get', get)
    monkeypatch.setattr(ray, 'remote', lambda **kw: lambda fn: NS(
        options=lambda **kw: NS(remote=lambda *a: submit('steps', 2))))
    def wait(refs, **kw):
        # Inference is ready before the slow FSDP model. Dynamically submitted
        # inference work must run without waiting for that model to finish.
        ready = next((ref for ref in refs if ref.name != 'model'), refs[0])
        return [ready], [ref for ref in refs if ref is not ready]
    monkeypatch.setattr(ray, 'wait', wait)
    monkeypatch.setattr(utils, 'get_strategy', lambda a: NS(args=a, print=lambda *a: None))
    monkeypatch.setattr(controller, 'generator_actor_options', lambda *a: {})
    pg = NS(ready=lambda: Ref('pg'))
    monkeypatch.setattr(import_module('ray.util.placement_group'), 'placement_group', lambda *a, **kw: pg)

    def pause(**kwargs):
        assert kwargs == {'clear_cache': False}
        return submit('pause')

    engine = NS(ready=NS(remote=lambda: submit('engine', True)),
                serve_openai=NS(remote=lambda: submit('openai', 'http://engine')),
                pause_generation=NS(remote=pause),
                resume_generation=NS(remote=lambda: submit('resume')))
    def engines(*a, **kw):
        assert kw['wait_for_ready'] == serial
        events.append('create:engine')
        if serial:
            get(engine.ready.remote())
        return [engine]
    monkeypatch.setattr(vllm, 'create_vllm_engines', engines)

    class Group:
        def __init__(self, *a, **kw):
            events.append('create:model')
        def async_init_model_from_pretrained(self, *a, **kw):
            assert kw['defer_vllm_sync'] == (not serial)
            return [submit('model')]
        def async_run_method(self, method):
            assert method == 'connect_vllm'
            assert 'get:engine' in events and 'get:model' in events
            if early and not serial:
                assert 'get:early_eval' in events and 'get:pause' in events
            return [submit('sync')]
    monkeypatch.setattr(groups, 'RayActorGroup', Group)
    router_handle = NS(ready=NS(remote=lambda: submit('router', 'http://router')))
    def router_options(**kwargs):
        assert kwargs['max_concurrency'] == 2
        return NS(remote=lambda *a, **kw: router_handle)
    monkeypatch.setattr(router, 'VllmRouterActor', NS(options=router_options))
    controller_handle = NS(
        get_max_steps=NS(remote=lambda: submit('steps', 2)),
        get_startup_state=NS(remote=lambda: submit('controller', {'max_steps': 2, 'resources': []})),
        bind_training_models=NS(remote=lambda *a: submit('training_bound')),
        bind_router_url=NS(remote=lambda *a: submit('router_bound')),
        run_initial_evaluation=NS(remote=lambda: submit('early_eval', {'pass1': 0.5})))
    def create_controller(*a, **kwargs):
        events.append('create:controller')
        assert kwargs.get('defer_training_actor', False) == (cpu_early and not serial)
        return controller_handle
    monkeypatch.setattr(controller, 'RLTrainer', NS(options=lambda **kw: NS(remote=create_controller), remote=create_controller))
    monkeypatch.setattr(router, 'create_vllm_router', lambda *a, **kw: (router_handle, 'http://router'))
    monkeypatch.setattr(entry, 'run_training_and_finalize', lambda *a: events.append('train'))
    monkeypatch.setattr(entry, 'cleanup_resources', lambda resources: [])
    if fail:
        with pytest.raises(RuntimeError, match='injected'):
            entry.train(args)
        assert 'submit:sync' not in events and 'train' not in events
    else:
        entry.train(args)
        assert events.index('get:model' if serial else 'get:sync') < events.index('train')
        if early and not serial:
            assert events.index('submit:early_eval') < events.index('get:model')
            if cpu_early:
                assert events.index('get:router_bound') < events.index('submit:early_eval')
            assert events.index('get:sync') < events.index('get:resume') < events.index('train')
        else:
            assert 'submit:early_eval' not in events
    if not (serial and fail == 'engine'):
        if serial:
            assert events.index('get:engine') < events.index('create:model')
        else:
            assert events.index('create:model') < events.index('get:engine')
            if cpu_early:
                assert events.index('create:controller') < events.index('create:model')


def test_router_shutdown_reaps_only_owned_child():
    from molt.trainer.rollout.router import VllmRouterActor
    cls = VllmRouterActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    events = []
    actor._proc = NS(poll=lambda: None, terminate=lambda: events.append('terminate'),
                     wait=lambda **kw: events.append('wait'))
    actor.shutdown()
    assert events == ['terminate', 'wait']


def test_deferred_training_cannot_handoff_or_bind_twice(monkeypatch):
    from molt.trainer import rl_trainer as module
    cls = module.RLTrainer.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor._deferred_training_actor = True
    actor.trainer_actor = None
    created = []
    def create(*groups):
        created.append(groups)
        actor.trainer_actor = object()
    actor._create_training_actor = create
    with pytest.raises(RuntimeError, match='before startup state'):
        actor.get_startup_state()
    with pytest.raises(ValueError, match='actor model'):
        actor.bind_training_models(None, None, [])
    assert not created
    groups = (object(), object(), [object()], object())
    assert actor.bind_training_models(*groups) is True
    assert created == [groups]
    with pytest.raises(RuntimeError, match='only be bound once'):
        actor.bind_training_models(*groups)


def test_runner_cpu_preparation_needs_no_endpoint_and_rejects_generation(monkeypatch):
    import asyncio
    import molt.agents.base as agents
    from molt.trainer.rollout import router
    monkeypatch.setattr(agents, 'load_agent_runner', lambda _: NS())
    sessions = []
    def session(**kwargs):
        sessions.append(kwargs)
        return object()
    monkeypatch.setattr(router.aiohttp, 'ClientSession', session)
    cls = router.AgentRunnerActor.__ray_metadata__.modified_class
    actor = cls('fixture.py', None)
    assert not sessions
    async def check():
        assert await actor.ready()
        with pytest.raises(RuntimeError, match='before its router'):
            await actor.run_group('p', {}, None, {}, 32, 1)
        with pytest.raises(ValueError, match='ready router'):
            await actor.bind_router_url('')
        assert await actor.bind_router_url('http://ready-router')
        client = actor._client
        assert await actor.bind_router_url('http://ready-router')
        assert actor._client is client and len(sessions) == 1
        with pytest.raises(RuntimeError, match='switch routers'):
            await actor.bind_router_url('http://other-router')
    asyncio.run(check())
