"""Dataset-pass boundaries with real sampling/trainer loops and offline RPCs."""
from collections import Counter
import queue
import threading
from types import SimpleNamespace as NS

import pytest
import ray

import molt.trainer.rl_trainer as module
from molt.trainer.rollout.samples_generator import SamplesGenerator
from molt.utils.distributed_sampler import DistributedSampler


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(ray, 'init', lambda **_: pytest.fail('Real Ray initialization is forbidden'))
    monkeypatch.setattr(ray, 'get', lambda value, **_: value)
    # Finish in reverse dispatch order to exercise partial-rollout tails.
    monkeypatch.setattr(ray, 'wait', lambda refs, **_: ([refs[-1]], refs[:-1]))
    monkeypatch.setattr(module, 'recipe_state', lambda _: {})
    monkeypatch.setattr(module, 'tqdm', lambda *args, **kwargs: NS(update=lambda _: None, close=lambda: None))
    import molt.trainer.rollout.samples_generator as sampling
    monkeypatch.setattr(sampling, 'tqdm', module.tqdm)


def pipeline(*, partial=True, sync=False, queue_size=1, final=True, empty=False,
             max_steps=30, start_episode=0, eval_steps=float('inf'), fail_eval=False,
             skip_updates=False, skip_tail=False, initial=True, export=False, drop_last=False, task_count=300, episodes=3,
             early=False, continuous=False, skip_first=0, empty_after_limit=False):
    args = NS(
        train=NS(num_episodes=episodes, max_steps=max_steps, force_sync_mode=sync,
                 partial_rollout_enable=partial, rollout_replay_dir=None, rollout_dump_dir=None,
                 drop_last_rollout_batch=drop_last, continuous_prompt_stream=continuous),
        eval=NS(steps=eval_steps, at_episode_end=not continuous, eval_at_end=final, seeds=None),
        rollout=NS(batch_size=32, vllm_generate_batch_size=32),
        algo=NS(dynamic_filtering_enable=False, advantage=NS(estimator='grpo'), frognano=NS(enable=True)),
        ckpt=NS(warm_resume_rollouts=False, save_hf_at_episode_end=export, output_dir="/model"),
    )

    class Loader:
        sampler = DistributedSampler(range(task_count), num_replicas=1, rank=0, seed=42, shuffle=True)

        def __iter__(self):
            for i in self.sampler:
                yield ['train'], [str(i)], [(self.sampler.epoch, i) if continuous else i], [None], [None]

        def __len__(self):
            return task_count

        def state_dict(self):
            return {}

    loader = Loader()
    producer_cls = module.GenerateSamplesActor.__ray_metadata__.modified_class
    producer = producer_cls.__new__(producer_cls)
    producer.args, producer.prompts_dataloader, producer.eval_dataloader = args, loader, object()
    producer.generate_kwargs = {}
    producer._partial_rollout, producer._eval_at_start = partial, initial and start_episode == 0
    producer._last_eval_step, producer._next_eval_step = -1, eval_steps
    producer._rollout_batch_index = 0
    producer._eval_barrier = queue.Queue(maxsize=1)
    lock_events = []
    producer.vllm_lock = NS(acquire=NS(remote=lambda: lock_events.append('acquire')),
                           release=NS(remote=lambda: lock_events.append('release')))
    producer.rollout_queue, producer.rollout_slots = queue.Queue(queue_size), queue.Queue(queue_size)
    for _ in range(queue_size):
        producer.rollout_slots.put(0)
    sampler = SamplesGenerator.__new__(SamplesGenerator)
    sampler.args, sampler.prompts_dataloader = args, loader
    sampler._dataloader_exhausted = False
    dispatched, batches, evaluations, logged, failures = [], [], [], [], []
    state = {'step': 0}
    exports = []
    sample_batches = []

    def dispatch(prompts, labels, **_):
        ep = loader.sampler.epoch
        identities = labels if continuous else [(ep, label) for label in labels]
        dispatched.extend(identities)
        return [NS(group_ids=[f'{epoch}:{label}']) for epoch, label in identities]

    sampler._dispatch_to_agent_runners = dispatch
    sampler._filter_group = lambda ref, *args, **kwargs: (
        [] if empty or (empty_after_limit and state['step'] >= max_steps) else [ref])
    producer.samples_generator = sampler

    def evaluate():
        ep = producer._completed_episodes
        assert not getattr(sampler, '_inflight_rollouts', [])
        assert not getattr(sampler, '_finished_samples', [])
        # Barrier must wait for the last short batch's update AND refit.
        assert producer._last_eval_step == state['step']
        if ep and not continuous:
            assert sum(n for batch_ep, n in batches if batch_ep == ep - 1) == (0 if empty else task_count // 32 * 32 if drop_last else task_count)
        evaluations.append((ep, state['step']))
        if fail_eval and ep:
            raise RuntimeError('scorer unavailable')
        return {'eval_verified_pass1': 0.5}

    producer._run_eval = evaluate
    consumer_cls = module.TrainingActor.__ray_metadata__.modified_class
    consumer = consumer_cls.__new__(consumer_cls)
    consumer.args = args
    consumer.rollout_queue, consumer.rollout_slots = producer.rollout_queue, producer.rollout_slots
    consumer.batches_consumed = 0
    consumer.wandb_logger = NS(log_eval=lambda step, metrics: logged.append((step, metrics)))
    consumer.tensorboard_logger = None
    consumer.save_logs_and_checkpoints = lambda *args: None
    consumer.save_best_checkpoint = lambda *args: None

    def train(samples, step):
        ep = int(samples[0].group_ids[0].split(':')[0])
        # No next-pass rollout may be dispatched before prior pass eval completes.
        if ep > start_episode and not continuous:
            assert any(completed == ep for completed, _ in evaluations)
        if not continuous:
            assert all(int(s.group_ids[0].split(':')[0]) == ep for s in samples)
        batches.append((ep, len(samples)))
        sample_batches.append([s.group_ids[0] for s in samples])
        # Refitting is part of train_step; represent zero-signal batches separately
        # in the empty case (no batch is submitted at all).
        state['step'] = step + int(not skip_updates and not (skip_tail and len(samples) < 32)
                                   and len(batches) > skip_first)
        return {'frognano/optimizer_updates': state['step']}, state['step']

    def export_model(*, method_name, output_dir):
        assert method_name == 'export_hf_model'
        ep = producer._completed_episodes
        assert sum(n for batch_ep, n in batches if batch_ep == ep - 1) == (0 if empty else task_count // 32 * 32 if drop_last else task_count)
        assert not getattr(sampler, '_inflight_rollouts', [])
        exports.append((output_dir, state['step']))
    consumer.actor_model_group = NS(async_run_method=export_model)
    consumer.train_step = train

    if early:
        args.eval.eval_at_start, args.eval.dataset = True, 'fixture'
        producer._completed_episodes = 0
        metrics = producer.run_initial_evaluation()
        consumer.record_evaluation(0, metrics, {'global_step': 0})

    def run(callback):
        try:
            callback()
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=run, args=(lambda: consumer.fit(0),), daemon=True),
               threading.Thread(target=run, args=(lambda: producer.fit(start_episode, task_count * start_episode),), daemon=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    if fail_eval:
        # Simulate the controller's failure teardown, without leaving a consumer
        # waiting for more work in the test process.
        producer.rollout_queue.put('done', timeout=1)
        threads[0].join(timeout=2)
    assert all(not t.is_alive() for t in threads), 'Episode boundary deadlocked'
    return NS(producer=producer, dispatched=dispatched, batches=batches, evaluations=evaluations,
              logged=logged, failures=failures, lock_events=lock_events, exports=exports,
              sample_batches=sample_batches, step=state['step'])


@pytest.mark.parametrize('partial,sync,queue_size', [(False, True, 1), (False, False, 3), (True, False, 3)])
def test_continuous_194_prompts_stop_at_exact_update(partial, sync, queue_size):
    result = pipeline(continuous=True, partial=partial, sync=sync, queue_size=queue_size,
                      task_count=194, episodes=1, max_steps=14, skip_first=1, initial=False)
    assert not result.failures
    assert result.step == 14
    assert len(result.batches) == 15
    assert all(n == 32 for _, n in result.batches)
    assert len({key for batch in result.sample_batches for key in batch}) == 15 * 32
    if not partial:
        assert Counter(key.split(':')[0] for key in result.sample_batches[6]) == {'0': 2, '1': 30}


def test_continuous_periodic_eval_uses_update_steps():
    result = pipeline(continuous=True, partial=False, sync=True, task_count=194,
                      max_steps=8, eval_steps=2, initial=True)
    assert not result.failures
    assert [step for _, step in result.evaluations] == [0, 2, 4, 6]
    assert result.step == 8


@pytest.mark.parametrize('partial,queue_size', [(False, 1), (False, 3), (True, 1), (True, 3)])
def test_continuous_stops_when_prefetch_is_filtered_after_final_update(partial, queue_size):
    result = pipeline(continuous=True, partial=partial, sync=False, queue_size=queue_size,
                      max_steps=1, skip_first=1, initial=False, empty_after_limit=True)
    assert not result.failures
    assert result.step == 1 and len(result.batches) == 2


@pytest.mark.parametrize('partial,sync', [(True, False), (False, False), (False, True)])
@pytest.mark.parametrize('queue_size', [1, 3])
@pytest.mark.parametrize('final', [False, True])
@pytest.mark.parametrize('empty', [False, True])
def test_three_complete_300_task_passes(partial, sync, queue_size, final, empty):
    result = pipeline(partial=partial, sync=sync, queue_size=queue_size, final=final, empty=empty)
    assert not result.failures
    assert result.producer._completed_episodes == 3
    assert Counter(result.dispatched) == Counter({(ep, i): 1 for ep in range(3) for i in range(300)})
    orders = [[task for ep, task in result.dispatched if ep == epoch] for epoch in range(3)]
    assert orders[0] != orders[1] != orders[2]
    expected_steps = [0, 10, 20] if final else [0, 10, 20, 30]
    if empty:
        expected_steps = [0] * len(expected_steps)
    assert result.evaluations == list(enumerate(expected_steps))
    for episode in range(3):
        assert [n for ep, n in result.batches if ep == episode] == ([] if empty else [32] * 9 + [12])
    boundary_logs = [metrics for _, metrics in result.logged if metrics.get('eval_episode_end')]
    assert [m['eval_episode'] for m in boundary_logs] == ([1., 2.] if final else [1., 2., 3.])
    if not partial:
        assert result.lock_events.count('acquire') == result.lock_events.count('release')


def test_update_limit_mid_pass_does_not_claim_a_complete_episode():
    result = pipeline(partial=False, sync=True, max_steps=3)
    assert not result.failures
    assert result.producer._completed_episodes == 0
    assert result.evaluations == [(0, 0)]
    assert len(result.batches) == 3


def test_two_sync_batches_evaluate_only_between_updates_before_final():
    result = pipeline(partial=False, sync=True, max_steps=2, eval_steps=1)
    assert not result.failures
    assert result.evaluations == [(0, 0), (0, 1)]
    assert [n for _, n in result.batches] == [32, 32]
    assert len(result.dispatched) == 64


def test_resume_starts_at_requested_pass_without_repeating_baseline():
    result = pipeline(start_episode=1)
    assert not result.failures
    assert result.producer._completed_episodes == 3
    assert {ep for ep, _ in result.dispatched} == {1, 2}
    assert result.evaluations == [(2, 10)]


def test_disabling_initial_eval_preserves_all_intermediate_boundaries():
    result = pipeline(initial=False)
    assert not result.failures
    assert result.evaluations == [(1, 10), (2, 20)]
    assert len(result.dispatched) == 900 and result.producer._completed_episodes == 3


def test_boundary_eval_failure_does_not_start_next_pass():
    result = pipeline(fail_eval=True)
    assert len(result.failures) == 1 and str(result.failures[0]) == 'scorer unavailable'
    assert {ep for ep, _ in result.dispatched} == {0}
    assert result.evaluations == [(0, 0), (1, 10)]


@pytest.mark.parametrize('skip_updates,expected', [(False, [0, 9, 18]), (True, [0, 0, 0])])
def test_skipped_updates_do_not_change_dataset_boundary(skip_updates, expected):
    result = pipeline(skip_updates=skip_updates, skip_tail=True, queue_size=3)
    assert not result.failures
    assert result.evaluations == list(enumerate(expected))
    assert len(result.dispatched) == 900 and len(result.batches) == 30


def test_optional_step_eval_coexists_with_episode_eval():
    result = pipeline(partial=False, sync=True, eval_steps=7)
    assert not result.failures
    assert any(step == 7 for _, step in result.evaluations)
    boundaries = [(step, metrics['eval_episode']) for step, metrics in result.logged
                  if metrics.get('eval_episode_end')]
    assert boundaries == [(10, 1.), (20, 2.)]


@pytest.mark.parametrize("empty,skip_updates", [(False, False), (True, False), (False, True)])
def test_hf_export_follows_each_drained_pass_including_final(empty, skip_updates):
    result = pipeline(export=True, empty=empty, skip_updates=skip_updates, queue_size=3)
    assert not result.failures
    assert result.exports == [(f"/model/episode{i}", 0 if empty or skip_updates else i * 10) for i in (1, 2, 3)]


def test_hf_export_does_not_save_incomplete_pass():
    result = pipeline(export=True, partial=False, sync=True, max_steps=3)
    assert not result.failures and result.exports == []


@pytest.mark.parametrize("partial", [False, True])
def test_drop_tail_five_105_task_episodes(partial):
    result = pipeline(partial=partial, drop_last=True, task_count=105, episodes=5)
    assert not result.failures
    assert result.producer._completed_episodes == 5
    assert len(result.dispatched) == 525
    for episode in range(5):
        assert [n for ep, n in result.batches if ep == episode] == [32] * 3
    assert result.evaluations == [(0, 0), (1, 3), (2, 6), (3, 9), (4, 12)]


@pytest.mark.parametrize('partial,sync', [(True, False), (False, False), (False, True)])
@pytest.mark.parametrize('queue_size', [1, 3])
def test_early_baseline_keeps_episode_cadence_and_backpressure(partial, sync, queue_size):
    regular = pipeline(partial=partial, sync=sync, queue_size=queue_size, task_count=65)
    early = pipeline(partial=partial, sync=sync, queue_size=queue_size, task_count=65, early=True)
    assert not regular.failures and not early.failures
    assert regular.evaluations == early.evaluations == [(0, 0), (1, 3), (2, 6)]
    assert regular.logged == early.logged
    assert regular.batches == early.batches and regular.dispatched == early.dispatched
