"""Evaluation isolation, explicit sampling seeds and equal-weight final artifacts."""
import json
from types import SimpleNamespace as NS

import pytest
import ray
import torch

from molt.trainer.algorithm.experience import Experience
from molt.trainer.rl_trainer import GenerateSamplesActor
from molt.utils.evaluation import derive_seed, engine_context_length, validate_eval_config


@pytest.fixture(autouse=True)
def offline_ray(monkeypatch):
    monkeypatch.setattr(ray, 'get', lambda value, **kwargs: value)
    monkeypatch.setattr(ray, 'init', lambda **kwargs: pytest.fail('Real Ray initialization is forbidden'))


def config(**overrides):
    values = dict(max_len=131072, max_turns=150, seeds=[42, 43, 44], n_samples_per_prompt=1)
    values.update(overrides)
    return NS(data=NS(max_len=65536), eval=NS(**values), rollout=NS(n_samples_per_prompt=8))


def test_engine_capacity_does_not_change_training_budget():
    args = config()
    validate_eval_config(args)
    assert engine_context_length(args) == 131072
    assert args.data.max_len == 65536
    assert engine_context_length(config(max_len=None)) == 65536


@pytest.mark.parametrize('overrides', [dict(max_len=0), dict(max_turns=-1), dict(seeds=[]),
    dict(seeds=[42, 42]), dict(seeds=[-1]), dict(seeds=[2**32]), dict(n_samples_per_prompt=2)])
def test_invalid_evaluation_settings_fail_early(overrides):
    with pytest.raises(ValueError):
        validate_eval_config(config(**overrides))


def actor(tmp_path, *, failed_seed=None, dropped=True):
    cls = GenerateSamplesActor.__ray_metadata__.modified_class
    obj = cls.__new__(cls)
    obj.args = config()
    obj.args.eval.dataset = 'verified.jsonl'
    obj.args.eval.temperature, obj.args.eval.top_p, obj.args.eval.max_new_tokens = 0.6, None, 8192
    obj.args.eval.final_output_dir = str(tmp_path / 'final')
    obj.args.ckpt = NS(output_dir=str(tmp_path / 'model'))
    obj.eval_dataloader = [(['default'], [f'p{i}'], [None], [None], [None]) for i in range(3)]
    obj.generate_kwargs = dict(max_len=65536, temperature=1., top_p=1., max_new_tokens=8192)
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        seed = kwargs['eval_seed']
        if seed == failed_seed:
            raise RuntimeError('scorer unavailable')
        count = seed - 41 if dropped else 3
        obj.samples_generator.last_eval_summary = dict(dispatched=3, completed=3, valid_groups=count,
            dropped_groups=3-count, usable_samples=count, drops={'infra': 3-count})
        scores = {42: [1, 1, 1], 43: [1, 0, 0], 44: [0, 0, 0]}[seed]
        return [Experience(prompts=[f'p{i}'], group_ids=[f'{seed}-{i}'],
                           scores=torch.tensor([float(scores[i])]), rewards=torch.tensor([0.5]),
                           response_length=torch.tensor([10]), truncated=torch.tensor([True]),
                           heavy_ref={'sequences': torch.tensor([[1, 2, 3]])}) for i in range(count)]

    obj.samples_generator = NS(generate_eval_samples=generate, last_eval_summary=None)
    return obj, calls


def test_three_seeds_use_equal_means_not_pooled_samples(tmp_path):
    obj, calls = actor(tmp_path)
    metrics = obj.run_final_eval(9)
    assert [c['eval_seed'] for c in calls] == [42, 43, 44]
    assert all(c['max_len'] == 131072 and c['max_turns'] == 150 and c['temperature'] == .6 for c in calls)
    assert obj.generate_kwargs['max_len'] == 65536 and obj.generate_kwargs['temperature'] == 1.
    assert metrics['eval_default_pass1'] == .5  # mean(1/1, 1/2, 0/3), NOT 2/6
    assert metrics['eval_num_samples'] == 2.0
    assert metrics['eval_num_seeds'] == 3
    assert metrics['eval_default_truncated_rate'] == 1  # Scores are not discounted.
    assert metrics['eval_seed_43_default_pass1'] == .5
    document = json.loads((tmp_path / 'final/metrics.json').read_text())
    assert document['status'] == 'completed' and document['global_step'] == 9
    assert document['scheduling']['valid_groups'] == 6
    assert document['scheduling']['dropped_groups'] == 3
    assert document['expected_evaluations'] == 9
    assert [row['coverage_complete'] for row in document['seed_results']] == [False, False, True]
    assert document['coverage_complete'] is False
    assert len(document['seed_results']) == 3
    assert not (tmp_path / 'final/samples.pt').exists()
    for seed, count in [(42, 1), (43, 2), (44, 3)]:
        path = tmp_path / f'final/seed-{seed}'
        samples = torch.load(path / 'samples.pt', weights_only=False)
        assert len(samples) == count and all(s.heavy_ref is None for s in samples)
        assert json.loads((path / 'metrics.json').read_text())['seed'] == seed
        assert path.stat().st_mode & 0o7777 == 0o2775
        assert (path / 'samples.pt').stat().st_mode & 0o777 == 0o664


def test_all_seeds_must_have_full_coverage(tmp_path):
    obj, _ = actor(tmp_path, dropped=False)
    obj.run_final_eval(0)
    assert json.loads((tmp_path / 'final/metrics.json').read_text())['coverage_complete'] is True


def test_eval_only_reuses_the_same_seed_series(tmp_path):
    obj, calls = actor(tmp_path)
    metrics = obj.run_eval_only()
    assert metrics['eval_default_pass1'] == .5
    assert [c['eval_seed'] for c in calls] == [42, 43, 44]
    assert not (tmp_path / 'final').exists()


def test_seed_failure_preserves_finished_artifacts_without_false_mean(tmp_path):
    obj, calls = actor(tmp_path, failed_seed=43)
    with pytest.raises(RuntimeError, match='scorer unavailable'):
        obj.run_final_eval(9)
    assert [c['eval_seed'] for c in calls] == [42, 43]
    document = json.loads((tmp_path / 'final/metrics.json').read_text())
    assert document['status'] == 'failed' and document['metrics'] == {}
    assert [row['status'] for row in document['seed_results']] == ['completed', 'failed']
    assert (tmp_path / 'final/seed-42/samples.pt').exists()
    assert json.loads((tmp_path / 'final/seed-43/metrics.json').read_text())['status'] == 'failed'
    assert not (tmp_path / 'final/seed-44').exists()


def test_empty_seed_is_not_a_successful_three_seed_mean(tmp_path):
    obj, calls = actor(tmp_path)
    generate = obj.samples_generator.generate_eval_samples
    obj.samples_generator.generate_eval_samples = lambda **kwargs: (
        [] if kwargs['eval_seed'] == 43 else generate(**kwargs))
    with pytest.raises(RuntimeError, match='seed 43 produced no usable samples'):
        obj.run_final_eval(9)
    assert (tmp_path / 'final/seed-42/samples.pt').exists()
    assert not (tmp_path / 'final/seed-44').exists()


def test_failure_receipt_error_does_not_hide_scoring_error(tmp_path, monkeypatch):
    from molt.trainer import final_eval

    obj, _ = actor(tmp_path, failed_seed=43)
    original = final_eval.write_json

    def fail_seed_receipt(path, document):
        if path.parent.name == 'seed-43':
            raise OSError('disk full')
        original(path, document)

    monkeypatch.setattr(final_eval, 'write_json', fail_seed_receipt)
    with pytest.raises(RuntimeError, match='scorer unavailable'):
        obj.run_final_eval(9)
    assert json.loads((tmp_path / 'final/metrics.json').read_text())['error']['message'] == 'scorer unavailable'


def test_seed_derivation_is_stable_and_task_specific():
    assert derive_seed(42, 'task') == derive_seed(42, 'task')
    assert len({derive_seed(s, task) for s in [42, 43, 44] for task in ['a', 'b']}) == 6


def test_episode_eval_reuses_seed_series_and_final_records_completed_passes(tmp_path):
    import queue

    obj, calls = actor(tmp_path)
    obj.args.eval.steps = float('inf')
    obj.args.eval.at_episode_end = True
    obj._partial_rollout = True
    obj._completed_episodes = 2
    obj._eval_barrier = queue.Queue()
    obj._eval_barrier.put(9)
    payloads = []
    obj.rollout_queue = NS(put=lambda payload, **_: payloads.append(payload))
    obj._evaluate_training(7, completed_episode=2)
    assert payloads[0][0] == 'eval_barrier'
    assert [c['eval_seed'] for c in calls] == [42, 43, 44]
    assert payloads[1][0:2] == ('eval', 9)
    assert payloads[1][2]['eval_episode'] == 2
    assert payloads[1][2]['eval_num_seeds'] == 3
    obj._completed_episodes = 3
    obj.run_final_eval(27)
    document = json.loads((tmp_path / 'final/metrics.json').read_text())
    assert document['completed_episodes'] == 3 and document['global_step'] == 27


def test_periodic_eval_waits_for_pending_update_and_uses_actual_step(tmp_path):
    import queue
    import threading
    from molt.trainer.rl_trainer import TrainingActor

    evaluator, calls = actor(tmp_path)
    cls = GenerateSamplesActor.__ray_metadata__.modified_class
    producer = cls.__new__(cls)
    producer.args = NS(eval=NS(steps=10, seeds=[42, 43, 44]),
                       train=NS(max_steps=10, num_episodes=1), ckpt=NS(save_hf_at_episode_end=False))

    class Loader:
        sampler = None

        def __len__(self):
            return 1

    producer.prompts_dataloader = Loader()
    producer.eval_dataloader = object()
    producer.samples_generator = NS()
    producer._partial_rollout = True
    producer._last_eval_step, producer._next_eval_step, producer._eval_at_start = 9, 10, False
    producer._eval_barrier = queue.Queue(maxsize=1)
    work, slots = queue.Queue(), queue.Queue()
    producer.rollout_queue, producer.rollout_slots = work, slots
    slots.put(10)  # Stale slot while the previous update is still pending.
    work.put(([object()], {}, {}, 0., 0.))
    cls = TrainingActor.__ray_metadata__.modified_class
    consumer = cls.__new__(cls)
    consumer.args = NS(train=NS(force_sync_mode=False),
                       algo=NS(frognano=NS(enable=False)))
    consumer.rollout_queue, consumer.rollout_slots = work, slots
    consumer.batches_consumed = 1
    consumer.wandb_logger = consumer.tensorboard_logger = None
    consumer.save_logs_and_checkpoints = lambda *args: None
    consumer.save_best_checkpoint = lambda *args: None
    events, errors = [], []

    def train_step(samples, step):
        events.append(('update-and-refit', step + 1))
        return {}, step + 1

    def evaluate():
        assert events == [('update-and-refit', 11)]
        metrics = evaluator._run_eval()
        assert [c['eval_seed'] for c in calls] == [42, 43, 44]
        events.append(('evaluated', producer._last_eval_step))
        return metrics

    consumer.train_step, producer._run_eval = train_step, evaluate

    def run(callback):
        try:
            callback()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(lambda: consumer.fit(10),), daemon=True),
               threading.Thread(target=run, args=(lambda: producer.fit(0, 0),), daemon=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors
    assert all(not t.is_alive() for t in threads), 'Evaluation barrier deadlocked'
    assert events == [('update-and-refit', 11), ('evaluated', 11)]
