"""Exercise the real mixed-seed scheduler with local RPC/model/score substitutes."""
import json
from types import SimpleNamespace as NS

import pytest
import ray
import torch

from molt.trainer.algorithm.experience import Experience
from molt.trainer.rl_trainer import GenerateSamplesActor
from molt.trainer.rollout.samples_generator import SamplesGenerator
from molt.utils.evaluation import derive_seed, validate_eval_config


@pytest.fixture(autouse=True)
def isolated_ray(monkeypatch):
    monkeypatch.setattr(ray, 'init', lambda **_: pytest.fail('Real Ray initialization forbidden'))


def scheduler(monkeypatch, *, size=3, capacity=2, dropped=False, wait_failure=False):
    obj = object.__new__(SamplesGenerator)
    obj.args = NS(eval=NS(max_inflight_prompts=capacity), rollout=NS(batch_size=2, n_samples_per_prompt=8))
    obj.args.actor = NS(loss_mode='dppo')
    obj.eval_dataloader = [(['default'], [f'p{i}'], [{'task_id': f't{i}'}], [None], [None])
                           for i in range(size)]
    obj._rr = 0
    events, values, cancelled, parameters = [], {}, [], []
    seed_lookup = {derive_seed(s, f't{i}'): s for s in (42, 43, 44) for i in range(size)}

    def dispatch(prompt, label, image, sampling, max_length, count, **options):
        seed = options['rollout_options']['eval_seed']
        assert seed_lookup[sampling.seed] == seed
        assert count == 1 and max_length == 131072
        assert options['rollout_options']['max_turns'] == 150
        ref = (prompt, seed)
        assert ref not in values
        events.append(('dispatch', ref))
        parameters.append((ref, sampling.seed, sampling.temperature))
        index = int(prompt[1:])
        keep = not dropped or index < seed - 41
        sample = Experience(prompts=[prompt], group_ids=[f'{prompt}-{seed}'],
                            scores=torch.tensor([float(seed == 42 or (seed == 43 and index == 0))]),
                            rewards=torch.tensor([.5]), response_length=torch.tensor([10]),
                            truncated=torch.tensor([True]),
                            heavy_ref={'sequences': torch.tensor([[1, 2, 3]])})
        values[ref] = [(sample, None)] if keep else [(None, 'infra')]
        return ref

    obj.agent_runners = [NS(run_group=NS(remote=dispatch)) for _ in range(2)]
    priority = [('p0', 42), ('p0', 43), ('p1', 42), ('p1', 43), ('p0', 44),
                ('p2', 42), ('p2', 43), ('p2', 44), ('p1', 44)] if size == 3 else []

    def wait(refs, **_):
        if wait_failure:
            raise RuntimeError('scheduler interrupted')
        ref = next((p for p in priority if p in refs), refs[0])
        if ref in priority:
            priority.remove(ref)
        events.append(('complete', ref))
        return [ref], [r for r in refs if r != ref]

    monkeypatch.setattr(ray, 'wait', wait)
    monkeypatch.setattr(ray, 'get', lambda ref, **_: values[ref] if isinstance(ref, tuple) else ref)
    monkeypatch.setattr(ray, 'cancel', lambda ref, **_: cancelled.append(ref))
    return obj, events, cancelled, parameters


def kwargs():
    return dict(max_len=131072, max_turns=150, temperature=.6, max_new_tokens=8192,
                n_samples_per_prompt=3)


def evaluator(tmp_path, generator):
    cls = GenerateSamplesActor.__ray_metadata__.modified_class
    obj = cls.__new__(cls)
    obj.args = NS(data=NS(max_len=65536), rollout=NS(n_samples_per_prompt=8),
                  eval=NS(seeds=[42, 43, 44], n_samples_per_prompt=3, temperature=.6, top_p=1.,
                          max_new_tokens=8192, max_len=131072, max_turns=150,
                          dataset='verified.jsonl', final_output_dir=str(tmp_path / 'final')),
                  ckpt=NS(output_dir='model'))
    validate_eval_config(obj.args)
    obj.eval_dataloader = generator.eval_dataloader
    obj.samples_generator = generator
    obj.generate_kwargs = dict(max_len=65536, temperature=1., top_p=1., max_new_tokens=8192)
    return obj


def test_prompt_window_refills_without_a_global_seed_barrier(monkeypatch):
    obj, events, cancelled, _ = scheduler(monkeypatch)
    results = list(obj.generate_eval_seed_samples([42, 43, 44], **kwargs()))
    first_completions = [ref for action, ref in events if action == 'complete'][:4]
    assert first_completions == [('p0', 42), ('p0', 43), ('p1', 42), ('p1', 43)]
    assert events.index(('complete', ('p0', 44))) < events.index(('dispatch', ('p2', 42)))
    assert events.index(('dispatch', ('p2', 42))) < events.index(('complete', ('p1', 44)))
    assert {seed: len(samples) for seed, samples, _ in results} == {42: 3, 43: 3, 44: 3}
    assert obj.last_eval_summary['peak_inflight_prompts'] == 2
    assert obj.last_eval_summary['peak_inflight_trajectories'] == 6
    assert obj.last_eval_summary['completed_prompts'] == 3
    assert obj.last_eval_summary['completed'] == 9
    assert cancelled == []


@pytest.mark.parametrize('size,capacity', [(1, 100), (4, 2), (5, 2), (500, 100), (3, None)])
def test_exact_dataset_coverage_and_bounded_window(monkeypatch, size, capacity):
    obj, events, cancelled, parameters = scheduler(monkeypatch, size=size, capacity=capacity)
    results = list(obj.generate_eval_seed_samples([42, 43, 44], **kwargs()))
    assert len(parameters) == size * 3
    assert len({ref for ref, *_ in parameters}) == size * 3
    assert all(temp == .6 for _, _, temp in parameters)
    assert {seed: len(samples) for seed, samples, _ in results} == {42: size, 43: size, 44: size}
    limit = capacity if capacity is not None else 2
    assert obj.last_eval_summary['peak_inflight_prompts'] == min(size, limit)
    assert obj.last_eval_summary['peak_inflight_trajectories'] <= limit * 3
    assert obj.last_eval_summary['completed_prompts'] == size
    assert cancelled == []


def test_individual_infra_drops_preserve_sibling_seeds_and_equal_means(tmp_path, monkeypatch):
    generator, _, _, _ = scheduler(monkeypatch, dropped=True)
    obj = evaluator(tmp_path, generator)
    metrics = obj.run_final_eval(9)
    assert metrics['eval_default_pass1'] == .5  # mean(1/1, 1/2, 0/3), not pooled 2/6.
    assert metrics['eval_num_samples'] == 2
    assert 'eval_default_pass3' not in metrics
    assert metrics['eval_default_truncated_rate'] == 1
    doc = json.loads((tmp_path / 'final/metrics.json').read_text())
    assert doc['status'] == 'completed' and doc['expected_evaluations'] == 9
    assert doc['scheduling']['completed'] == 9 and doc['scheduling']['dropped_groups'] == 3
    assert doc['scheduling']['completed_prompts'] == 3
    assert doc['coverage_complete'] is False
    assert [r['seed'] for r in doc['seed_results']] == [42, 43, 44]
    assert [r['scheduling']['valid_groups'] for r in doc['seed_results']] == [1, 2, 3]
    for seed, count in ((42, 1), (43, 2), (44, 3)):
        path = tmp_path / f'final/seed-{seed}'
        samples = torch.load(path / 'samples.pt', weights_only=False)
        assert len(samples) == count and all(s.heavy_ref is None for s in samples)
        assert (path.stat().st_mode & 0o7777) == 0o2775
        assert json.loads((path / 'metrics.json').read_text())['status'] == 'completed'


def test_eval_only_and_final_share_the_parallel_dispatcher(tmp_path, monkeypatch):
    generator, events, _, _ = scheduler(monkeypatch)
    obj = evaluator(tmp_path, generator)
    metrics = obj.run_eval_only()
    assert metrics['eval_num_seeds'] == 3
    assert len([e for e in events if e[0] == 'dispatch']) == 9
    assert not (tmp_path / 'final').exists()


def test_scheduler_error_cancels_pending_and_records_failure(tmp_path, monkeypatch):
    generator, _, cancelled, _ = scheduler(monkeypatch, wait_failure=True)
    obj = evaluator(tmp_path, generator)
    with pytest.raises(RuntimeError, match='scheduler interrupted'):
        obj.run_final_eval(9)
    assert len(cancelled) == 6
    doc = json.loads((tmp_path / 'final/metrics.json').read_text())
    assert doc['status'] == 'failed' and doc['metrics'] == {}
    assert all(r['status'] == 'failed' for r in doc['seed_results'])


def test_consumer_failure_closes_scheduler_preserving_finished_seed(tmp_path, monkeypatch):
    from molt.trainer import final_eval

    generator, _, cancelled, _ = scheduler(monkeypatch)
    obj = evaluator(tmp_path, generator)
    write = final_eval.write_samples

    def save(path, samples):
        if path.parent.name == 'seed-43':
            raise OSError('samples disk failure')
        write(path, samples)

    monkeypatch.setattr(final_eval, 'write_samples', save)
    with pytest.raises(OSError, match='samples disk failure'):
        obj.run_final_eval(9)
    assert (tmp_path / 'final/seed-42/samples.pt').exists()
    assert set(cancelled) == {('p1', 44), ('p2', 44)}
    doc = json.loads((tmp_path / 'final/metrics.json').read_text())
    assert doc['status'] == 'failed' and doc['metrics'] == {}
    assert [r['status'] for r in doc['seed_results']] == ['completed', 'failed', 'failed']


@pytest.mark.parametrize('capacity', [0, -1])
def test_invalid_prompt_window(monkeypatch, capacity):
    obj, events, _, _ = scheduler(monkeypatch, capacity=capacity)
    with pytest.raises(ValueError, match='max_inflight_prompts'):
        list(obj.generate_eval_seed_samples([42, 43, 44], **kwargs()))
    assert events == []


def test_empty_dataset_is_not_reported_as_a_successful_evaluation(tmp_path, monkeypatch):
    generator, _, cancelled, _ = scheduler(monkeypatch, size=0)
    obj = evaluator(tmp_path, generator)
    with pytest.raises(RuntimeError, match='seed 42 produced no usable samples'):
        obj.run_final_eval(9)
    assert cancelled == []
    doc = json.loads((tmp_path / 'final/metrics.json').read_text())
    assert doc['status'] == 'failed' and doc['metrics'] == {}


def test_loader_batches_crossing_window_do_not_lose_prompts(monkeypatch):
    obj, _, _, parameters = scheduler(monkeypatch, size=5, capacity=2)
    rows = obj.eval_dataloader
    obj.eval_dataloader = [tuple([item for row in rows[start:start+3] for item in row[field]]
                                for field in range(5)) for start in (0, 3)]
    results = list(obj.generate_eval_seed_samples([42, 43, 44], **kwargs()))
    assert len(parameters) == 15
    assert all(len(samples) == 5 for _, samples, _ in results)
    assert obj.last_eval_summary['peak_inflight_prompts'] == 2
