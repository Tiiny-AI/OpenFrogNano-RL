"""Fast-eval denominators, background tails and final-eval isolation, with no services."""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import ray
import torch

from molt.trainer.algorithm.experience import Experience
from molt.trainer.rl_trainer import GenerateSamplesActor, compute_eval_metrics
from molt.trainer.rollout.samples_generator import SamplesGenerator
from molt.utils.evaluation import derive_seed


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(ray, 'init', lambda **_: pytest.fail('Real Ray initialization forbidden'))
    monkeypatch.setattr(ray, 'cancel', lambda *a, **k: pytest.fail('Fast eval must not cancel actors'))


def scheduler(monkeypatch, size=500, capacity=250, infra=(), split_tail=False):
    obj = SamplesGenerator.__new__(SamplesGenerator)
    obj.args = NS(eval=NS(max_inflight_prompts=capacity), rollout=NS(batch_size=32, n_samples_per_prompt=8),
                  actor=NS(loss_mode='dppo'), algo=NS(frognano=NS(enable=False)))
    rows = [(['tail' if split_tail and i >= size-size//100 else 'verified'], [f'p{i}'],
             [{'task_id': f't{i}'}], [None], [None]) for i in range(size)]
    obj.eval_dataloader = rows
    obj._rr = 0
    obj._inflight_rollouts = ['training-tail']
    obj._finished_samples = ['training-ready']
    values, calls, waits, fetched = {}, [], [], []
    state = dict(background_ready=False, epoch=0)

    def dispatch(prompt, label, image, sampling, max_length, count, **options):
        i = int(prompt[1:])
        ref = (state['epoch'], i)
        calls.append(dict(index=i, seed=options['rollout_options']['eval_seed'],
                          sampling_seed=sampling.seed, temperature=sampling.temperature,
                          max_length=max_length, count=count,
                          max_turns=options['rollout_options']['max_turns']))
        values[ref] = [Experience(prompts=[prompt], group_ids=[str(ref)],
            scores=torch.tensor([1.]), rewards=torch.tensor([1.]),
            response_length=torch.tensor([10]), truncated=torch.tensor([False]),
            heavy_ref={'sequences': torch.tensor([[1, 2, 3]])})]
        return ref

    def wait(refs, *, num_returns=1, timeout=None):
        waits.append((list(refs), num_returns, timeout))
        if timeout == 0:
            return (list(refs), []) if state['background_ready'] else ([], list(refs))
        return refs[:1], refs[1:]

    def get(ref):
        if not isinstance(ref, tuple) or ref not in values:
            return ref
        fetched.append(ref)
        return values[ref]

    def filter_group(ref, dynamic, drops, **kwargs):
        assert not dynamic
        if ref[1] in infra:
            drops['infra'] += 1
            return []
        return ray.get(ref)

    obj.agent_runners = [NS(run_group=NS(remote=dispatch))]
    obj._filter_group = filter_group
    monkeypatch.setattr(ray, 'wait', wait)
    monkeypatch.setattr(ray, 'get', get)
    return obj, NS(calls=calls, waits=waits, fetched=fetched, state=state)


def evaluator(tmp_path, generator):
    cls = GenerateSamplesActor.__ray_metadata__.modified_class
    obj = cls.__new__(cls)
    obj.args = NS(eval=NS(fast_eval=True, max_len=131072, max_turns=150,
                         temperature=.6, top_p=None, max_new_tokens=8192,
                         seeds=[42, 43, 44], n_samples_per_prompt=3,
                         dataset='verified.jsonl', final_output_dir=str(tmp_path/'final')),
                  rollout=NS(n_samples_per_prompt=8), ckpt=NS(output_dir=str(tmp_path/'model')),
                  train=NS(rollout_dump_dir=str(tmp_path/'rollouts')))
    obj.eval_dataloader = generator.eval_dataloader
    obj.samples_generator = generator
    obj.generate_kwargs = dict(n_samples_per_prompt=8, max_len=65536, temperature=1.,
                               top_p=1., max_new_tokens=8192)
    obj._last_eval_step = 0
    obj._completed_episodes = 0
    return obj


def test_500_attempts_freeze_495_completions_and_keep_five_zeros(tmp_path, monkeypatch):
    gen, events = scheduler(monkeypatch)
    actor = evaluator(tmp_path, gen)
    metrics = actor._run_eval()
    summary = gen.last_eval_summary
    assert len(events.calls) == summary['dispatched'] == 500
    assert summary['completed'] == summary['valid_groups'] == 495
    assert summary['zero_scored_groups'] == summary['background_pending'] == 5
    assert metrics['eval_verified_pass1'] == .99
    assert metrics['eval_verified_pass1_upper_bound'] == 1.
    assert metrics['eval_num_samples'] == 500
    assert metrics['eval_completed_num_samples'] == 495
    assert metrics['eval_num_seeds'] == 1
    assert metrics['eval_verified_response_length_mean'] == 10
    assert metrics['eval_verified_truncated_rate'] == 0
    assert {c['seed'] for c in events.calls} == {42}
    assert all(c['count'] == 1 and c['max_turns'] == 150 and c['max_length'] == 131072
               and c['temperature'] == .6 and c['sampling_seed'] == derive_seed(42, f"t{c['index']}")
               for c in events.calls)
    assert actor.args.eval.seeds == [42, 43, 44] and actor.args.eval.n_samples_per_prompt == 3
    assert actor.generate_kwargs['max_len'] == 65536
    assert gen._inflight_rollouts == ['training-tail'] and gen._finished_samples == ['training-ready']
    receipt = json.loads(next((tmp_path/'eval/fast').glob('*.json')).read_text())
    assert receipt['metrics'] == metrics and receipt['late_results_ignored']
    assert [r['task_id'] for r in receipt['seed_results'][0]['scheduling']['zero_scored']] == [
        f't{i}' for i in range(495, 500)]
    frozen = json.dumps(receipt, sort_keys=True)
    events.state['background_ready'] = True
    gen._reap_eval_background()
    assert not gen._eval_background and len(events.fetched) == 500
    assert frozen == json.dumps(json.loads(next((tmp_path/'eval/fast').glob('*.json')).read_text()), sort_keys=True)
    assert events.waits[-1][2] == 0


@pytest.mark.parametrize('size,capacity,unfinished', [(1, 1, 0), (99, 20, 0), (100, 20, 1),
    (199, 25, 1), (201, 250, 2), (500, 1, 1), (500, 3, 3), (500, None, 5)])
def test_rounding_small_datasets_and_all_rows_dispatched(monkeypatch, size, capacity, unfinished):
    gen, events = scheduler(monkeypatch, size=size, capacity=capacity)
    samples = gen.generate_fast_eval_samples(max_len=131072, max_turns=150, max_new_tokens=8)
    assert len(events.calls) == size
    assert len(samples) == size-unfinished
    assert gen.last_eval_summary['zero_scored_groups'] == unfinished


def test_infra_excluded_but_pending_kept_in_denominator(tmp_path, monkeypatch):
    gen, _ = scheduler(monkeypatch, infra={0})
    metrics = evaluator(tmp_path, gen)._run_eval()
    assert metrics['eval_verified_pass1'] == 494/499
    assert metrics['eval_num_samples'] == 499
    assert metrics['eval_unfinished_zero_scored'] == 5
    assert gen.last_eval_summary['drops'] == {'infra': 1}


def test_zero_scored_datasource_without_completed_samples(tmp_path, monkeypatch):
    gen, _ = scheduler(monkeypatch, split_tail=True)
    metrics = evaluator(tmp_path, gen)._run_eval()
    assert metrics['eval_tail_pass1'] == 0 and metrics['eval_tail_pass1_upper_bound'] == 1
    assert metrics['eval_verified_pass1'] == 1
    assert 'eval_tail_response_length_mean' not in metrics


def test_small_batched_loader_counts_rows_not_batches(monkeypatch):
    gen, events = scheduler(monkeypatch, size=100, capacity=10)
    rows = gen.eval_dataloader
    gen.eval_dataloader = [tuple([item for row in rows[start:start+7] for item in row[field]]
        for field in range(5)) for start in range(0, 100, 7)]
    gen.generate_fast_eval_samples(max_len=131072, max_turns=150, max_new_tokens=8)
    assert len(events.calls) == 100 and gen.last_eval_summary['completed'] == 99


@pytest.mark.parametrize('size', [0, 500])
def test_no_usable_completed_samples_does_not_claim_success(tmp_path, monkeypatch, size):
    gen, _ = scheduler(monkeypatch, size=size, infra=set(range(size-size//100)))
    with pytest.raises(RuntimeError, match='no usable samples'):
        evaluator(tmp_path, gen)._run_eval()


def test_previous_background_tail_never_enters_next_eval(tmp_path, monkeypatch):
    gen, events = scheduler(monkeypatch)
    actor = evaluator(tmp_path, gen)
    first = actor._run_eval()
    old_tail = list(gen._eval_background)
    events.state['epoch'] = 1
    second = actor._run_eval()
    assert first['eval_verified_pass1'] == second['eval_verified_pass1'] == .99
    assert first['eval_num_samples'] == second['eval_num_samples'] == 500
    assert gen.last_eval_summary['zero_scored_groups'] == 5
    assert len(gen._eval_background) == 10 and gen._eval_background[:5] == old_tail
    assert len(list((tmp_path/'eval/fast').glob('*.json'))) == 2


@pytest.mark.parametrize('capacity', [0, -1])
def test_invalid_window_does_not_dispatch(monkeypatch, capacity):
    gen, events = scheduler(monkeypatch, capacity=capacity)
    with pytest.raises(ValueError, match='max_inflight_prompts'):
        gen.generate_fast_eval_samples()
    assert not events.calls


@pytest.mark.parametrize('entry', ['final', 'eval_only', 'disabled'])
def test_final_eval_and_eval_only_always_keep_full_three_seeds(tmp_path, monkeypatch, entry):
    gen, _ = scheduler(monkeypatch, size=100)
    actor = evaluator(tmp_path, gen)
    observed = []

    def full(seeds, **kwargs):
        assert seeds == [42, 43, 44] and kwargs['n_samples_per_prompt'] == 3
        for seed in seeds:
            observed.append(seed)
            samples = [Experience(prompts=[f'p{i}'], group_ids=[f'{seed}-{i}'],
                rewards=torch.tensor([1.]), scores=torch.tensor([1.]),
                response_length=torch.tensor([10]), truncated=torch.tensor([False]),
                heavy_ref={'sequences': torch.tensor([[1, 2, 3]])}) for i in range(100)]
            yield seed, samples, dict(dispatched=100, completed=100, valid_groups=100,
                dropped_groups=0, usable_samples=100, drops={})
        gen.last_eval_summary = dict(dispatched=300, completed=300, valid_groups=300,
                                    dropped_groups=0, usable_samples=300, drops={})

    gen.generate_eval_seed_samples = full
    gen.generate_fast_eval_samples = lambda **_: pytest.fail('Complete evaluation entered fast path')
    if entry == 'final':
        metrics = actor.run_final_eval(18)
        doc = json.loads((tmp_path/'final/metrics.json').read_text())
        assert doc['coverage_complete'] and doc['expected_evaluations'] == 300
    elif entry == 'eval_only':
        metrics = actor.run_eval_only()
    else:
        actor.args.eval.fast_eval = False
        metrics = actor._run_eval()
    assert observed == [42, 43, 44] and metrics['eval_verified_pass1'] == 1
    assert metrics['eval_num_seeds'] == 3 and 'eval_fast_eval' not in metrics


def test_cli_flags_independent_and_default_off():
    tree = ast.parse((Path(__file__).parents[2]/'molt/cli/train_rl_ray.py').read_text())
    parser = argparse.ArgumentParser()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'add_argument' and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in ('--eval.fast_eval', '--eval.eval_at_start')):
            exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.Expr(value=node)], type_ignores=[])), '<cli-flags>', 'exec'),
                 {'parser': parser})
    for flags, initial, fast in [([], False, False), (['--eval.fast_eval'], False, True),
        (['--eval.eval_at_start'], True, False),
        (['--eval.eval_at_start', '--eval.fast_eval'], True, True)]:
        args = parser.parse_args(flags)
        assert vars(args) == {'eval.eval_at_start': initial, 'eval.fast_eval': fast}
    with pytest.raises(SystemExit):
        parser.parse_args(['--no-eval.eval_at_start'])
