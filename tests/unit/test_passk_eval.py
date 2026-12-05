"""Real pass@k scheduling, aggregation and persistence, using local RPC substitutes."""
import json
from types import SimpleNamespace as NS

import pytest
import ray
import torch

from molt.trainer.algorithm.experience import Experience
from molt.trainer.rl_trainer import GenerateSamplesActor, compute_passk_metrics
from molt.trainer.rollout.samples_generator import SamplesGenerator
from molt.utils.evaluation import derive_seed, validate_eval_config


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(ray, 'init', lambda **_: pytest.fail('Real Ray forbidden'))


def fixture(monkeypatch, tmp_path, *, size=3, seeds=(42,), k=3, capacity=2,
            infra=(), fast=False, score=None, fail_wait=False):
    gen = SamplesGenerator.__new__(SamplesGenerator)
    config = NS(pass_k=k, seeds=list(seeds), n_samples_per_prompt=None, max_inflight_prompts=capacity,
        fast_eval=fast, max_len=131072, max_turns=150, temperature=.6, top_p=1., max_new_tokens=8192,
        dataset='verified', final_output_dir=str(tmp_path/'final'))
    gen.args = NS(eval=config, rollout=NS(batch_size=2, n_samples_per_prompt=8),
                  actor=NS(loss_mode='dppo'))
    validate_eval_config(gen.args)
    gen.eval_dataloader = [(['verified'], [f'p{i}'], [{'task_id': f't{i}'}], [None], [None])
                           for i in range(size)]
    gen._rr = 0
    calls, values, events, cancelled = [], {}, [], []
    score = score or (lambda i, seed, attempt: float(attempt == 1))

    def dispatch(prompt, label, image, sampling, length, count, **kwargs):
        options = kwargs['rollout_options']
        seed, attempt = options['eval_seed'], options['eval_attempt']
        index = int(prompt[1:])
        ref = (index, seed, attempt)
        assert ref not in values and count == 1 and length == 131072
        assert sampling.seed == derive_seed(seed, label['task_id'], attempt)
        assert options['max_turns'] == 150 and sampling.temperature == .6
        calls.append(dict(ref=ref, sampling_seed=sampling.seed, group_id=options['eval_group_id']))
        events.append(('dispatch', ref))
        sample = Experience(prompts=[prompt], group_ids=[options['eval_group_id']],
            scores=torch.tensor([score(index, seed, attempt)]), rewards=torch.tensor([.5]),
            response_length=torch.tensor([10]), truncated=torch.tensor([False]),
            heavy_ref={'sequences': torch.tensor([[1, 2, 3]])})
        values[ref] = [(None, 'infra')] if ref in infra else [(sample, None)]
        return ref

    gen.agent_runners = [NS(run_group=NS(remote=dispatch))]

    def wait(refs, **kwargs):
        if fail_wait:
            raise RuntimeError('wait failed')
        events.append(('complete', refs[0]))
        count = kwargs.get('num_returns', 1)
        return refs[:count], refs[count:]

    monkeypatch.setattr(ray, 'wait', wait)
    monkeypatch.setattr(ray, 'get', lambda value, **_: values[value] if isinstance(value, tuple) else value)
    monkeypatch.setattr(ray, 'cancel', lambda value, **_: cancelled.append(value))
    cls = GenerateSamplesActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor.args = gen.args
    actor.args.ckpt = NS(output_dir=str(tmp_path/'model'))
    actor.args.train = NS(rollout_dump_dir=str(tmp_path/'rollouts'))
    actor.samples_generator = gen
    actor.eval_dataloader = gen.eval_dataloader
    actor.generate_kwargs = dict(n_samples_per_prompt=8, max_len=131072, temperature=1.,
                                top_p=1., max_new_tokens=8192)
    return actor, gen, calls, events, cancelled


@pytest.mark.parametrize('seeds,k,size,capacity', [([42],3,500,100), ([42,43,44],3,500,100),
    ([42,43],5,7,2), ([42],1,3,1)])
def test_exact_cross_product_and_prompt_window(monkeypatch, tmp_path, seeds, k, size, capacity):
    actor, gen, calls, events, cancelled = fixture(monkeypatch, tmp_path, seeds=seeds, k=k,
                                                 size=size, capacity=capacity)
    metrics = actor.run_eval_only()
    assert len(calls) == size * len(seeds) * k
    assert len({c['sampling_seed'] for c in calls}) == len(calls)
    assert len({c['group_id'] for c in calls}) == size * len(seeds)
    assert gen.last_eval_summary['peak_inflight_prompts'] <= capacity
    assert gen.last_eval_summary['peak_inflight_trajectories'] <= capacity * len(seeds) * k
    assert gen.last_eval_summary['completed_prompts'] == size
    assert metrics[f'eval_verified_pass{k}'] == (1 if k > 1 else 0)
    assert metrics['eval_verified_pass1'] == pytest.approx(1/k if k > 1 else 0)
    assert not cancelled
    if size > capacity:
        refill = events.index(('dispatch', (capacity, seeds[0], 0)))
        assert events.index(('complete', (0, seeds[-1], k-1))) < refill
    assert actor.generate_kwargs['n_samples_per_prompt'] == 8


@pytest.mark.parametrize('fast', [False, True])
@pytest.mark.parametrize('avg', [False, True])
def test_early_initial_eval_reuses_sampling_metrics_and_frozen_tail(monkeypatch, tmp_path, fast, avg):
    actor, gen, calls, _, cancelled = fixture(monkeypatch, tmp_path, size=100, capacity=100,
                                            seeds=(42, 43), fast=fast)
    if avg:
        actor.args.eval.pass_k, actor.args.eval.avg_k = None, 3
        gen.args.eval = actor.args.eval
    actor.args.eval.eval_at_start, actor.args.eval.at_episode_end, actor.args.eval.steps = True, True, -1
    actor._last_eval_step, actor._rollout_batch_index, actor._completed_episodes = -1, 0, 0
    locks = []
    actor.vllm_lock = NS(acquire=NS(remote=lambda: locks.append('lock')),
                         release=NS(remote=lambda: locks.append('unlock')))
    metrics = actor.run_initial_evaluation()
    assert len(calls) == 600 and len({row['sampling_seed'] for row in calls}) == 600
    if avg:
        assert 'eval_verified_pass1' not in metrics
        assert metrics['eval_verified_avg3'] == pytest.approx(.33 if fast else 1/3)
    else:
        assert metrics['eval_verified_pass1'] == pytest.approx(.33 if fast else 1/3)
        assert metrics['eval_verified_pass3'] == (.99 if fast else 1)
    assert actor.run_initial_evaluation() == metrics and len(calls) == 600
    assert locks == ['lock', 'unlock'] and not cancelled
    if fast:
        documents = list((tmp_path/'eval/fast').glob('*.json'))
        assert len(documents) == 1
        document = json.loads(documents[0].read_text())
        assert document['stage'] == 'initial' and document['global_step'] == 0
        assert document['completed_episodes'] == 0 and document['late_results_ignored']
        assert len(gen._eval_background) == 6
    else:
        assert not getattr(gen, '_eval_background', [])


def test_no_cross_seed_union_and_equal_seed_mean(monkeypatch, tmp_path):
    actor, gen, calls, _, _ = fixture(monkeypatch, tmp_path, seeds=(42,43),
        score=lambda i,s,a: float((s == 42 and i == 0 and a == 2) or (s == 43 and i == 1 and a == 0)))
    result = actor.run_final_eval(7)
    assert result['eval_verified_pass3'] == pytest.approx(1/3)  # NOT union 2/3
    assert result['eval_verified_pass1'] == pytest.approx(1/9)
    doc = json.loads((tmp_path/'final/metrics.json').read_text())
    assert doc['sampling']['pass_k'] == 3 and doc['seeds'] == [42,43]
    assert doc['expected_evaluations'] == doc['scheduling']['completed'] == 18
    assert doc['coverage_complete'] and doc['status'] == 'completed'
    for seed in (42,43):
        saved = torch.load(tmp_path/f'final/seed-{seed}/samples.pt', weights_only=False)
        assert len(saved) == 9 and all(s.heavy_ref is None for s in saved)
        assert len({s.group_ids[0] for s in saved}) == 3
        assert json.loads((tmp_path/f'final/seed-{seed}/metrics.json').read_text())['pass_k'] == 3


def test_infra_excludes_only_its_prompt_seed_group_and_retains_archives(monkeypatch, tmp_path):
    actor, gen, calls, _, _ = fixture(monkeypatch, tmp_path, seeds=(42,43),
        infra=((0,42,0),(1,42,0)), score=lambda i,s,a: float(i==2 and s==42 and a==1))
    result = actor.run_final_eval(1)
    assert result['eval_seed_42_verified_num_prompts'] == 1
    assert result['eval_seed_43_verified_num_prompts'] == 3
    assert result['eval_verified_pass3'] == .5  # mean(1/1,0/3), not pooled 1/4
    assert gen.last_eval_summary['dropped_groups'] == 2
    assert gen.last_eval_summary['excluded_prompts'] == 2
    assert len(calls) == 18  # no replacement sampling
    assert len(torch.load(tmp_path/'final/seed-42/samples.pt', weights_only=False)) == 7
    assert not json.loads((tmp_path/'final/metrics.json').read_text())['coverage_complete']


def test_fast_uses_configured_k_and_seeds_and_freezes_tail(monkeypatch, tmp_path):
    actor, gen, calls, _, cancelled = fixture(monkeypatch, tmp_path, seeds=(43,), size=100,
                                             capacity=20, fast=True)
    metrics = actor._run_eval()
    assert len(calls) == 300 and gen.last_eval_summary['completed'] == 297
    assert metrics['eval_verified_pass3'] == .99
    assert metrics['eval_verified_pass1'] == pytest.approx(.33)
    assert metrics['eval_verified_pass3_upper_bound'] == 1
    assert metrics['eval_unfinished_zero_scored'] == 3
    assert len(gen._eval_background) == 3 and not cancelled
    path = next((tmp_path/'eval/fast').glob('*.json'))
    original = path.read_text()
    assert json.loads(original)['sampling']['seeds'] == [43]
    gen._reap_eval_background()
    assert not gen._eval_background and path.read_text() == original


def test_final_ignores_fast_flag(monkeypatch, tmp_path):
    actor, gen, calls, _, _ = fixture(monkeypatch, tmp_path, size=100, capacity=20, fast=True)
    assert actor.run_final_eval(1)['eval_verified_pass3'] == 1
    assert gen.last_eval_summary['completed'] == len(calls) == 300


def test_all_infra_group_cannot_be_claimed_as_passk(monkeypatch, tmp_path):
    actor, _, _, _, _ = fixture(monkeypatch, tmp_path, size=1, infra=((0,42,0),))
    with pytest.raises(RuntimeError, match='no complete pass@3 groups'):
        actor.run_final_eval(1)
    assert json.loads((tmp_path/'final/metrics.json').read_text())['status'] == 'failed'


def test_scheduler_exception_cancels_and_records_failure(monkeypatch, tmp_path):
    actor, _, _, _, cancelled = fixture(monkeypatch, tmp_path, fail_wait=True)
    with pytest.raises(RuntimeError, match='wait failed'):
        actor.run_final_eval(1)
    assert len(cancelled) == 6
    assert json.loads((tmp_path/'final/metrics.json').read_text())['status'] == 'failed'


def test_fast_partial_group_uses_completed_success_and_zero_pending():
    sample = Experience(prompts=['p'], group_ids=['g'], scores=torch.tensor([1.]),
        response_length=torch.tensor([9]), truncated=torch.tensor([False]))
    summary = dict(groups=[dict(group_id='g', datasource='v', dropped=0, pending_attempts=[1,2])],
                   cutoff=True, fast_eval=True, excluded_prompts=0)
    result = compute_passk_metrics([(['v'],['p'],[None],[None],[None])], [sample], 3, summary)
    assert result['eval_v_pass3'] == 1 and result['eval_v_pass1'] == pytest.approx(1/3)
    assert result['eval_num_samples'] == 3 and result['eval_response_length_mean'] == 9


def test_batched_loader_preserves_rows_and_final_expected_count(monkeypatch, tmp_path):
    actor, gen, calls, _, _ = fixture(monkeypatch, tmp_path, size=5, seeds=(42,43), capacity=2)
    original = gen.eval_dataloader
    gen.eval_dataloader = [tuple([item for row in original[start:start+3] for item in row[field]]
                                 for field in range(5)) for start in (0,3)]
    actor.eval_dataloader = gen.eval_dataloader
    actor.run_final_eval(1)
    doc = json.loads((tmp_path/'final/metrics.json').read_text())
    assert doc['expected_prompts'] == 5 and doc['expected_evaluations'] == len(calls) == 30
    assert doc['coverage_complete']


def test_seed_derivation_independent_of_completion_order(monkeypatch, tmp_path):
    first, _, first_calls, _, _ = fixture(monkeypatch, tmp_path/'first', seeds=(42,43))
    first._run_eval()
    second, _, second_calls, _, _ = fixture(monkeypatch, tmp_path/'second', seeds=(42,43))
    monkeypatch.setattr(ray, 'wait', lambda refs, **_: (refs[-1:], refs[:-1]))
    second._run_eval()
    assert {c['ref']: c['sampling_seed'] for c in first_calls} == {
        c['ref']: c['sampling_seed'] for c in second_calls}


def test_same_prompt_text_does_not_merge_task_or_source_groups():
    samples = [Experience(prompts=['same'], group_ids=[g], scores=torch.tensor([score]),
        response_length=torch.tensor([10]), truncated=torch.tensor([False]))
        for g, scores in [('a', [1.,0.,0.]), ('b', [0.,0.,0.])] for score in scores]
    summary = dict(groups=[dict(group_id=g, datasource=ds, dropped=0, pending_attempts=[])
                           for g,ds in [('a','first'),('b','second')]],
                   cutoff=False, fast_eval=False, excluded_prompts=0)
    metrics = compute_passk_metrics([(['first','second'],['same','same'],[None]*2,[None]*2,[None]*2)],
                                   samples, 3, summary)
    assert metrics['eval_first_pass3'] == 1 and metrics['eval_second_pass3'] == 0
    assert metrics['eval_num_prompts'] == 2


@pytest.mark.parametrize('missing', [{2}, {0,1,2}])
def test_offline_missing_images_skip_before_passk_dispatch(monkeypatch, tmp_path, missing):
    from test_offline_eval_images import configure
    actor, gen, calls, _, _ = fixture(monkeypatch, tmp_path, seeds=(42,43))
    configure(tmp_path, monkeypatch, gen, missing)
    result = actor.run_final_eval(1)
    assert len(calls) == (3-len(missing))*6
    assert not any(c['ref'][0] in missing for c in calls)
    doc = json.loads((tmp_path/'final/metrics.json').read_text())
    assert doc['expected_evaluations'] == 18 and not doc['coverage_complete']
    assert result['eval_offline_skipped_prompts'] == len(missing)
    if len(missing)==3:
        assert doc['status'] == 'skipped'
        assert not any(key.endswith('_pass3') for key in result)
    else:
        assert result['eval_verified_pass3'] == 1


def test_persist_failure_preserves_prior_seed(monkeypatch, tmp_path):
    from molt.trainer import final_eval
    actor, _, _, _, _ = fixture(monkeypatch, tmp_path, seeds=(42,43))
    original = final_eval.write_samples
    def save(path, samples):
        if path.parent.name == 'seed-43':
            raise OSError('write failed')
        original(path, samples)
    monkeypatch.setattr(final_eval, 'write_samples', save)
    with pytest.raises(OSError, match='write failed'):
        actor.run_final_eval(1)
    doc = json.loads((tmp_path/'final/metrics.json').read_text())
    assert [s['status'] for s in doc['seed_results']] == ['completed','failed']
    assert (tmp_path/'final/seed-42/samples.pt').exists()

@pytest.mark.parametrize('pass_k,avg_k', [(1,3), (3,1), (2,4), (4,2)])
def test_avg_pass_share_ordered_attempts(monkeypatch, tmp_path, pass_k, avg_k):
    actor, gen, calls, _, _ = fixture(monkeypatch, tmp_path,
        score=lambda i,s,a: float(a == 1), seeds=(42,43))
    actor.args.eval.pass_k = pass_k
    actor.args.eval.avg_k = avg_k
    validate_eval_config(actor.args)
    # Completion order must not determine which attempts belong to each metric.
    monkeypatch.setattr(ray, 'wait', lambda refs, **kw: (refs[-1:], refs[:-1]))
    result = actor.run_final_eval(0)
    assert len(calls) == 3 * 2 * max(pass_k, avg_k)
    assert result[f'eval_verified_avg{avg_k}'] == pytest.approx(1/avg_k if avg_k > 1 else 0)
    assert result[f'eval_verified_pass{pass_k}'] == (1 if pass_k > 1 else 0)
    assert result['eval_pass_k'] == pass_k and result['eval_avg_k'] == avg_k
    doc = json.loads((tmp_path/'final/metrics.json').read_text())
    assert doc['expected_evaluations'] == len(calls)
    assert doc['sampling']['pass_k'] == pass_k and doc['sampling']['avg_k'] == avg_k
    assert doc['coverage_complete']


def test_avg_infra_exclusion(monkeypatch, tmp_path):
    actor, gen, calls, _, _ = fixture(monkeypatch, tmp_path, infra=((0,42,2),))
    actor.args.eval.pass_k, actor.args.eval.avg_k = 1, 3
    result = actor.run_eval_only()
    assert len(calls) == 9
    assert result['eval_verified_num_prompts'] == 2
    assert result['eval_verified_avg3'] == pytest.approx(1/3)
    assert result['eval_verified_pass1'] == 0
    assert 'eval_verified_pass3' not in result


def test_avg_fast_pending_first_attempt(monkeypatch, tmp_path):
    actor, gen, calls, _, _ = fixture(monkeypatch, tmp_path, size=100, capacity=100, fast=True,
                                     score=lambda i,s,a: float(a == 0))
    actor.args.eval.pass_k, actor.args.eval.avg_k = 1, 3
    monkeypatch.setattr(ray, 'wait', lambda refs, **kw: (refs[-1:], refs[:-1]))
    result = actor._run_eval()
    assert len(calls) == 300
    assert result['eval_verified_pass1'] == pytest.approx(.99)
    assert result['eval_verified_pass1_upper_bound'] == 1
    assert result['eval_verified_avg3'] == pytest.approx(.33)
    assert result['eval_verified_avg3_upper_bound'] == pytest.approx(.34)


@pytest.mark.parametrize('value', [0, -1, True, 1.5])
def test_invalid_avg_k(monkeypatch, tmp_path, value):
    actor, *_ = fixture(monkeypatch, tmp_path)
    actor.args.eval.avg_k = value
    with pytest.raises(ValueError, match='avg_k'):
        validate_eval_config(actor.args)


def test_shared_attempt_count_validation(monkeypatch, tmp_path):
    actor, *_ = fixture(monkeypatch, tmp_path)
    actor.args.eval.avg_k, actor.args.eval.pass_k = 3, 1
    actor.args.eval.n_samples_per_prompt = 3
    validate_eval_config(actor.args)
    actor.args.eval.n_samples_per_prompt = 1
    with pytest.raises(ValueError, match='must equal'):
        validate_eval_config(actor.args)


@pytest.mark.parametrize('fast', [False, True])
def test_avg_only_has_no_pass_metrics(monkeypatch, tmp_path, fast):
    actor, gen, calls, _, _ = fixture(monkeypatch, tmp_path, size=100, capacity=100, fast=fast)
    actor.args.eval.pass_k, actor.args.eval.avg_k = 0, 3
    validate_eval_config(actor.args)
    result = actor._run_eval() if fast else actor.run_final_eval(0)
    assert len(calls) == 300
    assert result['eval_verified_avg3'] == pytest.approx(.33 if fast else 1/3)
    assert not any('pass' in key for key in result)
    assert all(not any('pass' in key for key in row['metrics']) for row in actor.last_eval_results)
    assert actor.args.eval.pass_k is None
