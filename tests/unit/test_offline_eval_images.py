"""Missing offline images never become model failures or fast-eval tail zeros."""
import json

import pytest

offline = pytest.importorskip("swe_sandbox.offline_eval")
from test_fast_eval import scheduler, evaluator
from test_parallel_seed_eval import scheduler as seed_scheduler, evaluator as seed_evaluator


def configure(tmp_path, monkeypatch, generator, missing_indices):
    specs = [dict(source_image_ref='fixture/repo@sha256:'+'a'*64, base_commit=str(i)*40,
                  prepare_steps=[], session_start=[], post_patch_steps=[]) for i in (0,1)]
    catalog = offline.make_catalog(specs)
    path = tmp_path/'catalog.json'
    path.write_text(json.dumps(catalog))
    monkeypatch.setenv(offline.CATALOG_ENV,str(path))
    monkeypatch.setenv('SWE_SANDBOX_EVAL_TARGET','local')
    monkeypatch.setenv('SWE_ROLLOUT_ARTIFACT_ROOT',str(tmp_path/'artifacts'))
    entries = catalog['environments']
    present = {entries[0]['key']: 'sha256:'+'b'*64}
    calls = []
    class Docker:
        def run(self,*args):
            calls.append(args)
            if args[:2] == ('image','ls'):
                return '\n'.join(e['tag']+' '+present[e['key']] for e in entries if e['key'] in present).encode()
            assert args[:2] == ('image','inspect')
            return '\n'.join(json.dumps(v)+' '+json.dumps({'frognano.prepared-key':k}) for k,v in present.items()).encode()
    monkeypatch.setattr(offline,'docker_for_target',lambda *_args, **_kwargs: Docker())
    for index,row in enumerate(generator.eval_dataloader):
        entry = entries[int(index in missing_indices)]
        row[2][0].update(source='SWE-bench_Verified', docker_image=entry['spec']['source_image_ref'],
                         base_commit=entry['spec']['base_commit'],cwd='/testbed')
    return present, calls, entries


def test_missing_images_excluded_before_fast_cutoff_and_requeried(tmp_path,monkeypatch):
    gen,events = scheduler(monkeypatch)
    present,calls,entries = configure(tmp_path,monkeypatch,gen,{0,499})
    actor=evaluator(tmp_path,gen)
    original=actor.eval_dataloader
    metrics=actor._run_eval()
    assert metrics['eval_num_samples']==498
    assert metrics['eval_verified_pass1']==494/498
    assert metrics['eval_offline_skipped_prompts']==2
    assert len(events.calls)==498
    assert not {0,499} & {c['index'] for c in events.calls}
    assert len(calls)==2
    assert actor.eval_dataloader is gen.eval_dataloader is original
    report=json.loads(next((tmp_path/'eval/fast').glob('*.json')).read_text())
    skipped=report['seed_results'][0]['scheduling']['offline_images']['skipped']
    assert [s['task_id'] for s in skipped]==['t0','t499']
    present[entries[1]['key']]='sha256:'+'c'*64
    events.state['epoch']+=1
    again=actor._run_eval()
    assert again['eval_num_samples']==500 and again['eval_offline_skipped_prompts']==0
    assert len(calls)==4  # Fresh lookup each evaluation, not stale negative caching.


def test_final_three_seeds_skip_same_tasks_and_do_not_claim_full_coverage(tmp_path,monkeypatch):
    gen,events,cancelled,_=seed_scheduler(monkeypatch)
    configure(tmp_path,monkeypatch,gen,{2})
    actor=seed_evaluator(tmp_path,gen)
    metrics=actor.run_final_eval(2)
    assert metrics['eval_num_samples']==2
    assert metrics['eval_offline_skipped_prompts']==1
    dispatched=[ref for action,ref in events if action=='dispatch']
    assert len(dispatched)==6 and all(ref[0]!='p2' for ref in dispatched)
    result=json.loads((tmp_path/'final/metrics.json').read_text())
    assert result['expected_evaluations']==9 and not result['coverage_complete']
    assert result['offline_images']['skipped_prompts']==1
    for seed in (42,43,44):
        row=json.loads((tmp_path/f'final/seed-{seed}/metrics.json').read_text())
        assert not row['coverage_complete'] and row['scheduling']['offline_images']['skipped_prompts']==1
    assert not cancelled


def test_all_images_missing_records_skip_without_a_zero_pass_rate(tmp_path,monkeypatch):
    gen,events=scheduler(monkeypatch,size=3)
    present,_,_=configure(tmp_path,monkeypatch,gen,{0,1,2})
    present.clear()
    actor=evaluator(tmp_path,gen)
    metrics=actor.run_final_eval(2)
    assert metrics['eval_num_samples']==0 and metrics['eval_offline_skipped_prompts']==3
    assert not any('pass1' in k for k in metrics)
    assert not events.calls
    result=json.loads((tmp_path/'final/metrics.json').read_text())
    assert result['status']=='skipped' and not result['coverage_complete']
