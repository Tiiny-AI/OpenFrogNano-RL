"""Finalization ordering and artifacts, using local substitutes for Ray/model/services."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import ray
import torch

from molt.cli.train_rl_ray import run_training_and_finalize
from molt.trainer.algorithm.experience import Experience
from molt.trainer.rl_trainer import GenerateSamplesActor, RLTrainer, TrainingActor


@pytest.fixture(autouse=True)
def local_ray(monkeypatch):
    monkeypatch.setattr(ray, 'get', lambda value, **_: value)
    monkeypatch.setattr(ray, 'init', lambda **_: pytest.fail('No real Ray initialization allowed'))


def remote(callback):
    return SimpleNamespace(remote=callback)


@pytest.mark.parametrize('failure', [None, 'train', 'export', 'eval'])
def test_export_precedes_final_eval_and_logger_close(tmp_path, failure):
    events = []
    model = tmp_path / 'model.safetensors'

    def phase(name):
        events.append(name)
        if name == failure:
            raise RuntimeError(name)
        if name == 'export':
            model.write_text('final weights')
        if name == 'eval':
            assert model.exists()

    controller = SimpleNamespace(fit=remote(lambda: phase('train')),
                                 run_final_eval=remote(lambda: phase('eval')),
                                 close_loggers=remote(lambda: phase('close')))
    actor = SimpleNamespace(async_export_hf_model=lambda: phase('export'))
    args = SimpleNamespace(ckpt=SimpleNamespace(disable_final_save=False),
                           eval=SimpleNamespace(eval_at_end=True))
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            run_training_and_finalize(controller, actor, args)
    else:
        run_training_and_finalize(controller, actor, args)
    expected = ['train', 'export', 'eval']
    if failure:
        expected = expected[:expected.index(failure) + 1]
    assert events == [*expected, 'close']
    assert model.exists() == (failure not in ['train', 'export'])


def test_cleanup_error_preserves_final_eval_failure():
    def fail(message):
        raise RuntimeError(message)

    controller = SimpleNamespace(fit=remote(lambda: None), run_final_eval=remote(lambda: fail('eval-error')),
                                 close_loggers=remote(lambda: fail('close-error')))
    args = SimpleNamespace(ckpt=SimpleNamespace(disable_final_save=False), eval=SimpleNamespace(eval_at_end=True))
    with pytest.raises(RuntimeError, match='eval-error'):
        run_training_and_finalize(controller, SimpleNamespace(async_export_hf_model=lambda: None), args)


def test_final_eval_opt_in_preserves_export_only_flow():
    events = []
    controller = SimpleNamespace(fit=remote(lambda: events.append('train')),
                                 close_loggers=remote(lambda: events.append('close')))
    args = SimpleNamespace(ckpt=SimpleNamespace(disable_final_save=False), eval=SimpleNamespace())
    run_training_and_finalize(controller, SimpleNamespace(async_export_hf_model=lambda: events.append('export')), args)
    assert events == ['train', 'export', 'close']


def generator(tmp_path, *, failure=None, dropped=0):
    cls = GenerateSamplesActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor.args = SimpleNamespace(
        ckpt=SimpleNamespace(output_dir=str(tmp_path / 'hf')),
        eval=SimpleNamespace(dataset='verified.jsonl', final_output_dir=str(tmp_path / 'eval/final'),
                             n_samples_per_prompt=1, temperature=None, top_p=None, max_new_tokens=8192))
    actor.generate_kwargs = dict(n_samples_per_prompt=8, temperature=1.0, top_p=1.0, max_new_tokens=1024)
    actor.eval_dataloader = [(['verified'], ['p'], [None], [None], [None])] * (1 + dropped)
    sample = Experience(prompts=['p'], group_ids=['group'], rollout_ids=['rollout'],
                        rewards=torch.tensor([1.]), scores=torch.tensor([1.]),
                        response_length=torch.tensor([2]), truncated=torch.tensor([False]),
                        heavy_ref={'sequences': torch.tensor([[1, 2, 3]])})
    captured = []

    def generate(**kwargs):
        captured.append(kwargs)
        if failure:
            raise RuntimeError('grader unavailable')
        actor.samples_generator.last_eval_summary = dict(dispatched=1+dropped, completed=1+dropped,
            valid_groups=1, dropped_groups=dropped, usable_samples=1, drops={'infra': dropped})
        return [sample]

    actor.samples_generator = SimpleNamespace(generate_eval_samples=generate, last_eval_summary={'stale': True})
    return actor, sample, captured


@pytest.mark.parametrize('step,dropped', [(0, 0), (7, 0), (10, 1)])
def test_final_eval_saves_actual_step_materialized_samples_and_coverage(tmp_path, step, dropped):
    actor, original, captured = generator(tmp_path, dropped=dropped)
    # A periodic evaluation at the same step does not replace stable final eval.
    actor._last_eval_step = step
    metrics = actor.run_final_eval(step)
    output = tmp_path / 'eval/final'
    document = json.loads((output / 'metrics.json').read_text())
    assert document['status'] == 'completed' and document['global_step'] == step
    assert document['metrics'] == metrics and document['coverage_complete'] == (dropped == 0)
    assert document['scheduling']['dropped_groups'] == dropped
    assert document['model_path'] == str(tmp_path / 'hf')
    samples = torch.load(output / 'samples.pt', weights_only=False)
    assert len(samples) == 1 and samples[0].heavy_ref is None
    assert samples[0].sequences.tolist() == [[1, 2, 3]]
    assert original.sequences is None and original.heavy_ref is not None
    assert captured == [dict(n_samples_per_prompt=1, temperature=1.0, top_p=1.0, max_new_tokens=8192)]
    assert document['sampling'] == {**captured[0], 'presence_penalty': None}
    assert output.stat().st_mode & 0o7777 == 0o2775
    for name in ['metrics.json', 'samples.pt']:
        assert (output / name).stat().st_gid == 100
        assert (output / name).stat().st_mode & 0o777 == 0o664


def test_final_eval_failure_has_durable_receipt(tmp_path):
    actor, _, _ = generator(tmp_path, failure=True)
    with pytest.raises(RuntimeError, match='grader unavailable'):
        actor.run_final_eval(7)
    document = json.loads((tmp_path / 'eval/final/metrics.json').read_text())
    assert document['status'] == 'failed' and document['global_step'] == 7
    assert document['error']['message'] == 'grader unavailable'
    assert document['scheduling'] is None  # No previous baseline counts reused.
    assert not (tmp_path / 'eval/final/samples.pt').exists()


def test_final_eval_samples_write_failure_propagates(tmp_path, monkeypatch):
    from molt.trainer import final_eval
    actor, _, _ = generator(tmp_path)

    def disk_full(*_):
        raise OSError('disk full')

    monkeypatch.setattr(final_eval, 'write_samples', disk_full)
    with pytest.raises(OSError, match='disk full'):
        actor.run_final_eval(7)
    assert json.loads((tmp_path / 'eval/final/metrics.json').read_text())['status'] == 'failed'


def test_final_metrics_write_failure_preserves_error_and_samples(tmp_path, monkeypatch):
    from molt.trainer import final_eval
    actor, _, _ = generator(tmp_path)
    original = final_eval.write_json

    def fail_completed(path, document):
        if document['status'] == 'completed':
            raise OSError('metrics commit failed')
        original(path, document)

    monkeypatch.setattr(final_eval, 'write_json', fail_completed)
    with pytest.raises(OSError, match='metrics commit failed'):
        actor.run_final_eval(7)
    assert json.loads((tmp_path / 'eval/final/metrics.json').read_text())['status'] == 'failed'
    assert (tmp_path / 'eval/final/samples.pt').exists()


def test_empty_final_eval_is_not_success(tmp_path):
    actor, _, _ = generator(tmp_path)
    actor.samples_generator.generate_eval_samples = lambda **_: []
    with pytest.raises(RuntimeError, match='no usable samples'):
        actor.run_final_eval(0)
    assert json.loads((tmp_path / 'eval/final/metrics.json').read_text())['status'] == 'failed'
    assert torch.load(tmp_path / 'eval/final/samples.pt', weights_only=False) == []


def test_final_eval_does_not_overwrite_an_existing_attempt(tmp_path):
    actor, _, _ = generator(tmp_path)
    actor.run_final_eval(7)
    before = (tmp_path / 'eval/final/metrics.json').read_bytes()
    with pytest.raises(FileExistsError):
        actor.run_final_eval(7)
    assert (tmp_path / 'eval/final/metrics.json').read_bytes() == before


def test_training_fit_retains_logger_and_returns_actual_step():
    cls = TrainingActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    events = []
    actor.rollout_queue = SimpleNamespace(get=lambda **_: 'done')
    actor.wandb_logger = SimpleNamespace(close=lambda: events.append('closed'),
                                         log_eval=lambda step, metrics: events.append((step, metrics)))
    actor.tensorboard_logger = None
    assert actor.fit(global_step=7) == 7
    assert not events
    actor.log_final_eval(7, {'pass1': 1.})
    actor.close_loggers()
    actor.close_loggers()
    assert events == [(7, {'pass1': 1., 'final': 1.}), 'closed']


def test_controller_final_eval_uses_drained_actual_step():
    cls = RLTrainer.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    events = []
    actor.generator_actor = SimpleNamespace(run_final_eval=remote(lambda step: events.append(('eval', step)) or {'p': 1}))
    actor.trainer_actor = SimpleNamespace(log_final_eval=remote(lambda *args: events.append(('log', *args))))
    with pytest.raises(RuntimeError, match='drained'):
        actor.run_final_eval()
    actor._final_global_step = 7
    assert actor.run_final_eval() == {'p': 1}
    assert events == [('eval', 7), ('log', 7, {'p': 1})]


def test_unused_partial_rollouts_finish_before_finalization(tmp_path, monkeypatch):
    actor, _, _ = generator(tmp_path)
    actor.samples_generator._inflight_rollouts = ['done', 'failed', 'done']
    actor.samples_generator._finished_samples = [object()]
    observed = []

    def wait(refs, **_):
        observed.append(list(refs))
        return refs[:1], refs[1:]

    def get(ref):
        if ref == 'failed':
            raise RuntimeError('unused rollout failed')

    monkeypatch.setattr(ray, 'wait', wait)
    monkeypatch.setattr(ray, 'get', get)
    assert actor.drain_training_rollouts() == {'drained_groups': 3, 'failed_groups': 1}
    assert len(observed) == 3
    assert not actor.samples_generator._inflight_rollouts
    assert not actor.samples_generator._finished_samples


def test_controller_waits_for_both_loops_and_drains_before_export_boundary():
    cls = RLTrainer.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor.args = SimpleNamespace(ckpt=SimpleNamespace(reset_dataloader_state=False),
                                 eval=SimpleNamespace(eval_at_end=True))
    events = []
    actor.trainer_actor = SimpleNamespace(
        load_checkpoint_states_or_default=remote(lambda: {}),
        restore_best_metric_tracker=remote(lambda state: None),
        fit=remote(lambda **_: events.append('last-update-and-refit') or 7))
    actor.generator_actor = SimpleNamespace(
        fit=remote(lambda **_: events.append('producer-done')),
        drain_training_rollouts=remote(lambda: events.append('drained')))
    actor.fit()
    assert actor._final_global_step == 7
    assert events == ['producer-done', 'last-update-and-refit', 'drained']
