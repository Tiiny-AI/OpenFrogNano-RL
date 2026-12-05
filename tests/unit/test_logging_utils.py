"""W&B authentication, redaction and metric-axis regression coverage."""
import argparse
import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from molt.cli.common_args import add_logger_args
from molt.utils.logging_utils import WandbLogger, wandb_config


def args(key=None):
    return SimpleNamespace(logger=SimpleNamespace(wandb=SimpleNamespace(
        enable=True, key=key, org=None, project='test', group=None, run_name='test',
    )))


def test_enable_without_cli_secret():
    parser = argparse.ArgumentParser()
    add_logger_args(parser, 'test', 'test')
    parsed = vars(parser.parse_args(['--logger.wandb.enable']))
    assert parsed['logger.wandb.enable'] is True
    assert parsed['logger.wandb.key'] is None


@pytest.mark.parametrize('mode,key,login', [
    ('online', None, False), ('online', 'legacy-secret', True),
    ('offline', 'legacy-secret', False), ('disabled', 'legacy-secret', False),
])
def test_auth_and_eval_axis(monkeypatch, mode, key, login):
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, 'wandb', sdk)
    monkeypatch.setenv('WANDB_MODE', mode)
    config = args(key)
    logger = WandbLogger(config)
    assert sdk.login.called is login
    assert sdk.init.call_args.kwargs['config']['logger']['wandb']['key'] == '[REDACTED]'
    assert config.logger.wandb.key == key
    sdk.define_metric.assert_any_call('eval/*', step_metric='eval/global_step', step_sync=True)
    logger.log_eval(5, {'reward': 0.7, 'missing': None})
    sdk.log.assert_called_with({'eval/reward': 0.7, 'eval/global_step': 5})
    logger.close()
    sdk.finish.assert_called_once()


def test_nested_redaction_does_not_mutate():
    original = {'items': [SimpleNamespace(api_key='secret', token='token', batch_size=8)]}
    assert wandb_config(original) == {
        'items': [{'api_key': '[REDACTED]', 'token': '[REDACTED]', 'batch_size': 8}]
    }
    assert original['items'][0].api_key == 'secret'


class SampleTable:
    def __init__(self, columns, data=None):
        self.columns = columns
        self.data = [] if data is None else data

    def add_data(self, *row):
        self.data.append(list(row))


def sample_logger(monkeypatch):
    sdk = MagicMock()
    sdk.Table.side_effect = SampleTable
    monkeypatch.setitem(sys.modules, 'wandb', sdk)
    return WandbLogger(args()), sdk


@pytest.mark.parametrize('failure_stage', ['construct', 'add_row', 'upload'])
def test_sample_failure_preserves_training_metrics_and_disables_retries(monkeypatch, caplog, failure_stage):
    monkeypatch.setattr(logging.getLogger('molt'), 'propagate', True)
    logger, sdk = sample_logger(monkeypatch)
    previous = logger.samples_table
    failure = RuntimeError('sensitive request details must not be logged')
    if failure_stage == 'construct':
        sdk.Table.side_effect = failure
    elif failure_stage == 'add_row':
        monkeypatch.setattr(SampleTable, 'add_data', MagicMock(side_effect=failure))
    else:
        def upload(data):
            if 'train/generated_samples' in data:
                raise failure
        sdk.log.side_effect = upload
    payload = {'generated_samples': ('text', 1.0), 'loss': 0.25, 'missing': None}
    logger.log_train(1, payload)
    sdk.log.assert_called_with({'train/loss': 0.25, 'train/global_step': 1})
    assert logger.samples_table is previous
    assert previous.data == []
    assert 'generated_samples' in payload
    assert 'will retry sample upload' in caplog.text
    assert 'sensitive request details' not in caplog.text
    logger.log_train(2, payload)
    logger.log_train(3, payload)
    assert logger._samples_upload_disabled
    assert 'disabling sample table uploads' in caplog.text
    table_calls = sdk.Table.call_count
    logger.log_train(4, payload)
    assert sdk.Table.call_count == table_calls
    sdk.log.assert_called_with({'train/loss': 0.25, 'train/global_step': 4})
    logger.log_eval(2, {'reward': 0.5})
    sdk.log.assert_called_with({'eval/reward': 0.5, 'eval/global_step': 2})


def test_successful_sample_upload_keeps_history(monkeypatch):
    logger, sdk = sample_logger(monkeypatch)
    logger.log_train(1, {'generated_samples': ('first', 1.0)})
    first = logger.samples_table
    logger.log_train(2, {'generated_samples': ('second', 0.0)})
    assert first.data == [[1, 'first', 1.0]]
    assert logger.samples_table.data == [[1, 'first', 1.0], [2, 'second', 0.0]]
    assert not logger._samples_upload_disabled


def test_sample_upload_does_not_swallow_user_interrupt(monkeypatch):
    logger, sdk = sample_logger(monkeypatch)
    sdk.log.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        logger.log_train(1, {'generated_samples': ('text', 1.0)})


def test_scalar_failure_is_not_misclassified_as_sample_failure(monkeypatch):
    logger, sdk = sample_logger(monkeypatch)
    sdk.log.side_effect = RuntimeError('scalar failure')
    with pytest.raises(RuntimeError, match='scalar failure'):
        logger.log_train(1, {'loss': 0.25})
    assert not logger._samples_upload_disabled


def test_sample_upload_success_resets_consecutive_failure_count(monkeypatch):
    logger, sdk = sample_logger(monkeypatch)
    attempts = []
    def upload(data):
        if 'train/generated_samples' in data:
            attempts.append(data)
            if len(attempts) in (1, 2, 4, 5):
                raise RuntimeError('temporary outage')
    sdk.log.side_effect = upload
    for step in range(1, 7):
        logger.log_train(step, {'generated_samples': ('text', 1.0), 'loss': 0.2})
    assert len(attempts) == 6
    assert logger._samples_upload_failures == 0
    assert not logger._samples_upload_disabled
    assert [row[0] for row in logger.samples_table.data] == [3, 6]
