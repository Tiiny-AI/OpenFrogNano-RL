"""Cancellation protocol with in-memory services and owned fake subprocesses."""
import io
import json
import threading
from types import SimpleNamespace as NS

import pytest

from molt.integrations.eval_control import CancelledEvaluation, install_hermes_control, install_scorer_control


def identity():
    return dict(molt_eval_job='step10-attempt1', molt_eval_session='session1', molt_eval_task='task--session1')


def handler_class():
    class Handler:
        def __init__(self, payload, path='/v1/molt_eval/cancel'):
            body = json.dumps(payload).encode()
            self.path, self.headers, self.rfile = path, {'Content-Length': str(len(body))}, io.BytesIO(body)
            self.replies = []
        def _authorized(self):
            return True
        def do_POST(self):
            return self._send_json(200, {'legacy': True})
        def do_GET(self):
            return self._send_json(200, {'legacy': True})
        def _send_json(self, status, value):
            self.replies.append((status, value))
        send_json = _send_json
    return Handler


def hermes_fixture():
    module = NS(_TrajectoryRequestHandler=handler_class())
    active, tools, legacy = {}, [], []
    def register(task, task_id):
        active[task_id] = object()
    module._register_task_environment = register
    module.handle_function_call = lambda *a, **kw: tools.append(kw['task_id'])
    def run(payload):
        if not payload.get('molt_eval_job'):
            legacy.append(payload)
            return 'legacy'
        task_id = payload['molt_eval_task']
        module._register_task_environment({}, task_id)
        module.handle_function_call('terminal', {}, task_id=task_id)
        return 'done'
    module._run_rollouts = run
    cleaned = []
    def cleanup(task_id, **kwargs):
        cleaned.append((task_id, kwargs))
        active.pop(task_id, None)
        return True
    terminal = NS(cleanup_vm=cleanup, get_active_env=active.get)
    registry = install_hermes_control(module, terminal=terminal)
    payload = dict(**identity(), runner='xml_tool_call', terminal_env='docker',
                   tasks=[{'task_id': 'task--session1', 'rollout_id': 'task--session1'}])
    return module, registry, payload, active, cleaned, tools, legacy


def test_hermes_cancel_before_arrival_prevents_any_future_tool_or_environment():
    module, registry, payload, active, cleaned, tools, legacy = hermes_fixture()
    cancel = module._TrajectoryRequestHandler(identity())
    cancel.do_POST()
    assert cancel.replies[-1][0] == 200
    assert cancel.replies[-1][1]['clean'] is True
    with pytest.raises(CancelledEvaluation):
        module._run_rollouts(payload)
    assert not active and not tools
    assert cleaned[0][0] == 'task--session1'
    assert module._run_rollouts({'tasks': ['unrelated training']}) == 'legacy'
    assert len(legacy) == 1


def test_completed_hermes_cleanup_is_idempotent_and_scope_is_exact():
    module, registry, payload, active, cleaned, tools, legacy = hermes_fixture()
    assert module._run_rollouts(payload) == 'done'
    active['external-task'] = object()
    for _ in range(2):
        cancel = module._TrajectoryRequestHandler(identity())
        cancel.do_POST()
        assert cancel.replies[-1][1]['clean'] is True
    assert list(active) == ['external-task']
    with pytest.raises(CancelledEvaluation):
        module.handle_function_call('terminal', {}, task_id='task--session1')
    module.handle_function_call('terminal', {}, task_id='external-task')
    assert tools == ['task--session1', 'external-task']


def test_cancellation_does_not_acknowledge_an_unfinished_episode():
    module, registry, payload, active, cleaned, tools, legacy = hermes_fixture()
    registry.start(identity())  # Simulate an unresponsive remote episode.
    cancel = module._TrajectoryRequestHandler({**identity(), 'timeout': .1})
    cancel.do_POST()
    assert cancel.replies[-1][0] == 409
    assert cancel.replies[-1][1]['clean'] is False


def test_cancellation_authentication_and_identity_checks(monkeypatch):
    module, *_ = hermes_fixture()
    monkeypatch.setenv('MOLT_EVAL_CONTROL_TOKEN', 'secret')
    cancel = module._TrajectoryRequestHandler(identity())
    cancel.do_POST()
    assert cancel.replies[-1][0] == 401
    cancel = module._TrajectoryRequestHandler({**identity(), 'molt_eval_task': 'other-session'})
    cancel.headers['Authorization'] = 'Bearer secret'
    cancel.do_POST()
    assert cancel.replies[-1][0] == 409


def test_scorer_cancellation_fences_queued_subprocess_and_waits_for_cleanup():
    spawned = []
    class Processes:
        def Popen(self, *a, **kw):
            spawned.append(a)
            return NS(pid=123)
    module = NS(Handler=handler_class(), subprocess=Processes())
    entered, release = threading.Event(), threading.Event()
    class Scorer:
        def score(self, data):
            if not data.get('molt_eval_job'):
                return {'legacy': True}
            entered.set()
            assert release.wait(2)
            # A queued score that wakes after cancellation must not launch.
            try:
                module.subprocess.Popen(['harness'], start_new_session=True)
            except CancelledEvaluation:
                return {'status': 'infra_error', 'reason': 'cancelled'}
            return {'status': 'ok'}
    module.Scorer = Scorer
    registry = install_scorer_control(module)
    data = {**identity(), 'rollout_id': identity()['molt_eval_task']}
    thread = threading.Thread(target=lambda: Scorer().score(data))
    thread.start()
    assert entered.wait(2)
    record = registry.record(identity())
    # The cancellation endpoint sets this before waiting for native cleanup.
    record['cancelled'] = True
    release.set()
    cancel = module.Handler(identity())
    cancel.do_POST()
    thread.join(2)
    assert not thread.is_alive() and not spawned
    assert cancel.replies[-1][1]['clean'] is True
    assert Scorer().score({'rollout_id': 'external'}) == {'legacy': True}
