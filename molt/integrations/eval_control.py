"""Opt-in cancellation adapters for the existing Hermes and SWE score services.

Install in a NEW service process, after the existing service-specific setup:
``install_hermes_control(trajectory_server)`` or
``install_scorer_control(swe_reward_server)``. No global Docker/Ray cleanup.
Unmarked training requests keep their existing code path.
"""
import json
import os
import signal
import threading
import time
from urllib.parse import urlparse


class CancelledEvaluation(RuntimeError):
    pass


class Requests:
    def __init__(self):
        self.lock = threading.RLock()
        self.records = {}

    def record(self, data):
        job, session, task = (data.get(key) for key in ('molt_eval_job', 'molt_eval_session', 'molt_eval_task'))
        if not all(isinstance(value, str) and value for value in (job, session, task)):
            raise ValueError('Cancellation requires eval job, session and exact task identity')
        if not task.endswith('--' + session):
            raise ValueError('Eval task must be bound to its session')
        key = (job, session)
        with self.lock:
            old = self.records.get(key)
            if old is None:
                old = dict(job=job, session=session, task=task, lock=threading.RLock(),
                           cancelled=False, started=False, done=threading.Event(), processes=[], cleanup_error=None)
                self.records[key] = old
            if old['task'] != task:
                raise ValueError('Conflicting cancellation identity')
            return old

    def start(self, data):
        record = self.record(data)
        with record['lock']:
            if record['cancelled'] or record['started']:
                raise CancelledEvaluation('Cancelled or duplicate eval session')
            record['started'] = True
        return record


def _install_http(module, handler_class, requests, cancel, *, send_name):
    original_post, original_get = handler_class.do_POST, handler_class.do_GET
    def reply(handler, status, value):
        return getattr(handler, send_name)(status, value)
    def authorized(handler):
        token = os.environ.get('MOLT_EVAL_CONTROL_TOKEN')
        if token:
            return handler.headers.get('Authorization') == 'Bearer ' + token
        return not hasattr(handler, '_authorized') or handler._authorized()
    def post(handler):
        if urlparse(handler.path).path != '/v1/molt_eval/cancel':
            return original_post(handler)
        if not authorized(handler):
            return reply(handler, 401, {'error': 'unauthorized'})
        try:
            size = int(handler.headers.get('Content-Length', 0))
            if not 0 < size <= 16384:
                raise ValueError('Invalid cancellation payload size')
            data = json.loads(handler.rfile.read(size))
            record = requests.record(data)  # Tombstone also fences a not-yet-arrived request.
            with record['lock']:
                record['cancelled'] = True
            cancel(record, min(120., max(.1, float(data.get('timeout', 100.)))))
            return reply(handler, 200, {'clean': True, 'molt_eval_job': record['job'],
                                        'molt_eval_session': record['session']})
        except Exception as exc:
            return reply(handler, 409, {'clean': False, 'error': repr(exc)})
    def get(handler):
        if urlparse(handler.path).path == '/v1/molt_eval/capabilities':
            return reply(handler, 200, {'cancel_protocol': 1})
        return original_get(handler)
    handler_class.do_POST, handler_class.do_GET = post, get
    module._molt_eval_control_installed = True


def install_hermes_control(module, *, terminal=None):
    """Fence each marked task and acknowledge sandbox removal + episode exit."""
    if getattr(module, '_molt_eval_control_installed', False):
        raise RuntimeError('Eval control already installed')
    if terminal is None:
        from tools import terminal_tool as terminal
    requests = Requests()
    original_run = module._run_rollouts
    original_register = module._register_task_environment
    original_tool = module.handle_function_call
    original_cleanup = terminal.cleanup_vm
    by_task = {}

    def run(payload):
        if not payload.get('molt_eval_job'):
            return original_run(payload)
        tasks = payload.get('tasks', [])
        if (len(tasks) != 1 or tasks[0].get('task_id') != payload.get('molt_eval_task')
                or tasks[0].get('rollout_id') != payload.get('molt_eval_task')
                or payload.get('runner') not in ('xml_tool_call', 'openai_tool_call')
                or payload.get('terminal_env') != 'docker'):
            raise ValueError('Cancellable eval requires one session-bound XML/OpenAI Docker task')
        record = requests.start(payload)
        with requests.lock:
            by_task[record['task']] = record
        try:
            return original_run(payload)
        finally:
            record['done'].set()

    def register(prompt_data, task_id):
        record = by_task.get(task_id)
        if record is None:
            return original_register(prompt_data, task_id)
        # Registration clears Hermes' closed-environment fence. Serialize it with
        # cancellation so it cannot reopen a task after cleanup acknowledged.
        with record['lock']:
            if record['cancelled']:
                raise CancelledEvaluation('Eval task cancelled before environment registration')
            return original_register(prompt_data, task_id)

    def tool(*args, **kwargs):
        record = by_task.get(kwargs.get('task_id'))
        if record is not None and record['cancelled']:
            raise CancelledEvaluation('Eval task cancelled before tool execution')
        return original_tool(*args, **kwargs)

    def cleanup(task_id, **kwargs):
        record = by_task.get(task_id)
        try:
            result = original_cleanup(task_id, **kwargs)
            if record is not None and result is not True:
                record['cleanup_error'] = 'Hermes sandbox cleanup was not acknowledged'
            return result
        except BaseException as exc:
            if record is not None:
                record['cleanup_error'] = repr(exc)
            raise

    def cancel(record, timeout):
        deadline = time.monotonic() + timeout
        # force_remove + wait also fences late tool threads in Hermes. Do not use
        # Docker label matching or touch another task's containers.
        if terminal.cleanup_vm(record['task'], force_remove=True, wait=True) is not True:
            raise RuntimeError('Hermes did not acknowledge sandbox cleanup')
        if record['started'] and not record['done'].wait(max(0., deadline - time.monotonic())):
            raise TimeoutError('Cancelled Hermes episode has not exited')
        if terminal.get_active_env(record['task']) is not None:
            raise RuntimeError('Hermes environment still active')
        if record['cleanup_error']:
            # cleanup_vm removes its lookup entry before slow Docker cleanup.
            # A later empty lookup cannot erase a previous cleanup failure.
            raise RuntimeError(record['cleanup_error'])

    module._run_rollouts, module._register_task_environment = run, register
    module.handle_function_call = tool
    terminal.cleanup_vm = cleanup
    _install_http(module, module._TrajectoryRequestHandler, requests, cancel, send_name='_send_json')
    return requests


def install_scorer_control(module):
    """Cancel the exact scoring subprocess group and await native container cleanup."""
    if getattr(module, '_molt_eval_control_installed', False):
        raise RuntimeError('Eval control already installed')
    requests, current = Requests(), threading.local()
    original_score, subprocess_module = module.Scorer.score, module.subprocess

    def score(scorer, data):
        if not data.get('molt_eval_job'):
            return original_score(scorer, data)
        if data.get('rollout_id') != data.get('molt_eval_task'):
            raise ValueError('Scoring rollout/cancellation identity mismatch')
        record = requests.start(data)
        current.record = record
        try:
            result = original_score(scorer, data)
            record['cleanup_error'] = result.get('cleanup_error') or result.get('client_close_error')
            return result
        finally:
            current.record = None
            with record['lock']:
                record['processes'].clear()
                record['done'].set()

    class SubprocessProxy:
        def __getattr__(self, name):
            return getattr(subprocess_module, name)

        def Popen(self, *args, **kwargs):
            record = getattr(current, 'record', None)
            if record is None:
                return subprocess_module.Popen(*args, **kwargs)
            with record['lock']:
                if record['cancelled']:
                    raise CancelledEvaluation('Eval scoring cancelled before subprocess start')
                if not kwargs.get('start_new_session'):
                    raise RuntimeError('Cancellable scorer requires an owned subprocess session')
                process = subprocess_module.Popen(*args, **kwargs)
                record['processes'].append(process)
                return process

    def cancel(record, timeout):
        deadline = time.monotonic() + timeout
        with record['lock']:
            for process in record['processes']:
                if process.poll() is not None:
                    continue
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=min(2., max(.1, deadline - time.monotonic())))
                except subprocess_module.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=max(.1, deadline - time.monotonic()))
        if record['started'] and not record['done'].wait(max(0., deadline - time.monotonic())):
            raise TimeoutError('Cancelled scorer has not finished native cleanup')
        if record['cleanup_error']:
            raise RuntimeError(record['cleanup_error'])

    module.Scorer.score, module.subprocess = score, SubprocessProxy()
    _install_http(module, module.Handler, requests, cancel, send_name='send_json')
    return requests
