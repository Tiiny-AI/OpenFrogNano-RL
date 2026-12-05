"""Optional per-rollout archive. Never part of Result, Experience or Ray messages."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import grp
import json
import logging
import os
from pathlib import Path
import re
import socket
import time

import torch

logger = logging.getLogger(__name__)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class ArchiveWriter:
    """One lazy executor per runner; acquire before making any large snapshots."""

    def __init__(self):
        self.gate = asyncio.Semaphore(1)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trajectory-archive")
        self.successes = self.failures = 0
        self.last_warning = float('-inf')

    def warn(self, rollout_id, path, exc):
        self.failures += 1
        now = time.monotonic()
        if now - self.last_warning >= 30:
            self.last_warning = now
            try:
                logger.warning("trajectory_archive error rollout_id=%s path=%s type=%s failures=%d",
                               rollout_id, path, type(exc).__name__, self.failures)
            except Exception:
                pass

    async def save(self, archive, session, result, error, finished_at, elapsed):
        queued = time.monotonic()
        await self.gate.acquire()
        locked = False
        try:
            # An outstanding model callback may still own the session after an HTTP
            # timeout. Do not wait for it or race its mutable lists on a worker thread.
            stable = session is not None and not session.lock.locked()
            if stable:
                await session.lock.acquire()
                locked = True
            future = asyncio.get_running_loop().run_in_executor(
                self.pool, archive.write, session if stable else None, result, error,
                finished_at, elapsed, time.monotonic() - queued,
            )
        except BaseException:
            if locked:
                session.lock.release()
            self.gate.release()
            raise

        def release(done):
            # On cancellation an already-running file write cannot be stopped.
            # Keep both permits until it finishes, bounding outstanding work to one.
            if locked:
                session.lock.release()
            self.gate.release()
            try:
                done.result()
            except Exception as exc:
                self.warn(archive.rollout_id, archive.path, exc)

        future.add_done_callback(release)
        try:
            await asyncio.shield(future)
        except Exception:
            # The completion callback logs each writer failure once. Cancellation
            # is a BaseException and deliberately propagates to the caller.
            pass


class TrajectoryArchive:
    def __init__(self, root, context, session_id, model_name, tokenizer, sampling, started_at, started):
        self.root = Path(root)
        context = context or {}
        self.rollout_id = context.get('rollout_id') or session_id
        if not self.root.is_absolute():
            raise ValueError('MOLT_TRAJECTORY_DIR must be absolute')
        if not isinstance(self.rollout_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', self.rollout_id):
            raise ValueError('unsafe rollout_id')
        self.path = self.root / self.rollout_id
        self.group_id = context.get('group_id')
        self.eval_seed = context.get('eval_seed')
        self.eval_attempt = context.get('eval_attempt')
        self.eval_job_id = context.get('eval_job_id')
        self.session_id = session_id
        self.started_at, self.started = started_at, started
        self.model_name = model_name
        self.tokenizer_name = getattr(tokenizer, 'name_or_path', None)
        self.sampling = sampling
        self.logical_task_id = self.hermes_task_id = None
        self.response = self.body = None
        self.hermes_expected = False
        self.artifacts = {}
        self.writer = None

    def register_task(self, logical_task_id, hermes_task_id):
        self.hermes_expected = True
        self.logical_task_id = logical_task_id
        self.hermes_task_id = hermes_task_id

    def capture_http(self, response):
        # Hold an existing response reference only. Parsing fallback and JSON
        # serialization happen in the writer; no headers or request payload saved.
        self.response = response

    def capture_body(self, body):
        self.body = body

    def artifact(self, name, path):
        self.artifacts[name] = path

    @staticmethod
    def tensor(value, dtype):
        if isinstance(value, torch.Tensor) and value.device.type != 'cpu':
            raise ValueError('archive refuses GPU synchronization')
        return torch.as_tensor(value, dtype=dtype, device='cpu').clone()

    def tokens(self, session):
        if session is None:
            raise ValueError('session unavailable or model callback still active')
        segments = []
        # _build_sampling_params only overrides temperature/top_p/max_tokens;
        # all turns inherit this same logprobs setting. Extraction raises if
        # requested action probabilities are absent, so committed actions are valid.
        requested = getattr(session.sampling_params, 'logprobs', None) is not None
        for index, traj in enumerate(session.trajectories):
            ids = self.tensor(traj.observation_tokens, torch.int64)
            ranges = self.tensor(traj.action_ranges, torch.int64).reshape(-1, 2)
            available = requested and traj.rollout_log_probs is not None and len(traj.rollout_log_probs) == len(ids)
            segments.append({
                'segment_index': index, 'token_ids': ids, 'action_ranges': ranges,
                'off_policy_action_lens': self.tensor(traj.off_policy_action_lens, torch.int64),
                'truncated': bool(traj.truncated), 'logprobs_available': available,
                'rollout_log_probs': self.tensor(traj.rollout_log_probs, torch.float32) if available else None,
            })
        return {'schema_version': 1, 'rollout_id': self.rollout_id, 'session_id': self.session_id,
                'logprobs_alignment': 'token positions; only action_ranges are valid; rollout, not recomputed policy',
                'segments': segments}

    def atomic(self, name, write):
        path = self.path / name
        temp = self.path / ('.' + name + '.tmp')
        try:
            with temp.open('xb') as stream:
                write(stream)
            # fuse.pfs may not inherit setgid. Touch only this archive's NEW files.
            os.chown(temp, -1, grp.getgrnam('users').gr_gid)
            temp.chmod(0o664)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @staticmethod
    def scalar(value):
        if isinstance(value, torch.Tensor):
            if value.device.type != 'cpu' or value.numel() != 1:
                return None
            return value.item()
        return value if value is None or type(value) in (int, float, bool, str) else None

    def write(self, session, result, error, finished_at, elapsed, queue_wait):
        start = time.monotonic()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path.mkdir()  # Never overwrite an existing rollout, including partial archives.
        os.chown(self.path, -1, grp.getgrnam('users').gr_gid)
        self.path.chmod(0o2775)
        saved, tokens_error, count = False, None, 0
        try:
            tokens = self.tokens(session)
            count = len(tokens['segments'])
            self.atomic('tokens.pt', lambda stream: torch.save(tokens, stream))
            saved = True
        except Exception as exc:
            tokens_error = type(exc).__name__
            self.writer.warn(self.rollout_id, self.path, exc)
        body, http, response_complete = self.body, None, not self.hermes_expected
        if self.response is not None:
            http = {'status_code': self.response.status_code}
            if body is None:
                try:
                    body = self.response.json()
                except Exception:
                    http['response_text_excerpt'] = self.response.text[:4096]
                    http['response_text_is_complete'] = False
            response_complete = body is not None
        elif body is not None:
            response_complete = True
        info = result.info if result is not None and isinstance(result.info, dict) else {}
        end_reason = info.get('hermes/end_reason')
        if end_reason is None and isinstance(body, dict):
            results = body.get('results')
            if isinstance(results, list) and len(results) == 1 and isinstance(results[0], dict):
                end_reason = results[0].get('end_reason')
        document = {
            'schema_version': 1, 'group_id': self.group_id, 'rollout_id': self.rollout_id,
            'session_id': self.session_id, 'logical_task_id': self.logical_task_id,
            'hermes_task_id': self.hermes_task_id, 'started_at': self.started_at,
            'finished_at': finished_at, 'rollout_elapsed_s': elapsed,
            'writer': {'hostname': socket.gethostname(), 'pid': os.getpid()},
            'model': {'name': self.model_name, 'tokenizer_name_or_path': self.tokenizer_name},
            'sampling': {
                **{k: self.scalar(getattr(self.sampling, k, None))
                   for k in ('temperature', 'top_p', 'max_tokens', 'seed')},
                **({'presence_penalty': self.scalar(self.sampling.presence_penalty)}
                   if getattr(self.sampling, 'presence_penalty', 0) else {}),
            },
            'eval_seed': self.eval_seed, 'eval_attempt': self.eval_attempt,
            'outcome': {
                'status': 'cancelled' if isinstance(error, asyncio.CancelledError) else 'error' if error is not None else 'returned',
                'reward': self.scalar(result.reward) if result is not None else None,
                'score': self.scalar(result.score) if result is not None else None,
                'terminated': result.terminated if result is not None else None,
                'truncated': result.truncated if result is not None else None, 'end_reason': end_reason,
            },
            'error': {'type': type(error).__name__, 'message': str(error)[:4096]} if error is not None else None,
            'hermes_response': body, 'hermes_http': http,
            'artifacts': {k: os.path.relpath(v, self.root.parent) for k, v in self.artifacts.items() if v is not None},
            'artifacts_relative_to': 'run_dir (parent of trajectory root)',
            'archive': {'tokens_file': 'tokens.pt', 'segment_count': count, 'tokens_saved': saved,
                        'tokens_error': tokens_error, 'capture_complete': saved and response_complete,
                        'training_disposition': 'unknown', 'queue_wait_s': queue_wait},
        }
        # No default=str: reject unknown objects rather than leaking arbitrary state.
        if self.eval_job_id is not None:
            document['eval_job_id'] = self.eval_job_id
        self.atomic('result.json', lambda stream: stream.write(json.dumps(document, ensure_ascii=False, allow_nan=False).encode()))
        self.writer.successes += int(saved)
        logger.info('trajectory_archive saved rollout_id=%s queue_wait_s=%.6f write_s=%.6f bytes=%d successes=%d failures=%d',
                    self.rollout_id, queue_wait, time.monotonic() - start,
                    sum(p.stat().st_size for p in self.path.iterdir() if p.is_file()),
                    self.writer.successes, self.writer.failures)
