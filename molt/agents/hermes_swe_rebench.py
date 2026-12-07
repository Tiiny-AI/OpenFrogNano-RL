"""Hermes rollout -> patch -> synthetic grader or benchmark harness -> reward.

This agent calls the external scoring service over HTTP (`SWE_TRAIN_REWARD_SERVER_URL`
for SWE-rebench and `SWE_REWARD_SERVER_URL` for SWE-bench Verified); it does not import
the harness locally. When the training URL is unset, SWE-rebench retains the legacy
`SWE_REWARD_SERVER_URL` fallback.

Synthetic rows use SYNTHESISED_TASKS_ROOT, SYNTHESISED_GRADER_URL and optional
SYNTHESISED_DATASET (defaults to the root directory name). Make swe_grader available
on each runner's PYTHONPATH; no TaskPilot or Hermes adapter imports are required.
The native Hermes episode protocol remains unchanged. Verified reward and score
are zero on rollout-budget exhaustion, even when the patch passes the harness.
The unmodified harness result is retained separately as raw_score.
HERMES_TRAIN_SERVER_URL handles training tasks; HERMES_EVAL_SERVER_URL handles
SWE-bench Verified. Both execution hosts require preloaded images.
"""
from __future__ import annotations
import asyncio
import base64
import gzip
import grp
import hashlib
import io
import json
import os
from functools import lru_cache
from pathlib import Path
import re
import shlex
import time
import uuid

import httpx
from molt.agents import ChatAgent, ChatAgentRunner, ChatContext, Result
from molt.trainer.algorithm.frognano import strict_think_format_reward


_TIMEOUT_CODES = {'client_deadline', 'execution_timeout', 'environment_prepare_timeout',
                  'queue_timeout', 'score_timeout', 'test_timeout'}


def _wait_timeout_error(exc):
    """Recognize typed wait failures through client wrappers, not arbitrary error text."""
    seen, pending = set(), [exc]
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, (TimeoutError, httpx.TimeoutException)) or getattr(item, 'code', None) in _TIMEOUT_CODES:
            return True
        if isinstance(item, httpx.HTTPStatusError) and item.response.status_code in (408, 504):
            return True
        pending.extend(x for x in (getattr(item, '__cause__', None), getattr(item, 'reason', None))
                       if isinstance(x, BaseException))
    return False


def _reported_timeout(value):
    """Trusted service failure fields only; never inspect patch text or test output."""
    if not isinstance(value, dict):
        return False
    if value.get('wait_timeout') is True or value.get('timeout') is True or value.get('code') in _TIMEOUT_CODES:
        return True
    error = value.get('error')
    if isinstance(error, dict):
        return _reported_timeout(error)
    if isinstance(error, str):
        if re.match(r'^(?:APITimeoutError|ReadTimeout|ConnectTimeout|WriteTimeout|PoolTimeout|TimeoutError|TimeoutExpired)\b', error):
            return True
        if value.get('reason') == 'scoring_error' and error.startswith(('scoring deadline exceeded', 'scoring deadline expired')):
            return True
    return _reported_timeout(value.get('metadata'))


@lru_cache(maxsize=8)
def synthesised_rows(root):
    # Optional dependency: existing benchmark runs need no swe-grader import.
    from swe_grader.datasets import load_rows
    return load_rows(root)


def prepare_synthesised(task, prompt):
    from swe_grader.datasets import unwrap_initialization
    from swe_grader.patches import export_command
    root = os.environ['SYNTHESISED_TASKS_ROOT']
    expected = synthesised_rows(str(Path(root).resolve()))[task['task_id']]
    if task != expected['task'] or prompt != expected['prompt']:
        raise ValueError('Synthetic task differs from the configured published dataset')
    task = dict(task)
    init = unwrap_initialization(task['docker_init_command'])
    task['docker_init_command'] = ('set -e\ncd -- ' + shlex.quote(task['cwd']) +
        '\ngit reset --hard ' + shlex.quote(task['base_commit']) + '\ngit clean -fd\n' + init)
    task.update(patch_export={'command': export_command(task['base_commit'])}, preserve_image_home=True,
                container_cpu=int(os.environ.get('SYNTHESISED_CONTAINER_CPUS', '2')),
                container_memory=int(os.environ.get('SYNTHESISED_CONTAINER_MEMORY_MB', '4096')))
    return task


def refresh_benchmark_export(task):
    """Upgrade known inline exporters from existing JSONL without rewriting data."""
    command = task.get('patch_export', {}).get('command', '')
    words = shlex.split(command)
    if (len(words) < 3 or words[-2] != '-c'
            or not re.fullmatch(r'python[0-9.]*', words[-3])
            or 'FN_PATCH_GZIP_BASE64' not in words[-1]
            or not command.endswith(shlex.quote(words[-1]))):
        return task
    from swe_grader.patches import export_template
    base = 'refs/frognano/image-base' if task['source'] == 'SWE-bench_Verified' else task['base_commit']
    program = export_template(exclude_issue=True, stage_all=True).format(base=base)
    task = dict(task, patch_export=dict(task['patch_export']))
    task['patch_export']['command'] = command[:-len(shlex.quote(words[-1]))] + shlex.quote(program)
    return task


async def score_synthesised(iid, rollout_id, artifact, digest, timeout):
    from swe_grader.client import GraderClient
    root = Path(os.environ['SYNTHESISED_TASKS_ROOT']).resolve()
    request = dict(schema_version=1, dataset=os.environ.get('SYNTHESISED_DATASET', root.name),
                   task_id=iid, attempt_id=rollout_id, mode='patch',
                   patch_ref=dict(path=str((artifact / 'patch.diff').resolve()), sha256=digest),
                   execution=dict(timeout_s=int(os.environ.get('SYNTHESISED_GRADER_EXEC_TIMEOUT', '360')), cpus=int(os.environ.get('SYNTHESISED_GRADER_CPUS', '2')),
                                  memory_mb=int(os.environ.get('SYNTHESISED_GRADER_MEMORY_MB', '4096'))))
    client = GraderClient(os.environ['SYNTHESISED_GRADER_URL'], wait_timeout_s=timeout)
    # The standard-library client polls synchronously; leave the rollout loop free.
    job = await asyncio.to_thread(client.evaluate_dataset, request)
    report = job['report']
    if _reported_timeout(report):
        raise TimeoutError(f'synthetic grading timeout: {report.get("error")}')
    if job['state'] != 'completed' or type(report.get('success')) is not bool:
        raise RuntimeError(f'infra_error: synthetic grading failed: {report.get("error")}')
    grade = dict(job=job, request=request, reason=report['outcome'], reward=float(report['success']),
                 artifact_dir=str(Path(report['logs'][0]['path']).parent) if report['logs'] else None)
    return grade


def decode_patch(export):
    if not isinstance(export, dict) or export.get('status') != 'passed':
        raise RuntimeError(f'infra_error: patch export failed: {export}')
    fields = {}
    for line in export.get('output', '').splitlines():
        if line.startswith('FN_PATCH_') and '=' in line:
            key, value = line.split('=', 1)
            if key in fields:
                raise RuntimeError('infra_error: duplicate patch marker')
            fields[key] = value
    compressed = base64.b64decode(fields['FN_PATCH_GZIP_BASE64'], validate=True)
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        patch = stream.read()
    if len(patch) != int(fields['FN_PATCH_BYTES']) or hashlib.sha256(patch).hexdigest() != fields['FN_PATCH_SHA256']:
        raise RuntimeError('infra_error: patch checksum/size mismatch')
    return patch


class SWERebenchAgent(ChatAgent):
    @staticmethod
    async def validate_async_eval():
        urls = [os.environ.get('HERMES_EVAL_SERVER_URL', '').rstrip('/'),
                os.environ.get('SWE_REWARD_SERVER_URL', '').rstrip('/')]
        async with httpx.AsyncClient(trust_env=False) as client:
            for url in urls:
                if not url:
                    raise ValueError('Async Verified eval requires execution and score service URLs')
                response = await client.get(url + '/v1/molt_eval/capabilities', timeout=10)
                response.raise_for_status()
                if response.json().get('cancel_protocol') != 1:
                    raise RuntimeError('Install molt.integrations.eval_control in the independent eval services')

    async def cancel(self, ctx):
        control = getattr(self, '_eval_control', None)
        if control is None:
            return  # No remote work was submitted during local preparation.
        headers = {}
        if token := os.environ.get('MOLT_EVAL_CONTROL_TOKEN') or os.environ.get('HERMES_TRAJECTORY_SERVER_TOKEN'):
            headers['Authorization'] = 'Bearer ' + token
        async with httpx.AsyncClient(trust_env=False) as client:
            async def stop(url):
                response = await client.post(url + '/v1/molt_eval/cancel',
                    json={**control['identity'], 'timeout': 100.}, headers=headers, timeout=110.)
                response.raise_for_status()
                if response.json().get('clean') is not True:
                    raise RuntimeError('Remote evaluation cleanup was not acknowledged')
            await asyncio.gather(*(stop(url) for url in control['urls']))

    async def run(self, ctx: ChatContext) -> Result:
        archive = getattr(ctx, 'archive', None)
        root = Path(os.environ['SWE_ROLLOUT_ARTIFACT_ROOT'])
        artifact = root / ('rollout-' + uuid.uuid4().hex)
        artifact.mkdir(parents=True, mode=0o2775)
        shared_gid = grp.getgrnam('users').gr_gid
        os.chown(artifact, -1, shared_gid)
        artifact.chmod(0o2775)
        def save(name, value):
            path = artifact / name
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2))
            os.chown(path, -1, shared_gid)
            path.chmod(0o664)

        count_repeated_turns = None

        def save_reward(document):
            format_fields = {}
            if count_repeated_turns is not None:
                repeated_turns = count_repeated_turns()
                passed = document['raw_score'] == 1
                document['reward'] = strict_think_format_reward(passed, document['truncated'], repeated_turns)
                format_fields = {
                    'repeated_think_close_turns': repeated_turns,
                    'format_discount_applied': passed and repeated_turns > 0,
                }
            save('reward.json', {**document, **format_fields})
            if archive is not None:
                archive.artifact('reward', str(artifact / 'reward.json'))
            return {f'swe/{name}': value for name, value in format_fields.items()}

        phase = 'prepare'
        def timeout_result(stage, detail):
            document = dict(raw_score=None, score=0.0, reward=0.0, truncated=True,
                end_reason='time_limit', timeout_stage=stage, timeout_detail=detail,
                score_policy=score_policy, truncation_discount_applied=False, wait_timeout=True)
            format_info = save_reward(document)
            return Result(reward=0.0, score=0.0, terminated=False, truncated=True,
                info={'swe/wait_timeout': True, 'swe/timeout_stage': stage,
                      'swe/score_policy': score_policy, 'hermes/end_reason': 'time_limit',
                      'swe/instance_id': iid, 'swe/reason': 'wait_timeout',
                      'swe/artifact_dir': str(artifact), **format_info})
        try:
            task = dict(ctx.label)
            iid = task['task_id']
            synthesised = 'source' not in task
            verified = task.get('source') == 'SWE-bench_Verified'
            if not verified:
                count_repeated_turns = getattr(ctx, 'count_repeated_think_close_turns', None)
            score_policy = 'verified_budget_failure_v1' if verified else 'raw_task_score_v1'
            if synthesised:
                task = prepare_synthesised(task, ctx.prompt)
            if (
                (not synthesised and task.get('source') not in {'SWE-rebench', 'SWE-bench_Verified'})
                or not re.fullmatch('[0-9a-f]{40}', task.get('base_commit', ''))
            ):
                raise ValueError('SWE task requires a supported source and pinned base_commit')
            if not task.get('patch_export', {}).get('command') or not task.get('docker_init_command'):
                raise ValueError('Regenerate SWE task JSONL: missing patch_export or docker_init_command')
            if 'verifier' in task:
                raise ValueError('SWE reward comes from external scoring; remove legacy verifier')
            if not synthesised:
                task = refresh_benchmark_export(task)
            if not verified or os.environ.get('SWE_SANDBOX_WORKFLOW') or os.environ.get('SWE_SANDBOX_EVAL_CATALOG'):
                from swe_sandbox.consumer import attach_prepared
                from swe_sandbox.training_preparation import source_initialization
                task = await attach_prepared(task, evaluation=verified,
                    source_initialization=source_initialization(ctx.label) if not verified else None)
                save('prepared_environment.json', task['metadata']['prepared_environment'])
            # Execution-only metadata: never passed to the external grader.
            if policy := os.environ.get('SWE_SANDBOX_ROLLOUT_POLICY'):
                task['rollout_network_policy'] = policy
            endpoint_key = ('HERMES_EVAL_SERVER_URL' if task.get('source') == 'SWE-bench_Verified'
                            else 'HERMES_TRAIN_SERVER_URL')
            hermes_url = os.environ.get(endpoint_key, '').strip().rstrip('/')
            if not hermes_url:
                raise ValueError(f'{endpoint_key} must specify the execution host')
            if not synthesised:
                reward_key = ('SWE_TRAIN_REWARD_SERVER_URL'
                              if task['source'] == 'SWE-rebench'
                              and os.environ.get('SWE_TRAIN_REWARD_SERVER_URL', '').strip()
                              else 'SWE_REWARD_SERVER_URL')
                score_url = os.environ.get(reward_key, '').strip().rstrip('/')
                if not score_url:
                    raise ValueError(f'{reward_key} must specify the benchmark scoring host')
            task['task_id'] = f'{iid}--{ctx.session_id}'
            eval_identity = {}
            if getattr(ctx, 'eval_job_id', None):
                if task.get('source') != 'SWE-bench_Verified' or synthesised:
                    raise ValueError('This adapter currently supports async cancellation for Verified eval only')
                task['rollout_id'] = task['task_id']
                eval_identity = dict(molt_eval_job=ctx.eval_job_id, molt_eval_session=ctx.session_id,
                                     molt_eval_task=task['task_id'])
                self._eval_control = dict(identity=eval_identity, urls=[hermes_url, score_url])
            if os.environ.get('MOLT_WEAVE_ENABLE') == '1':
                # Correlation only: never send W&B credentials to the rollout service.
                run_id = os.environ.get('WANDB_RUN_ID')
                entity = os.environ.get('WANDB_ENTITY')
                project = os.environ.get('WANDB_PROJECT')
                metadata = dict(task.get('metadata') or {})
                metadata['weave_context'] = {
                    'wandb_run_id': run_id,
                    'wandb_run_path': f'{entity}/{project}/{run_id}' if all((entity, project, run_id)) else None,
                    'session_id': ctx.session_id,
                    'rollout_id': archive.rollout_id if archive is not None else ctx.session_id,
                    'group_id': archive.group_id if archive is not None else None,
                }
                task['metadata'] = metadata
            if archive is not None:
                archive.register_task(iid, task['task_id'])
                archive.artifact('adapter_dir', str(artifact))
            task.setdefault('prompt', ctx.prompt)
            save('task.json', task)
            payload = {'runner': 'xml_tool_call', 'task_contract': 'on_policy', 'reward_mode': 'none',
                'distribution': 'terminal_only', 'terminal_env': 'docker',
                'max_turns': (getattr(ctx, 'max_turns', None)
                              or int(os.environ.get('HERMES_TRAJECTORY_MAX_TURNS', '150'))),
                'tool_call_repair_attempts': 0,
                'request_timeout': float(os.environ.get('HERMES_REQUEST_TIMEOUT', '600')),
                'command_timeout': int(os.environ.get('HERMES_COMMAND_TIMEOUT', '300')),
                'tool_call_timeout': float(os.environ.get('HERMES_TOOL_CALL_TIMEOUT', '300')),
                'timeout_as_failure': True,
                'max_tokens': ctx.sampling_params.max_tokens, 'temperature': ctx.sampling_params.temperature,
                'top_p': ctx.sampling_params.top_p, 'model': ctx.model_name,
                'model_base_url': ctx.base_url, 'model_api_key': ctx.api_key, 'tasks': [task]}
            if not verified:
                payload['tool_timeout_as_failure'] = False
            payload.update(eval_identity)
            headers = {}
            if token := os.environ.get('HERMES_TRAJECTORY_SERVER_TOKEN'):
                headers['Authorization'] = f'Bearer {token}'
            async with httpx.AsyncClient(trust_env=False) as client:
                phase = 'hermes_wait'
                response = await client.post(hermes_url + '/v1/trajectory_rollouts',
                    json=payload, headers=headers, timeout=float(os.environ.get('HERMES_TRAJECTORY_CLIENT_TIMEOUT', '2700')))
                if archive is not None:
                    archive.capture_http(response)
                response.raise_for_status()
                body = response.json()
                if archive is not None:
                    archive.capture_body(body)
                else:
                    save('hermes.json', body)
                results = body.get('results', [])
                if len(results) != 1 or results[0].get('task_id') != task['task_id']:
                    raise RuntimeError('infra_error: Hermes task identity/count mismatch')
                result = results[0]
                if (task.get('rollout_network_policy') and result.get('metadata', {}).get(
                        'rollout_network_policy_applied') != task['rollout_network_policy']):
                    raise RuntimeError('infra_error: Hermes did not apply the rollout network policy; upgrade the server')
                if _reported_timeout(result):
                    return timeout_result(result.get('metadata', {}).get('timeout_stage', 'hermes'),
                                          result.get('error') or result.get('metadata', {}).get('timeout_detail'))
                reason = result.get('end_reason')
                allowed = {
                    "natural_finish",
                    "protocol_failure",
                    "turn_limit",
                    "turn_length_truncation",
                    "generation_budget",
                    "context_limit",
                    "time_limit",
                    "max_context_length",
                    "max_time",
                }
                if reason not in allowed or result.get('success') is not True:
                    raise RuntimeError(f'infra_error: Hermes failed: {result.get("error", reason)}')
                if reason == "protocol_failure":
                    # A model protocol violation is a terminal task failure. The chat
                    # server retains the sampled tokens/logprobs for normal training.
                    # No patch export or external grading is needed for this outcome.
                    format_info = save_reward(dict(raw_score=0.0, score=0.0, reward=0.0,
                        score_policy=score_policy, truncated=False, end_reason=reason,
                        truncation_discount_applied=False))
                    return Result(reward=0.0, score=0.0, terminated=True, truncated=False,
                        info={'swe/raw_score': 0.0, 'swe/score_policy': score_policy,
                              'swe/truncation_discount_applied': False,
                              'hermes/end_reason': reason, 'swe/instance_id': iid,
                              'swe/reason': reason, 'swe/artifact_dir': str(artifact), **format_info})
                phase = 'patch_export'
                export = result.get('metadata', {}).get('patch_export')
                if _reported_timeout(export):
                    return timeout_result(phase, export.get('error'))
                patch = decode_patch(export)
                (artifact / 'patch.diff').write_bytes(patch)
                os.chown(artifact / 'patch.diff', -1, shared_gid)
                (artifact / 'patch.diff').chmod(0o664)
                if archive is not None:
                    archive.artifact('patch', str(artifact / 'patch.diff'))
                sha = hashlib.sha256(patch).hexdigest()
                score_timeout = float(os.environ.get('SWE_REWARD_TIMEOUT', '600'))
                phase = 'grading_wait'
                if synthesised:
                    grade = await score_synthesised(iid, task['task_id'], artifact, sha, score_timeout)
                else:
                    request = {'instance_id': iid, 'rollout_id': task['task_id'], 'base_commit': task['base_commit'],
                        'image_ref': task['docker_image'], 'patch_sha256': sha,
                        'patch_base64': base64.b64encode(patch).decode(),
                        'score_deadline_unix': time.time() + score_timeout}
                    request.update(eval_identity)
                    response = await asyncio.wait_for(client.post(score_url + '/score', json=request,
                        timeout=score_timeout), timeout=score_timeout)
                    response.raise_for_status()
                    grade = response.json()
                save('grade.json', grade)
                if archive is not None:
                    archive.artifact('grading', str(artifact / 'grade.json'))
                    archive.artifact('grading_dir', grade.get('artifact_dir'))
                if not synthesised and (grade.get('instance_id') != iid or grade.get('patch_sha256') != sha or grade.get('rollout_id') != task['task_id']):
                    raise RuntimeError('infra_error: scoring response identity/hash mismatch')
                if _reported_timeout(grade):
                    return timeout_result(phase, grade.get('error'))
                if not synthesised and grade.get('status') != 'ok':
                    raise RuntimeError(f'infra_error: {grade.get("reason")}: {grade.get("error")} ({grade.get("artifact_dir")})')
                reward = grade.get('reward')
                if isinstance(reward, bool) or reward not in (0.0, 1.0):
                    raise RuntimeError('infra_error: scoring response must contain binary reward')
            truncated = reason != "natural_finish"
            raw_score = float(reward)
            if verified:
                # Report Appendix A: exhausting the evaluation budget is a failure.
                # Keep the harness verdict for diagnostics, but return the budget-aware
                # score too: evaluation pass@1 prefers Result.score over Result.reward.
                score = 0.0 if truncated else raw_score
                reward = score
            else:
                score = raw_score
                legacy_truncation_zero = count_repeated_turns is None and getattr(ctx, 'zero_reward_on_truncation', False)
                truncated_reward = 0.0 if legacy_truncation_zero else 0.5
                reward = truncated_reward if truncated and raw_score == 1.0 else raw_score
            document = dict(raw_score=raw_score, score=score, reward=reward,
                            score_policy=score_policy, truncated=truncated,
                            end_reason=reason, truncation_discount_applied=reward != raw_score)
            format_info = save_reward(document)
            return Result(reward=document['reward'], score=score, terminated=not truncated, truncated=truncated,
                info={'swe/raw_score': raw_score, 'swe/score_policy': score_policy,
                      'swe/truncation_discount_applied': reward != raw_score,
                      'hermes/end_reason': reason, 'swe/instance_id': iid, 'swe/reason': grade['reason'],
                      'swe/patch_sha256': sha, 'swe/artifact_dir': str(artifact),
                      'swe/grade_dir': grade['artifact_dir'], **format_info})
        except Exception as exc:
            if phase != 'prepare' and _wait_timeout_error(exc):
                return timeout_result(phase, f'{type(exc).__name__}: {exc}')
            save('error.json', {'status': 'infra_error', 'error': repr(exc), 'session_id': ctx.session_id})
            raise RuntimeError(f'infra_error: {exc}; artifacts={artifact}') from exc


class AgentRunner(ChatAgentRunner):
    drop_group_on_error = True

    def __init__(self):
        super().__init__(SWERebenchAgent)
