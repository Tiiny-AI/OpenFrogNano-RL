# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenCode SWE-bench rollout adapter with binary verified rewards.

The OpenCode service owns the Docker task and verifier. This adapter owns the
Molt policy gateway, so root-agent generations are captured token-exactly while
Task subagents use the same model without entering the trainable trace.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import uuid
from typing import Any

import aiohttp
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from molt.agents._chat_server import (
    ChatServerState,
    _chat_completion_body,
    _run_turn,
    serve_on_current_loop,
)
from molt.agents.base import Runner, Trajectory

_TERMINAL_STATUSES = {"succeeded", "failed", "cancelled", "timed_out", "interrupted"}
_VERIFIER_PROFILES = {
    "swebench_verified": "swebench_verified_pinned_v1",
    "terminalbench_2": "terminalbench_2_pinned_v1",
}


def _env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if value is None or not value.strip():
        raise RuntimeError(f"Set {name} for the OpenCode SWE-bench runner")
    return value.strip()


def _scalar_prompt(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if not isinstance(prompt, list):
        return str(prompt)
    for message in reversed(prompt):
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(part.get("text", "") for part in content if part.get("type") == "text")
    return ""


def _verified_task(label: Any) -> tuple[str, str]:
    if isinstance(label, dict):
        raw = label.get("task_ref")
        if not raw and label.get("benchmark") and label.get("task_id"):
            raw = f"{label['benchmark']}:{label['task_id']}"
        if not raw:
            raw = next(
                (label[key] for key in ("task_id", "instance_id", "id") if label.get(key)),
                None,
            )
    else:
        raw = label
    value = "" if raw is None else str(raw).strip()
    if not value:
        raise ValueError("OpenCode verified rows require task_ref or an opaque SWE-bench task ID")
    if ":" not in value:
        return _VERIFIER_PROFILES["swebench_verified"], value
    benchmark, task_id = value.split(":", 1)
    if benchmark not in _VERIFIER_PROFILES or not task_id:
        raise ValueError(f"Unsupported OpenCode verified task reference: {value}")
    return _VERIFIER_PROFILES[benchmark], task_id


def _json_error(response: aiohttp.ClientResponse, body: str) -> RuntimeError:
    return RuntimeError(f"OpenCode HTTP {response.status}: {body[:500]}")


class _RootOnlyGateway:
    """Expose the policy-lease protocol over the existing token-exact chat server."""

    def __init__(self, transport, tokenizer, max_length, model_name="policy"):
        self.state = ChatServerState(transport, tokenizer, model_name, max_length, None)
        self.model_name = model_name
        self.max_length = max_length
        self.gateway_token = secrets.token_urlsafe(32)
        self._prepared: dict[str, dict[str, Any]] = {}
        self._registered: dict[str, tuple[str, Any, Any]] = {}
        self._tool_parser = None
        self._tool_actions: dict[str, dict[str, str]] = {}
        self._server_root: str | None = None
        self._server_task: asyncio.Task | None = None
        self._boot_lock = asyncio.Lock()

    async def start(self) -> str:
        if self._server_root is not None:
            return self._server_root
        async with self._boot_lock:
            if self._server_root is not None:
                return self._server_root
            app = FastAPI()

            def authorize(request: Request) -> None:
                if request.headers.get("authorization") != f"Bearer {self.gateway_token}":
                    raise HTTPException(status_code=401, detail="invalid gateway token")

            @app.post("/v1/sessions/{rollout_id}/prepare")
            async def prepare(rollout_id: str, request: Request):
                authorize(request)
                if rollout_id not in self._registered:
                    raise HTTPException(status_code=409, detail="rollout was not registered")
                body = await request.json()
                self._prepared[rollout_id] = {**body, "_termination_reason": "completed"}
                self._tool_actions[rollout_id] = {}
                prompt, label, sampling_params = self._registered[rollout_id]
                self.state.open(rollout_id, prompt, label, None, sampling_params)
                return {"ok": True}

            @app.get("/v1/sessions/{rollout_id}/models")
            async def models(rollout_id: str, request: Request):
                authorize(request)
                if rollout_id not in self._prepared:
                    raise HTTPException(status_code=404, detail="unknown policy session")
                return {
                    "object": "list",
                    "data": [{"id": self.model_name, "object": "model", "owned_by": "molt"}],
                }

            @app.post("/v1/sessions/{rollout_id}/chat/completions")
            async def root_completion(rollout_id: str, request: Request):
                return await self._completion(rollout_id, request, captured=True)

            @app.post("/v1/sessions/{rollout_id}/subagent/chat/completions")
            async def subagent_completion(rollout_id: str, request: Request):
                return await self._completion(rollout_id, request, captured=False)

            @app.get("/v1/sessions/{rollout_id}/trace")
            async def trace(rollout_id: str, request: Request):
                authorize(request)
                return self._trace(rollout_id)

            @app.delete("/v1/sessions/{rollout_id}")
            async def delete(rollout_id: str, request: Request):
                authorize(request)
                self._prepared.pop(rollout_id, None)
                self._registered.pop(rollout_id, None)
                self._tool_actions.pop(rollout_id, None)
                self.state.discard(rollout_id)
                return Response(status_code=204)

            host = os.getenv("MOLT_OPENCODE_GATEWAY_HOST", "127.0.0.1")
            port, self._server_task = await serve_on_current_loop(app, host=host)
            self._server_root = f"http://{host}:{port}"
        return self._server_root

    def register(self, rollout_id: str, prompt: str, label: Any, sampling_params: Any) -> None:
        if rollout_id in self._registered:
            raise RuntimeError(f"rollout ID was registered twice: {rollout_id}")
        self._registered[rollout_id] = (prompt, label, sampling_params)

    async def _completion(self, rollout_id: str, request: Request, captured: bool):
        authorize = request.headers.get("authorization") == f"Bearer {self.gateway_token}"
        if not authorize:
            raise HTTPException(status_code=401, detail="invalid gateway token")
        if rollout_id not in self._prepared:
            raise HTTPException(status_code=404, detail="unknown policy session")
        body = await request.json()
        messages = []
        for message in body.get("messages", []):
            calls = message.get("tool_calls") or []
            raw_actions = {
                self._tool_actions.get(rollout_id, {}).get(call.get("id"))
                for call in calls
                if isinstance(call, dict) and call.get("id")
            }
            raw_actions.discard(None)
            if message.get("role") == "assistant" and len(raw_actions) == 1:
                message = {**message, "content": raw_actions.pop()}
                message.pop("tool_calls", None)
            messages.append(message)
        body = {**body, "messages": messages}
        prepared = self._prepared[rollout_id]
        budget = prepared["budget"]
        max_tokens_per_call = int(budget["max_tokens_per_call"])
        token_keys = [key for key in ("max_tokens", "max_completion_tokens") if body.get(key) is not None]
        if not token_keys:
            body["max_tokens"] = max_tokens_per_call
        for key in token_keys:
            try:
                requested = int(body[key])
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"{key} must be an integer") from None
            if requested <= 0:
                raise HTTPException(status_code=400, detail=f"{key} must be positive")
            body[key] = min(requested, max_tokens_per_call)

        if captured:
            session = self.state.sessions.get(rollout_id)
            if session is None:
                raise HTTPException(status_code=409, detail="root session is not open")
            async with session.lock:
                action_calls = sum(len(trajectory.action_ranges) for trajectory in session.trajectories)
                replay = body.get("messages") == session.last_messages
                if not replay and prepared.get("_termination_reason") == "length":
                    action_text, finish_reason = "Model action token limit reached.", "stop"
                elif not replay and action_calls >= int(budget["max_model_calls"]):
                    prepared["_termination_reason"] = "model_call_budget"
                    action_text, finish_reason = "Model call budget reached.", "stop"
                else:
                    action_text, finish_reason = await _run_turn(self.state, session, body)
                    if finish_reason == "length":
                        prepared["_termination_reason"] = "length"
        else:
            # OpenCode sends the complete child conversation on each turn. A fresh
            # discarded session keeps child tokens out of the root trace.
            child_id = f"{rollout_id}:subagent:{uuid.uuid4().hex}"
            prompt, label, sampling_params = self._registered[rollout_id]
            self.state.open(child_id, prompt, label, None, sampling_params)
            try:
                session = self.state.sessions[child_id]
                action_text, finish_reason = await _run_turn(self.state, session, body)
            finally:
                self.state.discard(child_id)

        response = _chat_completion_body(self.model_name, action_text, finish_reason)
        if body.get("tools") and finish_reason != "length":
            if self._tool_parser is None:
                from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser

                tokenizer = getattr(self.state.processor, "tokenizer", self.state.processor)
                self._tool_parser = Qwen3EngineToolParser(tokenizer)
            parsed = self._tool_parser.extract_tool_calls(action_text, request=None)
            if parsed.tools_called and parsed.tool_calls:
                tool_calls = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in parsed.tool_calls
                ]
                for call in tool_calls:
                    self._tool_actions.setdefault(rollout_id, {})[call["id"]] = action_text
                choice = response["choices"][0]
                choice["message"] = {
                    "role": "assistant",
                    "content": parsed.content,
                    "tool_calls": tool_calls,
                }
                choice["finish_reason"] = "tool_calls"
        if body.get("stream"):
            choice = response["choices"][0]
            delta = dict(choice["message"])
            if delta.get("tool_calls"):
                delta["tool_calls"] = [
                    {"index": index, **call}
                    for index, call in enumerate(delta["tool_calls"])
                ]
            chunk = {
                "id": response["id"],
                "object": "chat.completion.chunk",
                "created": response["created"],
                "model": response["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": choice["finish_reason"],
                    }
                ],
            }
            payload = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            return Response(payload, media_type="text/event-stream")
        return JSONResponse(response)

    def _trace(self, rollout_id: str) -> dict[str, Any]:
        prepared = self._prepared.get(rollout_id)
        session = self.state.sessions.get(rollout_id)
        if prepared is None or session is None or not session.trajectories:
            raise HTTPException(status_code=404, detail="policy trace is not ready")
        segments = []
        action_calls = 0
        action_tokens = 0
        max_segment_tokens = 0
        truncated = False
        for trajectory in session.trajectories:
            ranges = [list(pair) for pair in trajectory.action_ranges]
            logs = []
            for start, end in trajectory.action_ranges:
                logs.extend(trajectory.rollout_log_probs[start:end])
            segment = {
                "observation_tokens": trajectory.observation_tokens,
                "action_ranges": ranges,
                "rollout_log_probs": logs,
                "off_policy_action_lens": list(trajectory.off_policy_action_lens),
                "truncated": bool(trajectory.truncated),
            }
            if trajectory.routed_experts is not None:
                segment["routed_experts"] = trajectory.routed_experts
            segments.append(segment)
            action_calls += len(ranges)
            action_tokens += sum(end - start for start, end in trajectory.action_ranges)
            max_segment_tokens = max(max_segment_tokens, len(trajectory.observation_tokens))
            truncated = truncated or trajectory.truncated

        budget = prepared["budget"]
        metadata = {
            "policy_version": int(prepared["policy_version"]),
            "tokenizer_hash": _env("MOLT_OPENCODE_TOKENIZER_HASH"),
            "chat_template_hash": _env("MOLT_OPENCODE_CHAT_TEMPLATE_HASH"),
        }
        return {
            "schema": "molt.policy_trace.v1",
            "session_id": rollout_id,
            **metadata,
            "enable_thinking": True,
            "termination_reason": "length" if truncated else prepared.get("_termination_reason", "completed"),
            "budget": budget,
            "usage": {
                "model_calls": action_calls,
                "action_tokens": action_tokens,
                "max_segment_tokens": max_segment_tokens,
            },
            "segments": segments,
        }


class OpenCodeSWEbenchRunner(Runner):
    """Run one verified SWE-bench task through opencode-traj-server."""

    PRERENDER_PROMPT = False

    def __init__(self):
        self._gateway: _RootOnlyGateway | None = None
        self._gateway_lock = asyncio.Lock()
        self._http: aiohttp.ClientSession | None = None
        self._lease_id: str | None = None
        self._lease_lock = asyncio.Lock()

    async def _ensure_gateway(self, llm_engine, hf_tokenizer, max_length, sampling_params) -> _RootOnlyGateway:
        if self._gateway is None:
            async with self._gateway_lock:
                if self._gateway is None:
                    gateway = _RootOnlyGateway(llm_engine, hf_tokenizer, max_length)
                    await gateway.start()
                    self._gateway = gateway
        return self._gateway

    async def _client(self) -> aiohttp.ClientSession:
        if self._http is None:
            self._http = aiohttp.ClientSession(
                base_url=_env("OPENCODE_TRAJECTORY_URL").rstrip("/"),
                timeout=aiohttp.ClientTimeout(total=None),
            )
        return self._http

    def _headers(self) -> dict[str, str]:
        token = os.getenv("OPENCODE_TRAJECTORY_TOKEN", "").strip()
        return {"authorization": f"Bearer {token}"} if token else {}

    async def _ensure_lease(self, gateway: _RootOnlyGateway) -> str:
        if self._lease_id is not None:
            return self._lease_id
        async with self._lease_lock:
            if self._lease_id is not None:
                return self._lease_id
            body = {
                "gateway_url": (await gateway.start()),
                "gateway_token": gateway.gateway_token,
                "model": "policy",
                "policy_version": int(_env("MOLT_OPENCODE_POLICY_VERSION")),
                "tokenizer_hash": _env("MOLT_OPENCODE_TOKENIZER_HASH"),
                "chat_template_hash": _env("MOLT_OPENCODE_CHAT_TEMPLATE_HASH"),
            }
            client = await self._client()
            async with client.post("/v1/policy-leases", json=body, headers=self._headers()) as response:
                if response.status not in (200, 201):
                    raise _json_error(response, await response.text())
                payload = await response.json()
            self._lease_id = payload["id"]
        return self._lease_id

    async def _request_json(self, method: str, path: str, **kwargs) -> dict[str, Any]:
        client = await self._client()
        headers = {**self._headers(), **kwargs.pop("headers", {})}
        async with client.request(method, path, headers=headers, **kwargs) as response:
            if response.status >= 400:
                raise _json_error(response, await response.text())
            if response.status == 204:
                return {}
            return await response.json()

    async def execute(
        self,
        prompt,
        label,
        sampling_params,
        max_length,
        hf_tokenizer,
        llm_engine,
        images=None,
        tools=None,
        rollout_context=None,
    ) -> list[Trajectory]:
        if images or tools:
            raise ValueError("OpenCode SWE-bench runner currently supports text-only tasks without dataset tools")
        if not rollout_context:
            raise ValueError("OpenCode runner requires preallocated group_id and rollout_id")
        group_id = rollout_context["group_id"]
        rollout_id = rollout_context["rollout_id"]
        gateway = await self._ensure_gateway(llm_engine, hf_tokenizer, max_length, sampling_params)
        gateway.register(rollout_id, _scalar_prompt(prompt), label, sampling_params)
        lease_id = await self._ensure_lease(gateway)
        max_tokens = int(sampling_params.max_tokens)
        max_context_tokens = int(os.getenv("MOLT_OPENCODE_MAX_CONTEXT_TOKENS", str(max_length)))
        max_action_tokens = int(os.getenv("MOLT_OPENCODE_MAX_ACTION_TOKENS", str(max_tokens * 4)))
        budget = {
            "max_model_calls": int(os.getenv("MOLT_OPENCODE_MAX_MODEL_CALLS", "12")),
            "max_action_tokens": max_action_tokens,
            "max_context_tokens": max_context_tokens,
            "max_tokens_per_call": max_tokens,
        }
        if max_tokens > max_context_tokens:
            raise ValueError("MOLT_OPENCODE_MAX_CONTEXT_TOKENS must cover max_tokens")
        verifier_profile, task_id = _verified_task(label)
        request = {
            "task": {"task_id": task_id, "prompt": _scalar_prompt(prompt)},
            "execution": {
                "backend": "docker",
                "verified": {
                    "profile": verifier_profile,
                    "task_id": task_id,
                },
            },
            "opencode": {"agent": os.getenv("MOLT_OPENCODE_AGENT", "build")},
            "timeout_seconds": int(os.getenv("MOLT_OPENCODE_TIMEOUT_SECONDS", "1800")),
            "rl": {
                "group_id": group_id,
                "rollout_id": rollout_id,
                "policy_lease_id": lease_id,
                "policy_version": int(_env("MOLT_OPENCODE_POLICY_VERSION")),
                "sampling": {
                    "temperature": float(sampling_params.temperature),
                    "top_p": float(sampling_params.top_p),
                    "top_k": int(getattr(sampling_params, "top_k", -1) or -1),
                    "max_tokens": max_tokens,
                },
                "budget": budget,
                "verifier_profile": verifier_profile,
            },
        }
        job = await self._request_json(
            "POST",
            "/v1/jobs",
            json=request,
            headers={"idempotency-key": rollout_id},
        )
        job_id = job["id"]
        while True:
            job = await self._request_json("GET", f"/v1/jobs/{job_id}")
            status = job.get("status")
            if status in _TERMINAL_STATUSES:
                break
            await asyncio.sleep(float(os.getenv("MOLT_OPENCODE_POLL_SECONDS", "1")))
        if status != "succeeded":
            raise RuntimeError(f"OpenCode verified job {job_id} ended with status {status}")
        trajectory = await self._request_json("GET", f"/v1/jobs/{job_id}/rl-trajectory")
        if (
            trajectory.get("schema") != "opd.rl_trajectory.v1"
            or trajectory.get("status") != "succeeded"
            or not trajectory.get("complete")
        ):
            raise RuntimeError("OpenCode returned an incomplete RL trajectory")
        if trajectory.get("group_id") != group_id or trajectory.get("rollout_id") != rollout_id:
            raise RuntimeError("OpenCode RL trajectory IDs do not match the rollout context")
        expected_identity = {
            "policy_version": int(_env("MOLT_OPENCODE_POLICY_VERSION")),
            "tokenizer_hash": _env("MOLT_OPENCODE_TOKENIZER_HASH"),
            "chat_template_hash": _env("MOLT_OPENCODE_CHAT_TEMPLATE_HASH"),
        }
        if any(trajectory.get(key) != value for key, value in expected_identity.items()):
            raise RuntimeError("OpenCode RL trajectory policy identity mismatch")
        if trajectory.get("budget") != budget:
            raise RuntimeError("OpenCode RL trajectory budget mismatch")
        reward = trajectory.get("reward")
        score = trajectory.get("score")
        if reward not in (0, 1) or score not in (0, 1) or reward != score:
            raise RuntimeError(f"OpenCode returned a non-binary reward: reward={reward}, score={score}")
        result = []
        for segment in trajectory.get("segments", []):
            tokens = list(segment["observation_tokens"])
            ranges = [tuple(pair) for pair in segment["action_ranges"]]
            previous_end = 0
            for start, end in ranges:
                if start < previous_end or end <= start or end > len(tokens):
                    raise RuntimeError("OpenCode returned an invalid root action range")
                previous_end = end
            action_logs = list(segment["rollout_log_probs"])
            expected = sum(end - start for start, end in ranges)
            if len(action_logs) != expected:
                raise RuntimeError("OpenCode action logprobs are not aligned with action ranges")
            dense_logs = [0.0] * len(tokens)
            cursor = 0
            for start, end in ranges:
                dense_logs[start:end] = action_logs[cursor : cursor + end - start]
                cursor += end - start
            result.append(
                Trajectory(
                    prompt=_scalar_prompt(prompt),
                    label=label,
                    images=None,
                    observation_text=hf_tokenizer.decode(tokens, skip_special_tokens=False),
                    observation_tokens=tokens,
                    action_ranges=ranges,
                    off_policy_action_lens=list(segment.get("off_policy_action_lens", [0] * len(ranges))),
                    rollout_log_probs=dense_logs,
                    routed_experts=segment.get("routed_experts"),
                    reward=float(reward),
                    scores=float(score),
                    truncated=bool(segment.get("truncated", False)),
                    group_id=group_id,
                    rollout_id=rollout_id,
                    extra_logs={
                        "official_resolved_score": float(reward),
                        "opencode_action_tokens": float(sum(end - start for start, end in ranges)),
                    },
                )
            )
        if not result:
            raise RuntimeError("OpenCode returned no trainable root trajectory segments")
        return result


class AgentRunner(OpenCodeSWEbenchRunner):
    pass
