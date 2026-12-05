# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one verified Hermes terminal task through Molt's token-capture session."""

from __future__ import annotations

import math
import os
from typing import Any

import httpx
from openai import AsyncOpenAI

from molt.agents import ChatAgent, ChatAgentRunner, ChatContext, Result


_SERVER_URL = os.environ.get("HERMES_TRAJECTORY_SERVER_URL", "http://127.0.0.1:8765").rstrip("/")
_REQUEST_TIMEOUT = float(os.environ.get("HERMES_TRAJECTORY_CLIENT_TIMEOUT", "660"))
_MAX_TURNS = int(os.environ.get("HERMES_TRAJECTORY_MAX_TURNS", "8"))
_TOOL_CALL_REPAIR_ATTEMPTS = int(os.environ.get("HERMES_TRAJECTORY_TOOL_CALL_REPAIR_ATTEMPTS", "1"))


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise RuntimeError(f"Hermes result {name} must be a number, got bool")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Hermes result is missing numeric {name}") from exc
    if not math.isfinite(value):
        raise RuntimeError(f"Hermes result {name} must be finite")
    return value


class HermesTrajectoryAgent(ChatAgent):
    async def run(self, ctx: ChatContext) -> Result:
        if not isinstance(ctx.label, dict):
            raise ValueError("Mixed rollouts require --data.label_full_record")

        source = ctx.label.get("molt_source")
        if source in {"deepseek_v4", "direct_generation"}:
            async with AsyncOpenAI(base_url=ctx.base_url, api_key=ctx.api_key) as client:
                await client.chat.completions.create(
                    model=ctx.model_name,
                    messages=list(ctx.messages),
                    max_tokens=ctx.sampling_params.max_tokens,
                    temperature=ctx.sampling_params.temperature,
                    top_p=ctx.sampling_params.top_p,
                )
            info = {"molt/source": source, "molt/is_hermes_trajectory": 0.0}
            if origin := ctx.label.get("molt_origin"):
                info["molt/origin"] = origin
            return Result(reward=0.0, score=0.0, info=info)
        if source not in {None, "hermes_trajectory"}:
            raise ValueError(f"Unsupported molt_source: {source!r}")

        reward_mode = os.environ.get("HERMES_TRAJECTORY_REWARD_MODE", "verifier").strip().lower()
        if reward_mode not in {"verifier", "none"}:
            raise ValueError("HERMES_TRAJECTORY_REWARD_MODE must be verifier or none")

        task = dict(ctx.label)
        logical_task_id = task.get("task_id")
        if not isinstance(logical_task_id, str) or not logical_task_id.strip():
            raise ValueError("Hermes task envelope requires a non-empty task_id")
        task["task_id"] = f"{logical_task_id}--{ctx.session_id}"
        task.setdefault("prompt", ctx.prompt)

        headers = {}
        if token := os.environ.get("HERMES_TRAJECTORY_SERVER_TOKEN"):
            headers["Authorization"] = f"Bearer {token}"
        payload = {
            "runner": "xml_tool_call",
            "task_contract": "on_policy",
            "reward_mode": reward_mode,
            "distribution": "terminal_only",
            "terminal_env": "docker",
            "max_turns": _MAX_TURNS,
            "tool_call_repair_attempts": _TOOL_CALL_REPAIR_ATTEMPTS,
            "max_tokens": ctx.sampling_params.max_tokens,
            "temperature": ctx.sampling_params.temperature,
            "top_p": ctx.sampling_params.top_p,
            "model": ctx.model_name,
            # Hermes calls this session URL for every turn, so Molt captures the exact tokens.
            "model_base_url": ctx.base_url,
            "model_api_key": ctx.api_key,
            "tasks": [task],
        }
        async with httpx.AsyncClient(timeout=_REQUEST_TIMEOUT, trust_env=False) as client:
            response = await client.post(f"{_SERVER_URL}/v1/trajectory_rollouts", json=payload, headers=headers)
            response.raise_for_status()
            body = response.json()

        results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(results, list) or len(results) != 1:
            raise RuntimeError("Hermes response must contain exactly one result")
        result = results[0]
        if not isinstance(result, dict) or result.get("task_id") != task["task_id"]:
            raise RuntimeError("Hermes response task_id does not match the submitted rollout")

        metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
        if metadata.get("reward_mode") != reward_mode:
            raise RuntimeError("Hermes response reward mode does not match the request")
        end_reason = result.get("end_reason") if isinstance(result.get("end_reason"), str) else None
        if end_reason is not None:
            # Server-side contract: every rollout reports exactly one end reason;
            # budget and protocol ends still carry a gradable workspace, so only
            # an infrastructure failure is not a policy outcome.
            if end_reason == "infra_error":
                raise RuntimeError("Hermes rollout failed in the environment or verifier (infra_error)")
            accepted_without_tool_or_final = end_reason == "protocol_failure"
            max_turns_reached = end_reason == "turn_limit"
            completed = end_reason == "natural_finish"
        else:
            # Older server without end_reason: keep the previous acceptance rules.
            accepted_without_tool_or_final = (
                reward_mode == "none"
                and result.get("success") is False
                and result.get("completed") is False
                and result.get("partial") is True
                and result.get("error") == "model_returned_no_tool_call_or_final"
            )
            if not accepted_without_tool_or_final and (
                result.get("success") is not True or result.get("error") is not None
            ):
                raise RuntimeError(f"Hermes rollout failed: {result.get('error', 'unknown error')}")
            max_turns_reached = (
                not accepted_without_tool_or_final
                and reward_mode == "none"
                and result.get("completed") is False
                and result.get("partial") is True
                and result.get("api_calls") == _MAX_TURNS
            )
            completed = result.get("completed") is True and result.get("partial") is False
            if not completed and not max_turns_reached and not accepted_without_tool_or_final:
                raise RuntimeError("Hermes rollout did not complete or reach the configured max-turn cutoff")

        info = {
            "molt/source": source or "hermes_trajectory",
            "molt/is_hermes_trajectory": 1.0,
            "hermes/logical_task_id": logical_task_id,
            "hermes/task_id": task["task_id"],
            "hermes/api_calls": result.get("api_calls"),
            "hermes/tool_stats": result.get("tool_stats"),
            "hermes/reward_mode": reward_mode,
            "hermes/terminated_by_max_turns": float(max_turns_reached),
            "hermes/accepted_without_tool_or_final": float(accepted_without_tool_or_final),
        }
        if end_reason is not None:
            info["hermes/end_reason"] = end_reason
        # Only a budget end (turns, per-turn length, total generation) is a
        # truncation; a protocol failure is the model stopping on its own.
        budget_ended = end_reason in ("turn_limit", "turn_length_truncation", "generation_budget") if end_reason else max_turns_reached
        if reward_mode == "none":
            if "reward" in result or "score" in result:
                raise RuntimeError("Verifier-free Hermes response must not include reward or score")
            return Result(
                reward=0.0,
                score=0.0,
                terminated=not budget_ended,
                truncated=budget_ended,
                info=info,
            )

        reward = _number(result.get("reward"), "reward")
        score = _number(result.get("score"), "score")
        info["hermes/verifier"] = metadata.get("verifier")
        return Result(reward=reward, score=score, terminated=not budget_ended, truncated=budget_ended, info=info)


class AgentRunner(ChatAgentRunner):
    def __init__(self):
        super().__init__(HermesTrajectoryAgent)
