# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib.util
import json
import sys
from types import SimpleNamespace

import pytest

from molt.agents.base import Trajectory

_SPEC = importlib.util.spec_from_file_location(
    "opencode_swebench_agent",
    "examples/python/agents/opencode_swebench.py",
)
_AGENT = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _AGENT
_SPEC.loader.exec_module(_AGENT)


class _Tokenizer:
    def decode(self, tokens, skip_special_tokens=False):
        return ":".join(map(str, tokens))


class _Gateway:
    gateway_token = "gateway-token"

    def __init__(self):
        self.registered = None

    def register(self, *args):
        self.registered = args

    async def start(self):
        return "http://127.0.0.1:9999"


class _Request:
    def __init__(self, token, body):
        self.headers = {"authorization": f"Bearer {token}"}
        self._body = body

    async def json(self):
        return self._body


@pytest.fixture(autouse=True)
def _identity(monkeypatch):
    monkeypatch.setenv("MOLT_OPENCODE_POLICY_VERSION", "3")
    monkeypatch.setenv("MOLT_OPENCODE_TOKENIZER_HASH", "tok")
    monkeypatch.setenv("MOLT_OPENCODE_CHAT_TEMPLATE_HASH", "chat")


def _sampling():
    return SimpleNamespace(max_tokens=8, temperature=0.7, top_p=0.95, top_k=-1)


def _budget():
    return {
        "max_model_calls": 12,
        "max_action_tokens": 32,
        "max_context_tokens": 32,
        "max_tokens_per_call": 8,
    }


def _external_trajectory(reward=1):
    return {
        "schema": "opd.rl_trajectory.v1",
        "status": "succeeded",
        "complete": True,
        "group_id": "group-1",
        "rollout_id": "rollout-1",
        "policy_version": 3,
        "tokenizer_hash": "tok",
        "chat_template_hash": "chat",
        "budget": _budget(),
        "reward": reward,
        "score": reward,
        "segments": [
            {
                "observation_tokens": [10, 11, 12, 13, 14],
                "action_ranges": [[1, 3], [4, 5]],
                "rollout_log_probs": [-0.1, -0.2, -0.3],
                "off_policy_action_lens": [0, 0],
                "truncated": False,
            }
        ],
    }


def test_policy_lease_request_has_no_expiry_and_keeps_identity(monkeypatch):
    monkeypatch.setenv("MOLT_OPENCODE_LEASE_SECONDS", "not-an-integer")
    captured = {}

    class Response:
        status = 201

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def json(self):
            return {"id": "lease-1"}

    class Client:
        def post(self, path, **kwargs):
            captured["path"] = path
            captured.update(kwargs)
            return Response()

    runner = _AGENT.OpenCodeSWEbenchRunner()
    monkeypatch.setattr(runner, "_client", lambda: asyncio.sleep(0, result=Client()))

    lease_id = asyncio.run(runner._ensure_lease(_Gateway()))

    assert lease_id == "lease-1"
    assert captured["path"] == "/v1/policy-leases"
    assert captured["json"] == {
        "gateway_url": "http://127.0.0.1:9999",
        "gateway_token": "gateway-token",
        "model": "policy",
        "policy_version": 3,
        "tokenizer_hash": "tok",
        "chat_template_hash": "chat",
    }


def test_verified_task_accepts_legacy_swe_label_and_mixed_task_refs():
    assert _AGENT._verified_task({"task_id": "pilot-verified-0002"}) == (
        "swebench_verified_pinned_v1",
        "pilot-verified-0002",
    )
    assert _AGENT._verified_task("terminalbench_2:terminal-0001") == (
        "terminalbench_2_pinned_v1",
        "terminal-0001",
    )
    with pytest.raises(ValueError, match="Unsupported"):
        _AGENT._verified_task("unknown:task-1")


def test_open_code_runner_imports_binary_reward_and_dense_logprobs(monkeypatch):
    monkeypatch.setenv("MOLT_OPENCODE_POLICY_VERSION", "3")
    gateway = _Gateway()
    runner = _AGENT.OpenCodeSWEbenchRunner()

    async def ensure_gateway(*args):
        return gateway

    async def ensure_lease(*args):
        return "lease-1"

    async def request(method, path, **kwargs):
        if method == "POST":
            assert kwargs["headers"]["idempotency-key"] == "rollout-1"
            assert kwargs["json"]["rl"]["group_id"] == "group-1"
            assert kwargs["json"]["execution"]["verified"] == {
                "profile": "swebench_verified_pinned_v1",
                "task_id": "task-1",
            }
            return {"id": "job-1"}
        if path.endswith("/rl-trajectory"):
            return _external_trajectory()
        return {"id": "job-1", "status": "succeeded"}

    monkeypatch.setattr(runner, "_ensure_gateway", ensure_gateway)
    monkeypatch.setattr(runner, "_ensure_lease", ensure_lease)
    monkeypatch.setattr(runner, "_request_json", request)

    trajectories = asyncio.run(
        runner.execute(
            prompt="fix it",
            label="task-1",
            sampling_params=_sampling(),
            max_length=32,
            hf_tokenizer=_Tokenizer(),
            llm_engine=object(),
            rollout_context={"group_id": "group-1", "rollout_id": "rollout-1"},
        )
    )

    assert gateway.registered[:2] == ("rollout-1", "fix it")
    assert len(trajectories) == 1
    trajectory = trajectories[0]
    assert trajectory.reward == trajectory.scores == 1.0
    assert trajectory.group_id == "group-1"
    assert trajectory.rollout_id == "rollout-1"
    assert trajectory.rollout_log_probs == [0.0, -0.1, -0.2, 0.0, -0.3]


def test_open_code_runner_rejects_non_binary_reward(monkeypatch):
    monkeypatch.setenv("MOLT_OPENCODE_POLICY_VERSION", "3")
    runner = _AGENT.OpenCodeSWEbenchRunner()

    async def request(method, path, **kwargs):
        if method == "POST":
            return {"id": "job-1"}
        if path.endswith("/rl-trajectory"):
            return _external_trajectory(0.5)
        return {"id": "job-1", "status": "succeeded"}

    monkeypatch.setattr(runner, "_ensure_gateway", lambda *args: asyncio.sleep(0, result=_Gateway()))
    monkeypatch.setattr(runner, "_ensure_lease", lambda *args: asyncio.sleep(0, result="lease-1"))
    monkeypatch.setattr(runner, "_request_json", request)

    with pytest.raises(RuntimeError, match="non-binary reward"):
        asyncio.run(
            runner.execute(
                prompt="fix it",
                label="task-1",
                sampling_params=_sampling(),
                max_length=32,
                hf_tokenizer=_Tokenizer(),
                llm_engine=object(),
                rollout_context={"group_id": "group-1", "rollout_id": "rollout-1"},
            )
        )


def test_gateway_trace_exports_action_only_logprobs(monkeypatch):
    monkeypatch.setenv("MOLT_OPENCODE_TOKENIZER_HASH", "tok")
    monkeypatch.setenv("MOLT_OPENCODE_CHAT_TEMPLATE_HASH", "chat")
    gateway = _AGENT._RootOnlyGateway(object(), _Tokenizer(), 32)
    gateway._prepared["rollout-1"] = {
        "policy_version": 3,
        "budget": {
            "max_model_calls": 4,
            "max_action_tokens": 16,
            "max_context_tokens": 32,
            "max_tokens_per_call": 8,
        },
    }
    gateway.state.open("rollout-1", "p", "l", None, _sampling())
    gateway.state.sessions["rollout-1"].trajectories.append(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=[10, 11, 12, 13, 14],
            action_ranges=[(1, 3), (4, 5)],
            off_policy_action_lens=[0, 0],
            rollout_log_probs=[0.0, -0.1, -0.2, 0.0, -0.3],
        )
    )

    trace = gateway._trace("rollout-1")

    assert trace["segments"][0]["rollout_log_probs"] == [-0.1, -0.2, -0.3]
    assert trace["usage"] == {"model_calls": 2, "action_tokens": 3, "max_segment_tokens": 5}


def test_gateway_stops_before_forwarding_a_root_call_past_the_budget(monkeypatch):
    gateway = _AGENT._RootOnlyGateway(object(), _Tokenizer(), 32)
    gateway._prepared["rollout-1"] = {
        "policy_version": 3,
        "_termination_reason": "completed",
        "budget": {**_budget(), "max_model_calls": 1},
    }
    gateway.state.open("rollout-1", "p", "l", None, _sampling())
    generated = 0

    async def fake_run_turn(state, session, body):
        nonlocal generated
        if body["messages"] == session.last_messages:
            return session.last_response
        generated += 1
        session.trajectories.append(
            Trajectory(
                prompt="p",
                label="l",
                images=None,
                observation_text="",
                observation_tokens=[1, 2],
                action_ranges=[(1, 2)],
                off_policy_action_lens=[0],
                rollout_log_probs=[0.0, -0.1],
            )
        )
        session.last_messages = body["messages"]
        session.last_response = ("policy answer", "stop")
        return session.last_response

    monkeypatch.setattr(_AGENT, "_run_turn", fake_run_turn)
    first_body = {"messages": [{"role": "user", "content": "first"}]}
    first = asyncio.run(
        gateway._completion(
            "rollout-1", _Request(gateway.gateway_token, first_body), captured=True
        )
    )
    assert json.loads(first.body)["choices"][0]["message"]["content"] == "policy answer"
    assert gateway._trace("rollout-1")["termination_reason"] == "completed"

    retry = asyncio.run(
        gateway._completion(
            "rollout-1", _Request(gateway.gateway_token, first_body), captured=True
        )
    )
    assert json.loads(retry.body)["choices"][0]["message"]["content"] == "policy answer"

    terminal = asyncio.run(
        gateway._completion(
            "rollout-1",
            _Request(
                gateway.gateway_token,
                {
                    "messages": [*first_body["messages"], {"role": "tool", "content": "result"}],
                    "stream": True,
                },
            ),
            captured=True,
        )
    )
    event = json.loads(terminal.body.decode().split("data: ", 1)[1].split("\n\n", 1)[0])
    choice = event["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["delta"]["content"] == "Model call budget reached."
    assert generated == 1

    trace = gateway._trace("rollout-1")
    assert trace["termination_reason"] == "model_call_budget"
    assert trace["usage"] == {"model_calls": 1, "action_tokens": 1, "max_segment_tokens": 2}
    assert trace["segments"][0]["action_ranges"] == [[1, 2]]
    assert trace["segments"][0]["rollout_log_probs"] == [-0.1]


def test_gateway_clamps_root_and_subagent_generation_requests(monkeypatch):
    gateway = _AGENT._RootOnlyGateway(object(), _Tokenizer(), 32)
    gateway._registered["rollout-1"] = ("p", "l", _sampling())
    gateway._prepared["rollout-1"] = {"_termination_reason": "completed", "budget": _budget()}
    gateway.state.open("rollout-1", "p", "l", None, _sampling())
    seen = []

    async def fake_run_turn(state, session, body):
        seen.append(body)
        if session.session_id == "rollout-1":
            session.trajectories.append(
                Trajectory(
                    prompt="p",
                    label="l",
                    images=None,
                    observation_text="",
                    observation_tokens=[1, 2],
                    action_ranges=[(1, 2)],
                    rollout_log_probs=[0.0, -0.1],
                )
            )
            session.last_messages = body["messages"]
            session.last_response = ("root", "stop")
        return "answer", "stop"

    monkeypatch.setattr(_AGENT, "_run_turn", fake_run_turn)
    asyncio.run(
        gateway._completion(
            "rollout-1",
            _Request(
                gateway.gateway_token,
                {
                    "messages": [{"role": "user", "content": "root"}],
                    "max_tokens": 99,
                    "max_completion_tokens": 77,
                },
            ),
            captured=True,
        )
    )
    asyncio.run(
        gateway._completion(
            "rollout-1",
            _Request(gateway.gateway_token, {"messages": [{"role": "user", "content": "child"}]}),
            captured=False,
        )
    )

    assert seen[0]["max_tokens"] == seen[0]["max_completion_tokens"] == 8
    assert seen[1]["max_tokens"] == 8

    with pytest.raises(_AGENT.HTTPException, match="must be an integer"):
        asyncio.run(
            gateway._completion(
                "rollout-1",
                _Request(
                    gateway.gateway_token,
                    {"messages": [{"role": "user", "content": "bad"}], "max_tokens": "many"},
                ),
                captured=False,
            )
        )


def test_gateway_keeps_length_action_and_ends_root_episode(monkeypatch):
    gateway = _AGENT._RootOnlyGateway(object(), _Tokenizer(), 32)
    gateway._registered["rollout-1"] = ("p", "l", _sampling())
    gateway._prepared["rollout-1"] = {
        "policy_version": 3,
        "_termination_reason": "completed",
        "budget": _budget(),
    }
    gateway.state.open("rollout-1", "p", "l", None, _sampling())
    generated = 0

    class Parser:
        def extract_tool_calls(self, text, request=None):
            raise AssertionError("length-truncated output must not be parsed as a tool call")

    gateway._tool_parser = Parser()

    async def fake_run_turn(state, session, body):
        nonlocal generated
        generated += 1
        assert body["max_tokens"] == 8
        session.trajectories.append(
            Trajectory(
                prompt="p",
                label="l",
                images=None,
                observation_text="",
                observation_tokens=list(range(9)),
                action_ranges=[(1, 9)],
                rollout_log_probs=[0.0] + [-0.1] * 8,
                truncated=True,
            )
        )
        session.last_messages = body["messages"]
        session.last_response = ("partial", "length")
        return session.last_response

    monkeypatch.setattr(_AGENT, "_run_turn", fake_run_turn)
    tools = [{"type": "function", "function": {"name": "task", "parameters": {"type": "object"}}}]
    first = asyncio.run(
        gateway._completion(
            "rollout-1",
            _Request(
                gateway.gateway_token,
                {"messages": [{"role": "user", "content": "first"}], "tools": tools},
            ),
            captured=True,
        )
    )
    assert json.loads(first.body)["choices"][0]["finish_reason"] == "length"

    second = asyncio.run(
        gateway._completion(
            "rollout-1",
            _Request(
                gateway.gateway_token,
                {
                    "messages": [
                        {"role": "user", "content": "first"},
                        {"role": "assistant", "content": "partial"},
                        {"role": "user", "content": "continue"},
                    ]
                },
            ),
            captured=True,
        )
    )
    assert json.loads(second.body)["choices"][0]["message"]["content"] == "Model action token limit reached."
    assert generated == 1
    trace = gateway._trace("rollout-1")
    assert trace["termination_reason"] == "length"
    assert trace["usage"]["action_tokens"] == 8
    assert trace["segments"][0]["truncated"] is True


def test_subagent_completion_does_not_change_root_trace(monkeypatch):
    gateway = _AGENT._RootOnlyGateway(object(), _Tokenizer(), 32)
    gateway._registered["rollout-1"] = ("p", "l", _sampling())
    gateway._prepared["rollout-1"] = {"budget": _budget()}
    gateway.state.open("rollout-1", "p", "l", None, _sampling())
    root_session = gateway.state.sessions["rollout-1"]

    async def fake_run_turn(state, session, body):
        session.trajectories.append(
            Trajectory(
                prompt="p",
                label="l",
                images=None,
                observation_text="",
                observation_tokens=[1, 2],
                action_ranges=[(1, 2)],
                rollout_log_probs=[0.0, -0.1],
            )
        )
        return "child result", "stop"

    monkeypatch.setattr(_AGENT, "_run_turn", fake_run_turn)
    asyncio.run(
        gateway._completion(
            "rollout-1",
            _Request(gateway.gateway_token, {"messages": [{"role": "user", "content": "inspect"}]}),
            captured=False,
        )
    )

    assert root_session.trajectories == []
    assert list(gateway.state.sessions) == ["rollout-1"]


def test_task_subagent_result_is_masked_root_feedback(monkeypatch):
    gateway = _AGENT._RootOnlyGateway(object(), _Tokenizer(), 32)
    gateway._registered["rollout-1"] = ("p", "l", _sampling())
    gateway._prepared["rollout-1"] = {"budget": _budget()}
    gateway._tool_actions["rollout-1"] = {}
    gateway.state.open("rollout-1", "p", "l", None, _sampling())
    raw_task_call = (
        "<tool_call>\n<function=task>\n<parameter=prompt>inspect</parameter>\n"
        "</function>\n</tool_call>"
    )
    seen_second_turn = None

    class Parser:
        def extract_tool_calls(self, text, request=None):
            if text != raw_task_call:
                return SimpleNamespace(tools_called=False, tool_calls=[], content=text)
            call = SimpleNamespace(
                id="task-call-1",
                function=SimpleNamespace(name="task", arguments='{"prompt":"inspect"}'),
            )
            return SimpleNamespace(tools_called=True, tool_calls=[call], content=None)

    gateway._tool_parser = Parser()

    async def fake_run_turn(state, session, body):
        nonlocal seen_second_turn
        if ":subagent:" in session.session_id:
            session.trajectories.append(
                Trajectory(
                    prompt="p",
                    label="l",
                    images=None,
                    observation_text="",
                    observation_tokens=[90, 99],
                    action_ranges=[(1, 2)],
                    rollout_log_probs=[0.0, -9.9],
                )
            )
            return "child delivery", "stop"
        if not session.trajectories:
            session.trajectories.append(
                Trajectory(
                    prompt="p",
                    label="l",
                    images=None,
                    observation_text="",
                    observation_tokens=[1, 10, 11],
                    action_ranges=[(1, 3)],
                    off_policy_action_lens=[0],
                    rollout_log_probs=[0.0, -0.1, -0.2],
                )
            )
            session.last_response = (raw_task_call, "stop")
            return raw_task_call, "stop"
        seen_second_turn = body["messages"]
        trajectory = session.trajectories[0]
        result = body["messages"][-1]["content"]
        trajectory.append_feedback(raw_task_call, result, [20, 21, 22])
        trajectory.append_action([30], [-0.3])
        return "done", "stop"

    monkeypatch.setattr(_AGENT, "_run_turn", fake_run_turn)
    tools = [{"type": "function", "function": {"name": "task", "parameters": {"type": "object"}}}]
    first = asyncio.run(
        gateway._completion(
            "rollout-1",
            _Request(
                gateway.gateway_token,
                {
                    "messages": [{"role": "user", "content": "fix it"}],
                    "tools": tools,
                    "stream": True,
                },
            ),
            captured=True,
        )
    )
    assert first.media_type == "text/event-stream"
    first_event = json.loads(first.body.decode().split("data: ", 1)[1].split("\n\n", 1)[0])
    assert first_event["choices"][0]["finish_reason"] == "tool_calls"
    first_message = first_event["choices"][0]["delta"]
    assert first_message["tool_calls"][0]["function"] == {
        "name": "task",
        "arguments": '{"prompt":"inspect"}',
    }

    child = asyncio.run(
        gateway._completion(
            "rollout-1",
            _Request(
                gateway.gateway_token,
                {"messages": [{"role": "user", "content": "inspect"}], "tools": tools},
            ),
            captured=False,
        )
    )
    assert json.loads(child.body)["choices"][0]["message"]["content"] == "child delivery"

    asyncio.run(
        gateway._completion(
            "rollout-1",
            _Request(
                gateway.gateway_token,
                {
                    "messages": [
                        {"role": "user", "content": "fix it"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": first_message["tool_calls"],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "task-call-1",
                            "content": "<task_result>child delivery</task_result>",
                        },
                    ],
                    "tools": tools,
                },
            ),
            captured=True,
        )
    )

    root = gateway.state.sessions["rollout-1"].trajectories[0]
    assert seen_second_turn[1] == {"role": "assistant", "content": raw_task_call}
    assert "child delivery" in root.observation_text
    assert root.action_ranges == [(1, 3), (6, 7)]
    assert root.rollout_log_probs == [0.0, -0.1, -0.2, 0.0, 0.0, 0.0, -0.3]
    assert 99 not in root.observation_tokens
