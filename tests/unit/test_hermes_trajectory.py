# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


_AGENT_PATH = Path(__file__).parents[2] / "examples/python/agents/hermes_trajectory.py"
_SPEC = importlib.util.spec_from_file_location("hermes_trajectory", _AGENT_PATH)
hermes = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hermes)


class _Response:
    def __init__(self, body, error=None):
        self.body = body
        self.error = error

    def raise_for_status(self):
        if self.error:
            raise self.error

    def json(self):
        return self.body


class _Client:
    def __init__(self, response, calls, **kwargs):
        self.response = response
        self.calls = calls
        self.kwargs = kwargs

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, *, json, headers):
        self.calls.append((url, json, headers))
        return self.response


class _Completions:
    def __init__(self, calls):
        self.calls = calls

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace()


class _OpenAIClient:
    def __init__(self, calls, **kwargs):
        calls.append(kwargs)
        self.chat = SimpleNamespace(completions=_Completions(calls))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


def _ctx(label):
    return SimpleNamespace(
        label=label,
        prompt="Create hello.txt containing hello.",
        messages=[{"role": "user", "content": "Create hello.txt containing hello."}],
        tools=None,
        session_id="rollout-123",
        base_url="http://127.0.0.1:32123/s/rollout-123/v1",
        model_name="policy",
        api_key="EMPTY",
        sampling_params=SimpleNamespace(max_tokens=64, temperature=0.7, top_p=0.9),
    )


def _run(monkeypatch, body, *, source=None):
    calls = []
    monkeypatch.setattr(hermes.httpx, "AsyncClient", lambda **kwargs: _Client(_Response(body), calls, **kwargs))
    label = {
        "task_id": "task-1",
        "environment_id": "python_unittest",
        "docker_image": "hermes-trajectory/python-unittest:latest",
        "cwd": "/workspace",
        "metadata": {"verifier": {"command": "test -f hello.txt"}},
    }
    if source is not None:
        label["molt_source"] = source
    return asyncio.run(hermes.HermesTrajectoryAgent().run(_ctx(label))), calls


def _result(**overrides):
    result = {
        "success": True,
        "task_id": "task-1--rollout-123",
        "completed": True,
        "partial": False,
        "reward": 1.0,
        "score": 1.0,
        "api_calls": 2,
        "tool_stats": {"terminal": {"count": 1, "success": 1, "failure": 0}},
        "metadata": {"reward_mode": "verifier", "verifier": {"passed": True, "exit_code": 0}},
        # This content is intentionally unrelated to the captured policy tokens.
        "conversations": [{"from": "gpt", "value": "must not be re-tokenized"}],
    }
    result.update(overrides)
    return {"results": [result]}


def test_deepseek_source_uses_session_policy_endpoint_without_hermes(monkeypatch):
    calls = []
    monkeypatch.setattr(hermes, "AsyncOpenAI", lambda **kwargs: _OpenAIClient(calls, **kwargs))
    monkeypatch.setattr(
        hermes.httpx,
        "AsyncClient",
        lambda **_: pytest.fail("DeepSeek rollout must not call the Hermes server"),
    )

    result = asyncio.run(
        hermes.HermesTrajectoryAgent().run(_ctx({"molt_source": "deepseek_v4", "prompt": "question"}))
    )

    assert result.reward == result.score == 0.0
    assert result.info["molt/source"] == "deepseek_v4"
    assert result.info["molt/is_hermes_trajectory"] == 0.0
    assert calls[0] == {"base_url": "http://127.0.0.1:32123/s/rollout-123/v1", "api_key": "EMPTY"}
    assert calls[1] == {
        "model": "policy",
        "messages": [{"role": "user", "content": "Create hello.txt containing hello."}],
        "max_tokens": 64,
        "temperature": 0.7,
        "top_p": 0.9,
    }


def test_direct_generation_source_uses_session_policy_endpoint(monkeypatch):
    calls = []
    monkeypatch.setattr(hermes, "AsyncOpenAI", lambda **kwargs: _OpenAIClient(calls, **kwargs))
    monkeypatch.setattr(
        hermes.httpx,
        "AsyncClient",
        lambda **_: pytest.fail("Direct generation must not call the Hermes server"),
    )

    label = {
        "molt_source": "direct_generation",
        "molt_origin": "sharegpt",
        "prompt": [{"role": "user", "content": "question"}],
    }
    result = asyncio.run(hermes.HermesTrajectoryAgent().run(_ctx(label)))

    assert result.reward == result.score == 0.0
    assert result.info == {
        "molt/source": "direct_generation",
        "molt/is_hermes_trajectory": 0.0,
        "molt/origin": "sharegpt",
    }
    assert calls[1]["messages"] == [{"role": "user", "content": "Create hello.txt containing hello."}]


def test_hermes_bridge_uses_session_policy_endpoint_and_verified_result(monkeypatch):
    result, calls = _run(monkeypatch, _result(), source="hermes_trajectory")

    assert result.reward == result.score == 1.0
    assert result.info["molt/is_hermes_trajectory"] == 1.0
    assert result.info["hermes/logical_task_id"] == "task-1"
    assert "conversations" not in result.info
    url, payload, headers = calls[0]
    assert url.endswith("/v1/trajectory_rollouts") and headers == {}
    assert payload["runner"] == "xml_tool_call"
    assert payload["reward_mode"] == "verifier"
    assert payload["tool_call_repair_attempts"] == 1
    assert payload["model_base_url"] == "http://127.0.0.1:32123/s/rollout-123/v1"
    assert payload["model"] == "policy"
    assert payload["tasks"][0]["task_id"] == "task-1--rollout-123"
    assert payload["tasks"][0]["prompt"] == "Create hello.txt containing hello."


@pytest.mark.parametrize(
    "result",
    [
        _result()["results"][0] | {"completed": False},
        _result()["results"][0] | {"completed": False, "partial": True, "api_calls": hermes._MAX_TURNS},
        _result()["results"][0] | {"error": "server failed"},
        _result()["results"][0] | {"task_id": "other"},
        _result()["results"][0] | {"reward": None},
        _result()["results"][0] | {"score": True},
    ],
)
def test_hermes_bridge_drops_invalid_rollouts(monkeypatch, result):
    with pytest.raises(RuntimeError):
        _run(monkeypatch, {"results": [result]})


def test_hermes_bridge_rejects_missing_task_envelope():
    with pytest.raises(ValueError, match="label_full_record"):
        asyncio.run(hermes.HermesTrajectoryAgent().run(_ctx("not a task")))


def test_unknown_source_fails_before_network_access(monkeypatch):
    monkeypatch.setattr(hermes, "AsyncOpenAI", lambda **_: pytest.fail("unexpected OpenAI request"))
    monkeypatch.setattr(hermes.httpx, "AsyncClient", lambda **_: pytest.fail("unexpected Hermes request"))

    with pytest.raises(ValueError, match="Unsupported molt_source"):
        asyncio.run(hermes.HermesTrajectoryAgent().run(_ctx({"molt_source": "unknown"})))


def test_markerless_row_keeps_legacy_hermes_routing(monkeypatch):
    result, calls = _run(monkeypatch, _result())

    assert result.info["molt/source"] == "hermes_trajectory"
    assert len(calls) == 1


def test_hermes_bridge_accepts_verifier_free_opd_result(monkeypatch):
    monkeypatch.setenv("HERMES_TRAJECTORY_REWARD_MODE", "none")
    body = _result()["results"][0]
    body.pop("reward")
    body.pop("score")
    body["metadata"] = {"reward_mode": "none"}

    result, calls = _run(monkeypatch, {"results": [body]})

    assert result.reward == result.score == 0.0
    assert result.terminated is True and result.truncated is False
    assert result.info["hermes/reward_mode"] == "none"
    assert result.info["hermes/terminated_by_max_turns"] == 0.0
    assert result.info["hermes/accepted_without_tool_or_final"] == 0.0
    assert calls[0][1]["reward_mode"] == "none"


def test_hermes_bridge_accepts_verifier_free_no_tool_or_final_as_completed(monkeypatch):
    monkeypatch.setenv("HERMES_TRAJECTORY_REWARD_MODE", "none")
    body = _result()["results"][0]
    body.pop("reward")
    body.pop("score")
    body.update(
        success=False,
        completed=False,
        partial=True,
        error="model_returned_no_tool_call_or_final",
        metadata={"reward_mode": "none"},
    )

    result, _ = _run(monkeypatch, {"results": [body]})

    assert result.reward == result.score == 0.0
    assert result.terminated is True and result.truncated is False
    assert result.info["hermes/terminated_by_max_turns"] == 0.0
    assert result.info["hermes/accepted_without_tool_or_final"] == 1.0


def test_hermes_bridge_accepts_verifier_free_max_turn_cutoff_with_failed_tool_call(monkeypatch):
    monkeypatch.setenv("HERMES_TRAJECTORY_REWARD_MODE", "none")
    body = _result()["results"][0]
    body.pop("reward")
    body.pop("score")
    body.update(
        completed=False,
        partial=True,
        api_calls=hermes._MAX_TURNS,
        tool_stats={"terminal": {"count": 8, "success": 7, "failure": 1}},
        metadata={"reward_mode": "none"},
    )

    result, _ = _run(monkeypatch, {"results": [body]})

    assert result.reward == result.score == 0.0
    assert result.terminated is False and result.truncated is True
    assert result.info["hermes/terminated_by_max_turns"] == 1.0
    assert result.info["hermes/accepted_without_tool_or_final"] == 0.0
    assert result.info["hermes/api_calls"] == hermes._MAX_TURNS


@pytest.mark.parametrize(
    "overrides",
    [
        {"api_calls": hermes._MAX_TURNS - 1},
        {"success": False},
        {"error": "policy endpoint failed"},
    ],
)
def test_hermes_bridge_rejects_invalid_verifier_free_partial(monkeypatch, overrides):
    monkeypatch.setenv("HERMES_TRAJECTORY_REWARD_MODE", "none")
    body = _result()["results"][0]
    body.pop("reward")
    body.pop("score")
    body.update(
        completed=False,
        partial=True,
        api_calls=hermes._MAX_TURNS,
        metadata={"reward_mode": "none"},
    )
    body.update(overrides)

    with pytest.raises(RuntimeError):
        _run(monkeypatch, {"results": [body]})


def test_hermes_bridge_rejects_reward_in_verifier_free_mode(monkeypatch):
    monkeypatch.setenv("HERMES_TRAJECTORY_REWARD_MODE", "none")
    body = _result()["results"][0]
    body.pop("score")
    body["metadata"] = {"reward_mode": "none"}

    with pytest.raises(RuntimeError, match="must not include reward"):
        _run(monkeypatch, {"results": [body]})


def test_hermes_bridge_rejects_reward_mode_mismatch(monkeypatch):
    result = _result()["results"][0] | {"metadata": {"reward_mode": "none"}}
    with pytest.raises(RuntimeError, match="reward mode"):
        _run(monkeypatch, {"results": [result]})
