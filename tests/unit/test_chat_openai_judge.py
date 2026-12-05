import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


_AGENT_PATH = Path(__file__).parents[2] / "examples/python/agents/chat_openai_judge.py"
_SPEC = importlib.util.spec_from_file_location("chat_openai_judge", _AGENT_PATH)
judge = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(judge)


def test_parse_quality_accepts_json_and_fence():
    assert judge._parse_quality('{"quality": 0.75}') == 0.75
    assert judge._parse_quality("```json\n{\"quality\": 0.25}\n```") == 0.25


@pytest.mark.parametrize(
    "content",
    [
        "{}",
        '{"quality": true}',
        '{"quality": "0.5"}',
        '{"quality": NaN}',
        '{"quality": 1.1}',
        "explanation {\"quality\": 0.5}",
    ],
)
def test_parse_quality_rejects_invalid_scores(content):
    with pytest.raises(ValueError):
        judge._parse_quality(content)


class _Completions:
    def __init__(self, owner):
        self.owner = owner

    async def create(self, **kwargs):
        self.owner.calls.append(kwargs)
        if kwargs["model"] == "policy":
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="candidate answer"))])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"quality": 0.8}'))])


class _Client:
    def __init__(self, calls, **kwargs):
        self.calls = calls
        self.kwargs = kwargs
        self.chat = SimpleNamespace(completions=_Completions(self))
        calls.append(("client", kwargs, self))


def _ctx():
    return SimpleNamespace(
        messages=[{"role": "user", "content": "What is 2+2?"}],
        base_url="http://policy.local/s/abc/v1",
        api_key="EMPTY",
        model_name="policy",
        sampling_params=SimpleNamespace(max_tokens=32, temperature=0.7, top_p=0.9),
    )


def _configure(monkeypatch):
    monkeypatch.setenv("MOLT_JUDGE_BASE_URL", "https://judge.example/v1")
    monkeypatch.setenv("MOLT_JUDGE_API_KEY", "secret-token")
    monkeypatch.setenv("MOLT_JUDGE_MODEL", "judge-model")


def test_policy_and_judge_are_separate_single_calls(monkeypatch):
    _configure(monkeypatch)
    calls = []

    def client_factory(**kwargs):
        return _Client(calls, **kwargs)

    monkeypatch.setattr(judge, "AsyncOpenAI", client_factory)
    result = asyncio.run(judge.OpenAIJudgeAgent().run(_ctx()))

    clients = [entry for entry in calls if isinstance(entry, tuple) and entry[0] == "client"]
    completions = [entry for entry in calls if isinstance(entry, dict)]
    assert len(clients) == 2
    assert clients[0][1] == {"base_url": "http://policy.local/s/abc/v1", "api_key": "EMPTY"}
    assert clients[1][1] == {
        "base_url": "https://judge.example/v1",
        "api_key": "secret-token",
        "max_retries": 0,
        "timeout": 120.0,
    }
    assert [call["model"] for call in completions] == ["policy", "judge-model"]
    assert completions[1]["max_tokens"] == 256
    assert result.reward.item() == pytest.approx(0.4)
    assert result.score.item() == pytest.approx(0.8)
    assert result.info == {
        "judge/quality": 0.8,
        "judge/reward": 0.4,
        "judge/failed": 0.0,
        "judge_score": 0.8,
        "judge_quality_reward": 0.4,
    }
    assert "https://judge.example/v1" not in completions[0]["messages"][0]["content"]
    assert completions[1]["messages"][1]["content"]


def test_judge_failure_keeps_sample_with_zero_quality(monkeypatch):
    _configure(monkeypatch)

    class _FailingCompletions(_Completions):
        async def create(self, **kwargs):
            self.owner.calls.append(kwargs)
            if kwargs["model"] == "policy":
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])
            raise RuntimeError("judge unavailable")

    class _FailingClient(_Client):
        def __init__(self, calls, **kwargs):
            self.calls = calls
            self.kwargs = kwargs
            self.chat = SimpleNamespace(completions=_FailingCompletions(self))
            calls.append(("client", kwargs, self))

    # Keep one shared call list so the test also proves both calls occurred.
    calls = []
    monkeypatch.setattr(judge, "AsyncOpenAI", lambda **kwargs: _FailingClient(calls, **kwargs))
    result = asyncio.run(judge.OpenAIJudgeAgent().run(_ctx()))

    assert result.reward.item() == 0.0
    assert result.score.item() == 0.0
    assert result.info["judge/failed"] == 1.0
    assert len([entry for entry in calls if isinstance(entry, tuple) and entry[0] == "client"]) == 2


def test_required_judge_configuration_is_validated(monkeypatch):
    for name in ("MOLT_JUDGE_BASE_URL", "MOLT_JUDGE_API_KEY", "MOLT_JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
        with pytest.raises(ValueError, match=name):
            judge.OpenAIJudgeAgent()
        monkeypatch.setenv(name, "configured")
