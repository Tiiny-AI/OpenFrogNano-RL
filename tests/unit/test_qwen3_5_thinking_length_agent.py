# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from molt.agents import StepEnvRunner, Trajectory

_AGENT_PATH = Path(__file__).resolve().parents[2] / "examples" / "python" / "agents" / "qwen3_5_thinking_length.py"
_SPEC = importlib.util.spec_from_file_location("qwen3_5_thinking_length_agent", _AGENT_PATH)
_AGENT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_AGENT)


class _Tokenizer:
    def __call__(self, text=None, add_special_tokens=False, return_tensors="pt"):
        assert text == "</think>"
        return {"input_ids": torch.tensor([[900, 901]], dtype=torch.long)}


def _trajectory(action_tokens, *, prompt_tokens=10, truncated=False):
    tokens = [1] * prompt_tokens + action_tokens
    return Trajectory(
        prompt="prompt",
        label=None,
        images=None,
        observation_text="prompt",
        observation_tokens=tokens,
        action_ranges=[(prompt_tokens, len(tokens))],
        off_policy_action_lens=[0],
        truncated=truncated,
    )


def _score(monkeypatch, trajectory, *, max_tokens=5000, max_length=6000):
    async def execute(self, *args, **kwargs):
        return trajectory

    monkeypatch.setattr(StepEnvRunner, "execute", execute)
    return asyncio.run(
        _AGENT.AgentRunner().execute(
            "prompt",
            None,
            SimpleNamespace(max_tokens=max_tokens),
            max_length,
            _Tokenizer(),
            None,
        )
    )


def test_exact_close_tag_includes_delimiter_at_short_boundary(monkeypatch):
    result = _score(monkeypatch, _trajectory([7] * 2998 + [900, 901]))

    assert result.reward == 1.0
    assert result.scores == 1.0
    assert result.extra_logs == {
        "thinking_tokens": 3000,
        "think_close_found": True,
        "effective_generation_cap": 5000,
        "length_truncated": False,
    }


def test_missing_close_tag_counts_full_generated_action(monkeypatch):
    result = _score(monkeypatch, _trajectory([7] * 4000))

    assert result.reward == pytest.approx(0.0)
    assert result.extra_logs["thinking_tokens"] == 4000
    assert result.extra_logs["think_close_found"] is False


def test_reward_uses_remaining_context_as_effective_cap(monkeypatch):
    result = _score(
        monkeypatch,
        _trajectory([7] * 3950, prompt_tokens=100),
        max_tokens=6000,
        max_length=5000,
    )

    assert result.reward == pytest.approx(0.0)
    assert result.extra_logs["effective_generation_cap"] == 4900


def test_truncation_overrides_short_thinking_reward(monkeypatch):
    result = _score(monkeypatch, _trajectory([7] * 10 + [900, 901], truncated=True))

    assert result.reward == -1.0
    assert result.extra_logs["thinking_tokens"] == 12
    assert result.extra_logs["length_truncated"] is True


def test_partial_close_tag_does_not_match(monkeypatch):
    result = _score(monkeypatch, _trajectory([7] * 3499 + [900, 902]))

    assert result.extra_logs["thinking_tokens"] == 3501
    assert result.extra_logs["think_close_found"] is False
    assert result.reward == pytest.approx(0.499)


def test_effective_cap_must_exceed_short_threshold(monkeypatch):
    with pytest.raises(ValueError, match="must exceed 3000"):
        _score(monkeypatch, _trajectory([7] * 10), max_tokens=3000)
