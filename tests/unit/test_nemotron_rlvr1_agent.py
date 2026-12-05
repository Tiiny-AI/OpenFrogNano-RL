# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest
import torch

_AGENT_PATH = Path(__file__).resolve().parents[2] / "examples" / "python" / "agents" / "nemotron_rlvr1_verifiable.py"


@pytest.fixture
def agent(monkeypatch, tmp_path):
    reward_path = tmp_path / "reward.py"
    reward_path.write_text(
        "calls = []\n"
        "def compute_score(data_source, solution_str, ground_truth):\n"
        "    calls.append((data_source, solution_str, ground_truth))\n"
        "    return {'score': 1.0, 'parsed': 1.0, 'route': 'ignored'}\n"
    )
    monkeypatch.setenv("NEMOTRON_RLVR1_REWARD_PATH", str(reward_path))
    spec = importlib.util.spec_from_file_location("nemotron_rlvr1_agent", _AGENT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("payload", "data_source"),
    [
        (
            {"answer_format": "terminal_label_v2", "allowed_labels": ["A", "B"], "expected_answer": "A"},
            "nemotron_rlvr1/mcqa",
        ),
        ({"expected_answer": "42"}, "nemotron_rlvr1/reasoning_gym"),
        ({"schema": {"type": "object"}, "schema_sha256": "abc"}, "nemotron_rlvr1/structured_output"),
    ],
)
def test_step_routes_deterministic_ground_truth(agent, payload, data_source):
    ground_truth = json.dumps(payload)
    result = asyncio.run(
        agent.NemotronRLVR1Env().step(
            {"action_text": "answer", "label": {"style": "rule", "ground_truth": ground_truth}}
        )
    )

    assert agent._REWARD.calls == [(data_source, "answer", ground_truth)]
    assert result.reward.dtype == torch.float32
    assert result.reward.item() == 1.0
    assert result.info["rlvr1_correct"].item() == 1.0
    assert result.info[f"rlvr1_{data_source.rsplit('/', 1)[-1]}"].item() == 1.0
    assert all(isinstance(value, torch.Tensor) for value in result.info.values())


@pytest.mark.parametrize(
    ("ground_truth", "message"),
    [
        (json.dumps({"expected_answer": "A", "schema": {"type": "string"}}), "Unsupported or ambiguous"),
        ("{", "not valid JSON"),
    ],
)
def test_step_rejects_invalid_ground_truth(agent, ground_truth, message):
    label = {"style": "rule", "ground_truth": ground_truth}

    with pytest.raises(ValueError, match=message):
        asyncio.run(agent.NemotronRLVR1Env().step({"action_text": "A", "label": label}))
