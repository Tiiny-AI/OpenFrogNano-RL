# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-turn rewards for the deterministic Nemotron RLVR1 subset."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import torch

from molt.agents import Env, Result, StepEnvRunner

_REWARD_PATH = os.environ.get("NEMOTRON_RLVR1_REWARD_PATH")
if not _REWARD_PATH:
    raise RuntimeError("Set NEMOTRON_RLVR1_REWARD_PATH to the deterministic RLVR1 reward module.")
_REWARD_PATH = Path(_REWARD_PATH).expanduser()
if not _REWARD_PATH.is_file():
    raise FileNotFoundError(f"RLVR1 reward module not found: {_REWARD_PATH}")
_REWARD_SPEC = importlib.util.spec_from_file_location("nemotron_rlvr1_reward", _REWARD_PATH)
if _REWARD_SPEC is None or _REWARD_SPEC.loader is None:
    raise ImportError(f"Could not load RLVR1 reward module: {_REWARD_PATH}")
_REWARD = importlib.util.module_from_spec(_REWARD_SPEC)
_REWARD_SPEC.loader.exec_module(_REWARD)


class NemotronRLVR1Env(Env):
    async def step(self, state) -> Result:
        label = state.get("label")
        if not isinstance(label, dict) or label.get("style") != "rule":
            raise ValueError("RLVR1 label must be a rule-style reward_model object")
        ground_truth = label.get("ground_truth")
        if not isinstance(ground_truth, str):
            raise ValueError("RLVR1 reward_model.ground_truth must be a JSON string")
        try:
            payload = json.loads(ground_truth)
        except json.JSONDecodeError as exc:
            raise ValueError("RLVR1 ground_truth is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("RLVR1 ground_truth must decode to an object")

        keys = set(payload)
        if keys == {"answer_format", "allowed_labels", "expected_answer"}:
            data_source = "nemotron_rlvr1/mcqa"
        elif keys == {"expected_answer"}:
            data_source = "nemotron_rlvr1/reasoning_gym"
        elif keys == {"schema", "schema_sha256"}:
            data_source = "nemotron_rlvr1/structured_output"
        else:
            raise ValueError(f"Unsupported or ambiguous RLVR1 ground_truth keys: {sorted(keys)}")

        result = _REWARD.compute_score(data_source, state["action_text"], ground_truth)
        score = result.get("score") if isinstance(result, dict) else None
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            raise ValueError("RLVR1 verifier must return a finite numeric score")
        reward = torch.tensor(float(score), dtype=torch.float32)
        info = {
            f"rlvr1_{key}": torch.tensor(float(value), dtype=torch.float32)
            for key, value in result.items()
            if key != "score" and isinstance(value, (bool, int, float))
        }
        info.update(
            {
                "rlvr1_correct": reward,
                "rlvr1_mcqa": torch.tensor(float(data_source.endswith("/mcqa"))),
                "rlvr1_reasoning_gym": torch.tensor(float(data_source.endswith("/reasoning_gym"))),
                "rlvr1_structured_output": torch.tensor(float(data_source.endswith("/structured_output"))),
            }
        )
        return Result(reward=reward, info=info)


class AgentRunner(StepEnvRunner):
    def __init__(self):
        super().__init__(NemotronRLVR1Env)
