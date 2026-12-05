# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-turn Qwen3.5 reward shaped only by thinking length."""

from molt.agents import Env, Result, StepEnvRunner

_SHORT_THINKING_TOKENS = 3000
_THINK_CLOSE = "</think>"


class ThinkingLengthEnv(Env):
    async def step(self, state) -> Result:
        return Result(reward=0.0, terminated=True)


class AgentRunner(StepEnvRunner):
    def __init__(self):
        super().__init__(ThinkingLengthEnv)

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
    ):
        trajectory = await super().execute(
            prompt,
            label,
            sampling_params,
            max_length,
            hf_tokenizer,
            llm_engine,
            images=images,
            tools=tools,
            rollout_context=rollout_context,
        )
        if len(trajectory.action_ranges) != 1:
            raise ValueError(f"Thinking-length reward requires one generated action, got {len(trajectory.action_ranges)}")

        action_start, action_end = trajectory.action_ranges[0]
        action_tokens = trajectory.observation_tokens[action_start:action_end]
        close_tokens = hf_tokenizer(
            text=_THINK_CLOSE, add_special_tokens=False, return_tensors="pt"
        )["input_ids"][0].tolist()
        if not close_tokens:
            raise ValueError("The tokenizer produced no tokens for </think>")

        close_start = next(
            (
                index
                for index in range(len(action_tokens) - len(close_tokens) + 1)
                if action_tokens[index : index + len(close_tokens)] == close_tokens
            ),
            None,
        )
        close_found = close_start is not None
        thinking_tokens = close_start + len(close_tokens) if close_found else len(action_tokens)

        remaining_context = max_length - action_start - trajectory.image_budget
        configured_cap = sampling_params.max_tokens
        effective_cap = min(configured_cap, remaining_context) if configured_cap is not None else remaining_context
        if effective_cap <= _SHORT_THINKING_TOKENS:
            raise ValueError(
                f"Effective generation cap must exceed {_SHORT_THINKING_TOKENS} tokens, got {effective_cap}"
            )

        if trajectory.truncated:
            reward = -1.0
        elif thinking_tokens <= _SHORT_THINKING_TOKENS:
            reward = 1.0
        else:
            reward = 1.0 - 2.0 * (thinking_tokens - _SHORT_THINKING_TOKENS) / (
                effective_cap - _SHORT_THINKING_TOKENS
            )
            reward = max(-1.0, min(1.0, reward))

        trajectory.reward = reward
        trajectory.scores = reward
        trajectory.extra_logs = {
            "thinking_tokens": thinking_tokens,
            "think_close_found": close_found,
            "effective_generation_cap": effective_cap,
            "length_truncated": trajectory.truncated,
        }
        return trajectory
