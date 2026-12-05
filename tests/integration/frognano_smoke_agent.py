"""Synthetic two-turn agent for infrastructure acceptance, never a task benchmark.

Rewards are deliberately assigned by attempt index to guarantee mixed groups.
The model generates real tokens through the normal captured chat/router path.
"""

import asyncio
from copy import deepcopy

from openai import AsyncOpenAI

from molt.agents.base import Result
from molt.agents.chat_agent import ChatAgent, ChatAgentRunner


class SmokeAgent(ChatAgent):
    async def run(self, ctx):
        async with AsyncOpenAI(base_url=ctx.base_url, api_key=ctx.api_key) as client:
            messages = list(ctx.messages)
            response = await client.chat.completions.create(
                model=ctx.model_name,
                messages=messages,
                max_tokens=16,
                temperature=1.0,
                top_p=1.0,
            )
            # Explicitly synthetic tool latency to force a request-boundary refit
            # between two turns during the mixed-version acceptance experiment.
            await asyncio.sleep(float(ctx.label.get("tool_delay_seconds", 0)))
            # Match Hermes XML tool feedback: this is a continuation, not a new user query.
            messages += [
                {"role": "assistant", "content": response.choices[0].message.content or ""},
                {"role": "user", "content": "<tool_response>Calculation finished. Continue briefly.</tool_response>"},
            ]
            await client.chat.completions.create(
                model=ctx.model_name,
                messages=messages,
                max_tokens=16,
                temperature=1.0,
                top_p=1.0,
            )
        score = float(ctx.label["success"])
        return Result(reward=score, score=score, info={"smoke/synthetic_reward": True})


class AgentRunner(ChatAgentRunner):
    drop_group_on_error = True

    def __init__(self):
        super().__init__(SmokeAgent)
        self.attempt = 0

    async def execute(self, **kwargs):
        label = deepcopy(kwargs["label"])
        label["success"] = 0 if label.get("uniform") else self.attempt % 2
        self.attempt += 1
        kwargs["label"] = label
        return await super().execute(**kwargs)
