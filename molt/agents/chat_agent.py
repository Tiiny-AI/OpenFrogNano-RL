# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Chat-completion agent — public face for the chat-agent path.

Subclass `ChatAgent` and implement `run(ctx)`. The rollout is a true black
box: any stock OpenAI *or* Anthropic client (opencode, claude code,
AgentScope, ...) just points at the session URL with `api_key=EMPTY`. The
server transparently captures the token trace because the URL carries the
session id as a path prefix (`/s/<id>`). No `extra_body`, no `logprobs=True`,
no auth/session plumbing leaks into agent code.

    from openai import AsyncOpenAI
    from molt.agents import ChatAgent, ChatAgentRunner, ChatContext, Result

    class MyAgent(ChatAgent):
        async def run(self, ctx: ChatContext) -> Result:
            client = AsyncOpenAI(base_url=ctx.base_url, api_key=ctx.api_key)
            resp = await client.chat.completions.create(
                model=ctx.model_name,
                messages=list(ctx.messages),  # the dataset row, ready to send
                max_tokens=ctx.sampling_params.max_tokens,
            )
            return Result(reward=grade(resp.choices[0].message.content, ctx.label))

    class AgentRunner(ChatAgentRunner):
        def __init__(self):
            super().__init__(MyAgent)

Same server, Anthropic wire — point `AsyncAnthropic` at `ctx.session_url`
(no `/v1` suffix; the SDK appends `/v1/messages` itself):

    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(base_url=ctx.session_url, api_key=ctx.api_key)
    msg = await client.messages.create(
        model=ctx.model_name,
        messages=list(ctx.messages),
        max_tokens=ctx.sampling_params.max_tokens,
    )
    text = msg.content[0].text

A FastAPI vLLM server runs on loopback under `ctx.session_url`. The same
endpoint also serves external HTTP callers (third-party agent frameworks that
speak either the OpenAI or the Anthropic HTTP wire protocol).
"""

from __future__ import annotations

import asyncio
import copy
import base64
import io
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from molt.agents._chat_server import (
    ChatServerState,
    mount_session_capture,
    serve_on_current_loop,
    stitch_session,
)
from molt.agents.base import Result, Runner, Trajectory
from molt.agents.trajectory_archive import ArchiveWriter, TrajectoryArchive, utc_now
from molt.utils.logging_utils import init_logger

# The chat server registers this as the policy model id; agents request it via
# ``ctx.model_name`` (vLLM validates ``request.model`` against served names).
_SERVED_MODEL_NAME = "policy"

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# ChatContext — per-rollout bundle handed to ChatAgent.run().
# ---------------------------------------------------------------------------
@dataclass
class ChatContext:
    # The dataset row as OpenAI wire-format messages: system/multi-turn structure preserved,
    # `<image>` placeholders inlined as image_url data URIs. Send them verbatim
    # (`messages=list(ctx.messages)`) — the chat server renders them once with the model's own
    # template, so step and chat runners consume the SAME chat-format dataset.
    messages: list
    # The dataset row's `tools` column (--data.tools_key): OpenAI function-call schemas, the
    # same ones the step runner renders into its prompt. None when the dataset has none.
    tools: list | None
    prompt: str  # the last user turn's text — a scalar view of the task (grading/logging)
    label: Any
    images: list | None
    # Session-scoped base_url WITH the "/v1" suffix, e.g.
    # "http://127.0.0.1:port/s/<sid>/v1". Point a stock OpenAI client here
    # (the SDK appends "/chat/completions"); every call is traced transparently.
    base_url: str
    # The same session root WITHOUT "/v1", e.g. ".../s/<sid>". Point a stock
    # Anthropic client here — AsyncAnthropic appends "/v1/messages" itself.
    session_url: str
    model_name: str
    api_key: str  # always "EMPTY" — session lives in base_url, not auth
    session_id: str  # raw id; rarely needed once base_url carries it
    sampling_params: Any
    max_length: int
    archive: TrajectoryArchive | None = None
    max_turns: int | None = None
    eval_seed: int | None = None
    zero_reward_on_truncation: bool = False
    eval_job_id: str | None = None
    count_repeated_think_close_turns: Callable[[], int] | None = None


def _count_repeated_think_close_turns(trajectories: list[Trajectory], hf_tokenizer: Any) -> int:
    tokenizer = getattr(hf_tokenizer, 'tokenizer', hf_tokenizer)
    close_id = tokenizer.convert_tokens_to_ids('</think>')
    if close_id is None or tokenizer.convert_ids_to_tokens(close_id) != '</think>':
        raise ValueError('repeated_think_close_penalty requires a standalone </think> token')
    return sum(
        trajectory.observation_tokens[start:end].count(close_id) >= 2
        for trajectory in trajectories
        for start, end in trajectory.action_ranges
    )


# ---------------------------------------------------------------------------
# ChatAgent — behavior class for the chat-agent path. User owns the loop and uses
# `openai.AsyncOpenAI` directly.
# ---------------------------------------------------------------------------
class ChatAgent(ABC):
    def __init__(self, *args, **kwargs):
        pass

    async def cancel(self, ctx: ChatContext):
        """Acknowledge termination of remote tools/scoring for this exact session.

        Async eval requires this or a worker cleanup hook. Closing an HTTP client
        alone does not prove that its remote tools have stopped.
        """
        raise NotImplementedError('Agent must implement remote cancellation for async eval')

    @abstractmethod
    async def run(self, ctx: ChatContext) -> Result:
        """Run one episode against an OpenAI-compatible endpoint and score it.

        Point ``openai.AsyncOpenAI(base_url=ctx.base_url, api_key=ctx.api_key)``
        at the session URL; every call through it is traced and stitched into a
        single training Trajectory automatically. Start from ``ctx.messages`` /
        ``ctx.tools`` (the dataset row, ready to send verbatim), grade against
        ``ctx.label``, and respect ``ctx.sampling_params`` / ``ctx.max_length``
        for the generation budget.

        Returns:
            Result with a scalar ``reward`` (required); ``score`` and ``info``
            are optional (same contract as ``Env.step``).
        """
        raise NotImplementedError


def _pil_data_uri(pil) -> str:
    buf = io.BytesIO()
    pil.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _extract_prompt_text(prompt) -> str:
    """Scalar text view of the last user turn: its text parts joined, images skipped.

    Multimodal rows carry list content ([{type:text}, {type:image_url}, ...]); keeping only
    the text guarantees ChatContext.prompt / grading always receive a plain string.
    """
    if not isinstance(prompt, list):
        return str(prompt)
    last_user = next((m for m in reversed(prompt) if m.get("role") == "user"), None)
    content = last_user.get("content") if last_user else ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    return "".join(part.get("text") or "" for part in content if isinstance(part, dict) and part.get("type") == "text")


def _wire_messages(prompt, images) -> list:
    """Dataset row -> OpenAI wire-format messages, ready to send verbatim.

    Each ``<image>`` in a user turn's text consumes the next image of the row's images
    column (in order) as an ``image_url`` data URI — the wire analogue of the step
    path's placeholder expansion, so both runners read the dataset identically.
    Structured (list) content and images the text never references pass through on
    ``ctx.images`` untouched."""
    messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
    from molt.utils.vlm_utils import load_images  # lazy: PIL/vision deps only on VLM rows

    pil_images = list(load_images(images)) if images else []
    out = []
    for msg in messages:
        content = msg.get("content")
        if pil_images and msg.get("role") == "user" and isinstance(content, str) and "<image>" in content:
            parts = []
            for i, chunk in enumerate(content.split("<image>")):
                if i:
                    # More markers than images: keep the literal marker so the mismatch
                    # surfaces at the processor's count check instead of vanishing here.
                    parts.append(
                        {"type": "image_url", "image_url": {"url": _pil_data_uri(pil_images.pop(0))}}
                        if pil_images
                        else {"type": "text", "text": "<image>"}
                    )
                if chunk:
                    parts.append({"type": "text", "text": chunk})
            msg = {**msg, "content": parts}
        out.append(msg)
    return out


# ---------------------------------------------------------------------------
# ChatAgentRunner — drives a ChatAgent subclass; stitches its chat traces into
# a list of Trajectory step-samples the trainer consumes.
# ---------------------------------------------------------------------------
class ChatAgentRunner(Runner):
    # The dataset hands the chat messages through raw (--data.apply_chat_template is required —
    # asserted at startup); the chat server renders them exactly once via the model's own chat
    # template. A dataset pre-render would double-template and drop the image on
    # structured-content VLMs.
    PRERENDER_PROMPT = False

    def __init__(self, agent_cls: type[ChatAgent]):
        assert issubclass(agent_cls, ChatAgent), "agent_cls must inherit from ChatAgent"
        self.agent_cls = agent_cls
        self.reasoning_effort: str | None = None
        self._state: ChatServerState | None = None
        self._server_root: str | None = None
        self._server_task: asyncio.Task | None = None
        self._boot_lock = asyncio.Lock()  # serialize first-call server bring-up
        self._archive_writer: ArchiveWriter | None = None
        self._eval_contexts = {}

    async def prepare_eval_job(self, job_id, *, remote_clean_available=False):
        if self._eval_contexts:
            raise RuntimeError('Previous eval sessions are still active')
        if not remote_clean_available:
            if self.agent_cls.cancel is ChatAgent.cancel:
                raise RuntimeError('Async eval requires agent.cancel(ctx) or async_cleanup_hook')
            validate = getattr(self.agent_cls, 'validate_async_eval', None)
            if validate is not None:
                await validate()
        self._eval_job = job_id

    async def cancel_eval_job(self, job_id, *, remote_clean=False):
        if getattr(self, '_eval_job', None) != job_id:
            raise RuntimeError('Chat runner eval job mismatch')
        active = list(self._eval_contexts.values())
        for agent, ctx in active:
            self._state.discard(ctx.session_id)
        if not remote_clean:
            await asyncio.gather(*(agent.cancel(ctx) for agent, ctx in active))
        self._eval_job = None
        self._eval_contexts.clear()

    async def aclose(self):
        """Release this runner's HTTP listener after its executions finish or cancel."""
        async with self._boot_lock:
            task = self._server_task
            if task is None:
                return
            task.cancel()
            waiter = asyncio.gather(task, return_exceptions=True)
            cancelled = False
            while not waiter.done():
                try:
                    await asyncio.shield(waiter)
                except asyncio.CancelledError:
                    cancelled = True
            result = waiter.result()[0]
            self._server_task = self._server_root = self._state = None
            if cancelled:
                raise asyncio.CancelledError
            if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                raise result

    async def _ensure_server(self, llm_engine, hf_tokenizer, max_length, sampling_params):
        """Bring the chat forwarder up once, on the actor's OWN event loop.
        It forwards each turn over HTTP to the router (via the transport's shared aiohttp
        session). Concurrent first calls are serialized; later return at once."""
        if self._state is not None:
            return
        async with self._boot_lock:
            if self._state is not None:
                return
            from fastapi import FastAPI

            app = FastAPI()

            @app.get("/health")
            async def _health():
                return {"status": "ok", "model": _SERVED_MODEL_NAME}

            # transport = the shared RouterGenerateClient; the forwarder renders each turn client-side
            # and generates token-in via the transport (/inference/v1/generate) — see _chat_server.
            state = ChatServerState(
                llm_engine,
                hf_tokenizer,
                _SERVED_MODEL_NAME,
                max_length,
                sampling_params,
                reasoning_effort=self.reasoning_effort,
            )
            mount_session_capture(app, state)
            external = os.environ.get("MOLT_CHAT_SERVER_EXTERNAL", "0")
            if external not in {"0", "1"}:
                raise ValueError("MOLT_CHAT_SERVER_EXTERNAL must be 0 or 1")
            bind_host = advertise_host = "127.0.0.1"
            if external == "1":
                from ray.util import get_node_ip_address

                bind_host = "0.0.0.0"
                advertise_host = get_node_ip_address()
            port, self._server_task = await serve_on_current_loop(app, host=bind_host)
            self._server_root = f"http://{advertise_host}:{port}"
            self._state = state
            logger.info(f"Chat server ready at {self._server_root} (model={_SERVED_MODEL_NAME})")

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
        started, started_at = time.monotonic(), utc_now()
        await self._ensure_server(llm_engine, hf_tokenizer, max_length, sampling_params)
        session_id = uuid4().hex
        messages = _wire_messages(prompt, images)
        # Scalar view of the task for grading/logging (and Trajectory.prompt): the last user
        # turn's text — taken from the RAW row (wire messages may have inlined its images).
        prompt_text = _extract_prompt_text(prompt)
        # Pass THIS call's sampling_params so the server defaults each turn to the right train-vs-eval
        # temperature/max_tokens even if the agent doesn't re-send them (see _Session.sampling_params).
        self._state.open(session_id, prompt_text, label, images, sampling_params, max_length=max_length)
        eval_job = getattr(self, '_eval_job', None)
        if eval_job is not None:
            llm_engine.eval_sessions = getattr(llm_engine, 'eval_sessions', {})
            llm_engine.eval_sessions[session_id] = eval_job
        session_root = f"{self._server_root}/s/{session_id}"
        archive = None
        if root := os.environ.get('MOLT_TRAJECTORY_DIR'):
            try:
                if self._archive_writer is None:
                    self._archive_writer = ArchiveWriter()
                archive = TrajectoryArchive(root, rollout_context, session_id, self._state.model_name,
                                            hf_tokenizer, sampling_params, started_at, started)
                archive.writer = self._archive_writer
            except Exception as exc:
                if self._archive_writer is not None:
                    self._archive_writer.warn(session_id, root, exc)
                else:
                    try:
                        logger.warning('trajectory_archive initialization failed type=%s', type(exc).__name__)
                    except Exception:
                        pass
        count_repeated_think_close_turns = None
        if (rollout_context or {}).get('repeated_think_close_penalty'):
            def count_repeated_think_close_turns():
                return _count_repeated_think_close_turns(self._state.sessions[session_id].trajectories, hf_tokenizer)

        ctx = ChatContext(
            messages=messages,
            tools=tools,
            prompt=prompt_text,
            label=label,
            images=images,
            base_url=f"{session_root}/v1",
            session_url=session_root,
            model_name=self._state.model_name,
            api_key="EMPTY",
            session_id=session_id,
            sampling_params=sampling_params,
            max_length=max_length,
            archive=archive,
            max_turns=(rollout_context or {}).get('max_turns'),
            eval_seed=(rollout_context or {}).get('eval_seed'),
            zero_reward_on_truncation=(rollout_context or {}).get('zero_reward_on_truncation', False),
            eval_job_id=eval_job,
            count_repeated_think_close_turns=count_repeated_think_close_turns,
        )
        result = error = None
        archive_session = None
        agent = self.agent_cls()
        if eval_job is not None:
            self._eval_contexts[session_id] = (agent, ctx)
        try:
            returned = await agent.run(ctx)
            if not isinstance(returned, Result):
                raise TypeError(f"ChatAgent.run must return a Result, got {type(returned).__name__}")
            result = returned
            if result.info and result.info.get('swe/wait_timeout'):
                session = self._state.sessions[session_id]
                if not session.trajectories:
                    # No invented actions: the observed task prompt is a zero-loss
                    # row so a first-call timeout still counts as a scored failure.
                    tokenizer = getattr(hf_tokenizer, 'tokenizer', hf_tokenizer)
                    ids = tokenizer.encode(prompt_text, add_special_tokens=True)[:max_length]
                    session.trajectories.append(Trajectory(prompt=prompt_text, label=label, images=images,
                        observation_text=prompt_text, observation_tokens=ids,
                        rollout_log_probs=[0.0] * len(ids)))
                trajectories = stitch_session(self._state, session_id, result)
                # A model callback can outlive its caller's HTTP timeout. Freeze
                # the captured prefix before it resumes and appends late tokens.
                archive_session = copy.copy(session)
                archive_session.trajectories = copy.deepcopy(trajectories)
                archive_session.lock = asyncio.Lock()
                return archive_session.trajectories
            return stitch_session(self._state, session_id, result)
        except BaseException as exc:
            error = exc
            raise
        finally:
            finished_at, elapsed = utc_now(), time.monotonic() - started
            try:
                if archive is not None:
                    try:
                        await self._archive_writer.save(archive, archive_session or self._state.sessions.get(session_id),
                                                        result, error, finished_at, elapsed)
                    except Exception as exc:
                        self._archive_writer.warn(archive.rollout_id, archive.path, exc)
            finally:
                self._state.discard(session_id)
                # Keep ownership records through cutoff cleanup, even if an
                # aborted model callback makes the local agent finish first.
                if eval_job is None:
                    self._eval_contexts.pop(session_id, None)
                if eval_job is not None:
                    llm_engine.eval_sessions.pop(session_id, None)
