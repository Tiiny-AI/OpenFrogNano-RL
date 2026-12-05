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

"""Unit tests for chat-agent prompt helpers."""

import asyncio

import pytest


def _import_helpers():
    try:
        from molt.agents.chat_agent import _extract_prompt_text
    except ImportError as exc:
        pytest.skip(f"chat_agent dependencies not available: {exc}")
    return _extract_prompt_text


def test_extract_prompt_text_uses_last_string_user_turn():
    _extract_prompt_text = _import_helpers()
    prompt = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "first"},
        {"role": "user", "content": "last"},
    ]
    assert _extract_prompt_text(prompt) == "last"


def test_extract_prompt_text_handles_scalar_prompt():
    _extract_prompt_text = _import_helpers()
    assert _extract_prompt_text("plain prompt") == "plain prompt"


def test_extract_prompt_text_extracts_text_from_structured_content():
    _extract_prompt_text = _import_helpers()
    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                {"type": "text", "text": "world"},
            ],
        }
    ]
    assert _extract_prompt_text(prompt) == "hello world"


def test_extract_prompt_text_returns_empty_string_when_no_user_turn():
    _extract_prompt_text = _import_helpers()
    assert _extract_prompt_text([{"role": "system", "content": "system only"}]) == ""


def test_extract_prompt_text_follows_last_user_turn_over_earlier_string():
    """The scalar view is the LAST user turn's text, even when an earlier user turn was a
    plain string and the final one carries structured (text + image) content."""
    _extract_prompt_text = _import_helpers()
    prompt = [
        {"role": "user", "content": "earlier"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "final"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ],
        },
    ]
    assert _extract_prompt_text(prompt) == "final"


def _boot_chat_server(monkeypatch, external=None):
    import molt.agents.chat_agent as chat_agent

    class _Agent(chat_agent.ChatAgent):
        async def run(self, ctx):
            raise AssertionError("not called")

    hosts = []

    async def serve(app, host):
        hosts.append(host)
        return 32123, None

    monkeypatch.setattr(chat_agent, "ChatServerState", lambda *args, **kwargs: object())
    monkeypatch.setattr(chat_agent, "mount_session_capture", lambda *args: None)
    monkeypatch.setattr(chat_agent, "serve_on_current_loop", serve)
    if external is None:
        monkeypatch.delenv("MOLT_CHAT_SERVER_EXTERNAL", raising=False)
    else:
        monkeypatch.setenv("MOLT_CHAT_SERVER_EXTERNAL", external)

    runner = chat_agent.ChatAgentRunner(_Agent)
    asyncio.run(runner._ensure_server(None, None, 128, None))
    return runner, hosts


def test_chat_server_defaults_to_loopback(monkeypatch):
    runner, hosts = _boot_chat_server(monkeypatch)

    assert hosts == ["127.0.0.1"]
    assert runner._server_root == "http://127.0.0.1:32123"


def test_rollout_truncation_policy_reaches_chat_context(monkeypatch):
    from types import SimpleNamespace
    import molt.agents.chat_agent as chat

    seen = []
    class Agent(chat.ChatAgent):
        async def run(self, ctx):
            seen.append(ctx.zero_reward_on_truncation)
            return chat.Result(reward=0.)

    runner = chat.ChatAgentRunner(Agent)
    runner._state = SimpleNamespace(open=lambda *a, **k: None, discard=lambda *a: None, model_name='policy')
    runner._server_root = 'http://unused'
    monkeypatch.delenv('MOLT_TRAJECTORY_DIR', raising=False)
    monkeypatch.setattr(chat, 'stitch_session', lambda *a: [])
    for context in [None, {'zero_reward_on_truncation': True}]:
        asyncio.run(runner.execute('p', 'l', None, 128, None, None, rollout_context=context))
    assert seen == [False, True]


def test_repeated_close_check_uses_sampled_turns_only(monkeypatch):
    from types import SimpleNamespace
    import molt.agents.chat_agent as chat

    close_id = 42
    normal = chat.Trajectory(prompt='p', label='l', images=None, observation_text='',
                             observation_tokens=[close_id, close_id])
    normal.append_action([close_id, 1])
    normal.append_feedback('', '', [close_id, close_id])
    normal.append_action([close_id, 2])
    repeated = chat.Trajectory(prompt='p', label='l', images=None, observation_text='',
                               observation_tokens=[close_id, close_id])
    repeated.append_action([close_id, 3, close_id, close_id])
    repeated.append_action([close_id, close_id])
    seen = []

    class Agent(chat.ChatAgent):
        async def run(self, ctx):
            count = ctx.count_repeated_think_close_turns
            seen.append(count() if count is not None else None)
            return chat.Result(reward=0.)

    def open_session(sid, *args, **kwargs):
        runner._state.sessions[sid] = SimpleNamespace(trajectories=trajectories)

    runner = chat.ChatAgentRunner(Agent)
    runner._state = SimpleNamespace(sessions={}, open=open_session, discard=lambda *a: None, model_name='policy')
    runner._server_root = 'http://unused'
    monkeypatch.delenv('MOLT_TRAJECTORY_DIR', raising=False)
    monkeypatch.setattr(chat, 'stitch_session', lambda *a: [])
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: close_id, convert_ids_to_tokens=lambda _: '</think>')
    for trajectories, context in [(None, None), ([normal], {'repeated_think_close_penalty': True}),
                                  ([normal, repeated], {'repeated_think_close_penalty': True})]:
        asyncio.run(runner.execute('p', 'l', None, 128, tokenizer, None, rollout_context=context))
    assert seen == [None, 0, 2]


def test_chat_server_can_advertise_ray_node_ip(monkeypatch):
    import ray.util

    monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: "172.31.2.74")
    runner, hosts = _boot_chat_server(monkeypatch, "1")

    assert hosts == ["0.0.0.0"]
    assert runner._server_root == "http://172.31.2.74:32123"


def test_chat_server_rejects_invalid_external_mode(monkeypatch):
    with pytest.raises(ValueError, match="must be 0 or 1"):
        _boot_chat_server(monkeypatch, "yes")


@pytest.mark.parametrize('cancel_close', [False, True])
def test_runner_aclose_waits_for_listener_cleanup_and_is_idempotent(monkeypatch, cancel_close):
    import molt.agents.chat_agent as chat_agent
    import molt.agents._chat_server as cs

    class Agent(chat_agent.ChatAgent):
        async def run(self, ctx):
            raise AssertionError('No model or agent calls in lifecycle test')

    async def exercise():
        monkeypatch.delenv('MOLT_CHAT_SERVER_EXTERNAL', raising=False)
        monkeypatch.setattr(chat_agent, 'ChatServerState', lambda *a, **k: object())
        monkeypatch.setattr(chat_agent, 'mount_session_capture', lambda *a: None)
        runner = chat_agent.ChatAgentRunner(Agent)
        await runner.aclose()  # Safe before startup.
        for _ in range(3):
            await runner._ensure_server(None, None, 128, None)
            port = int(runner._server_root.rsplit(':', 1)[1])
            server_task = runner._server_task
            if cancel_close:
                entered, release = asyncio.Event(), asyncio.Event()
                original = cs._AutoPortServer.shutdown

                async def delayed(server, sockets=None):
                    entered.set()
                    await release.wait()
                    await original(server, sockets=sockets)

                with monkeypatch.context() as patch:
                    patch.setattr(cs._AutoPortServer, 'shutdown', delayed)
                    closing = asyncio.create_task(runner.aclose())
                    await asyncio.wait_for(entered.wait(), timeout=10)
                    closing.cancel()
                    release.set()
                    with pytest.raises(asyncio.CancelledError):
                        await closing
            else:
                await runner.aclose()
            assert server_task.done()
            assert runner._server_task is runner._server_root is runner._state is None
            await runner.aclose()
            with pytest.raises(OSError):
                reader, writer = await asyncio.open_connection('127.0.0.1', port)
                writer.close()
                await writer.wait_closed()

    asyncio.run(exercise())
