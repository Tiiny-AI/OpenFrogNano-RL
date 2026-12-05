# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "prepare_deepseek_sft",
    Path("examples/python/utils/prepare_deepseek_sft.py"),
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def _trace_messages():
    return [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "first action",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": {"command": "pwd"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "workspace"},
        {
            "role": "assistant",
            "content": "second action",
            "tool_calls": [
                {
                    "id": "call-2",
                    "type": "function",
                    "function": {"name": "read", "arguments": {"path": "README"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-2", "content": "read result"},
        {"role": "assistant", "content": "final answer"},
    ]


def test_trim_rounds_removes_oldest_complete_rounds():
    messages = _trace_messages()
    rendered = lambda candidate: len("|".join(str(message) for message in candidate))
    trimmed, original_tokens, removed = _MODULE.trim_rounds(messages, 400, rendered)

    assert original_tokens > 350
    assert removed == 1
    assert trimmed[0:2] == messages[0:2]
    assert trimmed[-1] == messages[-1]
    assert trimmed[2]["tool_calls"][0]["id"] == "call-2"
    assert trimmed[3]["tool_call_id"] == "call-2"
    assert all(message.get("tool_call_id") != "call-1" for message in trimmed)


def test_trim_rounds_does_not_split_final_unremovable_round():
    messages = _trace_messages()
    with pytest.raises(ValueError, match="protected prefix plus final assistant round"):
        _MODULE.trim_rounds(messages, 1, lambda candidate: len(candidate) * 100)


def test_normalize_agent_events_preserves_reasoning_tools_and_images():
    events = [
        {
            "type": "message",
            "message": {
                "role": "developer",
                "content": [{"type": "text", "text": "system"}],
            },
        },
        {
            "type": "message",
            "message": {"role": "user", "content": [{"type": "text", "text": "task"}]},
        },
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "reason"},
                    {
                        "type": "toolCall",
                        "id": "call-1",
                        "name": "bash",
                        "arguments": '{"command":"pwd"}',
                    },
                ],
            },
        },
        {
            "type": "message",
            "message": {
                "role": "toolResult",
                "toolCallId": "call-1",
                "content": [
                    {"type": "text", "text": "ok"},
                    {"type": "image", "mimeType": "image/png", "data": "a" * 300},
                ],
            },
        },
    ]

    messages, images = _MODULE.normalize_agent_events(events)

    assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["reasoning_content"] == "reason"
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == {"command": "pwd"}
    assert messages[3]["tool_call_id"] == "call-1"
    assert messages[3]["content"][1]["type"] == "image"
    assert images[0].startswith("data:image/png;base64,")


def test_converted_messages_are_serialized_for_arrow():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return list(range(len(messages)))

    messages = _trace_messages()
    record, _ = _MODULE._convert_row("trace", messages, Tokenizer(), 100, True, "agent")

    assert json.loads(record["messages"]) == messages
    assert json.loads(record["images"]) == []


def test_message_images_follow_retained_messages():
    messages = _trace_messages()
    messages[3] = {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": [{"type": "image", "data": "data:image/png;base64,abc"}],
    }

    assert _MODULE._message_images(messages) == ["data:image/png;base64,abc"]


def test_filter_images_drops_literal_placeholders_from_both_sources(tmp_path, monkeypatch):
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return list(range(len(json.dumps(messages))))

    math_path = tmp_path / "math.jsonl"
    math_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"id": "drop-math", "input": "formula <image>", "output": "answer"},
                {"id": "keep-math", "input": "formula", "output": "answer"},
            ]
        )
        + "\n"
    )
    agent_dir = tmp_path / "agents"
    agent_dir.mkdir()
    for name, text in (("drop-agent", "run <image>"), ("keep-agent", "run command")):
        events = [
            {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "task"}]}},
            {
                "type": "message",
                "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
            },
        ]
        (agent_dir / f"{name}.jsonl").write_text("\n".join(json.dumps(event) for event in events) + "\n")

    output = tmp_path / "prepared.jsonl"
    monkeypatch.setattr(_MODULE, "_load_tokenizer", lambda _: Tokenizer())
    _MODULE.convert(
        SimpleNamespace(
            tokenizer="model",
            output=str(output),
            math_dataset=str(math_path),
            agent_dir=str(agent_dir),
            max_samples=None,
            max_length=1000,
            disable_thinking=False,
            drop_images=False,
            filter_images=True,
        )
    )

    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["id"] for record in records] == ["keep-math", "keep-agent"]
    assert all("<image>" not in record["messages"] for record in records)
