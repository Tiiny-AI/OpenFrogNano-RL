import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "examples/python/utils"))
import prepare_sharegpt_sft as prepare  # noqa: E402


def test_normalize_roles_reasoning_and_hermes_tool_response():
    messages = prepare.normalize_messages(
        [
            {"from": "system", "value": "policy"},
            {"from": "human", "value": "question"},
            {
                "from": "gpt",
                "value": '<tool_call>{"name":"bash"}</tool_call>',
                "reasoning_content": "inspect first",
            },
            {"from": "tool", "value": "<tool_response>output</tool_response>"},
            {"from": "gpt", "value": "answer"},
        ],
        unwrap_tool_response=True,
    )
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert messages[2]["reasoning_content"] == "inspect first"
    assert messages[2]["content"].startswith("<tool_call>")
    assert messages[3]["content"] == "output"


def test_system_messages_can_appear_after_a_round():
    messages = prepare.normalize_messages(
        [
            {"from": "human", "value": "first"},
            {"from": "gpt", "value": "first answer"},
            {"from": "system", "value": "new policy"},
            {"from": "human", "value": "second"},
            {"from": "gpt", "value": "second answer"},
        ]
    )
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "system",
        "user",
        "assistant",
    ]
    assert messages[2]["content"] == "new policy"


def test_media_and_invalid_trajectory_are_rejected():
    messages = [
        {"role": "user", "content": "<image>"},
        {"role": "assistant", "content": "answer"},
    ]
    assert prepare.has_media(messages)
    assert prepare.has_media([{"role": "assistant", "content": "answer", "reasoning_content": "<image>"}])
    with pytest.raises(ValueError, match="tool message"):
        prepare.normalize_messages(
            [
                {"from": "human", "value": "question"},
                {"from": "tool", "value": "result"},
            ]
        )


def test_convert_writes_source_order_without_pretokenizing(tmp_path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    first.write_text(
        json.dumps(
            {
                "conversations": [
                    {"from": "human", "value": "one"},
                    {"from": "gpt", "value": "answer"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    second.write_text(
        json.dumps(
            {
                "completed": False,
                "conversations": [{"from": "human", "value": "unfinished"}],
            }
        )
        + "\n"
        + json.dumps(
            {
                "completed": True,
                "conversations": [
                    {"from": "human", "value": "two"},
                    {"from": "gpt", "value": "answer"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "prepared.jsonl"
    summary = tmp_path / "summary.json"
    result = prepare.convert(
        Namespace(
            inputs=[str(first), str(second)],
            sources=["first", "second"],
            output=str(output),
            summary=str(summary),
            max_samples=None,
            dry_run=False,
        )
    )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in rows] == ["first:00000001", "second:00000002"]
    assert set(rows[0]) == {"id", "source", "source_line", "messages"}
    assert result["pretokenized"] is False
    assert result["totals"]["written_rows"] == 2
    assert result["sources"]["second"]["incomplete_rows"] == 1
    assert json.loads(summary.read_text(encoding="utf-8"))["totals"]["written_rows"] == 2


def test_convert_dry_run_does_not_write_output(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps(
            {
                "conversations": [
                    {"from": "human", "value": "question"},
                    {"from": "gpt", "value": "answer"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "prepared.jsonl"
    result = prepare.convert(
        Namespace(
            inputs=[str(source)],
            sources=["source"],
            output=str(output),
            summary=None,
            max_samples=1,
            dry_run=True,
        )
    )
    assert result["totals"]["written_rows"] == 1
    assert not output.exists()
