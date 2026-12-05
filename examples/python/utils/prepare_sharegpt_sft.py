#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normalize ShareGPT exports for text-only SFT without pre-tokenizing."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

_ROLE_MAP = {
    "human": "user",
    "gpt": "assistant",
    "system": "system",
    "tool": "tool",
}
_MEDIA_RE = re.compile(
    r"<(?:image|video|audio)>|data:(?:image|video|audio)/",
    re.IGNORECASE,
)
_TOOL_RESPONSE_RE = re.compile(
    r"\A\s*<tool_response>(.*)</tool_response>\s*\Z",
    re.IGNORECASE | re.DOTALL,
)


def _strip_tool_response(value: str) -> str:
    match = _TOOL_RESPONSE_RE.fullmatch(value)
    return match.group(1) if match else value


def normalize_messages(
    conversations: Any,
    *,
    unwrap_tool_response: bool = False,
) -> list[dict[str, Any]]:
    """Convert one ShareGPT conversation to Molt chat messages."""
    if not isinstance(conversations, list) or not conversations:
        raise ValueError("conversations must be a non-empty list")

    messages: list[dict[str, Any]] = []
    for index, item in enumerate(conversations):
        if not isinstance(item, dict):
            raise ValueError(f"message {index} is not an object")
        source_role = item.get("from")
        role = _ROLE_MAP.get(source_role)
        value = item.get("value")
        if role is None:
            raise ValueError(f"unsupported role: {source_role!r}")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"message {index} has empty or non-string value")
        previous_role = next(
            (message["role"] for message in reversed(messages) if message["role"] != "system"),
            None,
        )
        if role == "tool" and previous_role not in {"assistant", "tool"}:
            raise ValueError(f"tool message {index} does not follow assistant/tool")
        if role == "tool" and unwrap_tool_response:
            value = _strip_tool_response(value)
            if not value.strip():
                raise ValueError(f"message {index} has empty tool response")

        message: dict[str, Any] = {"role": role, "content": value}
        reasoning = item.get("reasoning_content")
        if role == "assistant" and reasoning is not None:
            if not isinstance(reasoning, str):
                raise ValueError(f"message {index} has non-string reasoning_content")
            if reasoning:
                message["reasoning_content"] = reasoning
        messages.append(message)

    roles = [message["role"] for message in messages]
    if roles[0] == "tool":
        raise ValueError("conversation cannot start with a tool message")
    if roles[-1] != "assistant":
        raise ValueError("conversation must end with an assistant message")
    if "user" not in roles or "assistant" not in roles:
        raise ValueError("conversation needs both user and assistant messages")
    return messages


def has_media(messages: Iterable[dict[str, Any]]) -> bool:
    return any(
        _MEDIA_RE.search(str(message.get(field, "")))
        for message in messages
        for field in ("content", "reasoning_content")
    )


def _source_stats() -> Counter:
    return Counter(
        raw_rows=0,
        accepted_rows=0,
        media_filtered_rows=0,
        incomplete_rows=0,
        malformed_rows=0,
        invalid_rows=0,
    )


def _iter_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                yield line_number, line


def convert(args) -> dict[str, Any]:
    if len(args.inputs) != len(args.sources):
        raise ValueError("--input and --source must have the same number of values")
    if not args.dry_run and not args.output:
        raise ValueError("--output is required unless --dry-run is used")
    output = Path(args.output) if args.output else None
    summary_path = Path(args.summary) if args.summary else None
    if output is not None and output.exists():
        raise FileExistsError(f"refusing to overwrite prepared dataset: {output}")
    if summary_path is not None and summary_path.exists():
        raise FileExistsError(f"refusing to overwrite summary: {summary_path}")

    partial = output.with_suffix(output.suffix + ".partial") if output else None
    if partial is not None and partial.exists():
        raise FileExistsError(f"remove stale partial output before retrying: {partial}")

    total = _source_stats()
    per_source: dict[str, Counter] = {}
    written = 0
    try:
        stream = partial.open("w", encoding="utf-8") if partial else None
        try:
            for path_string, source_name in zip(args.inputs, args.sources):
                path = Path(path_string)
                stats = per_source.setdefault(source_name, _source_stats())
                for line_number, line in _iter_rows(path):
                    if args.max_samples is not None and total["raw_rows"] >= args.max_samples:
                        break
                    total["raw_rows"] += 1
                    stats["raw_rows"] += 1
                    try:
                        row = json.loads(line)
                        if row.get("completed") is False:
                            stats["incomplete_rows"] += 1
                            total["incomplete_rows"] += 1
                            continue
                        messages = normalize_messages(
                            row.get("conversations"),
                            unwrap_tool_response=source_name == "hermes-sharegpt",
                        )
                        if has_media(messages):
                            stats["media_filtered_rows"] += 1
                            total["media_filtered_rows"] += 1
                            continue
                    except json.JSONDecodeError:
                        stats["malformed_rows"] += 1
                        total["malformed_rows"] += 1
                        continue
                    except ValueError:
                        stats["invalid_rows"] += 1
                        total["invalid_rows"] += 1
                        continue

                    record = {
                        "id": f"{source_name}:{line_number:08d}",
                        "source": source_name,
                        "source_line": line_number,
                        "messages": json.dumps(messages, ensure_ascii=False),
                    }
                    stats["accepted_rows"] += 1
                    total["accepted_rows"] += 1
                    written += 1
                    if stream is not None:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                if args.max_samples is not None and total["raw_rows"] >= args.max_samples:
                    break
        finally:
            if stream is not None:
                stream.close()

        summary = {
            "pretokenized": False,
            "length_validation": "deferred to SFTDataset strict_max_len",
            "media_filter": "image/video/audio placeholders and data URIs",
            "inputs": [
                {"source": source, "path": path}
                for path, source in zip(args.inputs, args.sources)
            ],
            "sources": {name: dict(stats) for name, stats in per_source.items()},
            "totals": {**dict(total), "written_rows": written},
        }
        if not args.dry_run:
            assert output is not None
            assert partial is not None
            os.replace(partial, output)
            if summary_path is not None:
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                summary_path.write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return summary
    except Exception:
        if partial is not None and partial.exists():
            partial.unlink()
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", dest="inputs", action="append", required=True)
    parser.add_argument("--source", dest="sources", action="append", required=True)
    parser.add_argument("--output")
    parser.add_argument("--summary")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        convert(args)
    except Exception as exc:
        print(f"prepare_sharegpt_sft.py: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
