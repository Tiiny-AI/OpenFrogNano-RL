# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare DeepSeek math and agent traces for long-context SFT."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

MAX_LENGTH = 131072


def _image_ref(item: dict[str, Any]) -> str | None:
    data = item.get("data") or item.get("url") or item.get("source")
    if not isinstance(data, str) or not data:
        return None
    if data.startswith(("data:", "http://", "https://", "file://")):
        return data
    mime = item.get("mimeType", "image/png")
    return f"data:{mime};base64,{data}"


def _content_parts(items: list[dict[str, Any]], keep_images: bool) -> tuple[str | list[dict[str, str]], list[str]]:
    text: list[str] = []
    parts: list[dict[str, str]] = []
    images: list[str] = []
    has_image = False
    for item in items:
        kind = item.get("type")
        if kind == "text":
            value = str(item.get("text", ""))
            text.append(value)
            if has_image:
                parts.append({"type": "text", "text": value})
        elif kind == "thinking":
            text.append(str(item.get("thinking", "")))
        elif kind == "image":
            if not keep_images:
                continue
            ref = _image_ref(item)
            if ref is None:
                raise ValueError("image content has no usable data/url/source")
            if not has_image:
                parts = [{"type": "text", "text": "".join(text)}] if text else []
            has_image = True
            parts.append({"type": "image", "data": ref})
            images.append(ref)
        else:
            raise ValueError(f"unsupported content item type: {kind!r}")
    if has_image:
        return parts, images
    return "".join(text), images


def _parse_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"tool arguments must be a JSON object, got {type(value).__name__}")


def _assistant_message(message: dict[str, Any], keep_images: bool) -> tuple[dict[str, Any], list[str]]:
    reasoning: list[str] = []
    text_items: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    for item in message.get("content", []):
        if item.get("type") == "thinking":
            reasoning.append(str(item.get("thinking", "")))
        elif item.get("type") == "toolCall":
            calls.append(
                {
                    "id": item.get("id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name"),
                        "arguments": _parse_arguments(item.get("arguments", {})),
                    },
                }
            )
        else:
            text_items.append(item)
    content, images = _content_parts(text_items, keep_images)
    result: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        result["reasoning_content"] = "\n".join(reasoning)
    if calls:
        if any(not call["id"] or not call["function"]["name"] for call in calls):
            raise ValueError("tool call is missing id or name")
        result["tool_calls"] = calls
    return result, images


def _tool_message(message: dict[str, Any], keep_images: bool) -> tuple[dict[str, Any], list[str]]:
    content, images = _content_parts(message.get("content", []), keep_images)
    result = {
        "role": "tool",
        "tool_call_id": message.get("toolCallId"),
        "content": content,
    }
    if not result["tool_call_id"]:
        raise ValueError("tool result is missing toolCallId")
    return result, images


def normalize_agent_events(events: list[dict[str, Any]], keep_images: bool = True) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert one raw Teich session to ordered target-model messages."""
    developers: list[str] = []
    messages: list[dict[str, Any]] = []
    images: list[str] = []
    for event in events:
        if event.get("type") != "message":
            continue
        raw = event.get("message") or {}
        role = raw.get("role")
        content = raw.get("content", [])
        if role == "developer":
            value, found = _content_parts(content, keep_images=False)
            developers.append(str(value))
        elif role == "user":
            value, found = _content_parts(content, keep_images)
            messages.append({"role": "user", "content": value})
            images.extend(found)
        elif role == "assistant":
            converted, found = _assistant_message(raw, keep_images)
            messages.append(converted)
            images.extend(found)
        elif role == "toolResult":
            converted, found = _tool_message(raw, keep_images)
            messages.append(converted)
            images.extend(found)
        else:
            raise ValueError(f"unsupported message role: {role!r}")
    if developers:
        messages.insert(0, {"role": "system", "content": "\n\n".join(developers)})
    if not any(message["role"] == "user" for message in messages):
        raise ValueError("agent trace has no user message")
    if not any(message["role"] == "assistant" for message in messages):
        raise ValueError("agent trace has no assistant message")
    return messages, images


def normalize_math_row(row: dict[str, Any]) -> tuple[list[dict[str, str]], list[str]]:
    return [
        {"role": "user", "content": str(row.get("input", ""))},
        {"role": "assistant", "content": str(row.get("output", ""))},
    ], []


def _blocks(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    first_assistant = next((i for i, message in enumerate(messages) if message.get("role") == "assistant"), None)
    if first_assistant is None:
        raise ValueError("conversation has no assistant message")
    prefix = messages[:first_assistant]
    blocks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for message in messages[first_assistant:]:
        if message.get("role") == "assistant" and current:
            blocks.append(current)
            current = []
        current.append(message)
    if current:
        blocks.append(current)
    return prefix, blocks


def _message_images(messages: list[dict[str, Any]]) -> list[str]:
    images = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") == "image" and item.get("data"):
                images.append(item["data"])
    return images


def trim_rounds(
    messages: list[dict[str, Any]],
    max_length: int,
    token_length: Callable[[list[dict[str, Any]]], int],
) -> tuple[list[dict[str, Any]], int, int]:
    """Remove the oldest complete agent rounds until the rendered chat fits."""
    prefix, blocks = _blocks(messages)
    original_length = token_length(messages)
    removed = 0
    while token_length(prefix + [message for block in blocks for message in block]) > max_length:
        if len(blocks) <= 1:
            raise ValueError(
                f"protected prefix plus final assistant round exceeds max length {max_length}; "
                "cannot remove a complete round without splitting a message"
            )
        blocks.pop(0)
        removed += 1
    retained = prefix + [message for block in blocks for message in block]
    return retained, original_length, removed


def _ids(value: Any) -> list[int]:
    if isinstance(value, dict):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    while value and isinstance(value[0], list):
        value = value[0]
    return list(value)


def _render_length(tokenizer, messages: list[dict[str, Any]], images: list[str], enable_thinking: bool) -> int:
    kwargs = {"tokenize": True, "add_generation_prompt": False, "enable_thinking": enable_thinking}
    try:
        value = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking")
        value = tokenizer.apply_chat_template(messages, **kwargs)
    ids = _ids(value)
    if images:
        from molt.utils.vlm_utils import load_images

        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        pil_images = load_images(images)
        if len(pil_images) != len(images):
            raise ValueError(f"failed to load {len(images) - len(pil_images)} image(s) for length validation")
        processed = tokenizer(
            text=[rendered], images=pil_images, add_special_tokens=False, return_tensors="pt"
        )
        ids = _ids(processed["input_ids"])
    return len(ids)


def _load_tokenizer(path: str):
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if hasattr(config, "vision_config"):
        return AutoProcessor.from_pretrained(path, trust_remote_code=True)
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=True)


def _convert_row(row_id: str, messages, tokenizer, max_length, enable_thinking, source):
    def length(candidate):
        return _render_length(tokenizer, candidate, _message_images(candidate), enable_thinking)

    retained, original_tokens, removed = trim_rounds(messages, max_length, length)
    images = _message_images(retained)
    final_tokens = length(retained)
    return {
        "id": row_id,
        "messages": json.dumps(retained, ensure_ascii=False),
        "images": json.dumps(images, ensure_ascii=False),
        "source": source,
        "original_tokens": original_tokens,
        "filtered_tokens": final_tokens,
        "filtered_rounds": removed,
    }, removed


def _read_events(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def convert(args) -> None:
    tokenizer = _load_tokenizer(args.tokenizer)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    max_final = 0
    written = 0

    with output.open("w", encoding="utf-8") as stream:
        math_path = Path(args.math_dataset)
        with math_path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if args.max_samples is not None and written >= args.max_samples:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                messages, _ = normalize_math_row(row)
                if args.filter_images and "<image>" in json.dumps(messages, ensure_ascii=False):
                    stats["filtered_image_placeholder_rows"] += 1
                    continue
                record, removed = _convert_row(
                    str(row.get("id", f"math-{line_number}")),
                    messages,
                    tokenizer,
                    args.max_length,
                    not args.disable_thinking,
                    "deepseek-v4",
                )
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stats["math"] += 1
                stats["trimmed"] += bool(removed)
                stats["rounds_removed"] += removed
                max_final = max(max_final, record["filtered_tokens"])
                written += 1

        if args.max_samples is None or written < args.max_samples:
            for path in sorted(Path(args.agent_dir).glob("*.jsonl")):
                if args.max_samples is not None and written >= args.max_samples:
                    break
                try:
                    messages, images = normalize_agent_events(_read_events(path), not args.drop_images)
                    has_image_placeholder = "<image>" in json.dumps(messages, ensure_ascii=False)
                    if args.filter_images and (images or has_image_placeholder):
                        stats["filtered_image_rows"] += bool(images)
                        stats["filtered_image_placeholder_rows"] += has_image_placeholder
                        continue
                    record, removed = _convert_row(
                        path.stem,
                        messages,
                        tokenizer,
                        args.max_length,
                        not args.disable_thinking,
                        "deepseek-v4-pro-agent",
                    )
                except Exception as exc:
                    raise RuntimeError(f"failed to convert {path}: {exc}") from exc
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stats["agent"] += 1
                stats["trimmed"] += bool(removed)
                stats["rounds_removed"] += removed
                stats["image_rows"] += record["images"] != "[]"
                max_final = max(max_final, record["filtered_tokens"])
                written += 1

    stats["rows"] = written
    stats["max_final_tokens"] = max_final
    print(json.dumps(dict(stats), sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--math-dataset", required=True)
    parser.add_argument("--agent-dir", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--disable-thinking", action="store_true")
    image_group = parser.add_mutually_exclusive_group()
    image_group.add_argument("--drop-images", action="store_true")
    image_group.add_argument("--filter-images", action="store_true")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
