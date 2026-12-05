#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an exact direct-generation/Hermes prompt mix for OPD."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from transformers import AutoTokenizer


_DEEPSEEK_SOURCE = "deepseek_v4"
_DIRECT_SOURCE = "direct_generation"
_HERMES_SOURCE = "hermes_trajectory"
_HERMES_REQUIRED_FIELDS = ("task_id", "prompt", "environment_id", "docker_image", "cwd")


def prepare(args) -> dict:
    sharegpt_path = getattr(args, "sharegpt", None)
    if sharegpt_path:
        sharegpt_count = getattr(args, "sharegpt_count", None)
        hermes_count = getattr(args, "hermes_count", None)
        manual_prompt_file = getattr(args, "manual_prompt_file", None)
        if not isinstance(sharegpt_count, int) or sharegpt_count <= 0:
            raise ValueError("--sharegpt-count must be positive in ShareGPT mode")
        if not isinstance(hermes_count, int) or hermes_count <= 0:
            raise ValueError("--hermes-count must be positive in ShareGPT mode")
        if not manual_prompt_file:
            raise ValueError("--manual-prompt-file is required in ShareGPT mode")
    else:
        count = args.samples_per_source
        if count <= 0:
            raise ValueError("--samples-per-source must be positive")
        deepseek_count = getattr(args, "deepseek_count", None)
        requested_hermes_count = getattr(args, "hermes_count", None)
        sharegpt_count = count if deepseek_count is None else deepseek_count
        hermes_count = count if requested_hermes_count is None else requested_hermes_count
        if sharegpt_count <= 0:
            raise ValueError("--deepseek-count must be positive")
        if hermes_count <= 0:
            raise ValueError("--hermes-count must be positive")

    student = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    teacher = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    if student.get_vocab() != teacher.get_vocab():
        raise ValueError("student and teacher tokenizer vocabularies differ")
    if student.special_tokens_map != teacher.special_tokens_map:
        raise ValueError("student and teacher special-token maps differ")
    if student.all_special_ids != teacher.all_special_ids:
        raise ValueError("student and teacher special-token IDs differ")
    allow_template_mismatch = getattr(args, "allow_chat_template_mismatch", False)
    if student.chat_template != teacher.chat_template and not allow_template_mismatch:
        raise ValueError("student and teacher chat templates differ")

    probe_texts = (
        "Tokenizer compatibility probe.",
        "<think>reasoning</think>answer",
        '<tool_call>{"name":"terminal","arguments":{"command":"pwd"}}</tool_call>',
    )
    for text in probe_texts:
        if student.encode(text, add_special_tokens=False) != teacher.encode(text, add_special_tokens=False):
            raise ValueError(f"student and teacher tokenization differs for probe {text!r}")
    probe_messages = [{"role": "user", "content": "Use the terminal, then explain the result."}]
    if not allow_template_mismatch:
        student_chat = student.apply_chat_template(probe_messages, tokenize=True, add_generation_prompt=True)
        teacher_chat = teacher.apply_chat_template(probe_messages, tokenize=True, add_generation_prompt=True)
        if student_chat != teacher_chat:
            raise ValueError("student and teacher rendered chat tokenization differs")

    direct_rows = []
    if sharegpt_path:
        with Path(sharegpt_path).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                messages = row.get("messages")
                if (
                    not isinstance(messages, list)
                    or not messages
                    or any(
                        not isinstance(message, dict)
                        or not isinstance(message.get("role"), str)
                        or not isinstance(message.get("content"), str)
                        for message in messages
                    )
                ):
                    continue
                direct_rows.append(
                    {
                        "id": f"sharegpt:{line_number:08d}",
                        "prompt": messages,
                        "molt_source": _DIRECT_SOURCE,
                        "molt_origin": "sharegpt",
                    }
                )
                if len(direct_rows) == sharegpt_count:
                    break
        if len(direct_rows) != sharegpt_count:
            raise ValueError(f"expected {sharegpt_count} valid ShareGPT prompts, found {len(direct_rows)}")
    else:
        with Path(args.deepseek).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt = row.get("input")
                if not isinstance(prompt, str) or not prompt.strip() or "<image>" in prompt:
                    continue
                row_id = row.get("id")
                direct_rows.append(
                    {
                        "id": row_id if isinstance(row_id, str) and row_id else f"deepseek_v4:{line_number:08d}",
                        "prompt": prompt,
                        "molt_source": _DEEPSEEK_SOURCE,
                    }
                )
                if len(direct_rows) == sharegpt_count:
                    break
        if len(direct_rows) != sharegpt_count:
            raise ValueError(f"expected {sharegpt_count} valid DeepSeek prompts, found {len(direct_rows)}")

    hermes_rows = []
    with Path(args.hermes).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("image_path"):
                continue
            if any(not isinstance(row.get(key), str) or not row[key].strip() for key in _HERMES_REQUIRED_FIELDS):
                continue
            task = dict(row)
            task["molt_source"] = _HERMES_SOURCE
            hermes_rows.append(task)
            if len(hermes_rows) == hermes_count:
                break
    if len(hermes_rows) != hermes_count:
        raise ValueError(f"expected {hermes_count} valid text-only Hermes tasks, found {len(hermes_rows)}")

    if sharegpt_path:
        manual_prompt = Path(manual_prompt_file).read_text(encoding="utf-8").strip()
        if not manual_prompt:
            raise ValueError("manual prompt file is empty")
        manual_row = {
            "id": "manual:flight-combat-simulator",
            "prompt": [{"role": "user", "content": manual_prompt}],
            "molt_source": _DIRECT_SOURCE,
            "molt_origin": "manual_flight_combat",
        }
        rows = [*direct_rows, *hermes_rows, manual_row]
    else:
        rows = []
        for index in range(max(len(direct_rows), len(hermes_rows))):
            if index < len(direct_rows):
                rows.append(direct_rows[index])
            if index < len(hermes_rows):
                rows.append(hermes_rows[index])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"remove stale partial output before retrying: {partial}")

    digest = hashlib.sha256()
    try:
        with partial.open("wb") as stream:
            for row in rows:
                encoded = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
                stream.write(encoded)
                digest.update(encoded)
        checksum = digest.hexdigest()
        if output.exists():
            existing_checksum = hashlib.sha256(output.read_bytes()).hexdigest()
            if existing_checksum != checksum:
                raise FileExistsError(f"refusing to overwrite different prepared dataset: {output}")
            partial.unlink()
        else:
            os.replace(partial, output)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise

    if sharegpt_path:
        summary = {
            "checksum": checksum,
            "direct_generation": len(direct_rows) + 1,
            "hermes_trajectory": len(hermes_rows),
            "manual_flight_combat": 1,
            "sharegpt": len(direct_rows),
            "total": len(rows),
        }
    else:
        summary = {
            "checksum": checksum,
            "deepseek_v4": len(direct_rows),
            "hermes_trajectory": len(hermes_rows),
            "total": len(rows),
        }
    print(json.dumps(summary, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--deepseek")
    source.add_argument("--sharegpt")
    parser.add_argument("--hermes", required=True)
    parser.add_argument("--student-model", required=True)
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples-per-source", type=int, default=2000)
    parser.add_argument("--deepseek-count", type=int)
    parser.add_argument("--sharegpt-count", type=int)
    parser.add_argument("--hermes-count", type=int)
    parser.add_argument("--allow-chat-template-mismatch", action="store_true")
    parser.add_argument("--manual-prompt-file")
    try:
        prepare(parser.parse_args())
    except Exception as exc:
        print(f"prepare_mixed_opd_prompts.py: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
