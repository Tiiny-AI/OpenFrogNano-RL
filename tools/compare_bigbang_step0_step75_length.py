#!/usr/bin/env python3
"""Compare fixed-prompt generation lengths through two exact vLLM rollout endpoints."""

import argparse
import json
import statistics
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

IM_END = 248046
EOT = 248044
THINK_CLOSE = "</think>"
CASES = [
    (
        "deepseek_data",
        "Generate an approximately fifteen-word sentence that describes all this data: "
        "Abilene Regional Airport CITY_SERVED Abilene, Texas; Abilene, Texas IS_PART_OF Texas; "
        "Abilene, Texas IS_PART_OF Taylor County, Texas; Abilene, Texas COUNTRY United States",
    ),
    (
        "deepseek_qa",
        "Extract the answer to the question from the following context. Question: Besides Telangana, "
        "what other place is Hyderabad a type of capital for? Context: Hyderabad is the capital of "
        "the southern Indian state of Telangana and de jure capital of Andhra Pradesh.",
    ),
    (
        "deepseek_math",
        "If John is currently 10 years old and his sister is currently twice his age, how old will "
        "his sister be when John turns 50?",
    ),
    (
        "hermes_code",
        "Task ID: python_unittest-001\nEnvironment profile: python_unittest\nWorking directory: /workspace\n\n"
        "Goal: Create a small Python project that implements invoice totals with duplicate records "
        "and deterministic ordering. Include normal, boundary, and invalid-input tests, then run the tests.",
    ),
]


def post_json(url, payload, timeout):
    request = urllib.request.Request(
        url.rstrip("/") + "/inference/v1/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def prompt_ids(tokenizer, text):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
    )
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(token) for token in ids]


def measure(tokenizer, endpoint, name, prompt, text, seed, max_tokens, timeout):
    ids = prompt_ids(tokenizer, text)
    payload = {
        "model": "default",
        "token_ids": ids,
        "sampling_params": {
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "seed": seed,
            "do_sample": True,
            "skip_special_tokens": False,
            "stop_token_ids": [IM_END, EOT],
        },
    }
    choice = post_json(endpoint, payload, timeout)["choices"][0]
    output = [int(token) for token in choice.get("token_ids", [])]
    close_ids = tokenizer(THINK_CLOSE, add_special_tokens=False)["input_ids"]
    close_at = next(
        (i for i in range(len(output) - len(close_ids) + 1) if output[i : i + len(close_ids)] == close_ids),
        None,
    )
    first_im_end = next((i for i, token in enumerate(output) if token == IM_END), None)
    finish = choice.get("finish_reason")
    if isinstance(finish, dict):
        finish = finish.get("type")
    finish = finish or "unknown"
    return {
        "step": name,
        "prompt": prompt,
        "prompt_tokens": len(ids),
        "output_tokens": len(output),
        "thinking_tokens": close_at + len(close_ids) if close_at is not None else len(output),
        "first_im_end": first_im_end,
        "finish_reason": finish,
        "reached_max_tokens": len(output) >= max_tokens and first_im_end is None,
        "raw_output_ids": output,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--step0-url", required=True, help="vLLM endpoint serving step 0")
    parser.add_argument("--step75-url", required=True, help="vLLM endpoint serving repaired step 75")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    rows = []
    for index, (case, text) in enumerate(CASES):
        step0 = measure(tokenizer, args.step0_url, "step0", case, text, args.seed + index, args.max_tokens, args.timeout)
        step75 = measure(tokenizer, args.step75_url, "step75", case, text, args.seed + index, args.max_tokens, args.timeout)
        delta = {
            key: step75[key] - step0[key]
            for key in ("prompt_tokens", "output_tokens", "thinking_tokens")
            if step0[key] is not None and step75[key] is not None
        }
        rows.append({"prompt": case, "step0": step0, "step75": step75, "delta": delta})

    deltas = [row["delta"] for row in rows]
    report = {
        "config": {
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "stop_token_ids": [IM_END, EOT],
            "tokenizer": str(Path(args.tokenizer)),
        },
        "rows": rows,
        "aggregate": {
            key: {
                "mean": statistics.mean(item[key] for item in deltas),
                "median": statistics.median(item[key] for item in deltas),
            }
            for key in ("output_tokens", "thinking_tokens")
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["aggregate"], indent=2))


if __name__ == "__main__":
    main()
