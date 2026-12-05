#!/usr/bin/env python3
"""Calibrate SETA tasks with Hermes and select a learnable first-round batch."""

from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen


def post_json(url: str, payload: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode()
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def available_image(image: str) -> str | None:
    suffix = image.split(":", 1)[1] if ":" in image else image
    candidates = (image, f"molt-seta-hidden:{suffix}")
    for candidate in candidates:
        if subprocess.run(
            ["docker", "image", "inspect", candidate],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0:
            return candidate
    return None


def image_exists(image: str) -> bool:
    return available_image(image) is not None


def use_available_image(task: dict) -> dict:
    image = available_image(task["docker_image"])
    if image is None:
        return task
    task = copy.deepcopy(task)
    task["docker_image"] = image
    return task


def classify_sample(result: dict, max_turns: int | None = None) -> tuple[str, str | None]:
    """Classify a rollout without treating protocol failures as task failures."""
    if (
        max_turns is not None
        and result.get("success")
        and not result.get("completed")
        and result.get("partial")
        and result.get("api_calls") == max_turns
    ):
        return "valid_fail", "max_turns_exhausted"
    if not result.get("success") or not result.get("completed"):
        return "invalid", result.get("error") or "rollout_incomplete"

    metadata = result.get("metadata")
    verifier = metadata.get("verifier") if isinstance(metadata, dict) else None
    if not isinstance(verifier, dict):
        return "invalid", "verifier_result_missing"
    if verifier.get("status") in {"infra_error", "error", "disabled"}:
        return "infra_error", verifier.get("error") or verifier.get("status")
    if verifier.get("infrastructure_error"):
        return "infra_error", str(verifier["infrastructure_error"])
    if verifier.get("passed") is True:
        return "valid_pass", None
    if verifier.get("passed") is False:
        return "valid_fail", verifier.get("reason")
    return "invalid", "verifier_result_ambiguous"


def sample_result(
    result: dict,
    logical_task_id: str,
    sample_index: int,
    rollout_id: str,
    max_turns: int | None = None,
) -> dict:
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    verifier = metadata.get("verifier") if isinstance(metadata.get("verifier"), dict) else {}
    sample_status, invalid_reason = classify_sample(result, max_turns)
    return {
        "task_id": result.get("task_id"),
        "logical_task_id": logical_task_id,
        "rollout_id": rollout_id,
        "sample_index": sample_index,
        "sample_status": sample_status,
        "invalid_reason": invalid_reason,
        "success": result.get("success"),
        "completed": result.get("completed"),
        "partial": result.get("partial"),
        "reward": result.get("reward"),
        "score": result.get("score"),
        "error": result.get("error"),
        "api_calls": result.get("api_calls"),
        "verifier": verifier,
    }


def summarize_samples(
    logical_task_id: str,
    samples: list[dict],
    requested: int,
) -> dict:
    valid_samples = [
        sample for sample in samples
        if sample.get("sample_status") in {"valid_pass", "valid_fail"}
    ]
    passed = sum(sample.get("sample_status") == "valid_pass" for sample in valid_samples)
    invalid = [sample for sample in samples if sample.get("sample_status") == "invalid"]
    infra_errors = [sample for sample in samples if sample.get("sample_status") == "infra_error"]
    complete = len(samples) == requested
    if infra_errors:
        status = "infra_error"
    elif invalid:
        status = "invalid"
    elif not complete:
        status = "incomplete"
    else:
        status = "complete"
    resolve_rate = passed / len(valid_samples) if valid_samples else None
    return {
        "task_id": logical_task_id,
        "status": status,
        "submitted": requested,
        "returned": len(samples),
        "valid": len(valid_samples),
        "invalid": len(invalid),
        "infra_errors": len(infra_errors),
        "passed": passed,
        "resolve_rate": resolve_rate,
        "selected": False,
        "samples": samples,
    }


def complete_valid_record(record: dict, requested: int) -> bool:
    samples = record.get("samples")
    if not isinstance(samples, list):
        return False
    return bool(
        record.get("status") == "complete"
        and record.get("submitted") == requested
        and len(samples) == requested
        and all(
            sample.get("sample_status") in {"valid_pass", "valid_fail"}
            for sample in samples
        )
    )


def calibrate(task: dict, args: argparse.Namespace) -> dict:
    logical_task_id = task["task_id"]
    samples = []
    for sample_index in range(args.samples_per_task):
        rollout_id = f"{logical_task_id}--sample-{sample_index:04d}"
        payload = {
            "runner": "xml_tool_call",
            "task_contract": "on_policy",
            "reward_mode": "verifier",
            "distribution": "terminal_only",
            "terminal_env": "docker",
            "command_timeout": args.command_timeout,
            "tool_call_timeout": args.command_timeout,
            "max_turns": args.max_turns,
            "max_tokens": args.max_tokens,
            "max_total_tokens": getattr(args, "max_total_tokens", None),
            "temperature": getattr(args, "temperature", None),
            "top_p": getattr(args, "top_p", None),
            "model": args.model,
            "model_base_url": args.model_base_url,
            "model_api_key": "EMPTY",
            "num_workers": 1,
            "tasks": [{**use_available_image(task), "rollout_id": rollout_id}],
        }
        try:
            response = post_json(
                f"{args.hermes_url.rstrip('/')}/v1/trajectory_rollouts",
                payload,
                args.request_timeout,
            )
        except Exception as exc:
            samples.append({
                "task_id": logical_task_id,
                "logical_task_id": logical_task_id,
                "rollout_id": rollout_id,
                "sample_index": sample_index,
                "sample_status": "infra_error",
                "invalid_reason": "request_error",
                "error": repr(exc),
                "verifier": {},
            })
            break
        result = next(
            (item for item in response.get("results", [])
             if isinstance(item, dict) and item.get("task_id") == logical_task_id),
            None,
        )
        if result is None:
            samples.append({
                "task_id": logical_task_id,
                "logical_task_id": logical_task_id,
                "rollout_id": rollout_id,
                "sample_index": sample_index,
                "sample_status": "invalid",
                "invalid_reason": "result_missing",
                "verifier": {},
            })
        else:
            samples.append(sample_result(result, logical_task_id, sample_index, rollout_id, args.max_turns))

    record = summarize_samples(logical_task_id, samples, args.samples_per_task)
    if record["resolve_rate"] is not None:
        record["selected"] = bool(
            record["status"] == "complete"
            and record["valid"] == args.samples_per_task
            and 0 < record["resolve_rate"] < 1
            and abs(record["resolve_rate"] - args.target_resolve_rate) <= args.resolve_tolerance
        )
    return record


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--num-tasks", type=int, default=8)
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-resolve-rate", type=float, default=0.5)
    parser.add_argument("--resolve-tolerance", type=float, default=0.0)
    parser.add_argument("--hermes-url", default="http://127.0.0.1:8765")
    parser.add_argument("--model-base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="default")
    parser.add_argument("--command-timeout", type=int, default=600)
    parser.add_argument("--request-timeout", type=float, default=7200)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.samples_per_task <= 0 or args.num_tasks <= 0:
        parser.error("--num-tasks and --samples-per-task must be positive")
    if not 0 <= args.target_resolve_rate <= 1:
        parser.error("--target-resolve-rate must be in [0, 1]")
    if args.resolve_tolerance < 0:
        parser.error("--resolve-tolerance must be nonnegative")

    rows = load_rows(args.input)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.num_tasks]
    existing = {}
    if args.results.exists():
        for line in args.results.open():
            if line.strip():
                record = json.loads(line)
                if record.get("task_id"):
                    existing[record["task_id"]] = record

    args.results.parent.mkdir(parents=True, exist_ok=True)
    for row in rows:
        task = row["task"]
        task_id = task["task_id"]
        if not args.force and complete_valid_record(existing.get(task_id, {}), args.samples_per_task):
            print(f"skip {task_id}", flush=True)
            continue
        if not image_exists(task["docker_image"]):
            record = {
                "task_id": task_id,
                "status": "infra_error",
                "infra_errors": 1,
                "error": "image_missing",
                "docker_image": task["docker_image"],
                "selected": False,
            }
        else:
            print(
                f"calibrate {task_id} "
                f"samples={args.samples_per_task}",
                flush=True,
            )
            record = calibrate(task, args)
        existing[task_id] = record
        print(
            f"result {task_id} status={record['status']} "
            f"resolve_rate={record.get('resolve_rate')}",
            flush=True,
        )

    with args.results.open("w") as output:
        for record in existing.values():
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
        output.flush()

    selected_rows = []
    for row in rows:
        record = existing.get(row["task"]["task_id"], {})
        if record.get("selected"):
            selected = copy.deepcopy(row)
            selected["taskpilot"] = {
                "iteration": 1,
                "target_resolve_rate": args.target_resolve_rate,
                "resolve_tolerance": args.resolve_tolerance,
                "calibration_samples": args.samples_per_task,
                "resolve_rate": record["resolve_rate"],
                "passed": record["passed"],
            }
            selected_rows.append(selected)
    args.selected.parent.mkdir(parents=True, exist_ok=True)
    with args.selected.open("w") as output:
        for row in selected_rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    complete = sum(
        complete_valid_record(record, args.samples_per_task)
        for record in existing.values()
    )
    print(
        json.dumps(
            {
                "candidates": len(rows),
                "complete": complete,
                "selected": len(selected_rows),
                "results": str(args.results),
                "selected_file": str(args.selected),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
