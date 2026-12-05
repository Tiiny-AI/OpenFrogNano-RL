from argparse import Namespace

from examples.python.seta_taskpilot_calibrate import (
    calibrate,
    classify_sample,
    complete_valid_record,
    summarize_samples,
)


def _args(samples_per_task=2):
    return Namespace(
        samples_per_task=samples_per_task,
        command_timeout=60,
        max_turns=12,
        max_tokens=128,
        model="default",
        model_base_url="http://127.0.0.1:30000/v1",
        request_timeout=10,
        hermes_url="http://127.0.0.1:8765",
        target_resolve_rate=0.5,
        resolve_tolerance=0.0,
    )


def _rollout(passed=True):
    return {
        "success": True,
        "completed": True,
        "metadata": {
            "verifier": {
                "passed": passed,
                "status": "passed" if passed else "failed",
                "exit_code": 0 if passed else 1,
            }
        },
    }


def test_valid_pass_and_fail_are_counted_but_invalid_is_not_selectable():
    assert classify_sample(_rollout(True)) == ("valid_pass", None)
    assert classify_sample(_rollout(False)) == ("valid_fail", None)
    assert classify_sample({"success": False, "completed": False})[0] == "invalid"

    record = summarize_samples(
        "task-1",
        [
            {"sample_status": "valid_pass"},
            {"sample_status": "invalid", "invalid_reason": "rollout_incomplete"},
        ],
        requested=2,
    )
    assert record["resolve_rate"] == 1.0
    assert record["status"] == "invalid"
    assert record["selected"] is False


def test_infrastructure_error_is_not_a_valid_failure():
    result = _rollout(False)
    result["metadata"]["verifier"]["status"] = "infra_error"
    result["metadata"]["verifier"]["error"] = "verifier assets unavailable"
    assert classify_sample(result) == ("infra_error", "verifier assets unavailable")


def test_calibration_sends_isolated_rollout_ids_and_retries_incomplete(monkeypatch):
    payloads = []

    def fake_post_json(url, payload, timeout):
        payloads.append(payload)
        index = len(payloads) - 1
        return {"results": [_rollout(index == 0) | {"task_id": "task-1"}]}

    monkeypatch.setattr(
        "examples.python.seta_taskpilot_calibrate.post_json", fake_post_json
    )
    monkeypatch.setattr(
        "examples.python.seta_taskpilot_calibrate.use_available_image",
        lambda task: dict(task),
    )
    record = calibrate(
        {"task_id": "task-1", "docker_image": "image:test", "prompt": "do it"},
        _args(),
    )

    assert record["status"] == "complete"
    assert record["resolve_rate"] == 0.5
    assert [payload["tasks"][0]["rollout_id"] for payload in payloads] == [
        "task-1--sample-0000",
        "task-1--sample-0001",
    ]


def test_only_complete_valid_records_are_skipped():
    valid = summarize_samples(
        "task-1",
        [{"sample_status": "valid_pass"}, {"sample_status": "valid_fail"}],
        requested=2,
    )
    invalid = summarize_samples(
        "task-1",
        [{"sample_status": "valid_pass"}, {"sample_status": "invalid"}],
        requested=2,
    )
    assert complete_valid_record(valid, 2)
    assert not complete_valid_record(invalid, 2)
