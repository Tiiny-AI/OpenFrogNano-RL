"""Validate recorded synthetic acceptance invariants without starting Ray or CUDA."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re


def inspect_run(run: Path) -> dict:
    if (run / "exit-code.txt").read_text().strip() != "0":
        raise AssertionError("Training driver did not exit successfully")
    text = re.sub(r"\x1b\[[0-9;]*m", "", (run / "console.log").read_text())
    batches = []
    for line in text.splitlines():
        match = re.search(r"Global step (\d+): (\{.*\})", line)
        if match:
            metrics = ast.literal_eval(match[2])
            assert metrics["frognano/optimizer_updates"] == int(match[1])
            if "dppo/action_tokens" in metrics:
                assert metrics["dppo/action_tokens"] == metrics["frognano/retained_rollouts"] * 32
                assert 0 <= metrics["dppo/mask_fraction"] <= 1
                for name in ("prob_diff", "log_ratio"):
                    histogram = [value for key, value in metrics.items() if key.startswith(f"dppo/{name}_histogram_")]
                    if histogram:
                        assert sum(histogram) == metrics["dppo/action_tokens"]
            batches.append(metrics)
    if not batches or not any(batch.get("dppo/kept_signal_tokens", 0) > 0 for batch in batches):
        raise AssertionError("No effective DPPO update was observed; exit code alone is insufficient")
    command = json.loads((run / "command.json").read_text())
    assert "--train.force_sync_mode" in command, "Expected synchronous FrogNano recipe"
    return {
        "run": str(run),
        "verified": True,
        "verification_scope": "training metrics and sync configuration; runtime ordering requires separate evidence",
        "batches": batches,
        "observed_updates": sum(batch.get("dppo/kept_signal_tokens", 0) > 0 for batch in batches),
        "last_update": batches[-1]["frognano/optimizer_updates"],
        "zero_variance_groups": sum(batch.get("frognano/zero_variance_groups", 0) for batch in batches),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = inspect_run(args.run)
    (args.run / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "batches"}, indent=2))


if __name__ == "__main__":
    main()
