"""Check the public recipe paths and round overrides without starting a trainer."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("round_id,steps,context,turns,cp", [
    (0, 100, 65536, 75, 1),
    (1, 200, 65536, 75, 1),
    (2, 70, 98304, 150, 1),
])
def test_round_from_another_directory(tmp_path, round_id, steps, context, turns, cp):
    capture = tmp_path / "capture"
    capture.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "print(json.dumps([sys.argv[1:], os.environ['HERMES_TRAJECTORY_MAX_TURNS']]))\n"
    )
    capture.chmod(0o755)
    env = {"PATH": os.environ["PATH"], "PYTHON": str(capture),
           "MODEL_PATH": "fixture", "TRAIN_DATASET": "train.jsonl", "EVAL_DATASET": "eval.jsonl"}
    recipe = ROOT / "recipes" / f"run_round{round_id}.sh"
    args, actual_turns = json.loads(subprocess.check_output([recipe], cwd=tmp_path, env=env))
    assert args[:3] == ["-u", "-m", "molt.cli.train_rl_ray"]
    # The trainer uses the last value when a round overrides the common recipe.
    options = dict(zip(args, args[1:]))
    agent = Path(options["--train.agent_path"])
    assert agent == ROOT / "molt/agents/hermes_swe_rebench.py"
    assert agent.is_file()
    assert int(options["--train.max_steps"]) == steps
    assert int(options["--data.max_len"]) == context
    assert int(options["--fsdp.cp_size"]) == cp
    assert ("--fsdp.activation_offload" in args) == (round_id == 2)
    assert int(actual_turns) == turns
    assert "--parallel-startup" in args and options["--eval.execution"] == "async"
    assert options["--eval.dataset"] == "eval.jsonl" and "--eval.eval_at_start" in args
    assert "--eval.eval_at_end" not in args
    assert options["--eval.async_worker_resource"] == "frognano_eval"
    assert Path(options["--eval.async_dir"]).name == "async-eval"
