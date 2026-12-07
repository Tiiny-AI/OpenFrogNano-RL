"""Exercise the actual shell recipes and Molt argument validation without Ray submission."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from unittest.mock import patch

import pytest

RL = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("round_num,length,turns,steps,cp", [(0, 65536, 75, 100, 1), (1, 65536, 75, 200, 1),
                                                            (2, 98304, 150, 70, 1)])
def test_round_and_async_worker_parse_matching_eval_config(tmp_path, round_num, length, turns, steps, cp):
    from molt.cli import train_rl_ray
    assert Path(train_rl_ray.__file__).resolve().is_relative_to(RL)
    from molt.trainer.async_eval import eval_recipe
    from molt.trainer.async_eval_launcher import recipe_worker_args
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    (model / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
    capture = tmp_path / "capture.py"
    capture.write_text(f"#!{sys.executable}\nimport json,os,sys\nprint(json.dumps([sys.argv[1:], os.environ['HERMES_TRAJECTORY_MAX_TURNS']]))\n")
    capture.chmod(0o755)
    env = {**os.environ, "PYTHON": str(capture), "MODEL_PATH": str(model), "TRAIN_DATASET": "train.jsonl",
           "EVAL_DATASET": "eval.jsonl", "OUT_DIR": str(tmp_path / "run")}
    env.pop("HERMES_TRAJECTORY_MAX_TURNS", None)
    env.pop("FSDP_ATTN_IMPLEMENTATION", None)
    cmd = RL / f"recipes/run_round{round_num}.sh"
    argv, actual_turns = json.loads(subprocess.check_output([cmd], cwd=RL, env=env))
    assert argv[:3] == ["-u", "-m", "molt.cli.train_rl_ray"] and int(actual_turns) == turns
    producers = []
    def validated(args):
        producers.append(args)
        assert (args.fsdp.tp_size, args.fsdp.ep_size, args.fsdp.pp_size) == (1, 1, 1)
        assert args.fsdp.activation_offload == (round_num == 2)
        assert args.actor.gradient_checkpoint == "full"
        assert args.fsdp.attn_implementation == "te"
        assert args.train.batch_size == 256 and args.train.micro_batch_size == 1
        assert args.train.force_on_policy and args.train.partial_rollout_enable
        assert not args.train.force_sync_mode and args.train.async_queue_size == 1
        assert args.eval.steps == 10 and args.eval.temperature == 0.6
        assert args.rollout.temperature == 1.0
        assert tuple(args.actor.adam.betas) == (0.9, 0.98)
        assert args.actor.adam.weight_decay == 0.1
        assert (args.data.max_len, args.train.max_steps, args.fsdp.cp_size) == (length, steps, cp)
        assert (args.data.input_key, args.data.label_key) == ("prompt", "task")
        assert args.parallel_startup and args.eval.execution == "async"
        assert args.eval.async_worker_resource == "frognano_eval"
        assert not args.eval.eval_at_end and args.eval.eval_at_start
        assert args.data.apply_chat_template and args.eval.max_turns == 150
    with patch.object(sys, "argv", ["train_rl_ray", *argv[3:]]):
        train_rl_ray.main(train_fn=validated)
    producer, = producers
    worker_argv = recipe_worker_args(producer, producer.eval.async_worker_resource)
    worker_argv += ["--eval.execution", "sync", "--eval.eval_only", "--eval.async_worker",
                    "--eval.async_dir", producer.eval.async_dir]
    with patch.object(sys, "argv", ["train_rl_ray", *worker_argv]):
        workers = []
        train_rl_ray.main(train_fn=workers.append)
    worker, = workers
    assert not worker.parallel_startup and worker.eval.async_worker and worker.eval.eval_only
    assert worker.ray.vllm_resource_name == producer.eval.async_worker_resource
    assert worker.eval.async_dir == producer.eval.async_dir
    assert eval_recipe(worker) == eval_recipe(producer)
