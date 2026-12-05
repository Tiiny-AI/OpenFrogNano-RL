"""Exercise the real train() Ray bootstrap without loading model workers."""
import sys
from types import SimpleNamespace

import pytest


class BootstrapCaptured(Exception):
    pass


@pytest.mark.parametrize("worker_python", [None, "/opt/conda/envs/molt/bin/python"])
def test_train_bootstrap_forwards_synthetic_environment(monkeypatch, worker_python):
    import ray
    import molt.utils
    from molt.cli.train_rl_ray import train

    # Model dependencies are deliberately unavailable here. The real train()
    # reaches ray.init and stops before any placement group or model is created.
    monkeypatch.setitem(sys.modules, "molt.trainer.vllm", SimpleNamespace(create_vllm_engines=None))
    monkeypatch.setitem(sys.modules, "molt.trainer.workers.actor_group",
                        SimpleNamespace(RayActorGroup=None, ReferenceModelActor=None))
    monkeypatch.setitem(sys.modules, "molt.trainer.workers.policy_actor", SimpleNamespace(PolicyModelActor=None))
    monkeypatch.setattr(molt.utils, "get_strategy", None)
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    expected = {
        "SYNTHESISED_TASKS_ROOT": "/data/checkpoint0",
        "SYNTHESISED_GRADER_URL": "http://grader:18462",
        "SYNTHESISED_DATASET": "checkpoint0",
        "SYNTHESISED_CONTAINER_CPUS": "2",
        "SYNTHESISED_CONTAINER_MEMORY_MB": "4096",
        "SYNTHESISED_GRADER_CPUS": "2",
        "SYNTHESISED_GRADER_MEMORY_MB": "4096",
        "MOLT_REPO": "/source/molt",
        "PYTHONPATH": "/source/molt:/source/grader",
        "CUDNN_HOME": "/cuda/cudnn",
        "CUDNN_PATH": "/cuda/cudnn/lib",
        "LD_LIBRARY_PATH": "/cuda/lib",
        "MOLT_WEAVE_SERVER_URL": "http://hermes:8765",
        "HERMES_TRAJECTORY_SERVER_URL": "http://hermes:8765",
        "HERMES_TRAIN_SERVER_URL": "http://train-hermes:8765",
        "HERMES_EVAL_SERVER_URL": "http://eval-hermes:8765",
        "HERMES_TRAJECTORY_CLIENT_TIMEOUT": "2700",
        "HERMES_REQUEST_TIMEOUT": "600",
        "HERMES_COMMAND_TIMEOUT": "300",
        "HERMES_TOOL_CALL_TIMEOUT": "300",
        "SWE_REWARD_SERVER_URL": "http://verified:8767",
        "SWE_TRAIN_REWARD_SERVER_URL": "http://rebench:8768",
        "SWE_ROLLOUT_ARTIFACT_ROOT": "/run/patches",
        "SWE_SANDBOX_ROLLOUT_POLICY": "frognano-rl",
        "SYNTHESISED_GRADER_EXEC_TIMEOUT": "360",
        "SWE_SANDBOX_TRAIN_CATALOG": "/run/training/prepared-catalog.json",
    }
    for name, value in expected.items():
        monkeypatch.setenv(name, value)
    if worker_python is None:
        monkeypatch.delenv("MOLT_RAY_PY_EXECUTABLE", raising=False)
    else:
        monkeypatch.setenv("MOLT_RAY_PY_EXECUTABLE", worker_python)
    captured = {}

    def capture_init(**kwargs):
        captured.update(kwargs)
        raise BootstrapCaptured

    monkeypatch.setattr(ray, "init", capture_init)
    args = SimpleNamespace(actor=SimpleNamespace(), train=SimpleNamespace())
    with pytest.raises(BootstrapCaptured):
        train(args)
    runtime = captured["runtime_env"]
    for name, value in expected.items():
        assert runtime["env_vars"][name] == value
    if worker_python is None:
        assert "py_executable" not in runtime
    else:
        assert runtime["py_executable"] == worker_python
