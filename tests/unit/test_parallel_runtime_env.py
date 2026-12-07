"""Check the training entry point forwards its Ray environment without a GPU cluster."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


CLI = Path(__file__).parents[2] / "molt/cli"


def runtime_env(module, environment):
    tree = ast.parse((CLI / (module + ".py")).read_text())
    block = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.operand, ast.Call)
        and isinstance(node.test.operand.func, ast.Attribute)
        and node.test.operand.func.attr == "is_initialized"
    )
    calls = []
    namespace = {
        "ray": NS(is_initialized=lambda: False, init=lambda **kw: calls.append(kw)),
        "os": NS(environ=environment),
        "args": NS(train=NS()),
    }
    exec(compile(ast.Module(body=[block], type_ignores=[]), "<runtime-env>", "exec"), namespace)
    assert len(calls) == 1
    return calls[0]["runtime_env"]


@pytest.mark.parametrize("overrides", [
    {},
    {"SWE_SANDBOX_TRAIN_CATALOG": "/run with spaces/prepared-catalog.json",
     "SYNTHESISED_GRADER_EXEC_TIMEOUT": "360", "MOLT_RUNNER_NODE_IP": "192.0.2.10"},
    {"SWE_SANDBOX_TRAIN_CATALOG": "", "SYNTHESISED_GRADER_EXEC_TIMEOUT": ""},
    {"MOLT_RAY_PY_EXECUTABLE": "/run/ray-python", "NCCL_DEBUG": "INFO"},
])
def test_training_environment_forwarding(overrides):
    runtime = runtime_env("train_rl_ray", overrides)
    assert runtime.get("py_executable") == overrides.get("MOLT_RAY_PY_EXECUTABLE")
    assert runtime["env_vars"]["NCCL_DEBUG"] == overrides.get("NCCL_DEBUG", "WARN")
    for name in ("SWE_SANDBOX_TRAIN_CATALOG", "SYNTHESISED_GRADER_EXEC_TIMEOUT", "MOLT_RUNNER_NODE_IP"):
        assert runtime["env_vars"].get(name) == (overrides.get(name) or None)
