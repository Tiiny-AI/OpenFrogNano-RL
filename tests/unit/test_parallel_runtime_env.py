"""Keep both startup entries' Ray environment propagation identical, without Ray/GPU imports."""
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
     "SYNTHESISED_GRADER_EXEC_TIMEOUT": "360"},
    {"SWE_SANDBOX_TRAIN_CATALOG": "", "SYNTHESISED_GRADER_EXEC_TIMEOUT": ""},
    {"MOLT_RAY_PY_EXECUTABLE": "/run/ray-python", "NCCL_DEBUG": "INFO"},
])
def test_parallel_runtime_environment_matches_serial(overrides):
    serial = runtime_env("train_rl_ray", overrides)
    parallel = runtime_env("train_rl_ray_parallel", overrides)
    assert parallel == serial
    for name in ("SWE_SANDBOX_TRAIN_CATALOG", "SYNTHESISED_GRADER_EXEC_TIMEOUT"):
        if overrides.get(name):
            assert parallel["env_vars"][name] == overrides[name]
        else:
            assert name not in parallel["env_vars"]


def test_runtime_environment_whitelists_cannot_drift():
    whitelists = []
    for module in ("train_rl_ray", "train_rl_ray_parallel"):
        tree = ast.parse((CLI / (module + ".py")).read_text())
        whitelists.append(next(
            {item.value for item in node.iter.elts}
            for node in ast.walk(tree)
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Tuple)
            and all(isinstance(item, ast.Constant) for item in node.iter.elts)
            and any(item.value == "WANDB_API_KEY" for item in node.iter.elts)
        ))
    assert whitelists[0] == whitelists[1]
