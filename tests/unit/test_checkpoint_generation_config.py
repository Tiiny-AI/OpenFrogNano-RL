# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from transformers import GenerationConfig


_CHECKPOINT_PATH = Path(__file__).parents[2] / "molt" / "trainer" / "fsdp" / "checkpoint.py"
_spec = importlib.util.spec_from_file_location("molt_checkpoint_under_test", _CHECKPOINT_PATH)
_checkpoint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_checkpoint)
CheckpointManager = _checkpoint.CheckpointManager


class _Strategy:
    pass


def test_restore_generation_config_from_model_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    payload = {
        "bos_token_id": 248044,
        "do_sample": True,
        "eos_token_id": [248046, 248044],
        "pad_token_id": 248044,
        "temperature": 1.0,
        "top_k": 20,
        "top_p": 0.95,
    }
    (source / "generation_config.json").write_text(json.dumps(payload))
    model = SimpleNamespace(
        name_or_path=str(source),
        config=SimpleNamespace(name_or_path=str(source)),
        generation_config=GenerationConfig(eos_token_id=248044),
    )

    CheckpointManager(_Strategy())._restore_generation_config(model)

    assert model.generation_config.to_dict()["eos_token_id"] == [248046, 248044]
    assert model.generation_config.do_sample is True
    assert model.generation_config.top_k == 20
    assert model.generation_config.top_p == 0.95


def test_restore_generation_config_without_source_is_noop(tmp_path):
    model = SimpleNamespace(
        name_or_path=str(tmp_path / "missing"),
        config=SimpleNamespace(name_or_path=str(tmp_path / "missing")),
        generation_config=GenerationConfig(eos_token_id=248044),
    )

    CheckpointManager(_Strategy())._restore_generation_config(model)

    assert model.generation_config.eos_token_id == 248044
