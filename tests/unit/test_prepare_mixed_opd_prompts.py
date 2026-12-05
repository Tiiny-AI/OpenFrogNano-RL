import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "examples/python/utils"))
import prepare_mixed_opd_prompts as prepare  # noqa: E402


class _Tokenizer:
    def __init__(self, *, vocab=None, special_ids=None, template="template", encode_suffix=0):
        self._vocab = vocab or {"a": 0, "b": 1}
        self.special_tokens_map = {"eos_token": "b"}
        self.all_special_ids = special_ids or [1]
        self.chat_template = template
        self.encode_suffix = encode_suffix

    def get_vocab(self):
        return self._vocab

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [len(text), self.encode_suffix]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return [len(messages[0]["content"]), self.encode_suffix]


def _args(tmp_path, deepseek, hermes):
    return Namespace(
        deepseek=str(deepseek),
        hermes=str(hermes),
        student_model="student",
        teacher_model="teacher",
        output=str(tmp_path / "mixed.jsonl"),
        samples_per_source=2,
    )


def _patch_tokenizers(monkeypatch, student=None, teacher=None):
    tokenizers = {
        "student": student or _Tokenizer(),
        "teacher": teacher or _Tokenizer(),
    }
    monkeypatch.setattr(prepare.AutoTokenizer, "from_pretrained", lambda path, **_: tokenizers[path])


def _write_sources(tmp_path):
    deepseek = tmp_path / "deepseek.jsonl"
    deepseek.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"id": "d0", "input": ""},
                {"id": "d1", "input": "first prompt"},
                {"id": "d2", "input": "second prompt"},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    hermes = tmp_path / "hermes.jsonl"
    hermes.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "task_id": "image",
                    "prompt": "skip image",
                    "environment_id": "python",
                    "docker_image": "image:latest",
                    "cwd": "/workspace",
                    "image_path": "/tmp/image.png",
                },
                {
                    "task_id": "missing-cwd",
                    "prompt": "skip invalid",
                    "environment_id": "python",
                    "docker_image": "image:latest",
                },
                {
                    "task_id": "h1",
                    "prompt": "first task",
                    "environment_id": "python",
                    "docker_image": "image:latest",
                    "cwd": "/workspace",
                    "metadata": {"keep": True},
                },
                {
                    "task_id": "h2",
                    "prompt": "second task",
                    "environment_id": "python",
                    "docker_image": "image:latest",
                    "cwd": "/workspace",
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    return deepseek, hermes


def test_prepare_writes_exact_alternating_mix_and_reuses_identical_output(tmp_path, monkeypatch):
    _patch_tokenizers(monkeypatch)
    deepseek, hermes = _write_sources(tmp_path)
    args = _args(tmp_path, deepseek, hermes)

    first = prepare.prepare(args)
    second = prepare.prepare(args)
    rows = [json.loads(line) for line in Path(args.output).read_text(encoding="utf-8").splitlines()]

    assert first == second
    assert first["total"] == 4
    assert [row["molt_source"] for row in rows] == [
        "deepseek_v4",
        "hermes_trajectory",
        "deepseek_v4",
        "hermes_trajectory",
    ]
    assert set(rows[0]) == {"id", "prompt", "molt_source"}
    assert rows[1]["metadata"] == {"keep": True}


def test_prepare_keeps_unequal_deepseek_remainder(tmp_path, monkeypatch):
    _patch_tokenizers(monkeypatch)
    deepseek, hermes = _write_sources(tmp_path)
    with deepseek.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"id": "image", "input": "formula: <image>"}) + "\n")
        stream.write(json.dumps({"id": "d3", "input": "third prompt"}) + "\n")
    args = _args(tmp_path, deepseek, hermes)
    args.deepseek_count = 3
    args.hermes_count = 2

    summary = prepare.prepare(args)
    rows = [json.loads(line) for line in Path(args.output).read_text(encoding="utf-8").splitlines()]

    assert summary["deepseek_v4"] == 3
    assert summary["hermes_trajectory"] == 2
    assert summary["total"] == 5
    assert [row["id"] for row in rows if row["molt_source"] == "deepseek_v4"] == ["d1", "d2", "d3"]
    assert [row["molt_source"] for row in rows] == [
        "deepseek_v4",
        "hermes_trajectory",
        "deepseek_v4",
        "hermes_trajectory",
        "deepseek_v4",
    ]


def test_prepare_allows_explicit_chat_template_mismatch(tmp_path, monkeypatch):
    _patch_tokenizers(monkeypatch, teacher=_Tokenizer(template="teacher-template"))
    deepseek, hermes = _write_sources(tmp_path)
    args = _args(tmp_path, deepseek, hermes)
    args.allow_chat_template_mismatch = True

    summary = prepare.prepare(args)

    assert summary["total"] == 4


def test_prepare_writes_exact_sharegpt_hermes_manual_mix(tmp_path, monkeypatch):
    _patch_tokenizers(monkeypatch)
    _, hermes = _write_sources(tmp_path)
    sharegpt = tmp_path / "sharegpt.jsonl"
    sharegpt.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"messages": []},
                {"messages": [{"role": "user", "content": "first prompt"}]},
                {"messages": [{"role": "system", "content": "brief"}, {"role": "user", "content": "second"}]},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    manual = tmp_path / "manual.txt"
    manual.write_text("Build the flight simulator.", encoding="utf-8")
    args = Namespace(
        deepseek=None,
        sharegpt=str(sharegpt),
        hermes=str(hermes),
        student_model="student",
        teacher_model="teacher",
        output=str(tmp_path / "mixed-sharegpt.jsonl"),
        samples_per_source=999,
        sharegpt_count=2,
        hermes_count=2,
        manual_prompt_file=str(manual),
    )

    first = prepare.prepare(args)
    second = prepare.prepare(args)
    rows = [json.loads(line) for line in Path(args.output).read_text(encoding="utf-8").splitlines()]

    assert first == second
    assert first | {"checksum": "ignored"} == {
        "checksum": "ignored",
        "direct_generation": 3,
        "hermes_trajectory": 2,
        "manual_flight_combat": 1,
        "sharegpt": 2,
        "total": 5,
    }
    assert [row["molt_source"] for row in rows] == [
        "direct_generation",
        "direct_generation",
        "hermes_trajectory",
        "hermes_trajectory",
        "direct_generation",
    ]
    assert rows[0]["prompt"] == [{"role": "user", "content": "first prompt"}]
    assert rows[1]["molt_origin"] == "sharegpt"
    assert rows[2]["metadata"] == {"keep": True}
    assert rows[-1]["prompt"] == [{"role": "user", "content": "Build the flight simulator."}]
    assert rows[-1]["molt_origin"] == "manual_flight_combat"


def test_prepare_rejects_insufficient_valid_hermes_envelopes(tmp_path, monkeypatch):
    _patch_tokenizers(monkeypatch)
    deepseek, hermes = _write_sources(tmp_path)
    hermes.write_text(
        json.dumps({"task_id": "bad", "prompt": "missing environment"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="expected 2 valid text-only Hermes tasks"):
        prepare.prepare(_args(tmp_path, deepseek, hermes))


@pytest.mark.parametrize(
    ("teacher", "message"),
    [
        (_Tokenizer(vocab={"a": 1}), "vocabularies"),
        (_Tokenizer(special_ids=[2]), "special-token IDs"),
        (_Tokenizer(template="different"), "chat templates"),
        (_Tokenizer(encode_suffix=1), "tokenization differs"),
    ],
)
def test_prepare_rejects_tokenizer_mismatches(tmp_path, monkeypatch, teacher, message):
    _patch_tokenizers(monkeypatch, teacher=teacher)
    deepseek, hermes = _write_sources(tmp_path)

    with pytest.raises(ValueError, match=message):
        prepare.prepare(_args(tmp_path, deepseek, hermes))
