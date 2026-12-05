# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from molt.trainer.algorithm.experience import Experience
from molt.trainer.workers.actor_group import RayActorGroup, ReferenceModelActor
from molt.trainer.workers.policy_actor import PolicyModelActor


def _reference_actor():
    actor_cls = ReferenceModelActor.__ray_metadata__.modified_class
    return object.__new__(actor_cls)


def _policy_actor():
    actor_cls = PolicyModelActor.__ray_metadata__.modified_class
    return object.__new__(actor_cls)


@pytest.mark.parametrize('tag', [None, 'global_step20'])
def test_periodic_hf_export_uses_separate_retention(tag):
    actor = _policy_actor()
    events = []
    actor.backload = lambda: events.append('backload')
    actor.actor, actor.tokenizer = object(), object()
    actor.strategy = SimpleNamespace(
        args=SimpleNamespace(ckpt=SimpleNamespace(path='/checkpoints', output_dir='/final', max_num=6, max_mem=float('inf'))),
        save_model=lambda model, tokenizer, output: events.append(('save', output)),
        prune_checkpoints=lambda *args: events.append(('prune', args)),
        is_rank_0=lambda: True,
    )
    actor.export_hf_model(checkpoint_tag=tag)
    if tag is None:
        assert events == ['backload', ('save', '/final')]
    else:
        assert events == ['backload', ('save', '/checkpoints/_hf/global_step20'),
                          ('prune', ('/checkpoints/_hf', tag, 6, float('inf')))]


def test_effective_num_actors_uses_duplicate_factor():
    group = object.__new__(RayActorGroup)
    group._actor_handlers = [object() for _ in range(16)]
    group.duplicate_actors = 4
    assert group.effective_num_actors == 4

    group.duplicate_actors = 1
    assert group.effective_num_actors == 16


class _Model(torch.nn.Module):
    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def cpu(self):
        self.calls.append("cpu")
        return self

    def to(self, device):
        self.calls.append(("to", device))
        return self

    def eval(self):
        self.calls.append("eval")
        return self


@pytest.mark.parametrize(("is_moe", "expected_replay"), [(False, False), (True, True)])
def test_reference_loads_bf16_weights_without_fp32_master_copy(monkeypatch, is_moe, expected_replay):
    calls = []
    kwargs = {}

    def actor_factory(*_, **actor_kwargs):
        kwargs.update(actor_kwargs)
        return _Model(calls)

    strategy = SimpleNamespace(
        args=SimpleNamespace(
            fsdp=SimpleNamespace(attn_implementation="sdpa", param_dtype="bf16", packing_samples=False),
            rollout=SimpleNamespace(temperature=1.0),
            train=SimpleNamespace(routing_replay=True),
            ref=SimpleNamespace(offload=False),
        ),
        device_mesh=object(),
        moe_mesh=None,
        distributed_config=object(),
        moe_config=None,
        setup_distributed=lambda: None,
        prepare=lambda model: model,
        print=lambda *_: None,
    )
    monkeypatch.setattr("molt.trainer.workers.actor_group.Actor", actor_factory)
    monkeypatch.setattr("molt.trainer.workers.actor_group._detect_moe_arch", lambda _: is_moe)

    actor = _reference_actor()
    actor.init_model_from_pretrained(strategy, "teacher")

    assert kwargs["use_fp32_master_weights"] is False
    assert kwargs["routing_replay"] is expected_replay
    assert calls == ["eval"]


def test_reference_uses_resharding_without_mutating_strategy(monkeypatch):
    from nemo_automodel.components.distributed.config import MoEParallelizerConfig

    captured = {}

    def actor_factory(*_, **actor_kwargs):
        captured.update(actor_kwargs)
        return _Model([])

    moe_config = MoEParallelizerConfig(reshard_after_forward=False)
    strategy = SimpleNamespace(
        args=SimpleNamespace(
            fsdp=SimpleNamespace(attn_implementation="sdpa", param_dtype="bf16", packing_samples=False),
            rollout=SimpleNamespace(temperature=1.0),
            train=SimpleNamespace(routing_replay=False),
            ref=SimpleNamespace(offload=False),
        ),
        device_mesh=object(),
        moe_mesh=None,
        distributed_config=object(),
        moe_config=moe_config,
        setup_distributed=lambda: None,
        prepare=lambda model: model,
        print=lambda *_: None,
    )
    monkeypatch.setattr("molt.trainer.workers.actor_group.Actor", actor_factory)
    monkeypatch.setattr("molt.trainer.workers.actor_group._detect_moe_arch", lambda _: True)

    actor = _reference_actor()
    actor.init_model_from_pretrained(strategy, "teacher")

    assert captured["moe_config"].reshard_after_forward is True
    assert strategy.moe_config.reshard_after_forward is False


def test_reference_offload_and_backload_are_idempotent(monkeypatch):
    calls = []

    class _FSDPModule(torch.nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def reshard(self):
            calls.append(("reshard", self.name))

    monkeypatch.setattr("molt.trainer.workers.actor_group.FSDPModule", _FSDPModule)
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.current_device", lambda: 3)

    actor = _reference_actor()
    actor.model = _Model(calls)
    actor.model.outer = _FSDPModule("outer")
    actor.model.outer.inner = _FSDPModule("inner")
    actor._offload_enabled = True
    actor._offloaded = False

    actor.offload()
    actor.offload()
    actor.backload()
    actor.backload()

    assert calls == [
        "sync",
        ("reshard", "inner"),
        ("reshard", "outer"),
        "cpu",
        "empty",
        "empty",
        ("to", 3),
        "sync",
    ]
    assert actor._offloaded is False


def test_reference_offload_diagnostic_reports_registered_cuda_residency(monkeypatch, capsys):
    monkeypatch.setenv("MOLT_QAT_MEMORY_DIAGNOSTICS", "1")
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.synchronize", lambda: None)
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.empty_cache", lambda: None)
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.current_device", lambda: 0)
    monkeypatch.setattr(
        "molt.trainer.workers.actor_group.torch.cuda.mem_get_info",
        lambda _device: (6 * 1024**3, 10 * 1024**3),
    )
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.memory_allocated", lambda _device: 1024**3)
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.memory_reserved", lambda _device: 2 * 1024**3)

    actor = _reference_actor()
    actor.model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    actor._rank = 0
    actor._offload_enabled = True
    actor._offloaded = False
    actor.offload()

    output = capsys.readouterr().out
    assert "[QATMemory] reference_offloaded" in output
    assert "cuda_tensors=0" in output
    assert "cuda_tensor_gib=0.000" in output
    assert "allocated_gib=1.000" in output
    assert "reserved_gib=2.000" in output


def test_reference_offload_disabled_does_not_move_model(monkeypatch):
    calls = []
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.empty_cache", lambda: calls.append("empty"))

    actor = _reference_actor()
    actor.model = _Model(calls)
    actor._offload_enabled = False
    actor._offloaded = False

    actor.offload()
    actor.backload()

    assert calls == []


def test_policy_model_offload_leaves_optimizer_state_resident(monkeypatch):
    calls = []
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.current_device", lambda: 3)

    actor = _policy_actor()
    actor.actor = SimpleNamespace(model=_Model(calls))
    actor.actor_optim = object()
    actor._offload_enabled = True
    actor._offloaded = False

    actor.offload()
    actor.offload()
    actor.backload()
    actor.backload()

    assert calls == ["sync", "cpu", "empty", "empty", ("to", 3), "sync"]
    assert actor._offloaded is False


def test_policy_broadcast_refits_before_offload(monkeypatch):
    calls = []
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.current_device", lambda: 3)

    actor = _policy_actor()
    actor.actor = SimpleNamespace(model=_Model(calls))
    actor.trainer = SimpleNamespace(broadcast_to_vllm=lambda: calls.append("refit"))
    actor._offload_enabled = True
    actor._offloaded = True

    actor.broadcast_to_vllm()

    assert calls == ["empty", ("to", 3), "sync", "refit", "sync", "cpu", "empty"]
    assert actor._offloaded is True


def test_policy_fit_counts_only_training_updates(monkeypatch):
    calls = []
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.empty_cache", lambda: None)
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.synchronize", lambda: None)

    actor = _policy_actor()
    actor.actor = SimpleNamespace(train=lambda: calls.append("train"))
    actor.backload = lambda: None
    actor.strategy = SimpleNamespace(args=SimpleNamespace(actor=SimpleNamespace(log_entropy=False)))
    actor.trainer = SimpleNamespace(
        _policy_update_step=0,
        policy_train=lambda kl_ctl: calls.append(("policy_train", kl_ctl)) or {"loss": kl_ctl},
        replay_buffer=SimpleNamespace(clear=lambda: calls.append("clear")),
    )

    assert actor.fit(kl_ctl=1.0, train=False) == {}
    assert actor.trainer._policy_update_step == 0
    assert actor.fit(kl_ctl=2.0, train=True) == {"loss": 2.0}
    assert actor.fit(kl_ctl=3.0, train=True) == {"loss": 3.0}
    assert actor.trainer._policy_update_step == 2
    assert calls == [
        "clear",
        "train",
        ("policy_train", 2.0),
        "clear",
        "train",
        ("policy_train", 3.0),
        "clear",
    ]


def test_policy_broadcast_keeps_actor_resident_when_refit_fails(monkeypatch):
    calls = []
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.current_device", lambda: 3)

    def fail_refit():
        raise RuntimeError("refit failed")

    actor = _policy_actor()
    actor.actor = SimpleNamespace(model=_Model(calls))
    actor.trainer = SimpleNamespace(broadcast_to_vllm=fail_refit)
    actor._offload_enabled = True
    actor._offloaded = True

    with pytest.raises(RuntimeError, match="refit failed"):
        actor.broadcast_to_vllm()

    assert calls == ["empty", ("to", 3), "sync"]
    assert actor._offloaded is False


class _TopKModel:
    is_vlm = False

    def __init__(self, output):
        self.output = output
        self.calls = []

    def __call__(self, sequences, action_mask, attention_mask, **kwargs):
        self.calls.append((sequences, action_mask, attention_mask, kwargs))
        return self.output

    def eval(self):
        self.calls.append("eval")

    def train(self):
        self.calls.append("train")


def _topk_strategy(k=2):
    return SimpleNamespace(
        args=SimpleNamespace(
            fsdp=SimpleNamespace(cp_size=1, tp_size=1),
            algo=SimpleNamespace(advantage=SimpleNamespace(opd_top_k=k)),
        )
    )


def test_policy_collects_exact_topk_support_and_reoffloads(monkeypatch):
    monkeypatch.setattr("molt.trainer.workers.policy_actor.torch.cuda.current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(Experience, "offload", lambda self: self)
    ids = torch.tensor([[[2, -1], [4, -1]]], dtype=torch.int32)
    scores = torch.tensor([[[-0.2, 0.0], [-0.7, 0.0]]])
    model = _TopKModel({"opd_topk_ids": ids, "opd_topk_log_probs": scores})
    actor = _policy_actor()
    actor.actor = model
    actor.strategy = _topk_strategy()
    actor._rank = 0
    actor.backload = lambda: None
    exp = Experience(
        sequences=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.ones(1, 3, dtype=torch.long),
        action_mask=torch.tensor([[1, 0]], dtype=torch.bool),
        opd_topk_loss_mask=torch.tensor([[0, 0]], dtype=torch.bool),
        routed_experts=torch.tensor([[[[3, 4, 5]]]]),
    )

    result = actor.collect_opd_support(exp)

    assert result is exp
    assert torch.equal(exp.opd_topk_ids, ids)
    assert torch.equal(exp.opd_topk_log_probs, scores)
    assert model.calls[0] == "eval"
    _, support_mask, _, kwargs = model.calls[1]
    assert torch.equal(support_mask, exp.action_mask)
    assert kwargs["opd_top_k"] == 2
    assert torch.equal(kwargs["routed_experts"], exp.routed_experts)
    assert model.calls[2] == "train"


def test_reference_scores_student_ids_and_builds_direct_advantages(monkeypatch):
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(Experience, "offload", lambda self: self)
    student = torch.tensor([[[0.6, 1.0], [0.3, 1.0]]]).log()
    teacher = torch.tensor([[[0.2, 1.0], [0.4, 1.0]]]).log()
    ids = torch.tensor([[[2, -1], [4, -1]]], dtype=torch.int32)
    model = _TopKModel({"opd_topk_log_probs": teacher})
    actor = _reference_actor()
    actor.model = model
    actor.strategy = _topk_strategy()
    actor._rank = 0
    exp = Experience(
        sequences=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.ones(1, 3, dtype=torch.long),
        action_mask=torch.tensor([[1, 0]], dtype=torch.bool),
        opd_topk_loss_mask=torch.tensor([[0, 0]], dtype=torch.bool),
        opd_topk_ids=ids,
        opd_topk_log_probs=student,
        info={},
    )

    result = actor.score_opd_support(exp)

    weights = torch.softmax(student, dim=1)
    expected = -(student - teacher) * weights * exp.action_mask.unsqueeze(1)
    assert result is exp
    torch.testing.assert_close(exp.opd_topk_advantages, expected)
    assert torch.equal(exp.action_mask, torch.tensor([[1, 0]], dtype=torch.bool))
    assert torch.equal(exp.opd_topk_loss_mask, torch.tensor([[0, 0]], dtype=torch.bool))
    assert exp.opd_topk_log_probs is None
    _, support_mask, _, kwargs = model.calls[0]
    assert torch.equal(support_mask, exp.action_mask)
    assert torch.equal(kwargs["opd_topk_ids"], ids)
    expected_kl = ((student - teacher) * weights).sum(dim=1)[:, 0]
    student_mass = torch.tensor([0.9])
    teacher_mass = torch.tensor([0.6])
    student_cond = torch.tensor([2 / 3, 1 / 3])
    teacher_cond = torch.tensor([1 / 3, 2 / 3])
    conditional_kl = (student_cond * (student_cond.log() - teacher_cond.log())).sum().reshape(1)
    support_gap = student_mass.log() - teacher_mass.log()
    outside_scale = (1 - student_mass) * expected_kl

    torch.testing.assert_close(exp.info["kl"], expected_kl)
    torch.testing.assert_close(exp.info["return"], -expected_kl)
    torch.testing.assert_close(exp.info["opd/topk_support_mass"], student_mass)
    torch.testing.assert_close(exp.info["opd/topk_teacher_support_mass"], teacher_mass)
    torch.testing.assert_close(exp.info["opd/topk_conditional_kl"], conditional_kl)
    torch.testing.assert_close(exp.info["opd/topk_support_log_mass_gap"], support_gap)
    torch.testing.assert_close(exp.info["opd/topk_surrogate_sum"], expected_kl)
    torch.testing.assert_close(exp.info["opd/topk_outside_gradient_scale"], outside_scale)
    torch.testing.assert_close(conditional_kl + support_gap, expected_kl)
    torch.testing.assert_close(exp.info["opd/topk_k"], torch.tensor([2.0]))
    for window in (
        "m256_to_m1",
        "p0_to_p127",
        "p128_to_p255",
        "p256_to_p511",
        "p512_to_p1024",
    ):
        torch.testing.assert_close(exp.info[f"opd/onset/{window}/token_count"], torch.tensor([0]))
        for metric in (
            "support_mass",
            "teacher_support_mass",
            "conditional_kl",
            "support_log_mass_gap",
            "surrogate_sum",
            "outside_gradient_scale",
        ):
            torch.testing.assert_close(
                exp.info[f"opd/onset/{window}/{metric}_sum"], torch.tensor([0.0])
            )


def test_reference_aggregates_support_diagnostics_around_repetition_onset(monkeypatch):
    monkeypatch.setattr("molt.trainer.workers.actor_group.torch.cuda.current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(Experience, "offload", lambda self: self)
    student = torch.tensor([0.6, 0.3]).reshape(1, 2, 1).expand(1, 2, 5).log()
    teacher = torch.tensor([0.2, 0.4]).reshape(1, 2, 1).expand(1, 2, 5).log()
    ids = torch.zeros(1, 2, 5, dtype=torch.int32)
    model = _TopKModel({"opd_topk_log_probs": teacher})
    actor = _reference_actor()
    actor.model = model
    actor.strategy = _topk_strategy()
    actor._rank = 0
    action_mask = torch.tensor([[1, 1, 0, 1, 1]], dtype=torch.bool)
    loss_mask = torch.tensor([[1, 0, 0, 1, 0]], dtype=torch.bool)
    exp = Experience(
        sequences=torch.tensor([[1, 2, 3, 4, 5, 6]]),
        attention_mask=torch.ones(1, 6, dtype=torch.long),
        action_mask=action_mask,
        opd_topk_loss_mask=loss_mask,
        opd_topk_ids=ids,
        opd_topk_log_probs=student,
        info={
            "opd/repetition_first_onset": torch.tensor([2]),
            "opd/repetition_onset_detected": torch.tensor([True]),
        },
    )

    actor.score_opd_support(exp)

    weights = torch.softmax(student, dim=1)
    expected_advantages = -(student - teacher) * weights * action_mask.unsqueeze(1)
    torch.testing.assert_close(exp.opd_topk_advantages, expected_advantages)
    assert torch.equal(exp.action_mask, action_mask)
    assert torch.equal(exp.opd_topk_loss_mask, loss_mask)

    student_mass = torch.tensor(0.9)
    teacher_mass = torch.tensor(0.6)
    student_cond = torch.tensor([2 / 3, 1 / 3])
    teacher_cond = torch.tensor([1 / 3, 2 / 3])
    conditional_kl = (student_cond * (student_cond.log() - teacher_cond.log())).sum()
    support_gap = student_mass.log() - teacher_mass.log()
    surrogate = conditional_kl + support_gap
    diagnostics = {
        "support_mass": student_mass,
        "teacher_support_mass": teacher_mass,
        "conditional_kl": conditional_kl,
        "support_log_mass_gap": support_gap,
        "surrogate_sum": surrogate,
        "outside_gradient_scale": (1 - student_mass) * surrogate,
    }
    expected_counts = {
        "m256_to_m1": 2,
        "p0_to_p127": 2,
        "p128_to_p255": 0,
        "p256_to_p511": 0,
        "p512_to_p1024": 0,
    }
    for window, count in expected_counts.items():
        torch.testing.assert_close(
            exp.info[f"opd/onset/{window}/token_count"], torch.tensor([count])
        )
        for metric, value in diagnostics.items():
            torch.testing.assert_close(
                exp.info[f"opd/onset/{window}/{metric}_sum"],
                torch.tensor([count * value]),
            )
