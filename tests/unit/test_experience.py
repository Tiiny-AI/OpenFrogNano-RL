# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import pytest
import torch

import molt.trainer.algorithm.experience as experience_mod
from molt.trainer.algorithm.experience import (
    Experience,
    balance_experiences,
    get_model_parallel_size,
    make_experience_batch,
    remove_padding_in_sequences,
    split_experience_batch,
)
from molt.trainer.rollout.experience_maker import RemoteExperienceMaker


def _args(cp=1, tp=1, ep=1, actor_gpus=1, pad_partial=False):
    return SimpleNamespace(
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=actor_gpus),
        fsdp=SimpleNamespace(cp_size=cp, tp_size=tp, ep_size=ep),
        train=SimpleNamespace(pad_partial_rollout_batch=pad_partial),
    )


def test_model_parallel_size_excludes_ep():
    assert get_model_parallel_size(_args(cp=2, tp=3, ep=4)) == 6


def _len_sample(length, idx):
    return Experience(total_length=torch.tensor([length]), rollout_ids=[f"r{idx}"])


def test_balance_experiences_excludes_ep_and_returns_flat_samples():
    # DP size = actor_gpus // (cp*tp) = 4 (EP is excluded from the divisor). 6 per-sample
    # experiences -> keep (6 // 4) * 4 = 4 (drop the 2-sample remainder). If EP were wrongly in
    # the divisor, dp would be 2 and all 6 would be kept.
    samples = [_len_sample(6 - i, i) for i in range(6)]
    balanced = balance_experiences(samples, _args(ep=2, actor_gpus=4))

    assert len(balanced) == 4  # flat, equal count per rank (1×4), remainder dropped — not concatenated
    ids = {id(s) for s in samples}
    assert all(id(b) in ids for b in balanced)  # returns the input samples themselves (no concat)


def test_balance_experiences_equal_count_and_length_sorted():
    # 10 samples across 4 DP ranks: the 2-sample remainder is dropped so every rank receives the
    # SAME count (2) — unequal counts desync num_steps and deadlock the world all_reduce. The flat
    # result is contiguous per-rank blocks; within each block samples are sorted by length descending
    # (k-th microbatch size-matched across ranks so no straggler trips the NCCL watchdog).
    samples = [_len_sample(10 - i, i) for i in range(10)]
    balanced = balance_experiences(samples, _args(actor_gpus=4))

    assert len(balanced) == 8  # 4 ranks × 2 samples; trailing 2-sample remainder dropped
    assert len({id(b) for b in balanced}) == 8  # no duplicates
    for rank in range(4):
        block = balanced[rank * 2 : rank * 2 + 2]
        block_lengths = [int(b.total_length.item()) for b in block]
        assert block_lengths == sorted(block_lengths, reverse=True)


def test_balance_experiences_pads_three_real_samples_to_dp4_without_signal():
    heavy_refs = [object() for _ in range(3)]
    samples = [
        Experience(
            action_mask=torch.ones(1, length - 1, dtype=torch.bool),
            rewards=torch.tensor([float(index + 1)]),
            scores=torch.ones(1),
            response_length=torch.tensor([length - 1]),
            truncated=torch.ones(1, dtype=torch.bool),
            total_length=torch.tensor([length]),
            index=[index],
            info={
                "reward": torch.tensor([float(index + 1)]),
                **({"direct_metric": torch.tensor([10.0])} if index == 0 else {}),
                **({"hermes_metric": torch.tensor([20.0])} if index == 1 else {}),
            },
            group_ids=[f"g{index}"],
            rollout_ids=[f"r{index}"],
            heavy_ref=heavy_refs[index],
        )
        for index, length in enumerate((8, 6, 4))
    ]

    balanced = balance_experiences(samples, _args(actor_gpus=4, pad_partial=True))

    assert len(balanced) == 4
    real = [exp for exp in balanced if not exp.dp_padding.item()]
    padding = [exp for exp in balanced if exp.dp_padding.item()]
    assert {id(exp) for exp in real} == {id(exp) for exp in samples}
    assert all(set(exp.info) == {"reward", "direct_metric", "hermes_metric"} for exp in balanced)
    assert samples[0].info["hermes_metric"].numel() == 0
    assert samples[1].info["direct_metric"].numel() == 0
    assert len(padding) == 1
    pad = padding[0]
    assert pad.heavy_ref is heavy_refs[2]
    assert not pad.action_mask.any()
    assert not pad.rewards.any() and not pad.scores.any() and not pad.response_length.any()
    assert not pad.truncated.any()
    assert set(pad.info) == {"reward", "direct_metric", "hermes_metric"}
    assert pad.info["reward"].numel() == 0
    assert pad.info["direct_metric"].numel() == 0
    assert pad.info["hermes_metric"].numel() == 0
    assert pad.group_ids[0].startswith("dp-padding-")
    assert pad.rollout_ids[0].startswith("dp-padding-")


def _padding_sample(index):
    return Experience(
        action_mask=torch.ones(1, 2, dtype=torch.bool),
        rewards=torch.ones(1),
        scores=torch.ones(1),
        response_length=torch.tensor([2]),
        truncated=torch.zeros(1, dtype=torch.bool),
        total_length=torch.tensor([3]),
        index=[index],
        rollout_ids=[f"padding-{index}"],
    )


def test_balance_experiences_supports_a_common_reference_partition_count():
    samples = [_padding_sample(index) for index in range(3)]
    balanced = balance_experiences(
        samples,
        _args(actor_gpus=16, pad_partial=True),
        effective_num=16,
    )

    assert len(balanced) == 16
    assert sum(bool(exp.dp_padding.item()) for exp in balanced) == 13
    assert all(not exp.action_mask.any() for exp in balanced if exp.dp_padding.item())


def test_balance_experiences_rejects_undersized_common_partition_count():
    samples = [_padding_sample(index) for index in range(3)]
    with pytest.raises(ValueError, match="Cannot balance 3 samples across 16 DP ranks"):
        balance_experiences(samples, _args(actor_gpus=16), effective_num=16)


def test_empty_sparse_info_survives_replay_split_and_collation():
    experience = Experience(
        sequences=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.ones(1, 3, dtype=torch.long),
        action_mask=torch.ones(1, 2, dtype=torch.bool),
        info={
            "reward": torch.tensor([2.0]),
            "hermes/api_calls": torch.empty(0),
        },
    )

    [item] = split_experience_batch(experience)
    assert item.info["hermes/api_calls"].numel() == 0

    batch = make_experience_batch([item])
    torch.testing.assert_close(batch.info["reward"], torch.tensor([2.0]))
    assert batch.info["hermes/api_calls"].numel() == 0


def test_balance_experiences_keeps_short_batch_error_without_padding():
    samples = [_len_sample(3, index) for index in range(3)]
    with pytest.raises(ValueError, match="Cannot balance 3 samples across 4 DP ranks"):
        balance_experiences(samples, _args(actor_gpus=4))


def _grpo_maker(repetition_reward_coef=0.0, repetition_reward_threshold=0.1, clip_range=None):
    """A duck-typed RemoteExperienceMaker self with just the fields compute_advantages reads."""
    maker = SimpleNamespace(
        advantage_estimator="grpo",
        kl_ctl=SimpleNamespace(value=0.0),
        args=SimpleNamespace(
            reward=SimpleNamespace(clip_range=clip_range),
            algo=SimpleNamespace(
                advantage=SimpleNamespace(
                    gamma=1.0,
                    lam=1.0,
                    no_whiten=False,
                    opd_repetition_coef=0.0,
                    opd_repetition_free_threshold=0.1,
                    repetition_reward_coef=repetition_reward_coef,
                    repetition_reward_threshold=repetition_reward_threshold,
                )
            ),
            rollout=SimpleNamespace(n_samples_per_prompt=4),
        ),
    )
    # Bind the two instance methods the estimator path dispatches through (each reads only its args).
    maker._merge_rollout_rewards = RemoteExperienceMaker._merge_rollout_rewards.__get__(maker)
    maker.compute_advantages_and_returns = RemoteExperienceMaker.compute_advantages_and_returns.__get__(maker)
    return maker


def _sample(idx, group_id, reward, length=6, repetition_rate=None):
    # Equal length so the concatenated path stacks without padding — the two paths are
    # then directly comparable row-by-row.
    info = {}
    if repetition_rate is not None:
        info["opd/repetition_rate"] = torch.tensor([repetition_rate])
    return Experience(
        action_mask=torch.ones(1, length, dtype=torch.bool),
        kl=torch.zeros(1, length),
        rewards=torch.tensor([float(reward)]),
        index=[idx],
        group_ids=[group_id],
        rollout_ids=[f"r{idx}"],
        info=info,
    )


def test_distributed_advantages_match_materialized():
    # The distributed path runs compute_advantages_and_returns on per-sample "light"
    # Experiences; the materialized path runs it on the concatenated batch. Advantages are
    # a function of (reward, group, mask) only, so the per-sample results must be identical
    # — this is what lets the trainer skip gathering the heavy batch on the controller.
    rewards = [1.0, 0.0, 0.5, 0.25, 0.9, 0.1, 0.4, 0.6]
    groups = ["g0"] * 4 + ["g1"] * 4

    per_sample = [_sample(i, groups[i], rewards[i]) for i in range(8)]
    RemoteExperienceMaker.compute_advantages_and_returns(_grpo_maker(), per_sample)

    concat = make_experience_batch([_sample(i, groups[i], rewards[i]) for i in range(8)])
    RemoteExperienceMaker.compute_advantages_and_returns(_grpo_maker(), [concat])

    for i in range(8):
        assert torch.allclose(per_sample[i].advantages[0], concat.advantages[i])
        assert torch.allclose(per_sample[i].returns[0], concat.returns[i])


def test_grpo_repetition_reward_is_additive_and_relative():
    samples = [
        _sample(0, "g0", 0.25, repetition_rate=0.0),
        _sample(1, "g0", 0.25, repetition_rate=0.2),
    ]

    _grpo_maker(repetition_reward_coef=1.0).compute_advantages_and_returns(samples)

    torch.testing.assert_close(samples[0].info["task_reward"], torch.tensor([0.25]))
    torch.testing.assert_close(samples[1].info["task_reward"], torch.tensor([0.25]))
    torch.testing.assert_close(samples[0].info["repetition_reward"], torch.tensor([0.1]))
    torch.testing.assert_close(samples[1].info["repetition_reward"], torch.tensor([-0.1]))
    torch.testing.assert_close(samples[0].rewards, torch.tensor([0.35]))
    torch.testing.assert_close(samples[1].rewards, torch.tensor([0.15]))
    assert samples[0].advantages[0, 0] > 0
    assert samples[1].advantages[0, 0] < 0


def test_grpo_repetition_reward_clips_after_shaping():
    samples = [
        _sample(0, "g0", 0.2, repetition_rate=0.0),
        _sample(1, "g0", 0.0, repetition_rate=0.2),
    ]

    _grpo_maker(repetition_reward_coef=1.0, clip_range=(-0.05, 0.05)).compute_advantages_and_returns(samples)

    torch.testing.assert_close(samples[0].rewards, torch.tensor([0.3]))
    torch.testing.assert_close(samples[1].rewards, torch.tensor([-0.1]))
    assert samples[0].advantages[0, 0] > 0
    assert samples[1].advantages[0, 0] < 0
    torch.testing.assert_close(samples[0].returns.abs(), samples[1].returns.abs())


def test_active_grpo_repetition_reward_requires_rollout_metric():
    samples = [_sample(0, "g0", 0.0), _sample(1, "g0", 0.0)]

    with pytest.raises(ValueError, match="requires opd/repetition_rate"):
        _grpo_maker(repetition_reward_coef=1.0).compute_advantages_and_returns(samples)


def _opd_maker(clip_range=None, repetition_coef=0.2):
    maker = RemoteExperienceMaker.__new__(RemoteExperienceMaker)
    maker.advantage_estimator = "on_policy_distill"
    maker.kl_ctl = SimpleNamespace(value=1.0)
    maker.args = SimpleNamespace(
        reward=SimpleNamespace(clip_range=clip_range),
        algo=SimpleNamespace(
            advantage=SimpleNamespace(
                gamma=1.0,
                lam=1.0,
                no_whiten=False,
                opd_repetition_coef=repetition_coef,
                opd_repetition_free_threshold=0.1,
            )
        ),
        rollout=SimpleNamespace(n_samples_per_prompt=1),
    )
    return maker


def test_opd_repetition_rate_becomes_sequence_penalty_and_advantage():
    exp = _sample(0, "g0", 0.0, length=2)
    exp.info["opd/repetition_rate"] = torch.tensor([0.6])

    _opd_maker().compute_advantages_and_returns([exp])

    torch.testing.assert_close(exp.info["opd/repetition_penalty"], torch.tensor([0.1]))
    torch.testing.assert_close(exp.advantages, torch.full((1, 2), -0.1))


def test_active_opd_repetition_penalty_requires_rollout_metric():
    exp = _sample(0, "g0", 0.0, length=2)

    with pytest.raises(ValueError, match="requires opd/repetition_rate"):
        _opd_maker().compute_advantages_and_returns([exp])


def test_sampled_opd_clips_token_reward_and_reports_action_only_fraction():
    exp = Experience(
        action_mask=torch.tensor([[1, 1, 0, 1], [0, 0, 0, 0]], dtype=torch.bool),
        kl=torch.tensor([[-20.0, -2.0, 30.0, 20.0], [-50.0, 50.0, -50.0, 50.0]]),
        rewards=torch.zeros(2),
        index=[0, 1],
        group_ids=["g0", "g1"],
        rollout_ids=["r0", "r1"],
        info={},
    )

    _opd_maker(clip_range=(-10.0, 10.0), repetition_coef=0.0).compute_advantages_and_returns([exp])

    expected = torch.tensor([[10.0, 2.0, 0.0, -10.0], [0.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(exp.advantages, expected)
    torch.testing.assert_close(exp.returns, expected)
    torch.testing.assert_close(exp.info["opd/reward_clip_fraction"], torch.tensor([2 / 3, 0.0]))
    assert exp.kl is None


@pytest.mark.parametrize(
    ("opd_mode", "method_name"),
    [("topk", "make_topk_experience"), ("full_vocab_reverse_kl", "make_full_vocab_experience")],
)
def test_exact_opd_modes_bypass_sampled_advantage_path(opd_mode, method_name):
    maker = RemoteExperienceMaker.__new__(RemoteExperienceMaker)
    maker.opd_mode = opd_mode
    calls = []
    setattr(maker, method_name, lambda samples: calls.append(method_name) or ["exact"])
    maker.make_experience = lambda _: pytest.fail("exact OPD entered sampled experience construction")
    maker.compute_advantages_and_returns = lambda _: pytest.fail("exact OPD entered sampled advantage construction")

    assert maker.build_experiences([]) == ["exact"]
    assert calls == [method_name]


def test_topk_step_fields_pad_split_and_trim_sequence_last():
    ids_a = torch.tensor([[2, -1, 4], [5, -1, 6]], dtype=torch.int32)
    ids_b = torch.tensor([[7, 8, -1, 9, 10], [11, 12, -1, 13, 14]], dtype=torch.int32)
    scores_a = torch.randn(2, 3)
    scores_b = torch.randn(2, 5)
    items = [
        Experience(
            sequences=torch.arange(4),
            attention_mask=torch.ones(4, dtype=torch.long),
            action_mask=torch.tensor([1, 0, 1], dtype=torch.bool),
            opd_topk_loss_mask=torch.tensor([1, 0, 0], dtype=torch.bool),
            opd_topk_ids=ids_a,
            opd_topk_log_probs=scores_a,
        ),
        Experience(
            sequences=torch.arange(6),
            attention_mask=torch.ones(6, dtype=torch.long),
            action_mask=torch.tensor([1, 1, 0, 1, 1], dtype=torch.bool),
            opd_topk_loss_mask=torch.tensor([1, 0, 0, 1, 0], dtype=torch.bool),
            opd_topk_ids=ids_b,
            opd_topk_log_probs=scores_b,
        ),
    ]

    batch = make_experience_batch(items)
    assert batch.opd_topk_ids.shape == (2, 2, 5)
    assert torch.equal(batch.opd_topk_ids[0, :, 3:], torch.full((2, 2), -1, dtype=torch.int32))
    assert torch.count_nonzero(batch.opd_topk_log_probs[0, :, 3:]) == 0
    assert torch.equal(batch.opd_topk_loss_mask[0], torch.tensor([1, 0, 0, 0, 0], dtype=torch.bool))

    restored = remove_padding_in_sequences(split_experience_batch(batch))
    assert torch.equal(restored[0].opd_topk_ids, ids_a)
    assert torch.equal(restored[1].opd_topk_ids, ids_b)
    torch.testing.assert_close(restored[0].opd_topk_log_probs, scores_a)
    torch.testing.assert_close(restored[1].opd_topk_log_probs, scores_b)
    assert torch.equal(restored[0].opd_topk_loss_mask, torch.tensor([1, 0, 0], dtype=torch.bool))
    assert torch.equal(
        restored[1].opd_topk_loss_mask,
        torch.tensor([1, 0, 0, 1, 0], dtype=torch.bool),
    )


def test_experience_offload_reload_roundtrip(monkeypatch):
    # offload() moves the heavy fields into the object store (leaving a ref) and keeps the
    # lightweight ones in place; reload() restores them exactly. The controller only ever reads
    # the light fields, so a batch of these handles never fetches an image.
    store = {}

    def fake_put(obj):
        store[len(store)] = obj
        return len(store) - 1

    monkeypatch.setattr(experience_mod.ray, "put", fake_put)
    monkeypatch.setattr(experience_mod.ray, "get", lambda key: store[key])

    exp = Experience(
        sequences=torch.arange(6).view(1, 6),
        attention_mask=torch.ones(1, 6, dtype=torch.long),
        action_mask=torch.ones(1, 5, dtype=torch.bool),
        opd_topk_loss_mask=torch.tensor([[1, 1, 0, 0, 0]], dtype=torch.bool),
        rewards=torch.tensor([1.0]),
        opd_topk_ids=torch.full((1, 2, 5), 3, dtype=torch.int32),
        opd_topk_advantages=torch.ones(1, 2, 5),
        mm_train_inputs=[{"pixel_values": torch.zeros(2, 3)}],
    )
    exp.offload()
    assert exp.heavy_ref is not None
    assert exp.sequences is None and exp.attention_mask is None and exp.mm_train_inputs is None
    assert exp.opd_topk_ids is None and exp.opd_topk_advantages is None
    assert exp.action_mask is not None and exp.opd_topk_loss_mask is not None
    assert exp.rewards is not None  # light fields untouched

    # offload() is idempotent: a second call must not re-put the now-nulled fields and clobber the
    # ref (the reload below would then restore Nones and lose the sample's tensors).
    first_ref = exp.heavy_ref
    exp.offload()
    assert exp.heavy_ref == first_ref

    exp.reload()
    assert exp.heavy_ref is None
    assert torch.equal(exp.sequences, torch.arange(6).view(1, 6))
    assert torch.equal(exp.opd_topk_ids, torch.full((1, 2, 5), 3, dtype=torch.int32))
    assert torch.equal(exp.opd_topk_advantages, torch.ones(1, 2, 5))
    assert torch.equal(exp.mm_train_inputs[0]["pixel_values"], torch.zeros(2, 3))
    exp.reload()  # idempotent — second call is a no-op


class _RayRef:
    def __init__(self, value=None, error=None):
        self.value = value
        self.error = error


class _ForwardGroup:
    duplicate_actors = 1

    def __init__(self, name, calls, output=None, fail_forward=False):
        self.name = name
        self.calls = calls
        self.output = output
        self.fail_forward = fail_forward
        self.inputs = []

    def async_run_method(self, method_name, **_kwargs):
        self.calls.append(f"{self.name}:{method_name}")
        return [_RayRef()]

    def async_run_method_batch(self, method_name, **kwargs):
        self.calls.append(f"{self.name}:{method_name}")
        self.inputs.append(kwargs["experience"])
        error = RuntimeError("teacher forward failed") if self.fail_forward else None
        return [_RayRef([self.output], error=error)]


def _offload_maker(calls, *, offload=True, fail_teacher=False):
    maker = RemoteExperienceMaker.__new__(RemoteExperienceMaker)
    maker.args = SimpleNamespace(
        ref=SimpleNamespace(offload=offload),
        train=SimpleNamespace(force_on_policy=False),
        algo=SimpleNamespace(kl=SimpleNamespace(init_coef=1.0, use_loss=False, estimator="k1")),
    )
    maker.critic_model_group = None
    maker.initial_model_group = _ForwardGroup(
        "teacher",
        calls,
        output=torch.tensor([[-0.3, -0.4]]),
        fail_forward=fail_teacher,
    )
    maker.actor_model_group = _ForwardGroup("actor", calls, output=torch.tensor([[-0.2, -0.5]]))
    return maker


def _light_experience():
    return Experience(action_mask=torch.ones(1, 2, dtype=torch.bool), info={})


def _fake_ray_get(refs):
    values = []
    for ref in refs:
        if ref.error is not None:
            raise ref.error
        values.append(ref.value)
    return values


def test_reference_offload_wraps_teacher_forward_before_actor(monkeypatch):
    calls = []
    monkeypatch.setattr("molt.trainer.rollout.experience_maker.ray.get", _fake_ray_get)

    _offload_maker(calls).make_experience([_light_experience()])

    assert calls == [
        "teacher:backload",
        "teacher:forward",
        "teacher:empty_cache",
        "teacher:offload",
        "actor:forward",
        "actor:empty_cache",
    ]


def test_reference_without_offload_keeps_existing_forward_path(monkeypatch):
    calls = []
    monkeypatch.setattr("molt.trainer.rollout.experience_maker.ray.get", _fake_ray_get)

    _offload_maker(calls, offload=False).make_experience([_light_experience()])

    assert calls == [
        "teacher:forward",
        "teacher:empty_cache",
        "actor:forward",
        "actor:empty_cache",
    ]


def test_reference_forward_failure_still_offloads(monkeypatch):
    calls = []
    monkeypatch.setattr("molt.trainer.rollout.experience_maker.ray.get", _fake_ray_get)

    with pytest.raises(RuntimeError, match="teacher forward failed"):
        _offload_maker(calls, fail_teacher=True).make_experience([_light_experience()])

    assert calls == ["teacher:backload", "teacher:forward", "teacher:offload"]


def _topk_maker(calls, *, fail_teacher=False):
    support = Experience(action_mask=torch.ones(1, 2, dtype=torch.bool), info={}, heavy_ref="support")
    final = Experience(action_mask=torch.ones(1, 2, dtype=torch.bool), info={"kl": torch.tensor([0.1])}, heavy_ref="final")
    maker = RemoteExperienceMaker.__new__(RemoteExperienceMaker)
    maker.args = SimpleNamespace(ref=SimpleNamespace(offload=True))
    maker.actor_model_group = _ForwardGroup("actor", calls, output=support)
    maker.initial_model_group = _ForwardGroup("teacher", calls, output=final, fail_forward=fail_teacher)
    return maker, support, final


def test_topk_experience_stages_lazy_actor_output_into_teacher(monkeypatch):
    calls = []
    monkeypatch.setattr("molt.trainer.rollout.experience_maker.ray.get", _fake_ray_get)
    maker, support, final = _topk_maker(calls)

    result = maker.make_topk_experience([_light_experience()])

    assert result == [final]
    assert final.index == [0]
    assert maker.initial_model_group.inputs == [[support]]
    assert support.opd_topk_ids is None and support.heavy_ref == "support"
    assert final.opd_topk_advantages is None and final.heavy_ref == "final"
    assert calls == [
        "actor:collect_opd_support",
        "actor:empty_cache",
        "actor:offload",
        "teacher:backload",
        "teacher:score_opd_support",
        "teacher:empty_cache",
        "teacher:offload",
    ]


def test_topk_teacher_failure_offloads_both_models(monkeypatch):
    calls = []
    monkeypatch.setattr("molt.trainer.rollout.experience_maker.ray.get", _fake_ray_get)
    maker, _, _ = _topk_maker(calls, fail_teacher=True)

    with pytest.raises(RuntimeError, match="teacher forward failed"):
        maker.make_topk_experience([_light_experience()])

    assert calls == [
        "actor:collect_opd_support",
        "actor:empty_cache",
        "actor:offload",
        "teacher:backload",
        "teacher:score_opd_support",
        "teacher:offload",
    ]
