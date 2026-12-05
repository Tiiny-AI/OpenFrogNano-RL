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

import math
from types import SimpleNamespace

import pytest
import torch

from molt.models import PolicyLoss
from molt.models.utils import compute_approx_kl
from molt.trainer.algorithm.experience import Experience, make_experience_batch, split_experience_batch
from molt.trainer.workers.policy_actor import PolicyTrainer


def test_seq_mask_tis_uses_raw_token_importance_weights_for_kept_sequences():
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.0, 1e14],
        is_correction_level="geo",
        is_correction_mode="mask",
    )
    rollout_log_probs = torch.tensor([[-math.log(3.0), -math.log(12.0)]])

    loss, *_, is_filter_ratio = loss_fn(
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.ones(1, 2),
        action_mask=torch.ones(1, 2, dtype=torch.bool),
        rollout_log_probs=rollout_log_probs,
    )

    torch.testing.assert_close(loss, torch.tensor(-(3.0 + 12.0) / 2.0))
    torch.testing.assert_close(is_filter_ratio, torch.tensor(0.0))


def test_force_on_policy_old_equals_action_gives_reinforce_gradient():
    # force_on_policy skips the old-logprob forward and sets old = action.detach()
    # (policy_actor). The PPO ratio is then exactly 1, so the surrogate's gradient is
    # REINFORCE: proportional to -advantage. Verify the grad has that structure.
    logp = torch.randn(3, 4, requires_grad=True)
    adv = torch.tensor([[1.0, -2.0, 0.5, -1.5]]).repeat(3, 1)
    mask = torch.ones(3, 4, dtype=torch.bool)
    loss_fn = PolicyLoss(clip_eps_low=0.2, clip_eps_high=0.2)  # no IS, no dual-clip

    loss, *_ = loss_fn(logp, logp.detach(), adv, action_mask=mask)
    loss.backward()

    # grad_i = c * (-adv_i) for one shared token-mean weight c > 0 -> ratio is constant.
    ratio = logp.grad / (-adv)
    torch.testing.assert_close(ratio, ratio.flatten()[:1].expand_as(ratio).contiguous())
    assert (ratio > 0).all()


def test_force_on_policy_reinforce_still_applies_is_correction():
    # With old = action.detach(), the IS correction still runs vs the rollout log-probs
    # (behavior policy = vLLM). vllm_kl = mean(rollout - old).
    logp = torch.zeros(1, 2)
    rollout = torch.tensor([[-0.1, -0.1]])  # old(0) - rollout(-0.1) = 0.1
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.0, 100.0],
        is_correction_level="token",
        is_correction_mode="trunc",
    )

    _, _, _, _, vllm_kl, _ = loss_fn(
        logp,
        logp.detach(),
        torch.ones(1, 2),
        action_mask=torch.ones(1, 2, dtype=torch.bool),
        rollout_log_probs=rollout,
    )

    torch.testing.assert_close(vllm_kl, torch.tensor(-0.1))


def test_tis_caps_large_importance_weights_without_flooring_small_weights():
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.5, 2.0],
        is_correction_level="token",
        is_correction_mode="trunc",
    )

    loss, *_ = loss_fn(
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.ones(1, 2),
        action_mask=torch.ones(1, 2, dtype=torch.bool),
        rollout_log_probs=torch.tensor([[math.log(10.0), -math.log(10.0)]]),
    )

    torch.testing.assert_close(loss, torch.tensor(-(0.1 + 2.0) / 2.0))


def test_icepop_importance_weights_do_not_nan_on_overflow():
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.5, 2.0],
        is_correction_level="token",
        is_correction_mode="mask",
    )

    loss, *_ = loss_fn(
        torch.zeros(1, 1),
        torch.full((1, 1), 1000.0),
        torch.ones(1, 1),
        action_mask=torch.ones(1, 1, dtype=torch.bool),
        rollout_log_probs=torch.zeros(1, 1),
    )

    assert torch.isfinite(loss)


def test_policy_loss_zero_advantage_handles_extreme_policy_ratio():
    loss_fn = PolicyLoss()

    loss, *_ = loss_fn(
        torch.full((1, 1), 1000.0),
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        action_mask=torch.ones(1, 1, dtype=torch.bool),
    )

    torch.testing.assert_close(loss, torch.tensor(0.0))


def test_policy_loss_zero_advantage_handles_equal_negative_infinity_logprobs():
    loss_fn = PolicyLoss()

    loss, _reported, clip_ratio, policy_kl, *_ = loss_fn(
        torch.full((1, 1), -torch.inf),
        torch.full((1, 1), -torch.inf),
        torch.zeros(1, 1),
        action_mask=torch.ones(1, 1, dtype=torch.bool),
    )

    torch.testing.assert_close(loss, torch.tensor(0.0))
    assert torch.isfinite(clip_ratio)
    assert torch.isfinite(policy_kl)


def test_policy_loss_empty_action_mask_returns_zero():
    loss_fn = PolicyLoss()

    loss, _reported, clip_ratio, policy_kl, *_ = loss_fn(
        torch.full((1, 2), torch.nan),
        torch.full((1, 2), torch.nan),
        torch.ones(1, 2),
        action_mask=torch.zeros(1, 2, dtype=torch.bool),
    )

    torch.testing.assert_close(loss, torch.tensor(0.0))
    torch.testing.assert_close(clip_ratio, torch.tensor(0.0))
    torch.testing.assert_close(policy_kl, torch.tensor(0.0))


def test_tis_caps_overflowed_importance_weights_at_high_threshold():
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.5, 2.0],
        is_correction_level="token",
        is_correction_mode="trunc",
    )

    loss, *_ = loss_fn(
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        torch.ones(1, 1),
        action_mask=torch.ones(1, 1, dtype=torch.bool),
        rollout_log_probs=torch.full((1, 1), -1000.0),
    )

    torch.testing.assert_close(loss, torch.tensor(-2.0))


def test_seq_mask_tis_drops_overflowed_importance_weight_without_nan():
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.5, 2.0],
        is_correction_level="geo",
        is_correction_mode="mask",
    )

    loss, *_, is_filter_ratio = loss_fn(
        torch.full((1, 1), 1000.0),
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        action_mask=torch.ones(1, 1, dtype=torch.bool),
        rollout_log_probs=torch.full((1, 1), -1000.0),
    )

    torch.testing.assert_close(loss, torch.tensor(0.0))
    torch.testing.assert_close(is_filter_ratio, torch.tensor(1.0))


def test_mask_is_filter_counts_exclude_padding_and_track_partial_tokens():
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.5, 2.0],
        is_correction_level="token",
        is_correction_mode="mask",
    )

    *_, counts, _vllm_kl, is_filter_ratio = loss_fn(
        torch.zeros(2, 2),
        torch.zeros(2, 2),
        torch.ones(2, 2),
        action_mask=torch.tensor([[True, True], [False, False]]),
        rollout_log_probs=torch.tensor([[0.0, -math.log(3.0)], [0.0, 0.0]]),
        return_is_filter_counts=True,
    )

    torch.testing.assert_close(counts, torch.tensor([[2.0, 1.0], [0.0, 0.0]]))
    torch.testing.assert_close(is_filter_ratio, torch.tensor(0.5))


@pytest.mark.parametrize("level", ["seq", "geo"])
def test_sequence_mask_filter_counts_ignore_all_false_rows(level):
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.9, 1.1],
        is_correction_level=level,
        is_correction_mode="mask",
    )

    *_, counts, _vllm_kl, is_filter_ratio = loss_fn(
        torch.zeros(2, 2),
        torch.zeros(2, 2),
        torch.ones(2, 2),
        action_mask=torch.tensor([[True, True], [False, False]]),
        rollout_log_probs=torch.tensor([[-math.log(2.0), -math.log(2.0)], [0.0, 0.0]]),
        return_is_filter_counts=True,
    )

    torch.testing.assert_close(counts, torch.tensor([[1.0, 1.0], [0.0, 0.0]]))
    torch.testing.assert_close(is_filter_ratio, torch.tensor(1.0))


def test_clip_filter_ratio_never_returns_skip_eligible_counts():
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.5, 2.0],
        is_correction_level="token",
        is_correction_mode="clip",
    )

    *_, counts, _vllm_kl, is_filter_ratio = loss_fn(
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.ones(1, 2),
        action_mask=torch.ones(1, 2, dtype=torch.bool),
        rollout_log_probs=torch.tensor([[-math.log(3.0), math.log(3.0)]]),
        return_is_filter_counts=True,
    )

    assert counts is None
    torch.testing.assert_close(is_filter_ratio, torch.tensor(1.0))


def test_policy_loss_sanitizes_nonfinite_vllm_kl_metric():
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.5, 2.0],
        is_correction_level="token",
        is_correction_mode="trunc",
    )

    loss, *_, vllm_kl, is_filter_ratio = loss_fn(
        torch.zeros(1, 1),
        torch.full((1, 1), -torch.inf),
        torch.zeros(1, 1),
        action_mask=torch.ones(1, 1, dtype=torch.bool),
        rollout_log_probs=torch.full((1, 1), -torch.inf),
    )

    torch.testing.assert_close(loss, torch.tensor(0.0))
    assert torch.isfinite(vllm_kl)
    assert torch.isfinite(is_filter_ratio)


def test_token_clip_clamps_each_token_weight_without_dropping():
    # token x clip: keep every token, clamp its IS weight into [low, high]
    # (contrast with token x mask, which zeros out-of-band tokens).
    loss_fn = PolicyLoss(
        is_correction_threshold=[0.5, 2.0],
        is_correction_level="token",
        is_correction_mode="clip",
    )
    # token ratios pi_train/pi_rollout = [3, 1/3]  (old=0, rollout=[-log3, +log3])
    loss, *_, is_filter_ratio = loss_fn(
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.ones(1, 2),
        action_mask=torch.ones(1, 2, dtype=torch.bool),
        rollout_log_probs=torch.tensor([[-math.log(3.0), math.log(3.0)]]),
    )
    # base per-token loss -1; weights clamp to [2.0, 0.5] -> mean(-(2.0+0.5)/2)
    torch.testing.assert_close(loss, torch.tensor(-(2.0 + 0.5) / 2.0))
    torch.testing.assert_close(is_filter_ratio, torch.tensor(1.0))  # both clamped, none dropped


def test_level_off_disables_correction_even_with_rollout_logprobs():
    # level="off" (default) folds in the old enable=False: no IS weight is applied
    # even when rollout_log_probs are passed, and the vllm_kl / is_filter metrics
    # stay None. Loss is the plain policy loss (ratio 1 -> -advantage).
    loss_fn = PolicyLoss()  # default is_correction_level="off"
    loss, *_, vllm_kl, is_filter_ratio = loss_fn(
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.ones(1, 2),
        action_mask=torch.ones(1, 2, dtype=torch.bool),
        rollout_log_probs=torch.tensor([[-math.log(3.0), math.log(3.0)]]),
    )
    torch.testing.assert_close(loss, torch.tensor(-1.0))  # no IS scaling applied
    assert vllm_kl is None
    assert is_filter_ratio is None


@pytest.mark.parametrize("level", ["seq", "geo"])
@pytest.mark.parametrize("mode", ["clip", "trunc"])
def test_sequence_geometric_levels_only_allow_mask(level, mode):
    # seq/geo are per-sequence rejection FILTERS (survivors keep their per-token IS
    # weight), so clip/trunc — which would replace that with one clamped sequence
    # weight — are rejected at construction.
    with pytest.raises(ValueError, match="only supports is_correction_mode=mask"):
        PolicyLoss(
            is_correction_threshold=[0.5, 2.0],
            is_correction_level=level,
            is_correction_mode=mode,
        )


def test_cispo_clamps_only_ratios_above_the_ceiling():
    # ratios = exp(log_probs - old_log_probs) = exp([0.5, -0.5]) ~= [1.65, 0.61].
    # Ceiling 1.2: the first token is clamped down to 1.2, the second (below the
    # ceiling, and below 1.0) passes through unclamped -- CISPO has no lower clip.
    loss_fn = PolicyLoss(loss_mode="cispo", clip_eps_high=1.2)
    log_probs = torch.tensor([[0.5, -0.5]])
    old_log_probs = torch.zeros(1, 2)
    advantages = torch.ones(1, 2)

    loss, *_ = loss_fn(
        log_probs,
        old_log_probs,
        advantages,
        action_mask=torch.ones(1, 2, dtype=torch.bool),
    )

    ratio = log_probs.exp()
    expected = -(1.2 * 1.0 * log_probs[0, 0] + ratio[0, 1] * 1.0 * log_probs[0, 1]) / 2.0
    torch.testing.assert_close(loss, expected)


def test_cispo_clip_ratio_metric_reports_fraction_above_ceiling():
    loss_fn = PolicyLoss(loss_mode="cispo", clip_eps_high=1.2)
    # ratios ~= [1.65, 0.61, 1.65]: 2 of 3 tokens exceed the 1.2 ceiling.
    log_probs = torch.tensor([[0.5, -0.5, 0.5]])
    old_log_probs = torch.zeros(1, 3)

    _, _, clip_ratio, *_ = loss_fn(
        log_probs,
        old_log_probs,
        torch.ones(1, 3),
        action_mask=torch.ones(1, 3, dtype=torch.bool),
    )

    torch.testing.assert_close(clip_ratio, torch.tensor(2.0 / 3.0))


def test_cispo_gradient_flows_only_through_log_probs_not_the_clip_weight():
    # The defining CISPO property: the IS weight is stop-gradient'd (detach()), so the
    # gradient is a plain REINFORCE term through log_probs, not a PPO-style ratio*advantage
    # gradient through the (clipped) ratio itself.
    loss_fn = PolicyLoss(loss_mode="cispo", clip_eps_high=1.2)
    log_probs = torch.zeros(1, 2, requires_grad=True)  # ratio = 1, below the ceiling
    old_log_probs = torch.zeros(1, 2)
    advantages = torch.tensor([[2.0, -3.0]])

    loss, *_ = loss_fn(
        log_probs,
        old_log_probs,
        advantages,
        action_mask=torch.ones(1, 2, dtype=torch.bool),
    )
    loss.backward()

    # d(-1 * A * log_probs)/d(log_probs) = -A, token-mean aggregated.
    torch.testing.assert_close(log_probs.grad, -advantages / 2.0)


def test_candidate_policy_loss_sums_k_before_token_mean():
    log_probs = torch.zeros(1, 2, 3, requires_grad=True)
    advantages = torch.tensor([[[1.0, 2.0, 3.0], [100.0, 100.0, 100.0]]])
    action_mask = torch.tensor([[1, 0]], dtype=torch.bool)

    loss, reported, *_ = PolicyLoss()(
        log_probs,
        log_probs.detach(),
        advantages,
        action_mask=action_mask,
        batch_num_tokens=1,
    )
    loss.backward()

    torch.testing.assert_close(loss, torch.tensor(-6.0))
    torch.testing.assert_close(reported, torch.tensor(-6.0))
    torch.testing.assert_close(log_probs.grad[0, 0], -advantages[0, 0])
    torch.testing.assert_close(log_probs.grad[0, 1], torch.zeros(3))


def test_candidate_policy_loss_uses_global_token_mean_with_unequal_lengths():
    log_probs = torch.zeros(3, 3, 2, requires_grad=True)
    advantages = torch.tensor(
        [
            [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            [[5.0, 5.0], [100.0, 100.0], [100.0, 100.0]],
            [[100.0, 100.0], [100.0, 100.0], [100.0, 100.0]],
        ]
    )
    action_mask = torch.tensor([[1, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)

    loss, reported, *_ = PolicyLoss()(
        log_probs,
        log_probs.detach(),
        advantages,
        action_mask=action_mask,
        batch_num_tokens=4,
    )
    loss.backward()

    # Candidate losses sum to -2 per long-row token and -10 for the short row.
    # OPD divides their total by the four active tokens: (-2 * 3 - 10) / 4.
    torch.testing.assert_close(loss, torch.tensor(-4.0))
    torch.testing.assert_close(reported, torch.tensor(-4.0))
    torch.testing.assert_close(log_probs.grad[0], torch.full((3, 2), -1.0 / 4.0))
    torch.testing.assert_close(log_probs.grad[1, 0], torch.full((2,), -5.0 / 4.0))
    torch.testing.assert_close(log_probs.grad[1, 1:], torch.zeros(2, 2))
    torch.testing.assert_close(log_probs.grad[2], torch.zeros(3, 2))


def test_candidate_policy_loss_empty_mask_has_graph_connected_zero():
    log_probs = torch.randn(2, 3, 4, requires_grad=True)
    action_mask = torch.zeros(2, 3, dtype=torch.bool)

    loss, reported, *_ = PolicyLoss()(
        log_probs,
        log_probs.detach(),
        torch.ones_like(log_probs),
        action_mask=action_mask,
        batch_num_tokens=0,
    )
    loss.backward()

    torch.testing.assert_close(loss, torch.tensor(0.0))
    torch.testing.assert_close(reported, torch.tensor(0.0))
    torch.testing.assert_close(log_probs.grad, torch.zeros_like(log_probs))


def test_candidate_policy_loss_uses_narrowed_mask_for_numerator_and_denominator():
    log_probs = torch.zeros(1, 4, 2, requires_grad=True)
    advantages = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0], [100.0, 100.0]]])
    loss_mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)

    loss, reported, *_ = PolicyLoss()(
        log_probs,
        log_probs.detach(),
        advantages,
        action_mask=loss_mask,
        batch_num_tokens=2,
    )
    loss.backward()

    torch.testing.assert_close(loss, torch.tensor(-4.0))
    torch.testing.assert_close(reported, torch.tensor(-4.0))
    torch.testing.assert_close(log_probs.grad[0, :2], torch.tensor([[-0.5, -0.5], [-1.5, -1.5]]))
    torch.testing.assert_close(log_probs.grad[0, 2:], torch.zeros(2, 2))


def test_candidate_policy_loss_applies_ppo_clipping_per_candidate():
    ratios = torch.tensor([[[1.5, 0.5]]])
    log_probs = ratios.log()
    advantages = torch.tensor([[[1.0, -1.0]]])

    loss, reported, clip_ratio, *_ = PolicyLoss(clip_eps_low=0.2, clip_eps_high=0.2)(
        log_probs,
        torch.zeros_like(log_probs),
        advantages,
        action_mask=torch.ones(1, 1, dtype=torch.bool),
    )

    expected = torch.tensor(-1.2 + 0.8)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(reported, expected)
    torch.testing.assert_close(clip_ratio, torch.tensor(1.0))


def test_candidate_policy_loss_rejects_sampled_action_is_and_shape_mismatch():
    values = torch.zeros(1, 2, 3)
    mask = torch.ones(1, 2, dtype=torch.bool)

    with pytest.raises(ValueError, match=r"share \[B,T,K\]"):
        PolicyLoss()(values, values[:, :, :2], values, action_mask=mask)
    with pytest.raises(ValueError, match="sampled-action IS"):
        PolicyLoss()(values, values, values, action_mask=mask, rollout_log_probs=torch.zeros(1, 2))
    with pytest.raises(ValueError, match="sampled-action IS"):
        PolicyLoss(is_correction_level="token", is_correction_threshold=[0.5, 2.0])(
            values,
            values,
            values,
            action_mask=mask,
        )


def test_compute_approx_kl_sanitizes_equal_negative_infinity_logprobs():
    kl = compute_approx_kl(
        torch.full((1, 1), -torch.inf),
        torch.full((1, 1), -torch.inf),
        kl_estimator="k2",
    )

    torch.testing.assert_close(kl, torch.zeros(1, 1))


def test_compute_approx_kl_k1_keeps_finite_log_ratios_unclipped():
    kl = compute_approx_kl(
        torch.tensor([[20.0, -20.0]]),
        torch.zeros(1, 2),
        kl_estimator="k1",
    )

    torch.testing.assert_close(kl, torch.tensor([[20.0, -20.0]]))


def test_policy_loss_registry_rejects_unknown_and_duplicate_names():
    from molt.models.loss import POLICY_LOSSES, get_policy_loss, register_policy_loss

    assert {"ppo", "cispo"} <= set(POLICY_LOSSES)  # built-in surrogates are registered
    with pytest.raises(ValueError, match="Unknown policy loss"):
        get_policy_loss("nope")
    with pytest.raises(ValueError, match="Unknown policy loss"):
        PolicyLoss(loss_mode="nope")  # surfaced at construction
    with pytest.raises(ValueError, match="already registered"):
        register_policy_loss("ppo")(lambda *a, **k: None)  # no silent shadowing


class _MetricActor:
    is_vlm = False

    def train(self):
        pass

    def __call__(self, sequences, action_mask, **kwargs):
        return {"action_log_probs": torch.zeros_like(action_mask, dtype=torch.float, requires_grad=True)}


class _MetricStrategy:
    dp_size = 1

    def __init__(self):
        self.backward_calls = 0
        self.optimizer_calls = []

    def backward(self, *args, **kwargs):
        self.backward_calls += 1

    def optimizer_step(self, *args, **kwargs):
        self.optimizer_calls.append(kwargs)

    def all_reduce(self, value, op="mean"):
        return value

    def get_grad_norm(self, _model):
        return 0.0


def test_policy_training_step_excludes_dp_padding_from_sample_metrics():
    trainer = PolicyTrainer.__new__(PolicyTrainer)
    trainer.actor = _MetricActor()
    trainer.actor_optim = object()
    trainer.actor_scheduler = SimpleNamespace(get_last_lr=lambda: [2e-6])
    trainer.actor_loss_fn = PolicyLoss()
    trainer.strategy = _MetricStrategy()
    trainer.aux_loss = False
    trainer.max_epochs = 2
    trainer._defer_grad_sync = False
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(dynamic_batch_enable=False),
        algo=SimpleNamespace(
            advantage=SimpleNamespace(opd_top_k=0),
            kl=SimpleNamespace(use_loss=False, estimator="k1"),
        ),
        actor=SimpleNamespace(entropy_coef=None),
    )
    experience = Experience(
        sequences=torch.tensor([[1, 2, 3], [4, 5, 6]]),
        attention_mask=torch.ones(2, 3, dtype=torch.long),
        action_mask=torch.tensor([[1, 1], [0, 0]], dtype=torch.bool),
        action_log_probs=torch.zeros(2, 2),
        base_action_log_probs=torch.tensor([[-0.5, -0.5], [-999.0, -999.0]]),
        rollout_log_probs=torch.zeros(2, 2),
        advantages=torch.tensor([[1.0, 1.0], [0.0, 0.0]]),
        response_length=torch.tensor([2, 0]),
        total_length=torch.tensor([3, 3]),
        dp_padding=torch.tensor([False, True]),
        info={"reward": torch.tensor([2.0, 999.0])},
    )

    real, padding = (make_experience_batch([item]) for item in split_experience_batch(experience))
    status = trainer.training_step(
        experience,
        kl_ctl=0.0,
        batch_num_tokens=torch.tensor(2),
        num_microbatches=1,
        is_optimizer_step=False,
    )

    assert status["num_samples"] == 1.0
    assert status["num_action_tokens"] == 2.0
    torch.testing.assert_close(status["metrics"]["reward"], torch.tensor([2.0]))
    torch.testing.assert_close(status["metrics"]["response_length"], torch.tensor([2]))
    torch.testing.assert_close(status["metrics"]["replay/current_kl"], torch.tensor(0.5))
    torch.testing.assert_close(status["metrics"]["replay/current_logprobs_diff"], torch.tensor(0.5))
    assert status["weights"]["replay/current_kl"] == "token"
    assert status["weights"]["replay/current_logprobs_diff"] == "token"
    assert "dp_padding" not in status["metrics"]

    real_status = trainer.training_step(
        real,
        kl_ctl=0.0,
        batch_num_tokens=torch.tensor(2),
        num_microbatches=1,
        is_optimizer_step=False,
    )
    padding_status = trainer.training_step(
        padding,
        kl_ctl=0.0,
        batch_num_tokens=torch.tensor(0),
        num_microbatches=1,
        is_optimizer_step=False,
    )

    assert padding_status["num_samples"] == 0.0
    assert padding_status["num_action_tokens"] == 0.0
    assert padding_status["metrics"].keys() == real_status["metrics"].keys()
    assert padding_status["weights"] == real_status["weights"]
    assert padding_status["metrics"]["reward"].numel() == 0
    assert padding_status["metrics"]["response_length"].numel() == 0

    class _Pbar:
        def set_postfix(self, _status):
            pass

    recorded = []
    real_record = trainer._record_status(real_status, recorded, _Pbar())
    padding_record = trainer._record_status(padding_status, recorded, _Pbar())
    assert real_record is recorded[0]
    assert padding_record is recorded[1]
    assert recorded[0]["reward"] == 2.0
    assert recorded[0]["_metric_counts"]["reward"] == 1
    assert recorded[0]["_metric_counts"]["replay/current_kl"] == 2
    assert recorded[1]["reward"] == 0.0
    assert recorded[1]["_metric_counts"]["reward"] == 0


@pytest.mark.parametrize(
    ("rollout_log_probs", "expected_skip"),
    [
        (torch.full((1, 2), -math.log(2.0)), True),
        (torch.zeros(1, 2), False),
    ],
)
def test_training_step_skips_optimizer_only_when_every_masked_unit_is_filtered(
    rollout_log_probs,
    expected_skip,
):
    trainer = PolicyTrainer.__new__(PolicyTrainer)
    trainer.actor = _MetricActor()
    trainer.actor_optim = object()
    trainer.actor_scheduler = SimpleNamespace(get_last_lr=lambda: [2e-6])
    trainer.actor_loss_fn = PolicyLoss(
        is_correction_threshold=[0.95, 1.05],
        is_correction_level="geo",
        is_correction_mode="mask",
    )
    trainer.strategy = _MetricStrategy()
    trainer.aux_loss = False
    trainer.max_epochs = 1
    trainer._defer_grad_sync = False
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(dynamic_batch_enable=False),
        algo=SimpleNamespace(
            advantage=SimpleNamespace(opd_top_k=0),
            kl=SimpleNamespace(use_loss=False, estimator="k1"),
        ),
        actor=SimpleNamespace(entropy_coef=None),
    )
    experience = Experience(
        sequences=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.ones(1, 3, dtype=torch.long),
        action_mask=torch.ones(1, 2, dtype=torch.bool),
        action_log_probs=torch.zeros(1, 2),
        base_action_log_probs=torch.zeros(1, 2),
        rollout_log_probs=rollout_log_probs,
        advantages=torch.ones(1, 2),
        info={},
    )
    filter_state = {"counts": torch.zeros(2), "skipped": False}

    trainer.training_step(
        experience,
        kl_ctl=0.0,
        batch_num_tokens=torch.tensor(2),
        num_microbatches=1,
        is_optimizer_step=True,
        filter_state=filter_state,
    )

    assert trainer.strategy.backward_calls == 1
    assert trainer.strategy.optimizer_calls == [
        {"name": "actor", "accumulate": False, "skip": expected_skip}
    ]
    assert filter_state["skipped"] is expected_skip
