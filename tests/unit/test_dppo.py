"""Numerical contract for Binary-TV DPPO, with an independent scalar oracle."""

import math

import pytest
import torch

from molt.models.loss import PolicyLoss


def evaluate(logp, behavior, advantages, mask=None, **kwargs):
    mask = torch.ones_like(logp, dtype=torch.bool) if mask is None else mask
    return PolicyLoss(loss_mode="dppo", **kwargs)(
        logp,
        torch.full_like(logp, float("nan")),
        advantages,
        action_mask=mask,
        rollout_log_probs=behavior,
    )


def test_missing_behavior_logprobs_are_rejected():
    logp = torch.full((1, 3), -1.0)
    with pytest.raises(ValueError, match="rollout_log_probs"):
        evaluate(logp, None, torch.ones_like(logp))


def test_directional_mask_and_capped_gradient():
    logp = torch.tensor([[0.9, 0.55, 0.3, 0.9, 0.1, 0.05, 0.9]]).log().requires_grad_()
    behavior = torch.tensor([[0.5, 0.5, 0.6, 0.5, 0.5, 0.01, 0.5]]).log().requires_grad_()
    advantages = torch.tensor([[1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 0.0]], requires_grad=True)
    evaluate(logp, behavior, advantages)[0].backward()
    torch.testing.assert_close(logp.grad, torch.tensor([[0.0, -1.1, 0.0, 1.8, -0.2, -3.0, 0.0]]) / 7)
    assert behavior.grad is None and advantages.grad is None


def test_logits_gradient_matches_independent_scalar_oracle():
    torch.manual_seed(72)
    logits = torch.randn(3, 5, 9, requires_grad=True)
    actions = torch.randint(9, (3, 5))
    logp = logits.log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    behavior = torch.randn(3, 5, 9).log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    adv = torch.randn(3, 5)
    mask = torch.rand(3, 5) > 0.2
    actual = evaluate(logp, behavior, adv, mask)[0]
    actual.backward()
    reference_logits = logits.detach().double().requires_grad_()
    reference_lp = reference_logits.log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    expected = reference_lp.sum() * 0
    for i, j in mask.nonzero().tolist():
        lp, b, a = reference_lp[i, j], float(behavior[i, j]), float(adv[i, j])
        difference = math.exp(float(lp.detach())) - math.exp(b)
        invalid = difference > 0.2 if a > 0 else difference < -0.2
        if not invalid:
            weight = min(math.exp(min(float(lp.detach()) - b, 20)), 3)
            expected = expected - a * weight * lp / int(mask.sum())
    expected.backward()
    torch.testing.assert_close(actual.double(), expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(logits.grad.double(), reference_logits.grad, atol=1e-6, rtol=1e-5)


def test_masked_nonfinite_slots_are_safe():
    lp = torch.tensor([[-2.0, float("nan"), float("inf")]], requires_grad=True)
    b = torch.tensor([[-2.0, float("inf"), float("nan")]])
    mask = torch.tensor([[True, False, False]])
    loss = evaluate(lp, b, torch.ones_like(lp), mask)[0]
    loss.backward()
    torch.testing.assert_close(lp.grad, torch.tensor([[-1.0, 0.0, 0.0]]))
    assert torch.isfinite(loss)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 0.1])
def test_invalid_action_logprobs_fail(value):
    with pytest.raises(ValueError, match="finite"):
        evaluate(torch.tensor([[value]]), torch.tensor([[-2.0]]), torch.ones(1, 1))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dppo_delta": -1},
        {"dppo_delta": float("nan")},
        {"dppo_delta": 1.1},
        {"dppo_clip_ratio_c": 0},
        {"dppo_clip_ratio_c": -float("inf")},
        {"dppo_clip_ratio_c": float("nan")},
        {"dual_clip": 10},
        {"is_correction_level": "token"},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        PolicyLoss(loss_mode="dppo", **kwargs)


def test_inf_cap_retains_upstream_numerical_limit():
    lp = torch.tensor([[-5.0, -100.0]], requires_grad=True)
    evaluate(lp, torch.tensor([[-100.0, -5.0]]), torch.ones_like(lp), dppo_clip_ratio_c=float("inf"))[0].backward()
    torch.testing.assert_close(lp.grad[0, 0], torch.tensor(-math.exp(20) / 2))
    assert lp.grad[0, 1].abs() < 1e-30


@pytest.mark.parametrize(
    "kwargs,expected_grad",
    [
        ({}, [[0.0, -0.2], [-0.2, 0.0]]),
        ({"loss_agg_mode": "seq-mean-token-mean"}, [[0.0, -0.15], [-0.3, 0.0]]),
        ({"token_level_loss": False}, [[0.0, -0.15], [-0.3, 0.0]]),
        ({"loss_agg_mode": "seq-mean-token-sum"}, [[0.0, -0.3], [-0.3, 0.0]]),
        ({"loss_agg_mode": "seq-mean-token-sum-norm"}, [[0.0, -0.15], [-0.15, 0.0]]),
    ],
)
def test_dppo_aggregation_gradients_use_global_pre_mask_counts(kwargs, expected_grad):
    # This shard has lengths 2 and 1. The first action is DPPO-masked,
    # but remains in the denominator. Global counts include other shards
    # and microbatches, so local normalization would produce wrong gradients.
    lp = torch.tensor([[0.9, 0.3], [0.3, 0.3]]).log().requires_grad_()
    behavior = torch.full_like(lp, math.log(0.5))
    mask = torch.tensor([[True, True], [True, False]])
    loss = PolicyLoss(loss_mode="dppo", **kwargs)(
        lp, behavior, torch.ones_like(lp), action_mask=mask,
        rollout_log_probs=behavior, dp_size=2,
        batch_num_tokens=6, global_batch_size=4,
    )[0]
    loss.backward()
    torch.testing.assert_close(lp.grad, torch.tensor(expected_grad))


def test_mask_boundary_and_zero_denominator():
    lp = torch.tensor([[math.log(0.5), math.log(0.25)]], requires_grad=True)
    b = torch.tensor([[math.log(0.25), math.log(0.5)]])
    adv = torch.tensor([[1.0, -1.0]])
    evaluate(lp, b, adv, dppo_delta=0.25)[0].backward()
    torch.testing.assert_close(lp.grad, torch.tensor([[-1.0, 0.25]]))
    lp2 = torch.full((1, 2), float("nan"), requires_grad=True)
    zero = evaluate(lp2, b, adv, torch.zeros(1, 2, dtype=torch.bool))[0]
    zero.backward()
    assert zero.item() == 0 and lp2.grad.eq(0).all()


def test_global_denominator_invariant_to_microbatch_partition():
    lp = torch.tensor([[-1.0, -2.0, -3.0], [-4.0, -2.0, -1.0]], requires_grad=True)
    q = lp.detach() - 0.15
    adv = torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    loss_fn = PolicyLoss(loss_mode="dppo")
    loss_fn(lp, None, adv, mask, q)[0].backward()
    expected = lp.grad.clone()
    lp.grad = None
    for i in range(2):
        loss_fn(lp[i : i + 1], None, adv[i : i + 1], mask[i : i + 1], q[i : i + 1], batch_num_tokens=mask.sum())[
            0
        ].backward()
    torch.testing.assert_close(lp.grad, expected)
