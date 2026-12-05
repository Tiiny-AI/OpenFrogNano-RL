"""Rollout-level reward and completeness tests (no Ray cluster required)."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from molt.trainer.algorithm.experience import Experience
from molt.trainer.algorithm.frognano import LengthPenalty, prepare_frognano_batch


def rollout(group, rollout, success, *, tokens=3, truncated=False):
    return Experience(
        group_ids=[group],
        rollout_ids=[rollout],
        action_mask=torch.ones(1, tokens, dtype=torch.bool),
        rewards=torch.tensor([float(success)]),
        scores=torch.tensor([float(success)]),
        rollout_metadata=[
            dict(
                schema_version=3,
                assistant_token_count=tokens,
                task_success=success,
                budget_truncated=truncated,
                end_reason="budget_limit" if truncated else "natural_finish",
            )
        ],
    )


def prepare(rows, **kwargs):
    return prepare_frognano_batch(
        rows,
        group_size=2,
        length_penalty=kwargs.pop("length_penalty", LengthPenalty()),
        **kwargs
    )


def test_raw_filter_precedes_shaping_and_truncation():
    rows = [
        rollout("a", "a1", 1, tokens=10),
        rollout("a", "a2", 1, tokens=100, truncated=True),
        rollout("b", "b1", 0),
        rollout("b", "b2", 0),
        rollout("c", "c1", 1, tokens=20),
        rollout("c", "c2", 0),
    ]
    kept, metrics = prepare(rows, length_penalty=LengthPenalty(True, 0.5, 10))
    assert [e.rollout_ids[0] for e in kept] == ["c1", "c2"]
    assert kept[0].rewards.item() == pytest.approx(1 - 0.5 * torch.log(torch.tensor(2.0)).item())
    assert metrics["frognano/zero_variance_groups"] == 2
    assert metrics["frognano/raw_solve_rate"] == 0.5


def test_truncated_success_not_length_penalized():
    kept, _ = prepare(
        [rollout("g", "r1", 1, truncated=True, tokens=100), rollout("g", "r2", 0)],
        length_penalty=LengthPenalty(True, 2.0, 10),
    )
    assert kept[0].rewards.item() == 0.5


@pytest.mark.parametrize('zero_on_truncation', [False, True])
@pytest.mark.parametrize('length_enabled', [False, True])
def test_zero_truncation_reward_reaches_training_batch(zero_on_truncation, length_enabled):
    rows = [rollout('g', 'a', 1, truncated=True, tokens=100), rollout('g', 'b', 0)]
    kept, metrics = prepare(rows, length_penalty=LengthPenalty(
        length_enabled, 2.0, 10, zero_reward_on_truncation=zero_on_truncation))
    expected = 0.0 if zero_on_truncation else 0.5
    assert [row.rewards.item() for row in kept] == [expected, 0.0]
    assert kept[0].scores.item() == 1.0
    assert metrics['frognano/base_reward_mean'] == expected / 2
    assert metrics['frognano/length_penalty_mean'] == 0.0
    # Raw success filtering stays independent of the shaped rewards.
    assert metrics['frognano/retained_groups'] == 1


def test_missing_rollouts_drop_whole_group():
    assert not prepare([rollout("g", "r1", 1)])[0]


@pytest.mark.parametrize("truncate", [False, True])
def test_action_loss_is_rejected_at_batch_preparation(truncate):
    rows = [rollout("g", "r1", 1), rollout("g", "r2", 0)]
    if truncate:
        rows[0].action_mask = rows[0].action_mask[:, :-1]
    else:
        rows[0].action_mask[0, 0] = False
    with pytest.raises(ValueError, match="truncated or pre-masked"):
        prepare(rows)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda m: m.update(schema_version=0), "schema"),
        (lambda m: m.update(end_reason="unknown_failure"), "end reason"),
        (lambda m: m.update(assistant_token_count=9), "token count"),
    ],
)
def test_corrupt_metadata_fails(mutation, match):
    rows = [rollout("g", "r1", 1), rollout("g", "r2", 0)]
    mutation(rows[0].rollout_metadata[0])
    with pytest.raises(ValueError, match=match):
        prepare(rows)




def test_duplicate_rollout_is_not_treated_as_an_independent_attempt():
    rows = [rollout("g", "r1", 1), rollout("g", "r2", 0)]
    with pytest.raises(ValueError, match="duplicate rollout ID"):
        prepare([*rows, deepcopy(rows[0])])


@pytest.mark.parametrize("alpha,tokens", [(None, 10), (0.1, None), (float("nan"), 10), (0.1, 0)])
def test_enabled_length_requires_explicit_valid_parameters(alpha, tokens):
    with pytest.raises(ValueError):
        LengthPenalty(True, alpha, tokens)


def test_grpo_uses_group_standardization_without_batch_whitening():
    from molt.trainer.algorithm.advantage import AdvantageContext, grpo

    ctx = AdvantageContext(
        sample_to_rollout=torch.arange(4),
        exp_len=[4],
        action_masks=[torch.ones(4, 1)],
        kls=[torch.zeros(4, 1)],
        kl_coef=0.0,
        gamma=1.0,
        lam=1.0,
        values=None,
        grpo_epsilon=1e-6,
    )
    rewards = torch.tensor([1.0, 0.0, 0.000002, 0.0])
    adv, _ = grpo(rewards, [[0, 1], [2, 3]], ctx)
    expected = torch.tensor(
        [0.5 / (0.5**0.5 + 1e-6)]
        + [-0.5 / (0.5**0.5 + 1e-6), 1e-6 / (2**0.5 * 1e-6 + 1e-6), -1e-6 / (2**0.5 * 1e-6 + 1e-6)]
    )
    torch.testing.assert_close(adv[0].flatten(), expected)


def test_invalid_uniform_success_cannot_disappear_as_zero_variance():
    with pytest.raises(ValueError, match="binary"):
        prepare([rollout("g", "a", 2), rollout("g", "b", 2)])


def test_training_rng_round_trip():
    import random
    import numpy as np
    from molt.trainer.algorithm.frognano import capture_rng_state, restore_rng_state

    original = capture_rng_state()
    try:
        saved = capture_rng_state()
        expected = (random.random(), np.random.rand(), torch.rand(4))
        restore_rng_state(saved)
        assert random.random() == expected[0]
        assert np.random.rand() == expected[1]
        torch.testing.assert_close(torch.rand(4), expected[2], rtol=0, atol=0)
    finally:
        restore_rng_state(original)




def test_stamp_records_rollout_outcome_and_length():
    from molt.trainer.algorithm.frognano import SCHEMA_VERSION, stamp_rollout_metadata

    trajectory = SimpleNamespace(
        action_ranges=[(2, 5), (10, 16)], extra_logs={}, scores=1, truncated=False
    )
    stamp_rollout_metadata(trajectory)
    assert trajectory.rollout_metadata == {
        "schema_version": SCHEMA_VERSION,
        "assistant_token_count": 9,
        "task_success": 1,
        "budget_truncated": False,
        "end_reason": "natural_finish",
    }


def test_legacy_rollout_version_metadata_does_not_change_rewards():
    rows = [rollout("g", "r1", 1), rollout("g", "r2", 0)]
    for row in rows:
        row.rollout_metadata[0]["policy_version_lower_bound"] = 0
    kept, metrics = prepare(rows)
    assert kept == rows
    assert [row.rewards.item() for row in kept] == [1.0, 0.0]
    assert not any("lag" in key for key in metrics)


def test_protocol_failure_remains_in_mixed_training_group():
    rows = [rollout("g", "r1", 1), rollout("g", "r2", 0)]
    rows[1].rollout_metadata[0]["end_reason"] = "protocol_failure"
    kept, metrics = prepare(rows)
    assert len(kept) == 2
    assert kept[1].rewards.item() == 0.0
    assert metrics["frognano/retained_groups"] == 1
