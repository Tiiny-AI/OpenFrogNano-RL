"""Binary-TV DPPO token objective, independent of batching and distributed state."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DppoLossResult:
    token_loss: torch.Tensor
    statistics: dict[str, torch.Tensor]
    signal_counts: torch.Tensor


def compute_dppo_loss(
    log_probs: torch.Tensor,
    rollout_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    delta: float,
    clip_ratio_c: float,
) -> DppoLossResult:
    """Compute the upstream Binary-TV objective on validated, sanitized inputs.

    The behavior policy, advantages, mask and capped ratio are constants for
    differentiation. Additive statistics allow unbiased cross-rank aggregation.
    """
    adv = advantages.detach()
    behavior = rollout_log_probs.detach()
    diff = log_probs.detach().exp() - behavior.exp()
    invalid = torch.where(adv > 0, diff > delta, diff < -delta) & action_mask
    log_ratio = log_probs.detach() - behavior
    raw_weight = log_ratio.clamp(max=20.0).exp()
    weight = raw_weight.clamp(max=clip_ratio_c)
    keep = action_mask & ~invalid
    loss = -adv * weight * keep * log_probs
    signal = action_mask & (adv != 0)
    stats = {
        "action_tokens": action_mask.sum(),
        "masked_tokens": invalid.sum(),
        "signal_tokens": signal.sum(),
        "kept_signal_tokens": (keep & signal).sum(),
        "positive_tokens": ((adv > 0) & action_mask).sum(),
        "negative_tokens": ((adv < 0) & action_mask).sum(),
        "positive_masked_tokens": (invalid & (adv > 0)).sum(),
        "negative_masked_tokens": (invalid & (adv < 0)).sum(),
        "ratio_capped_tokens": ((raw_weight > clip_ratio_c) & action_mask).sum(),
        "log_ratio_saturated_tokens": ((log_ratio > 20) & action_mask).sum(),
        "behavior_gap_sum": torch.where(action_mask, -log_ratio, 0.0).sum(),
        "prob_diff_sum": torch.where(action_mask, diff, 0.0).sum(),
        "abs_prob_diff_sum": torch.where(action_mask, diff.abs(), 0.0).sum(),
    }
    # Fixed histogram bins are additive across ranks and microbatches; unlike
    # averaging local quantiles, merging these preserves token weighting.
    for name, values, lower, upper in (
        ("prob_diff", diff, -1.0, 1.0),
        ("log_ratio", log_ratio, -20.0, 20.0),
    ):
        selected = values[action_mask].float()
        histogram = torch.histc(selected.clamp(lower, upper), bins=20, min=lower, max=upper)
        for index, count in enumerate(histogram):
            stats[f"{name}_histogram_{index:02d}"] = count
        stats[f"{name}_underflow"] = (selected < lower).sum()
        stats[f"{name}_overflow"] = (selected > upper).sum()
    counts = torch.stack((signal.sum(-1), (signal & invalid).sum(-1)), dim=-1).float()
    return DppoLossResult(loss, stats, counts)
