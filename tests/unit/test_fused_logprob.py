# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc

import pytest
import torch
import torch.nn.functional as F

from molt.models.loss import PolicyLoss
from molt.models.utils import fused_full_vocab_reverse_kl, fused_selective_log_probs, fused_topk_log_probs


def _dense_log_probs(hidden, weight, targets, bias=None, temperature=1.0):
    logits = F.linear(hidden, weight, bias).float() / temperature
    return logits.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def test_fused_selective_log_probs_forward_backward_fp32():
    torch.manual_seed(7)
    hidden = torch.randn(2, 5, 7, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(11, 7, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(11, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, 11, (2, 5))
    upstream = torch.randn(2, 5)

    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    ref_bias = bias.detach().clone().requires_grad_(True)
    expected = _dense_log_probs(ref_hidden, ref_weight, targets, ref_bias, temperature=0.9)
    expected.backward(upstream)

    actual = fused_selective_log_probs(
        hidden,
        weight,
        targets,
        bias,
        temperature=0.9,
        seq_chunk_size=3,
        vocab_chunk_size=4,
    )
    actual.backward(upstream)

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, atol=2e-5, rtol=1e-3)
    torch.testing.assert_close(weight.grad, ref_weight.grad, atol=2e-5, rtol=1e-3)
    torch.testing.assert_close(bias.grad, ref_bias.grad, atol=2e-5, rtol=1e-3)


@pytest.mark.parametrize("penalty", [0.0, 1.5, -0.5])
def test_presence_penalty_matches_dense_logits_and_gradients(penalty):
    torch.manual_seed(2026)
    hidden = torch.randn(2, 10, 5, requires_grad=True)
    weight = torch.randn(13, 5, requires_grad=True)
    bias = torch.randn(13, requires_grad=True)
    targets = torch.tensor([[2, 4, 4, 2, 2, 4, 8, 4, 2, 4], [8, 4, 4, 8, 6, 4, 4, 6, 9, 0]])
    turns = torch.tensor([[0, 1, 1, 1, 2, 2, 0, 3, 3, 3], [1, 1, 1, 1, 0, 2, 2, 2, 0, 0]])
    seen = torch.zeros((2, 10, len(weight)), dtype=torch.bool)
    for row in range(2):
        for t in range(10):
            if turn := turns[row, t].item():
                seen[row, t, targets[row, :t][turns[row, :t] == turn]] = True
    upstream = torch.randn_like(targets, dtype=torch.float32)

    reference = tuple(x.detach().clone().requires_grad_() for x in (hidden, weight, bias))
    temperature = 0.9
    raw_logits = F.linear(reference[0], reference[1], reference[2])
    logprobs = ((raw_logits - penalty * seen) / temperature).log_softmax(-1)
    expected = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    expected.backward(upstream)
    raw_logprobs = (raw_logits.detach() / temperature).log_softmax(-1)
    expected_entropy = -(raw_logprobs.exp() * raw_logprobs).sum(-1)

    actual, entropy = fused_selective_log_probs(
        hidden, weight, targets, bias, temperature=temperature, seq_chunk_size=3, vocab_chunk_size=4,
        return_entropy=True, presence_penalty=penalty, presence_turn_ids=turns,
    )
    actual.backward(upstream)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(entropy, expected_entropy, atol=2e-5, rtol=1e-5)
    for x, ref in zip((hidden, weight, bias), reference):
        torch.testing.assert_close(x.grad, ref.grad, atol=2e-5, rtol=1e-3)


def test_fused_selective_log_probs_multiple_targets_matches_dense_forward_backward():
    torch.manual_seed(8)
    hidden = torch.randn(2, 4, 6, requires_grad=True)
    weight = torch.randn(13, 6, requires_grad=True)
    bias = torch.randn(13, requires_grad=True)
    targets = torch.randint(0, weight.shape[0], (2, 4, 5))
    upstream = torch.randn(2, 4, 5)

    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    ref_bias = bias.detach().clone().requires_grad_(True)
    logits = F.linear(ref_hidden, ref_weight, ref_bias).float() / 0.7
    expected = logits.log_softmax(dim=-1).gather(-1, targets)
    expected.backward(upstream)

    actual = fused_selective_log_probs(
        hidden,
        weight,
        targets,
        bias,
        temperature=0.7,
        seq_chunk_size=3,
        vocab_chunk_size=4,
    )
    actual.backward(upstream)

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, atol=2e-5, rtol=1e-3)
    torch.testing.assert_close(weight.grad, ref_weight.grad, atol=2e-5, rtol=1e-3)
    torch.testing.assert_close(bias.grad, ref_bias.grad, atol=2e-5, rtol=1e-3)


def test_fused_full_vocab_reverse_kl_matches_dense_forward_backward():
    torch.manual_seed(12)
    student_hidden = torch.randn(2, 5, 7, requires_grad=True)
    student_weight = torch.randn(11, 7, requires_grad=True)
    student_bias = torch.randn(11, requires_grad=True)
    teacher_hidden = torch.randn(2, 5, 7)
    teacher_weight = torch.randn(11, 7)
    teacher_bias = torch.randn(11)
    upstream = torch.randn(2, 5)

    ref_hidden = student_hidden.detach().clone().requires_grad_(True)
    ref_weight = student_weight.detach().clone().requires_grad_(True)
    ref_bias = student_bias.detach().clone().requires_grad_(True)
    student_logits = F.linear(ref_hidden, ref_weight, ref_bias).float() / 0.9
    teacher_logits = F.linear(teacher_hidden, teacher_weight, teacher_bias).float() / 0.9
    student_log_probs = student_logits.log_softmax(dim=-1)
    teacher_log_probs = teacher_logits.log_softmax(dim=-1)
    expected = (student_log_probs.exp() * (student_log_probs - teacher_log_probs)).sum(dim=-1)
    expected.backward(upstream)

    actual = fused_full_vocab_reverse_kl(
        student_hidden,
        student_weight,
        teacher_hidden,
        teacher_weight,
        student_bias,
        teacher_bias,
        temperature=0.9,
        seq_chunk_size=3,
        vocab_chunk_size=4,
    )
    actual.backward(upstream)

    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(student_hidden.grad, ref_hidden.grad, atol=3e-5, rtol=1e-3)
    torch.testing.assert_close(student_weight.grad, ref_weight.grad, atol=3e-5, rtol=1e-3)
    torch.testing.assert_close(student_bias.grad, ref_bias.grad, atol=3e-5, rtol=1e-3)
    assert teacher_hidden.grad is None
    assert teacher_weight.grad is None
    assert teacher_bias.grad is None


def test_fused_topk_log_probs_matches_full_vocabulary_normalization():
    torch.manual_seed(10)
    hidden = torch.randn(2, 5, 7)
    weight = torch.randn(17, 7)
    bias = torch.randn(17)

    logits = F.linear(hidden, weight, bias).float() / 0.85
    expected_values, expected_ids = logits.log_softmax(dim=-1).topk(6, dim=-1)
    ids, values = fused_topk_log_probs(
        hidden,
        weight,
        6,
        bias,
        temperature=0.85,
        seq_chunk_size=3,
        vocab_chunk_size=5,
    )

    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(values, expected_values, atol=2e-5, rtol=1e-5)
    support_mass = values.exp().sum(dim=-1)
    assert torch.all(support_mass < 1.0)


def test_fused_selective_log_probs_treats_empty_bias_as_no_bias():
    torch.manual_seed(9)
    hidden = torch.randn(2, 4, 5, requires_grad=True)
    weight = torch.randn(7, 5, requires_grad=True)
    targets = torch.randint(0, weight.shape[0], hidden.shape[:2])
    upstream = torch.randn(hidden.shape[:2])

    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    expected = fused_selective_log_probs(ref_hidden, ref_weight, targets)
    expected.backward(upstream)

    actual = fused_selective_log_probs(hidden, weight, targets, hidden.new_empty(0))
    actual.backward(upstream)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad)
    torch.testing.assert_close(weight.grad, ref_weight.grad)


def test_fused_selective_log_probs_crosses_production_chunk_boundaries():
    torch.manual_seed(11)
    hidden = torch.randn(1, 2049, 2)
    weight = torch.randn(4097, 2)
    targets = torch.randint(0, weight.shape[0], hidden.shape[:2])

    expected = _dense_log_probs(hidden, weight, targets, temperature=1.1)
    actual = fused_selective_log_probs(hidden, weight, targets, temperature=1.1)

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 parity requires CUDA")
def test_fused_selective_log_probs_forward_backward_bf16():
    torch.manual_seed(13)
    device = torch.device("cuda")
    hidden = torch.randn(2, 17, 31, device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(123, 31, device=device, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(123, device=device, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, weight.shape[0], hidden.shape[:2], device=device)
    upstream = torch.randn(hidden.shape[:2], device=device)

    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    ref_bias = bias.detach().clone().requires_grad_(True)
    expected = _dense_log_probs(ref_hidden, ref_weight, targets, ref_bias, temperature=0.9)
    expected.backward(upstream)

    actual = fused_selective_log_probs(
        hidden,
        weight,
        targets,
        bias,
        temperature=0.9,
        seq_chunk_size=8,
        vocab_chunk_size=64,
    )
    actual.backward(upstream)

    torch.testing.assert_close(actual, expected, atol=0.1, rtol=0.1)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, atol=0.1, rtol=0.5)
    torch.testing.assert_close(weight.grad, ref_weight.grad, atol=0.1, rtol=0.5)
    torch.testing.assert_close(bias.grad, ref_bias.grad, atol=0.1, rtol=0.5)


@pytest.mark.parametrize("loss_mode", ["ppo", "cispo"])
def test_fused_selective_log_probs_matches_policy_loss_gradients(loss_mode):
    torch.manual_seed(17)
    hidden = torch.randn(2, 6, 5, requires_grad=True)
    weight = torch.randn(9, 5, requires_grad=True)
    targets = torch.randint(0, weight.shape[0], hidden.shape[:2])
    action_mask = torch.tensor([[1, 1, 0, 1, 0, 1], [0, 1, 1, 1, 1, 0]], dtype=torch.bool)
    advantages = torch.tensor([[1.3, -0.8, 0.0, 0.4, 0.0, -1.1], [0.0, -0.2, 0.9, -1.4, 0.7, 0.0]])

    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    dense = _dense_log_probs(ref_hidden, ref_weight, targets, temperature=0.85)
    old_log_probs = dense.detach() + torch.tensor(
        [[0.3, -0.4, 0.0, 0.1, 0.0, -0.3], [0.0, 0.2, -0.5, 0.4, -0.2, 0.0]]
    )
    policy_loss = PolicyLoss(loss_mode=loss_mode, clip_eps_high=1.2 if loss_mode == "cispo" else 0.2)
    dense_loss = policy_loss(
        dense,
        old_log_probs,
        advantages,
        action_mask,
        batch_num_tokens=action_mask.sum(),
    )[0]
    dense_loss.backward()

    fused = fused_selective_log_probs(
        hidden,
        weight,
        targets,
        temperature=0.85,
        seq_chunk_size=4,
        vocab_chunk_size=5,
    )
    fused_loss = policy_loss(
        fused,
        old_log_probs,
        advantages,
        action_mask,
        batch_num_tokens=action_mask.sum(),
    )[0]
    fused_loss.backward()

    torch.testing.assert_close(fused_loss, dense_loss, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, atol=2e-5, rtol=1e-3)
    torch.testing.assert_close(weight.grad, ref_weight.grad, atol=2e-5, rtol=1e-3)


def test_fused_selective_log_probs_validates_shapes_and_temperature():
    hidden = torch.randn(1, 2, 3)
    weight = torch.randn(5, 3)
    targets = torch.zeros(1, 2, dtype=torch.long)

    with pytest.raises(ValueError, match="expected hidden"):
        fused_selective_log_probs(hidden.squeeze(0), weight, targets)
    with pytest.raises(ValueError, match="LM-head size"):
        fused_selective_log_probs(hidden, torch.randn(5, 4), targets)
    with pytest.raises(ValueError, match="positive"):
        fused_selective_log_probs(hidden, weight, targets, temperature=0)
    with pytest.raises(TypeError, match="integer token ids"):
        fused_selective_log_probs(hidden, weight, targets.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="peak-memory comparison requires CUDA")
def test_fused_selective_log_probs_uses_less_cuda_memory_than_dense():
    device = torch.device("cuda")
    shape = (1, 2048, 128)
    vocab_size = 16384
    source_hidden = torch.randn(*shape, dtype=torch.bfloat16)
    source_weight = torch.randn(vocab_size, shape[-1], dtype=torch.bfloat16)
    targets = torch.randint(0, vocab_size, shape[:2], device=device)
    upstream = torch.randn(shape[:2], device=device)

    def run(fused):
        torch.cuda.empty_cache()
        gc.collect()
        hidden = source_hidden.to(device).requires_grad_(True)
        weight = source_weight.to(device).requires_grad_(True)
        torch.cuda.reset_peak_memory_stats()
        if fused:
            output = fused_selective_log_probs(hidden, weight, targets)
        else:
            output = _dense_log_probs(hidden, weight, targets)
        output.backward(upstream)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        result = output.detach().clone()
        del output, hidden, weight
        return result, peak

    expected, dense_peak = run(False)
    actual, fused_peak = run(True)

    torch.testing.assert_close(actual, expected, atol=0.1, rtol=0.1)
    assert fused_peak < dense_peak
