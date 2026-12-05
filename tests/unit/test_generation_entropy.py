"""Monitoring is a detached observation of the same complete policy distribution."""
import pytest
import torch

from molt.models import utils


@pytest.fixture(autouse=True)
def eager_cpu_moment(monkeypatch):
    monkeypatch.setattr(utils, "_entropy_shifted_moment", lambda z, p, m: (p * (z - m[:, None])).sum(-1))


@pytest.mark.parametrize("temperature", [0.6, 1.0, 1.7])
@pytest.mark.parametrize("offset", [0., 10000.])
def test_monitor_preserves_scores_gradients_and_adam(temperature, offset):
    torch.manual_seed(51)
    h = torch.randn(2, 9, 16, requires_grad=True)
    w = torch.randn(53, 16, requires_grad=True)
    b = torch.full((53,), offset, requires_grad=True)
    y = torch.randint(53, (2, 9))
    kwargs = dict(bias=b, temperature=temperature, seq_chunk_size=7, vocab_chunk_size=13)
    baseline = utils.fused_selective_log_probs(h, w, y, **kwargs)
    scores, entropy = utils.fused_selective_log_probs(h, w, y, return_entropy=True, **kwargs)
    assert torch.equal(scores, baseline)
    assert not entropy.requires_grad and entropy.shape == y.shape
    g0 = torch.autograd.grad(baseline.mean(), (h, w, b))
    g1 = torch.autograd.grad(scores.mean(), (h, w, b))
    assert all(torch.equal(x, y) for x, y in zip(g0, g1))
    # Match tiled logits, so GEMM rounding is not counted as entropy error.
    flat = h.detach().reshape(-1, h.shape[-1])
    z = torch.cat([torch.cat([(flat[s:s+7] @ w[v:v+13].t()).float() for v in range(0, 53, 13)], 1) for s in range(0, 18, 7)], 0)
    z.add_(b.detach()).mul_(1 / temperature)
    logp = z.double().log_softmax(-1)
    reference = -(logp.exp() * logp).sum(-1).reshape(y.shape)
    torch.testing.assert_close(entropy.double(), reference, atol=3e-5, rtol=0)
    params = [h.detach().clone().requires_grad_() for _ in range(2)]
    opts = [torch.optim.AdamW([p]) for p in params]
    for p, opt, grad in zip(params, opts, (g0[0], g1[0])):
        p.grad = grad
        opt.step()
    assert torch.equal(*params)
    assert all(torch.equal(opts[0].state[params[0]][k], opts[1].state[params[1]][k]) for k in opts[0].state[params[0]])


def test_uniform_and_peaked_distributions():
    h = torch.zeros(1, 3, 4)
    w = torch.zeros(11, 4)
    y = torch.zeros(1, 3, dtype=torch.long)
    _, entropy = utils.fused_selective_log_probs(h, w, y, return_entropy=True, vocab_chunk_size=4)
    torch.testing.assert_close(entropy, torch.full_like(entropy, torch.tensor(11.).log()))
    bias = torch.zeros(11)
    bias[4] = 100
    _, entropy = utils.fused_selective_log_probs(h, w, y, bias=bias, return_entropy=True, vocab_chunk_size=4)
    assert entropy.abs().max() < 1e-5


def test_actor_monitor_keeps_fused_path_and_next_token_alignment():
    from test_actor_forward_output import _TinyQwen
    from molt.models.actor import Actor
    torch.manual_seed(12)
    model = _TinyQwen()
    actor = Actor(model, temperature=.8)
    actor._packing_style = "automodel"
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    mask = torch.tensor([[False, True, False, True, False]])
    before = actor(ids, action_mask=mask, attention_mask=torch.ones_like(ids))
    after = actor(ids, action_mask=mask, attention_mask=torch.ones_like(ids), return_entropy_for_logging=True)
    assert before.fused_log_probs and after.fused_log_probs
    assert torch.equal(before.action_log_probs, after.action_log_probs)
    assert not after.generation_entropy.requires_grad
    z = model.lm_head(model.embed(ids)).float() / .8
    p = z.double().log_softmax(-1)
    reference = -(p.exp() * p).sum(-1)[:, :-1]
    torch.testing.assert_close(after.generation_entropy.double(), reference, atol=2e-6, rtol=0)


def test_cadence_uses_restored_global_step_and_requires_controller_state(monkeypatch):
    # Exercise the real Ray actor method without initializing a Ray/GPU cluster.
    from types import SimpleNamespace as NS
    from molt.trainer.workers.policy_actor import PolicyModelActor
    method = PolicyModelActor.__ray_metadata__.modified_class.fit
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    trainer = NS(_policy_update_step=777, replay_buffer=NS(clear=lambda: None))
    trainer.policy_train = lambda _: {"observed": trainer._log_entropy_this_step}
    worker = NS(backload=lambda: None, actor=NS(train=lambda: None), trainer=trainer,
                strategy=NS(args=NS(actor=NS(log_entropy=True, entropy_log_steps=5))))
    assert method(worker, global_step=120) == {"observed": False}
    assert method(worker, global_step=124) == {"observed": True}
    assert method(worker, train=False, global_step=124) == {}
    assert not trainer._log_entropy_this_step
    with pytest.raises(ValueError, match="restored global_step"):
        method(worker)
