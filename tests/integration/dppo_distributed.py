"""Run with torchrun --standalone --nproc_per_node=2; verifies NCCL/DDP gradients."""

import copy
import json
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from molt.models.loss import PolicyLoss
from molt.trainer.fsdp.strategy import FsdpStrategy


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", rank)
    torch.manual_seed(7)
    model = torch.nn.Linear(3, 5, bias=False).to(device)
    original = copy.deepcopy(model)
    ddp = DistributedDataParallel(model, device_ids=[rank])
    loss_fn = PolicyLoss(loss_mode="dppo")
    inputs = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]]], device=device)
    adv = torch.tensor([[1.0, -1.0, 0.5]], device=device)
    actions = torch.tensor([[0, 1, 2]], device=device)
    # Rank 1 is entirely padding; two microbatches still participate in collectives.
    mask = torch.full((1, 3), rank == 0, device=device, dtype=torch.bool)
    for _ in range(2):
        lp = ddp(inputs).log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
        behavior = lp.detach() - 0.1
        loss_fn(lp, None, adv, mask, behavior, dp_size=2, batch_num_tokens=6)[0].backward()
    expected_lp = original(inputs).log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    # Independent unmasked/uncapped report objective has the same gradient here.
    (-adv * (expected_lp - (expected_lp.detach() - 0.1)).exp()).mean().backward()
    torch.testing.assert_close(model.weight.grad, original.weight.grad, atol=2e-6, rtol=1e-5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=100)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    saved_parameters = copy.deepcopy(model.state_dict())
    saved_optimizer = copy.deepcopy(optimizer.state_dict())
    saved_scheduler = copy.deepcopy(scheduler.state_dict())
    lp = ddp(inputs).log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    zero_adv = torch.zeros_like(adv)
    result = loss_fn(
        lp, None, zero_adv, mask, lp.detach(), dp_size=2, batch_num_tokens=3, return_is_filter_counts=True
    )
    result[0].backward()
    counts = result[4].sum(0)
    dist.all_reduce(counts)
    assert counts.eq(0).all()
    strategy = FsdpStrategy.__new__(FsdpStrategy)
    strategy.optimizer_step(optimizer, model, scheduler, accumulate=False, skip=True)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, saved_parameters[key], rtol=0, atol=0)
    for key, value in optimizer.state_dict()["state"][0].items():
        torch.testing.assert_close(value, saved_optimizer["state"][0][key], rtol=0, atol=0)
    assert scheduler.state_dict() == saved_scheduler
    # All nonzero advantages are masked: skip must also preserve Adam momentum.
    lp = ddp(inputs).log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    assert (lp.exp() < 0.8).all()
    result = loss_fn(
        lp,
        None,
        -torch.ones_like(adv),
        mask,
        torch.zeros_like(lp),
        dp_size=2,
        batch_num_tokens=3,
        return_is_filter_counts=True,
    )
    result[0].backward()
    counts = result[4].sum(0)
    dist.all_reduce(counts)
    assert counts[0] == counts[1] and counts[0] > 0
    strategy.optimizer_step(optimizer, model, scheduler, accumulate=False, skip=True)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, saved_parameters[key], rtol=0, atol=0)
    for key, value in optimizer.state_dict()["state"][0].items():
        torch.testing.assert_close(value, saved_optimizer["state"][0][key], rtol=0, atol=0)
    assert scheduler.state_dict() == saved_scheduler
    # One rank gets bad data; both must raise before entering backward.
    bad_lp = torch.tensor([[float("nan") if rank == 0 else -2.0]], device=device)
    try:
        loss_fn(
            bad_lp,
            None,
            torch.ones_like(bad_lp),
            torch.ones_like(bad_lp, dtype=torch.bool),
            torch.full_like(bad_lp, -2.0),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Corruption was not propagated to every rank")
    if rank == 0:
        print(
            json.dumps(
                {
                    "nccl_ddp_gradient": "PASS",
                    "padding_rank": "PASS",
                    "adam_state_skip": "PASS",
                    "all_masked_skip": "PASS",
                    "collective_corruption_error": "PASS",
                }
            ),
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
