"""`make_lr_scheduler`: cosine decays to 10 % of the base rate like torch's CosineAnnealingLR; unknown names raise."""

import pytest
import torch

from syntofi.model.lr_schedule import make_lr_scheduler


def _lrs(schedule: str, steps: int, lr: float = 3e-4, n: int = 50) -> list[float]:
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=lr)
    sched = make_lr_scheduler(opt, schedule, steps, lr)
    out = []
    for _ in range(n):
        opt.step()
        sched.step()
        out.append(opt.param_groups[0]["lr"])
    return out


def test_cosine_matches_torch_cosine_annealing():
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=3e-4)
    old = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=3e-4 * 0.1)
    ref = []
    for _ in range(50):
        opt.step()
        old.step()
        ref.append(opt.param_groups[0]["lr"])
    assert _lrs("cosine", 40) == ref


def test_unknown_schedule_raises():
    with pytest.raises(ValueError, match="unknown lr schedule"):
        _lrs("linear", 10)
