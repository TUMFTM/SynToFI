"""The learning-rate schedule shared by pretraining and fine-tuning.

- `cosine`: anneal from lr to lr/10 over `steps`. The step budget sets the whole learning-rate path,
  so a run with a larger budget is not the same run trained longer.
"""
from __future__ import annotations

SCHEDULES = ("cosine",)


def make_lr_scheduler(opt, schedule: str, steps: int, lr: float):
    """A scheduler the trainer steps once per optimiser step. torch imported lazily so the CLI
    choices (`SCHEDULES`) stay importable from torch-free modules."""
    import torch

    if schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    raise ValueError(f"unknown lr schedule {schedule!r}, expected one of {SCHEDULES}")
