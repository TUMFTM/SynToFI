"""The intermediate-checkpoint grid.

Pretraining keeps intermediate checkpoints so that the number of training steps can be selected on the
held-out validation data afterwards. The archived steps must line up with scored validation rounds, span
the run, and never repeat the final checkpoint, which the run saves anyway.
"""
from syntofi.model.pretrain import archive_grid


def test_every_archived_step_lands_on_a_val_round():
    """Otherwise the checkpoint has no val number beside it and cannot be placed on the curve."""
    steps = archive_grid(400_000, 10_000, 8)
    assert steps, "expected a non-empty grid"
    assert all(s % 10_000 == 0 for s in steps), sorted(steps)


def test_the_final_step_is_never_archived():
    """The run persists the final weights itself; duplicating them wastes ~13 MB and confuses the
    'which of these is the deliverable' question."""
    assert 400_000 not in archive_grid(400_000, 10_000, 8)
    assert all(s < 400_000 for s in archive_grid(400_000, 10_000, 8))


def test_the_grid_is_log_spaced_not_uniform():
    """The validation curve moves fast early and slowly late, so uniform spacing would place most
    checkpoints where little changes."""
    steps = sorted(archive_grid(800_000, 10_000, 8))
    first_gap, last_gap = steps[1] - steps[0], steps[-1] - steps[-2]
    assert last_gap > first_gap * 3, f"gaps {first_gap} -> {last_gap} look uniform, not log-spaced"


def test_zero_disables_archiving():
    """A run that keeps only its final checkpoint stays reachable."""
    assert archive_grid(400_000, 10_000, 0) == set()


def test_a_short_run_still_produces_a_usable_grid():
    """Short test runs must not crash or emit step 0 / duplicate steps."""
    steps = archive_grid(20_000, 10_000, 8)
    assert all(0 < s < 20_000 for s in steps), sorted(steps)
