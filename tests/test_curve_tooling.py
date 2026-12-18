"""Training-curve recorder (`syntofi.utils.curve_recorder`).

Guards the property the curves are useless without: the train loss is a running mean (not one
random minibatch), and the `.jsonl` sidecar is readable while a run is still going.
"""
import json

import pytest

from syntofi.utils.curve_recorder import CurveRecorder


def read_sidecar(path) -> tuple[dict, list[dict]]:
    """(header, checkpoints) of a `.jsonl` sidecar: the `_meta` line, then one line per checkpoint."""
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return next(r for r in recs if "_meta" in r), [r for r in recs if "_meta" not in r]


# ---------------------------------------------------------------- recorder

def test_train_loss_is_the_interval_mean_not_the_last_step():
    """A checkpoint's train loss is the mean over its interval, not one random minibatch."""
    rec = CurveRecorder()
    for v in (1.0, 2.0, 9.0):
        rec.observe(v)
    pt = rec.checkpoint(step=100, val_nmae=0.5, train_nmae=0.4)
    assert pt["train_loss"] == pytest.approx(4.0)      # mean(1,2,9), NOT 9.0 (the last step)
    assert pt["train_loss"] != 9.0


def test_accumulator_resets_between_checkpoints():
    rec = CurveRecorder()
    rec.observe(1.0)
    rec.checkpoint(1, val_nmae=0.5)
    rec.observe(3.0)
    assert rec.checkpoint(2, val_nmae=0.5)["train_loss"] == pytest.approx(3.0)


def test_checkpoint_without_observed_steps_raises():
    """No silent fallback: an empty interval must not become a plausible-looking 0.0."""
    with pytest.raises(ValueError, match="no observed training steps"):
        CurveRecorder().checkpoint(step=10, val_nmae=0.5)


def test_gap_is_recorded_and_nmae_metrics_are_optional():
    rec = CurveRecorder()
    rec.observe(1.0)
    pt = rec.checkpoint(1, val_nmae=0.60, train_nmae=0.40)
    assert pt["val_nmae"] - pt["train_nmae"] == pytest.approx(0.20)
    rec.observe(1.0)
    assert rec.checkpoint(2, val_nmae=0.5)["train_nmae"] is None   # absent, never zero-filled


def test_sidecar_is_appended_per_checkpoint(tmp_path):
    """A running job must be inspectable before it finishes."""
    side = tmp_path / "curves" / "run.jsonl"
    rec = CurveRecorder(side, meta={"city": "madrid"}, metric="share_nmae")
    rec.observe(1.0)
    rec.checkpoint(1, val_nmae=0.5, train_nmae=0.4)
    header, pts = read_sidecar(side)          # readable mid-run
    assert header["_meta"]["metric"] == "share_nmae" and len(pts) == 1
    rec.observe(2.0)
    rec.checkpoint(2, val_nmae=0.4, train_nmae=0.35)
    assert len(read_sidecar(side)[1]) == 2


def test_sidecar_rerun_truncates_rather_than_splicing(tmp_path):
    side = tmp_path / "run.jsonl"
    first = CurveRecorder(side)
    first.observe(1.0)
    first.checkpoint(1, val_nmae=0.5)
    second = CurveRecorder(side)                        # same step_name rerun
    second.observe(1.0)
    second.checkpoint(1, val_nmae=0.3)
    pts = read_sidecar(side)[1]
    assert len(pts) == 1 and pts[0]["val_nmae"] == 0.3  # not two trainings spliced together
