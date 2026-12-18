"""Pretraining must survive being killed.

A long pretraining run can outlive the time limit of one job, so it snapshots its state and
resumes. These pin the two properties a resume needs to be trustworthy:

- it restores the training state (weights, optimizer, schedule, both RNG streams, the curve),
  so the continued run is the run that was interrupted, not a fresh one wearing its name;
- it REFUSES a snapshot written by a different configuration, rather than silently splicing two
  hyperparameter settings into one training run.
"""

import numpy as np
import pytest
import torch

from syntofi.config import PretrainConfig
from syntofi.model.pretrain import Pretrainer
from syntofi.utils.curve_recorder import CurveRecorder


def _trainer(tmp_path, seed=42):
    """A trainer with just enough real state for the snapshot round trip — the resume methods
    touch model/opt/sched/cfg/cities only, so building the full city context would test nothing
    extra and would need a bank on disk."""
    t = object.__new__(Pretrainer)
    t.cfg = PretrainConfig(seed=seed)
    t.cfg.out_dir = tmp_path
    t.cities = ["almaty_20km", "amman_20km"]
    t.val_cities = []
    t.device = torch.device("cpu")
    t.model = torch.nn.Linear(4, 2)
    t.opt = torch.optim.AdamW(t.model.parameters(), lr=1e-3)
    t.sched = torch.optim.lr_scheduler.CosineAnnealingLR(t.opt, T_max=100)
    return t


def _recorder():
    return CurveRecorder(None, meta={}, metric="share_nmae")


def test_resume_restores_the_run_that_was_interrupted(tmp_path):
    t = _trainer(tmp_path)
    rng = np.random.default_rng([42, 61])
    rec = _recorder()
    rec.points = [{"step": 1000, "val_nmae": 0.5}]

    # take one optimizer step so opt/sched carry non-initial state worth restoring
    t.model(torch.zeros(1, 4)).sum().backward()
    t.opt.step()
    t.sched.step()
    rng.random(7)

    path = tmp_path / "resume" / "arm.pt"
    best_state = {k: v.detach().clone() for k, v in t.model.state_dict().items()}
    t._save_resume(path, step=1000, rng=rng, rec=rec, best=0.42, best_step=800,
                   best_state=best_state, waited=3)
    expected_next = rng.random(5)
    expected_w = t.model.weight.detach().clone()
    expected_lr = t.sched.get_last_lr()

    # a fresh process would start from a different model and an unadvanced rng
    t2 = _trainer(tmp_path)
    rng2 = np.random.default_rng([42, 61])
    rec2 = _recorder()
    step, best, best_step, restored_best_state, waited = t2._load_resume(path, rng2, rec2)

    assert (step, best, best_step, waited) == (1000, 0.42, 800, 3)
    assert torch.equal(t2.model.weight, expected_w)
    assert t2.sched.get_last_lr() == expected_lr
    assert t2.opt.state_dict()["state"], "optimizer moments were not restored"
    assert rec2.points == [{"step": 1000, "val_nmae": 0.5}]
    assert restored_best_state.keys() == best_state.keys()
    # the random stream continues where it stopped — otherwise the resumed run draws the
    # patches the interrupted one already trained on
    assert np.array_equal(rng2.random(5), expected_next)


def test_resume_refuses_a_snapshot_from_another_configuration(tmp_path):
    t = _trainer(tmp_path, seed=42)
    path = tmp_path / "resume" / "arm.pt"
    t._save_resume(path, step=10, rng=np.random.default_rng([42, 61]), rec=_recorder(),
                   best=1.0, best_step=None, best_state=None, waited=0)

    other = _trainer(tmp_path, seed=43)          # same step-name, different seed
    with pytest.raises(ValueError, match="DIFFERENT configuration"):
        other._load_resume(path, np.random.default_rng([43, 61]), _recorder())


def test_roster_is_part_of_the_fingerprint(tmp_path):
    """Adding cities must not silently continue a run trained on fewer: the roster is part of
    the run's identity."""
    t = _trainer(tmp_path)
    before = t._resume_fingerprint()
    t.cities = t.cities + ["barcelona_20km"]
    assert t._resume_fingerprint() != before


def _scripted(t, vals, steps, val_every=10, patience=0):
    """Run the real train loop with the step and the validation replaced by a script: the
    validation score at round i is vals[i], and the weight records the step it was taken at."""
    t.cfg.impute_steps, t.cfg.val_every, t.cfg.patience = steps, val_every, patience
    t.cfg.val_min_delta, t.cfg.archive_checkpoints = 0.002, 0
    t.cfg.grad_clip = 0
    t.step_count = 0
    rounds = iter(vals)

    def step(_rng):
        t.step_count += 1
        with torch.no_grad():
            t.model.weight.fill_(t.step_count)
        return torch.tensor(0.0)
    t._step = step
    t._eval_val_cities = lambda: next(rounds)
    return t


def test_selected_step_names_the_restored_weights(tmp_path):
    """The stopping step is not the selected step: round 3 (step 30) is best, later rounds are
    within min_delta, so step 30's weights come back and the report must say 30, not 50."""
    t = _scripted(_trainer(tmp_path), [0.50, 0.40, 0.30, 0.299, 0.31], steps=50)
    t.train()
    assert t.stopped_at_step == 50
    assert t.selected_step == 30
    assert float(t.model.weight[0, 0].detach()) == 30.0


def test_selected_step_after_early_stop(tmp_path):
    t = _scripted(_trainer(tmp_path), [0.5, 0.4, 0.45, 0.46], steps=100, patience=2)
    t.train()
    assert (t.stopped_at_step, t.selected_step) == (40, 20)
    assert float(t.model.weight[0, 0].detach()) == 20.0


def test_selected_step_survives_a_resume(tmp_path, monkeypatch):
    """Best round before the kill, run finished after the resume: the step must come from the
    snapshot, not from the resumed segment."""
    import syntofi.model.pretrain as im
    monkeypatch.setattr(im, "RESUME_EVERY_SECONDS", 0)
    monkeypatch.setattr(im, "git_commit", lambda: "test")
    t = _scripted(_trainer(tmp_path), [0.5, 0.3, 0.4], steps=50)
    real_step = t._step

    def killed(rng):
        if t.step_count == 30:
            raise KeyboardInterrupt
        return real_step(rng)
    t._step = killed
    with pytest.raises(KeyboardInterrupt):
        t.train("arm")
    t2 = _scripted(_trainer(tmp_path), [0.35, 0.36], steps=50)
    t2.step_count = 30
    t2.train("arm")
    assert t2.selected_step == 20 and float(t2.model.weight[0, 0].detach()) == 20.0
