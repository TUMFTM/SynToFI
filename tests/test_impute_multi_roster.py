"""`Pretrainer` roster guards: eval-only val cities, roster membership, resume fingerprint.

These tests construct the trainer only far enough to hit the guards, so no data fixtures are needed.
"""
import pytest

from syntofi.config import PretrainConfig
from syntofi.model.pretrain import Pretrainer


def test_training_validates_on_its_own_cities_and_refuses_val_cities():
    """The validation signal is each TRAINING city's own held-out demand scenarios, so `val_cities` exists only for `setup_for_eval` and training refuses it."""
    t = Pretrainer(PretrainConfig(), cities=["madrid_20km"], val_cities=["almaty_20km"])
    with pytest.raises(ValueError, match="eval-only"):
        t.setup()


def test_resume_fingerprint_covers_the_commit(monkeypatch):
    """A run long enough to outlive one job resumes inside a later job.

    Without the commit in the fingerprint, a code change landing between the two jobs would hand
    the second half of one training run different code and nothing would notice.
    """
    import syntofi.model.pretrain as im

    trainer = Pretrainer.__new__(Pretrainer)
    trainer.cfg, trainer.cities, trainer.val_cities = PretrainConfig(), ["madrid_20km"], []

    monkeypatch.setattr(im, "git_commit", lambda *a, **k: "aaaaaaa")
    at_first_commit = trainer._resume_fingerprint()
    monkeypatch.setattr(im, "git_commit", lambda *a, **k: "bbbbbbb")
    after_a_push = trainer._resume_fingerprint()

    assert at_first_commit != after_a_push, (
        "the fingerprint ignores the commit — a code change between two jobs would splice two codebases "
        "into one training run")


def _roster_trainer(tmp_path, cities):
    t = object.__new__(Pretrainer)
    t.cfg = PretrainConfig(workspace=tmp_path, roster="synthetic_coverage")
    t.cities, t.val_cities = cities, []
    return t


def test_roster_guard_accepts_rostered_city_with_bank(tmp_path):
    (tmp_path / "data" / "sim" / "bank" / "bern_20km_spt").mkdir(parents=True)
    _roster_trainer(tmp_path, ["bern_20km"])._require_roster_cities()


def test_roster_guard_refuses_city_outside_roster(tmp_path):
    with pytest.raises(ValueError, match="not in pretraining roster"):
        _roster_trainer(tmp_path, ["tokyo_20km"])._require_roster_cities()


def test_roster_guard_refuses_missing_bank(tmp_path):
    with pytest.raises(FileNotFoundError, match="bank directories missing"):
        _roster_trainer(tmp_path, ["bern_20km"])._require_roster_cities()


def test_unknown_roster_name_raises():
    with pytest.raises(KeyError, match="unknown pretraining roster"):
        PretrainConfig(roster="nope")
