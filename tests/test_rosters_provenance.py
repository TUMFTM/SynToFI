"""configs/rosters.json loader and the result stamp."""
import subprocess

import pytest

from syntofi import provenance as prov
from syntofi.utils import rosters


def test_rosters_have_the_paper_sizes():
    assert len(rosters.census()) == 37 and rosters.census() == sorted(rosters.census())
    sizes = {n: len(rosters.pretraining(n)) for n in rosters.pretraining_names()}
    assert sizes == {"syntofi": 100, "transfer": 77, "transfer30": 30, "transfer10": 10, "owncity": 20,
                     "synthetic_coverage": 5}
    assert rosters.synthetic_coverage() == rosters.pretraining("synthetic_coverage")


def test_nested_transfer_rosters():
    transfer = set(rosters.pretraining("transfer"))
    assert set(rosters.pretraining("transfer10")) <= set(rosters.pretraining("transfer30")) <= transfer
    assert transfer <= set(rosters.pretraining("syntofi"))


def test_unknown_roster_raises():
    with pytest.raises(KeyError, match="unknown pretraining roster"):
        rosters.pretraining("nope")


def test_provenance_has_commit_and_command_only():
    p = prov.provenance()
    assert set(p) == {"git_commit", "command"} and p["git_commit"]


def test_git_commit_outside_a_checkout_raises(tmp_path):
    if subprocess.run(["git", "-C", str(tmp_path), "rev-parse"], capture_output=True).returncode == 0:
        pytest.skip("tmp_path lies inside a git checkout")
    with pytest.raises(RuntimeError, match="not a git checkout"):
        prov.git_commit(tmp_path)


def test_built_census_keeps_the_cities_with_a_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(rosters, "census", lambda: ["basel_2015_core", "speyer_2016_core"])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/cities/core/speyer_2016_core").mkdir(parents=True)
    assert rosters.built_census() == ["speyer_2016_core"]


def test_built_census_without_any_city_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(rosters, "census", lambda: ["basel_2015_core"])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        rosters.built_census()
