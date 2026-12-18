"""Hop distances follow turn direction, bins match the paper's hop bins, thin bins never enter a contrast."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from syntofi.eval import hops_report as hr


def test_directed_and_undirected_distances_on_a_chain():
    # 0 → 1 → 2 → 3, plus an isolated node 4; revealed at 1
    d = hr.distances(5, np.array([0, 1, 2]), np.array([1, 2, 3]), np.array([1]))
    assert list(d["hops"][:4]) == [1, 0, 1, 2] and np.isinf(d["hops"][4])
    assert np.isinf(d["hops_up"][0]) and d["hops_up"][3] == 2          # revealed → target
    assert d["hops_down"][0] == 1 and np.isinf(d["hops_down"][3])      # target → revealed


def test_bins_match_protocol():
    h = np.array([0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 25, 26, 400, np.inf])
    assert list(hr.hop_bin(h)) == ["0", "1", "2", "3-4", "3-4", "5-8", "5-8", "9-16", "9-16",
                                   "17-25", "17-25", "26+", "26+", "unreachable"]


def test_gap_is_control_minus_arm_and_masks_thin_bins():
    t = lambda nmae, rows: pd.DataFrame({"flow_nmae": nmae, "rows": rows}, index=["1", "2"])
    tables = {"a": t([0.5, 0.5], [1000, 10]), "b": t([0.4, 0.1], [1000, 1000])}
    g = hr.gap(tables, ("a",), ("b",))
    assert np.isclose(g["1"], 0.1) and np.isnan(g["2"])
    assert hr.gap(tables, ("a",), ("missing",)) is None


def test_summary_does_not_drop_cities_missing_dirsage():
    name = "D3_turn_minus_sage"
    result = hr.summarise({"a_core": {name: pd.Series({"1": 0.1})},
                           "b_core": {name: None}})
    assert result[name] == "pending"


def test_unit_without_labelled_revealed_sensor_is_unreachable():
    d = hr.distances(3, np.array([0, 1]), np.array([1, 2]), np.array([], dtype=np.int64))
    assert all(np.isinf(v).all() for v in d.values())


def test_missing_claim_predictions_raise_with_city_and_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="b_core: required claim predictions missing") as exc:
        hr.city_table(tmp_path, "b_core")
    assert str(tmp_path) in str(exc.value)


@pytest.mark.parametrize("missing_city", ["b_core"])
def test_requested_city_missing_claim_cannot_publish_reduced_roster(tmp_path, monkeypatch, missing_city):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/paper_roster.json").write_text(json.dumps({"utd19": ["a_core", "b_core"]}))
    out = tmp_path / "report.json"
    out.write_text("previous report\n")
    monkeypatch.setattr(sys, "argv", ["hops_report", "--cities", "a_core", missing_city,
                                     "--split-root", str(tmp_path),
                                     "--out", str(out)])
    original = hr.city_table
    def city_table(pred_dir, city, tag):
        if city == missing_city:
            return original(pred_dir, city, tag)
        table = pd.DataFrame({"flow_nmae": [0.4], "rows": [1000]}, index=["1"])
        return {arm: table for arm in (*hr.NON_PRIOR, "syntofi", "dirsage_prior")}, pd.Series({"1": 1.0}), 0
    monkeypatch.setattr(hr, "city_table", city_table)
    monkeypatch.setattr(hr, "overall_nmae", lambda *_: 0.4)
    with pytest.raises(FileNotFoundError, match=missing_city):
        hr.main()
    assert out.read_text() == "previous report\n"
