"""Label subsets of the sensitivity check: segment flags, truth matching, pooled and paired scores."""
import pandas as pd
import pytest

from syntofi.eval import label_sensitivity as ls


def test_provenance_uses_code_checkout_from_external_data_directory(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    root = Path(ls.git_output("rev-parse", "--show-toplevel").decode().strip())
    assert root == Path(ls.__file__).resolve().parents[2]


def test_edge_flags_any_all_over_retained_matched_detectors_only():
    match = pd.DataFrame({"edge_id": [1, 1, 2, 2, 3],
                          "status": ["ok", "ambiguous_kept", "ambiguous_kept", "ambiguous_kept", "ok"]})
    f = ls.edge_flags(pd.concat([match, pd.DataFrame({"edge_id": [3], "status": ["ambiguous_dropped"]})]),
                      pd.Index(["1", "2", "3"]))
    assert f["amb_any"].tolist() == [True, True, False]
    assert f["amb_all"].tolist() == [False, True, False]


def test_edge_flags_raise_on_labelled_edge_without_retained_matched_detector():
    with pytest.raises(ValueError, match="without a retained matched detector"):
        ls.edge_flags(pd.DataFrame({"edge_id": ["1"], "status": ["dropped"]}), pd.Index(["1"]))


def _wide():
    return pd.DataFrame([[10.0, 20.0], [30.0, 40.0]], index=["t0", "t1"], columns=["a", "b"])


def test_full_rows_map_edges():
    df = pd.DataFrame({"seed": [0, 1], "init_seed": 0, "time": ["t1", "t1"], "k": [2, 1],
                       "sensor": [1, 0], "y_true": [40.0, 30.0], "y_pred": [38.0, 30.0]})
    df = ls.full_rows(df, "x", _wide())
    assert df["edge_id"].tolist() == ["b", "a"] and df["err"].tolist() == [2.0, 0.0]


def test_full_rows_raise_when_truth_disagrees():
    df = pd.DataFrame({"seed": [0], "init_seed": 0, "time": ["t0"], "k": [1], "sensor": [1],
                       "y_true": [10.0], "y_pred": [1.0]})
    with pytest.raises(ValueError, match="does not match"):
        ls.full_rows(df, "x", _wide())


def _sums():
    return pd.DataFrame({"city": "c", "arm": "x", "fold": [0, 0, 1, 1], "init_seed": 0,
                         "amb_any": [False, True, False, True], "amb_all": [False, True, False, False],
                         "err": [1.0, 3.0, 2.0, 2.0], "y_true": [10.0, 10.0, 10.0, 10.0]})


def test_scores_pool_sums_and_report_truth_coverage():
    sc = ls.scores(_sums()).set_index("subset")
    assert sc.loc["all", "nmae"] == pytest.approx(8 / 40)
    assert sc.loc["drop_amb_any", "nmae"] == pytest.approx(3 / 20)
    assert sc.loc["drop_amb_any", "truth_share"] == pytest.approx(0.5)
    assert sc.loc["drop_amb_all", "nmae"] == pytest.approx(5 / 30)
    assert sc.loc["only_amb_any", "nmae"] == pytest.approx(5 / 20)


def test_cells_pair_each_fold_with_its_own_subset():
    t = ls.cells(_sums()).set_index("fold")
    assert t.loc[0, "delta_drop_amb_any"] == pytest.approx(0.1 - 0.2)
    assert t.loc[1, "delta_drop_amb_any"] == pytest.approx(0.2 - 0.2)


def test_claim_variants_drop_legacy_cities():
    rows = []
    for city, claim in (("a", 0.1), ("b", 0.3)):
        for arm in ls.NON_PRIOR:
            rows.append({"city": city, "arm": arm, "nmae": 0.2})
        rows.append({"city": city, "arm": "syntofi", "nmae": claim})
    sc = pd.concat([pd.DataFrame(rows).assign(subset=s) for s in ls.SUBSETS])
    per_city, readout = ls.claim_variants(sc, {"a": False, "b": True})
    assert per_city.loc["b", "all"] == pytest.approx(-0.1)
    assert readout["all|all_cities"]["wins"] == 1 and readout["all|drop_legacy_lane"]["n"] == 1
    assert readout["all|drop_legacy_lane"]["wins"] == 1


def test_require_arms_raises_on_absent_arm(tmp_path):
    (tmp_path / "c").mkdir()
    with pytest.raises(FileNotFoundError, match="mlp_prior"):
        ls.require_arms(tmp_path, ["c"], ("mlp_prior",))


def test_legacy_lane_raises_on_city_missing_from_audit(tmp_path, monkeypatch):
    p = tmp_path / "lane_audit.json"
    p.write_text('{"results": [{"city": "a", "status": "ok"}, {"city": "b", "status": "no_cached_response"}]}')
    monkeypatch.setattr(ls, "LANE_AUDIT", p)
    assert ls.legacy_lane(["a", "b"]) == {"a": False, "b": True}
    with pytest.raises(ValueError, match="absent"):
        ls.legacy_lane(["z"])


@pytest.mark.parametrize("column,value,message", [
    ("time", "absent", "timestamp absent"),
    ("sensor", -1, "invalid sensor"),
    ("y_pred", float("nan"), "non-finite"),
])
def test_full_rows_reject_invalid_cells(column, value, message):
    row = dict(seed=0, init_seed=0, time="t1", k=2, sensor=0, y_true=30.0, y_pred=31.0)
    row[column] = value
    with pytest.raises(ValueError, match=message):
        ls.full_rows(pd.DataFrame([row]), "x", _wide())
