"""Fine-tuning on synthetic flows in place of detector data: demand-scenario and segment hold-outs,
with the same fine-tuning code on top."""
import numpy as np
import pandas as pd
import pytest

from syntofi.model import finetune as ml
from syntofi.model.synthetic_finetune_data import (
    SyntheticFinetuneData, scenario_roles, segment_roles)

N, T = 120, 25


def _graph():
    rng = np.random.default_rng(3)
    nodes = pd.DataFrame({
        "node_idx": np.arange(N), "osm_edge_id": [f"e{i}" for i in range(N)],
        "road_type": np.array(["primary", "secondary", "residential"])[np.arange(N) % 3],
        "num_lanes": 1 + np.arange(N) % 2, "speed": 10.0 + np.arange(N) % 5, "length": 50.0 + np.arange(N),
        "chord_bearing_deg": rng.uniform(0, 360, N), "lat": 47 + 0.001 * np.arange(N),
        "lon": 8 + 0.001 * np.arange(N)})
    src = np.concatenate([np.arange(N - 1), np.arange(N - 2)])
    dst = np.concatenate([np.arange(1, N), np.arange(2, N)])
    return nodes, pd.DataFrame({"source_node_idx": src, "target_node_idx": dst}), "osm_edge_id"


def _flows(drop_node=None):
    rng = np.random.default_rng(4)
    rows = [(e, n, float(rng.gamma(2.0, 100.0))) for e in range(T) for n in range(N) if n != drop_node]
    return pd.DataFrame(rows, columns=["episode", "node_idx", "flow"])


@pytest.fixture(scope="module")
def data():
    return SyntheticFinetuneData("toy_20km", graph=_graph(), flows=_flows(drop_node=7))


def test_scenarios_split_60_20_20_and_are_deterministic():
    r = scenario_roles(25)
    assert [int((r == k).sum()) for k in ("train", "val", "test")] == [15, 5, 5]
    assert (r == scenario_roles(25)).all()
    with pytest.raises(ValueError, match="cannot fill"):
        scenario_roles(4)


def test_segment_roles_are_a_20_10_70_partition_with_every_segment_tested_once(data):
    cls = data.road_class[data.sensor_node]
    n = len(data.sensor_ids)
    seen = np.concatenate([data.roles[i]["test"] for i in range(5)])
    assert sorted(seen.tolist()) == list(range(n))                     # one partition, rotated
    for r in data.roles.values():
        assert not set(r["test"]) & set(r["val"]) and not set(r["test"]) & set(r["train"])
        assert not set(r["val"]) & set(r["train"])
        assert len(r["test"]) + len(r["val"]) + len(r["train"]) == n
        assert abs(len(r["test"]) / n - 0.20) < 0.04 and abs(len(r["val"]) / n - 0.10) < 0.04
    assert segment_roles.__name__ and cls.size == n


def test_segments_without_a_flow_in_every_scenario_are_dropped_and_counted(data):
    assert data.n_dropped == 1 and 7 not in data.sensor_node.tolist()
    assert data.F.shape == (T, N - 1) and np.isfinite(data.F).all()
    assert data.sow_size == 1 and (data.cal == 0).all()


def test_finetuning_runs_on_scenarios_and_scores_test_segments_on_test_scenarios(data, tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "OUT", tmp_path)
    monkeypatch.setattr(ml, "N_VAL_TIMES", 4)
    monkeypatch.setattr(ml, "N_TEST_TIMES", 4)
    split = ml.build_split(data, seed=7)
    assert split["ks"][0] == 0 and split["ks"][1] == max(len(r["train"]) for r in data.roles.values())
    assert set(split["test_times"]) <= set(data.times[data.slots["test"]])
    tr = ml.Finetuner(data, split, 0, "gnn", hidden=16, num_layers=2, steps=3, val_every=3,
                              n_owned=10, calendar=True, history=True, anchor="ratio")
    assert 5 <= len(tr.owned) <= 10 and set(tr.owned) <= set(data.roles[0]["train"])   # class-stratified rounding
    tr.fit(tmp_path / "curve.jsonl")
    preds = tr.test_preds()
    assert set(preds["time"]) <= set(split["test_times"])
    assert set(preds["sensor"]) <= set(data.roles[0]["test"])
    assert np.isfinite(tr._nmae())


def test_level_zero_scores_a_prior_with_no_detectors(data, tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "OUT", tmp_path)
    monkeypatch.setattr(ml, "N_VAL_TIMES", 4)
    monkeypatch.setattr(ml, "N_TEST_TIMES", 4)
    split = ml.build_split(data, seed=7)
    assert len(data.owned_sensors(0, 0)) == 0
    tr = ml.Finetuner(data, split, 0, "gnn", hidden=16, num_layers=2, steps=0, n_owned=0,
                              calendar=True, history=True, anchor="ratio")
    assert len(tr.owned) == 0
    assert len(tr.test_preds()) > 0
