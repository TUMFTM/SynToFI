"""Junction conservation metric on a hand-checkable toy (syntofi/eval/conservation_report.py)."""
import numpy as np
import pandas as pd
import pytest

from syntofi.eval.conservation_report import incidence, junction_hops, violation

#: Junction 7: segments 0, 1 in → 2, 3 out (4 turns). Junction 8 is a dead end and must be ignored.
EDGES = pd.DataFrame({"source_node_idx": [0, 0, 1, 1, 2], "target_node_idx": [2, 3, 2, 3, 4],
                      "osm_junction_id": [7, 7, 7, 7, 8],
                      "osm_junction_type": ["priority"] * 4 + ["dead_end"]})


def test_conserving_flows_score_zero():
    b_in, b_out = incidence(EDGES, 5)
    assert b_in.shape == (1, 5)
    out = violation(b_in, b_out, np.array([300.0, 100.0, 250.0, 150.0, 999.0]))
    assert out == {"cvr": 0.0, "n_junctions": 1, "share_viol": 0.0}


def test_known_imbalance():
    b_in, b_out = incidence(EDGES, 5)
    # in = 400, out = 300 → |gap| 100 over throughput 350; 100 > 10 % of 400 → violated
    out = violation(b_in, b_out, np.array([300.0, 100.0, 200.0, 100.0, 0.0]))
    assert out["cvr"] == pytest.approx(100 / 350)
    assert out["share_viol"] == 1.0


def test_scale_free():
    b_in, b_out = incidence(EDGES, 5)
    y = np.array([300.0, 100.0, 200.0, 100.0, 0.0])
    assert violation(b_in, b_out, 3 * y)["cvr"] == pytest.approx(violation(b_in, b_out, y)["cvr"])


def test_junction_hops_takes_nearest_incident_segment():
    b_in, b_out = incidence(EDGES, 5)
    assert junction_hops(b_in, b_out, np.array([5.0, 4.0, 2.0, 9.0, 0.0])).tolist() == [2.0]
