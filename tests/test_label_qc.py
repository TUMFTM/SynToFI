"""Tests for the three label-level consistency checks (`syntofi.utd19.label_qc`).

These are diagnostics, so the thing to check is that they cannot report health they have not
measured: an undefined check must say "undefined" rather than "fine", and each must actually fire
on the defect it claims to detect.
"""
import numpy as np
import pandas as pd
import pytest

from syntofi.utd19.label_qc import (LabelQcConfig, class_levels, junction_conservation,
                                temporal_continuity)

CFG = LabelQcConfig()


def _md(rows, cov=1.0, road="residential"):
    """rows: (edge_id, hour_offset, flow)."""
    t0 = pd.Timestamp("2017-05-06 00:00")
    return pd.DataFrame([{"edge_id": e, "time": t0 + pd.Timedelta(minutes=15 * h),
                          "edge_total": f, "cov_lanes": cov, "road_type": road}
                         for e, h, f in rows])


# ----------------------------------------------------------------------
# junction conservation
# ----------------------------------------------------------------------

def _junction(in_edges, out_edges, jid=1):
    """A dual-graph junction: every (in, out) pair is a turn edge."""
    nodes, rows = {}, []
    for i, e in enumerate(in_edges + out_edges):
        nodes[i] = e
    n_in = len(in_edges)
    for a in range(n_in):
        for b in range(n_in, n_in + len(out_edges)):
            rows.append({"source_node_idx": a, "target_node_idx": b, "osm_junction_id": jid})
    return pd.DataFrame(rows), nodes


def test_a_conserving_junction_reports_zero_imbalance():
    edges, n2e = _junction(["A", "B"], ["C"])
    md = pd.concat([_md([("A", h, 100.0) for h in range(10)]),
                    _md([("B", h, 200.0) for h in range(10)]),
                    _md([("C", h, 300.0) for h in range(10)])])
    out = junction_conservation(md, edges, n2e, CFG)
    assert out["n_cells"] == 10
    assert out["imbalance_p50"] == pytest.approx(0.0)
    assert out["pct_within_tol"] == 100.0


def test_a_leaking_junction_is_caught():
    edges, n2e = _junction(["A", "B"], ["C"])
    md = pd.concat([_md([("A", h, 100.0) for h in range(10)]),
                    _md([("B", h, 200.0) for h in range(10)]),
                    _md([("C", h, 150.0) for h in range(10)])])
    out = junction_conservation(md, edges, n2e, CFG)
    assert out["imbalance_p50"] == pytest.approx(0.5)
    assert out["pct_within_tol"] == 0.0


def test_a_junction_with_an_unmeasured_arm_is_undefined_not_passing():
    """The failure mode that matters: silently scoring a partial junction as conserved."""
    edges, n2e = _junction(["A", "B"], ["C"])
    md = _md([("A", h, 100.0) for h in range(10)])         # B and C never measured
    out = junction_conservation(md, edges, n2e, CFG)
    assert out["n_junctions_fully_measured"] == 0
    assert out["n_cells"] == 0
    assert out["imbalance_p50"] is None


def test_a_through_junction_is_not_counted_as_evidence():
    """One in, one out is the within-edge check restated; conservation there is arithmetic."""
    edges, n2e = _junction(["A"], ["B"])
    md = pd.concat([_md([("A", h, 100.0) for h in range(10)]),
                    _md([("B", h, 100.0) for h in range(10)])])
    out = junction_conservation(md, edges, n2e, CFG)
    assert out["n_junctions_branching"] == 0 and out["n_cells"] == 0


def test_quiet_cells_are_excluded_so_quantisation_is_not_read_as_a_leak():
    edges, n2e = _junction(["A", "B"], ["C"])
    md = pd.concat([_md([("A", h, 5.0) for h in range(10)]),
                    _md([("B", h, 5.0) for h in range(10)]),
                    _md([("C", h, 4.0) for h in range(10)])])
    assert junction_conservation(md, edges, n2e, CFG)["n_cells"] == 0


# ----------------------------------------------------------------------
# temporal continuity
# ----------------------------------------------------------------------

def test_an_isolated_spike_is_found():
    rows = [("A", h, 100.0) for h in range(50)]
    rows[20] = ("A", 20, 9000.0)
    out = temporal_continuity(_md(rows), CFG)
    assert out["n_spikes"] == 1 and out["n_edges_with_a_spike"] == 1


def test_a_sustained_rise_is_not_a_spike():
    """A rush hour climbs and stays; an instrument glitch returns where it came from."""
    rows = [("A", h, 100.0 if h < 20 else 900.0) for h in range(50)]
    assert temporal_continuity(_md(rows), CFG)["n_spikes"] == 0


def _diurnal(night_flow, day_flow, days=2):
    """Two days, because the 01:00-05:00 window holds only 16 quarter-hours — a single-day city
    can never clear `diurnal_min_obs`, which is why vilnius and frankfurt report no ratio."""
    rows = []
    for d in range(days):
        rows += [("A", d * 96 + h, night_flow) for h in range(4, 20)]     # 01:00-05:00
        rows += [("A", d * 96 + h, day_flow) for h in range(28, 76)]      # 07:00-19:00
    return _md(rows)


def test_an_edge_busier_at_night_is_counted():
    """No threshold needed: more traffic at 03:00 than at 17:00 is broken or mis-assigned."""
    out = temporal_continuity(_diurnal(900.0, 100.0), CFG)
    assert out["n_edges_diurnal_testable"] == 1
    assert out["n_edges_busier_at_night"] == 1
    assert out["diurnal_day_over_night_p50"] < 1.0


def test_a_normal_diurnal_profile_is_clean():
    out = temporal_continuity(_diurnal(50.0, 500.0), CFG)
    assert out["n_edges_busier_at_night"] == 0
    assert out["diurnal_day_over_night_p50"] == pytest.approx(10.0)


def test_an_edge_with_too_few_night_observations_is_not_judged():
    """A one-day city cannot fill the night window, and must not be scored as if it had."""
    assert temporal_continuity(_diurnal(900.0, 100.0, days=1),
                               CFG)["n_edges_diurnal_testable"] == 0


# ----------------------------------------------------------------------
# between-class levels
# ----------------------------------------------------------------------

def test_ordered_classes_score_full_marks():
    rows, n = [], CFG.class_min_edges
    for i in range(n):
        rows += [(f"res{i}", h, 100.0) for h in range(5)]
        rows += [(f"pri{i}", h, 500.0) for h in range(5)]
    md = pd.concat([_md([r for r in rows if r[0].startswith("res")], road="residential"),
                    _md([r for r in rows if r[0].startswith("pri")], road="primary")])
    out = class_levels(md, CFG)
    assert out["pct_class_pairs_ordered"] == 100.0


def test_an_inverted_ordering_is_reported():
    """A corpus where side streets out-carry arterials is not measuring what it thinks."""
    rows, n = [], CFG.class_min_edges
    for i in range(n):
        rows += [(f"res{i}", h, 900.0) for h in range(5)]
        rows += [(f"pri{i}", h, 100.0) for h in range(5)]
    md = pd.concat([_md([r for r in rows if r[0].startswith("res")], road="residential"),
                    _md([r for r in rows if r[0].startswith("pri")], road="primary")])
    assert class_levels(md, CFG)["pct_class_pairs_ordered"] == 0.0


def test_levels_are_per_lane_so_width_does_not_decide_the_order():
    """A 4-lane arterial carrying 4x the total of a 1-lane street carries the SAME per lane."""
    n = CFG.class_min_edges
    res = _md([(f"res{i}", h, 100.0) for i in range(n) for h in range(5)],
              cov=1.0, road="residential")
    pri = _md([(f"pri{i}", h, 400.0) for i in range(n) for h in range(5)],
              cov=4.0, road="primary")
    out = class_levels(pd.concat([res, pri]), CFG)
    med = out["median_veh_h_per_lane_by_class_rank"]
    assert med[0] == pytest.approx(med[3])


def test_a_class_with_too_few_edges_is_not_compared():
    n = CFG.class_min_edges
    res = _md([(f"res{i}", h, 100.0) for i in range(n) for h in range(5)], road="residential")
    pri = _md([("pri0", h, 900.0) for h in range(5)], road="primary")     # 1 edge only
    out = class_levels(pd.concat([res, pri]), CFG)
    assert out["n_class_pairs_compared"] == 0
    assert out["pct_class_pairs_ordered"] is None
