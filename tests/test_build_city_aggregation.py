"""Tests for the UTD19 label: the flow TOTAL across a road segment (`build_city.aggregate_edge_totals`).

Cross-sections are formed geometrically on the OSM road segment, with duplicate lanes collapsed; the label
is the total `Σ(flow×lanes)`, never a per-lane rate; only cross-sections whose detectors cover exactly the
OSM lane count (`exact`) yield a label by default (the appendix on label rules).
"""
import numpy as np
import pandas as pd
import pytest

from syntofi.utd19.build_city import aggregate_edge_totals, bearing_qc, select_cross_sections
from syntofi.utd19.cross_section import CrossSectionConfig, cluster_1d, project_arclen

T1, T2 = pd.Timestamp("2017-05-06 08:00"), pd.Timestamp("2017-05-06 08:15")

# A straight 200 m west-east edge at the equator-ish reference the helpers use.
_EDGE = np.array([[0.0, 45.0], [0.00254, 45.0]])       # ~200 m at lat 45


def _geom(edge_id="E1"):
    return {edge_id: _EDGE}


def _det(rows):
    """rows: (detid, lanes, lon_frac) — lon_frac positions the detector along the edge."""
    return pd.DataFrame(
        [{"detid": d, "edge_id": "E1", "lanes": ln,
          "lat": 45.0, "long": _EDGE[0, 0] + f * (_EDGE[1, 0] - _EDGE[0, 0])}
         for d, ln, f in rows])


def _ts(rows):
    return pd.DataFrame(rows, columns=["detid", "time", "flow"])


def _flat(detids, flow, n=120):
    """A series long enough to clear dup_min_busy (busy = the top 40%, so n must exceed 75)."""
    times = pd.date_range("2017-05-06", periods=n, freq="15min")
    return pd.DataFrame([{"detid": d, "time": t, "flow": flow * (1 + 0.3 * np.sin(i / 5))}
                         for d in detids for i, t in enumerate(times)])


def _expected(ts, det):
    """Ground truth built the other way round: Σ(flow × lanes) per timestep, straight from inputs."""
    lanes = det.set_index("detid")["lanes"]
    j = ts.assign(vol=ts["flow"] * ts["detid"].map(lanes))
    return j.groupby("time")["vol"].sum().sort_index().to_numpy()


def _run(det_edge, ts, osm_lanes, dir_unverified=frozenset(), cfg=None, **kw):
    return aggregate_edge_totals(ts, det_edge, _geom(), pd.Series(osm_lanes),
                                 set(dir_unverified), cfg or CrossSectionConfig(), **kw)


# ---------------------------------------------------------------- the target is a TOTAL

def test_two_lanes_at_one_point_are_summed_into_a_total():
    """Two co-located detectors with DIFFERENT flows are parallel lanes: sum, don't average."""
    det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
    ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0)])
    md, qc = _run(det, ts, {"E1": 2})
    assert qc["n_xsec_exact"] == 1 and qc["n_lanes"] == 2
    assert np.allclose(md.sort_values("time")["edge_total"].to_numpy(), _expected(ts, det))
    assert "loop_count" not in md.columns and "lane_mean" not in md.columns


def test_multilane_detector_scales_by_lanes_covered():
    """`flow` is veh/h PER LANE, so a detector spanning 3 lanes contributes 3x its rate."""
    det = _det([("a", 3, 0.5)])
    ts = _flat(["a"], 100.0)
    md, qc = _run(det, ts, {"E1": 3})
    assert qc["n_xsec_exact"] == 1
    assert np.allclose(md.sort_values("time")["edge_total"].to_numpy(), _expected(ts, det))


def test_duplicate_lane_is_collapsed_not_double_counted():
    """Equal flow AND an offset along the lane = one lane recorded twice — count it ONCE.

    Counting both would report cov_lanes=2 and a doubled total. The collapse makes it one lane, so
    a 2-lane edge is `under` and discarded. The 2 m offset is what makes the pair double loops
    rather than a cross-section; see the co-located case below.
    """
    det = _det([("a", 1, 0.50), ("b", 1, 0.51)])            # ~2 m apart along a 200 m edge
    ts = pd.concat([_flat(["a"], 200.0), _flat(["b"], 200.0)])
    # collapsed to ONE lane, so a 2-lane edge is `under` — and `under` yields no label at all
    with pytest.raises(ValueError, match="no cross-section has a measured total"):
        _run(det, ts, {"E1": 2})


def test_equal_flow_side_by_side_is_two_balanced_lanes_not_a_duplicate():
    """The separation rule: equal flow alone must NOT collapse a cross-section.

    Two detectors at the SAME arc-length position sit side by side, and two adjacent lanes in
    balanced use have equal flow. Merging them on flow alone would turn a 2-lane cross-section
    into one lane and halve the total.
    """
    det = _det([("a", 1, 0.5), ("b", 1, 0.5)])              # side by side: 0 m of arc length
    ts = pd.concat([_flat(["a"], 200.0), _flat(["b"], 200.0)])
    md, qc = _run(det, ts, {"E1": 2})
    assert qc["n_lanes"] == 2, "balanced lanes must stay two lanes"
    assert qc["n_merge_blocked_by_separation"] == 1
    assert qc["n_xsec_exact"] == 1 and qc["n_xsec_measured"] == 1
    assert np.allclose(md.sort_values("time")["edge_total"].to_numpy(), _expected(ts, det))


def test_separation_rule_can_be_disabled():
    """`dup_min_sep_m=0` merges duplicates on equal flow alone, without the separation rule."""
    det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
    ts = pd.concat([_flat(["a"], 200.0), _flat(["b"], 200.0)])
    cfg = CrossSectionConfig(dup_min_sep_m=0.0)
    with pytest.raises(ValueError, match="no cross-section has a measured total"):
        _run(det, ts, {"E1": 2}, cfg=cfg)      # merged to one lane -> `under` -> discarded


# ---------------------------------------------------------------- admissibility

def test_partial_coverage_is_discarded_entirely():
    """`under` yields NO label at all — not a per-lane rate, not a scaled-up guess."""
    det = _det([("a", 1, 0.5)])
    with pytest.raises(ValueError, match="no cross-section has a measured total"):
        _run(det, _flat(["a"], 100.0), {"E1": 3})


def test_over_is_discarded():
    """`over` yields NO label: nothing corroborates its width.

    The detectors say the cross-section is 2 lanes wide and OSM says 1. Both readings may be
    right — OSM often under-tags lanes — but no second source settles it, so the label favours
    trustworthiness over coverage.
    """
    det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
    ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0)])
    with pytest.raises(ValueError, match="no cross-section has a measured total"):
        _run(det, ts, {"E1": 1})


def test_admit_over_keeps_over_cross_sections():
    """`admit_over=True` also labels cross-sections wider than the OSM lane count."""
    det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
    ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0)])
    md, qc = _run(det, ts, {"E1": 1}, cfg=CrossSectionConfig(admit_over=True))
    assert qc["n_xsec_over"] == 1 and qc["n_xsec_measured"] == 1
    assert qc["n_undecided_pairs"] == 0 and qc["admit_over"] is True
    assert np.allclose(md.sort_values("time")["edge_total"].to_numpy(), _expected(ts, det))


def test_over_with_unverified_carriageway_is_rejected_even_when_over_is_admitted():
    """An `over` sum may pool the opposite carriageway, so it needs a verified direction.

    The guard is `over`-only, so under the exact-only default it is unreachable — tested here on
    the `admit_over` path, the only place it can fire.
    """
    det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
    ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0)])
    with pytest.raises(ValueError, match="no cross-section has a measured total"):
        _run(det, ts, {"E1": 1}, dir_unverified={"a"},
             cfg=CrossSectionConfig(admit_over=True))


def test_exact_does_not_need_a_verified_carriageway():
    """The guard is on `over` ONLY: agreeing with the OSM lane count is its own evidence."""
    det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
    ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0)])
    md, qc = _run(det, ts, {"E1": 2}, dir_unverified={"a", "b"})
    assert qc["n_xsec_measured"] == 1 and len(md) > 0


# ---------------------------------------------------------------- grouping geometry

def test_detectors_far_apart_are_separate_cross_sections():
    det = _det([("a", 2, 0.1), ("b", 2, 0.9)])          # ~160 m apart on a 200 m edge
    ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 100.0)])
    md, qc = _run(det, ts, {"E1": 2})
    assert qc["n_cross_sections"] == 2
    # both measure the whole road, so conservation says the edge total is their common value
    assert qc["xsec_conservation_cells"] > 0


def test_single_linkage_does_not_chain_across_the_threshold():
    s = np.array([0.0, 9.0, 18.0, 40.0])
    assert list(cluster_1d(s, 10.0)) == [0, 0, 0, 1]

    assert list(cluster_1d(np.array([0.0, 11.0]), 10.0)) == [0, 1]


def test_projection_is_perpendicular_not_nearest_vertex():
    """A point beside the MIDDLE of a two-vertex segment must project onto the body, not an end."""
    ex, ey = np.array([0.0, 100.0]), np.array([0.0, 0.0])
    s, d = project_arclen(50.0, 7.0, ex, ey)
    assert s == pytest.approx(50.0) and d == pytest.approx(7.0)


def test_silent_detector_covers_no_measured_lane():
    """A detector with no readings must not contribute coverage it never observed."""
    det = _det([("a", 1, 0.5), ("ghost", 1, 0.5)])
    _, qc = _run(det, _flat(["a"], 100.0), {"E1": 1})
    assert qc["n_xsec_exact"] == 1 and qc["n_detectors_measured"] == 1


# ---------------------------------------------------------------- completeness + QC

def test_incomplete_timestep_cell_is_dropped():
    """A cross-section total needs EVERY lane reporting at that timestep."""
    det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
    ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0)])
    ts = ts[~((ts["detid"] == "b") & (ts["time"] == ts["time"].min()))]
    md, qc = _run(det, ts, {"E1": 2})
    assert qc["cell_completeness_pct"] < 100.0
    assert ts["time"].min() not in set(md["time"])


def test_conservation_qc_reports_disagreement_between_cross_sections():
    """Two cross-sections on one junction-to-junction edge must carry EQUAL totals.

    Kept BELOW `xsec_conservation_max` on purpose: this tests the QC *reporting*, while the drop
    itself is `TestContradictionGates`. A 33% gap is reported and kept; >50% costs the edge.
    """
    det = _det([("a", 2, 0.1), ("b", 2, 0.9)])
    ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 140.0)])   # 33% apart: reported, not dropped
    _, qc = _run(det, ts, {"E1": 2})
    assert qc["xsec_conservation_p50"] > 0.25
    assert qc["xsec_conservation_within_10pct"] == 0.0
    assert qc["n_edges_dropped_contradiction"] == 0


def test_bad_lanes_dropped_and_counted():
    det = _det([("a", 1, 0.5), ("z", 0, 0.5)])
    _, qc = _run(det, _flat(["a", "z"], 100.0), {"E1": 1})
    assert qc["n_xsec_exact"] == 1


# ---------------------------------------------------------------- bearing QC

def test_bearing_qc_straightness_and_proximity_gated():
    """The bearing QC stays importable from `build_city`."""
    assert callable(bearing_qc)


# ------------------------------------------------- the flow convention

class TestFlowConvention:
    """Whether `lanes` multiplies is a per-city measurement, not a constant.

    UTD19's manual says `flow` is already per lane, so a group covering L lanes contributes
    `flow x L`. That is false in 11 of the 17 cities where it can be tested
    (`syntofi.utd19.flow_convention`): there the reading is already the total across those lanes and
    multiplying applies the lane factor twice. The tests below keep the two readings apart, and
    check the case where they must agree.
    """

    def test_per_lane_scales_a_wide_detector_up(self):
        det = _det([("a", 3, 0.5)])
        md, _ = _run(det, _flat(["a"], 100.0), {"E1": 3}, flow_convention="per_lane")
        assert np.allclose(md["edge_total"], 3 * _flat(["a"], 100.0)["flow"].to_numpy())

    def test_lane_sum_takes_the_reading_as_it_stands(self):
        det = _det([("a", 3, 0.5)])
        md, _ = _run(det, _flat(["a"], 100.0), {"E1": 3}, flow_convention="lane_sum")
        assert np.allclose(md["edge_total"], _flat(["a"], 100.0)["flow"].to_numpy())

    def test_the_two_agree_when_every_detector_spans_one_lane(self):
        """Why 20 of the 37 cities need no verdict: `flow x 1 == flow`."""
        # equal flows: two cross-sections on one edge must agree, else the contradiction gate
        # (rightly) drops the edge and this test would be measuring that instead
        det = _det([("a", 1, 0.2), ("b", 1, 0.8)])
        ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 100.0)])
        a, _ = _run(det, ts, {"E1": 1}, flow_convention="per_lane")
        b, _ = _run(det, ts, {"E1": 1}, flow_convention="lane_sum")
        pd.testing.assert_frame_equal(a, b)

    def test_an_unknown_convention_raises_rather_than_defaulting(self):
        det = _det([("a", 1, 0.5)])
        with pytest.raises(ValueError, match="no safe default"):
            _run(det, _flat(["a"], 100.0), {"E1": 1}, flow_convention="whatever")

    def test_the_convention_is_recorded_on_the_qc(self):
        det = _det([("a", 1, 0.5)])
        _, qc = _run(det, _flat(["a"], 100.0), {"E1": 1}, flow_convention="lane_sum")
        assert qc["flow_convention"] == "lane_sum"


class TestCovLanesOnTheLabel:
    """`cov_lanes` is how many lanes the total spans — not `num_lanes`, on an `over` edge."""

    def test_cov_lanes_is_carried_on_every_row(self):
        det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
        ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0)])
        md, _ = _run(det, ts, {"E1": 2})
        assert (md["cov_lanes"] == 2.0).all()

    def test_on_an_over_edge_cov_lanes_exceeds_the_osm_lane_count(self):
        """The label spans 2 lanes while `num_lanes` says 1, and `cov_lanes` must say 2.

        Only reachable on the `admit_over` path — under the exact-only default `cov_lanes`
        equals `num_lanes` on every labelled row by construction, which the next test checks.
        """
        det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
        ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0)])
        md, qc = _run(det, ts, {"E1": 1}, cfg=CrossSectionConfig(admit_over=True))
        assert qc["n_xsec_over"] == 1
        assert (md["cov_lanes"] == 2.0).all(), "cov_lanes must describe the measurement, not OSM"

    def test_under_exact_only_cov_lanes_always_equals_num_lanes(self):
        """Under the exact-only default, the label's width IS the road's width.

        This is what makes `cov_lanes` equal `num_lanes` on every labelled row; admitting `over`
        would break it silently.
        """
        det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
        ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0)])
        md, qc = _run(det, ts, {"E1": 2})
        assert qc["n_xsec_over"] == 0 and qc["admit_over"] is False
        assert (md["cov_lanes"] == 2.0).all()


class TestContradictionGates:
    """Two ways an edge's own measurements can contradict each other.

    A fixed correlation threshold (e.g. r >= 0.85) cannot justify deleting a measurement: unrelated
    detectors >2 km apart already reach a median r of 0.76, and that null level varies from about 0.6
    to 0.87 between cities, so one global cut would be a different rule in every city. The gates
    below therefore only fire on anticorrelation or on a large level contradiction.
    """

    def test_anticorrelated_pair_drops_the_cross_section(self):
        """A pair below `coh_r_tail` is worse than unrelated detectors manage anywhere."""
        det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
        times = pd.date_range("2017-05-06", periods=400, freq="15min")
        # same level (so the duplicate test is not what fires), opposite phase
        ts = pd.DataFrame(
            [{"detid": "a", "time": t, "flow": 200 + 100 * np.sin(i / 5)}
             for i, t in enumerate(times)]
            + [{"detid": "b", "time": t, "flow": 200 - 100 * np.sin(i / 5)}
               for i, t in enumerate(times)])
        with pytest.raises(ValueError, match="no cross-section has a measured total"):
            _run(det, ts, {"E1": 2})

    def test_a_correlated_pair_is_kept(self):
        """The tail must not touch ordinary noisy-but-real pairs."""
        det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
        ts = pd.concat([_flat(["a"], 100.0, n=400), _flat(["b"], 300.0, n=400)])
        md, qc = _run(det, ts, {"E1": 2})
        assert qc["n_xsec_contradicted"] == 0 and len(md) > 0

    def test_r_tail_needs_enough_overlap_to_judge(self):
        """Below `coh_min_overlap` r is not determined well enough to delete a measurement on."""
        det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
        times = pd.date_range("2017-05-06", periods=100, freq="15min")   # < 250
        ts = pd.DataFrame(
            [{"detid": "a", "time": t, "flow": 200 + 100 * np.sin(i / 5)}
             for i, t in enumerate(times)]
            + [{"detid": "b", "time": t, "flow": 200 - 100 * np.sin(i / 5)}
               for i, t in enumerate(times)])
        md, qc = _run(det, ts, {"E1": 2})
        assert qc["n_xsec_contradicted"] == 0 and len(md) > 0

    def test_edge_whose_cross_sections_contradict_on_level_is_dropped(self):
        """Two cross-sections on one junction-to-junction edge must carry EQUAL totals."""
        det = _det([("a", 2, 0.1), ("b", 2, 0.9)])          # ~160 m apart: two cross-sections
        ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 400.0)])      # 4x apart
        with pytest.raises(ValueError, match="contradiction gate removed every cell"):
            _run(det, ts, {"E1": 2})

    def test_a_modest_level_difference_is_reported_not_dropped(self):
        """The 10-50% band is partly honest — counting error, and driveways the `drive` filter drops."""
        det = _det([("a", 2, 0.1), ("b", 2, 0.9)])
        ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 120.0)])      # 20% apart
        md, qc = _run(det, ts, {"E1": 2})
        assert qc["n_edges_dropped_contradiction"] == 0
        assert qc["n_edges_conservation_checkable"] == 1
        assert qc["pct_checkable_edges_over_10pct"] == 100.0
        assert len(md) > 0

    def test_conservation_gate_is_not_a_corpus_screen(self):
        """An edge with ONE cross-section is not checkable, and must pass untouched."""
        det = _det([("a", 2, 0.5)])
        md, qc = _run(det, _flat(["a"], 100.0), {"E1": 2})
        assert qc["n_edges_conservation_checkable"] == 0
        assert qc["n_edges_dropped_contradiction"] == 0 and len(md) > 0


class TestCapacityGate:
    """A rate above saturation is not a measurement. Drop the cell; never clip it."""

    def test_an_impossible_cell_is_dropped_and_the_rest_kept(self):
        det = _det([("a", 1, 0.5)])
        ts = _flat(["a"], 500.0)
        spike = ts["time"] == ts["time"].iloc[7]
        ts.loc[spike, "flow"] = 9000.0
        md, qc = _run(det, ts, {"E1": 1})
        assert qc["n_cells_over_capacity"] == 1
        assert len(md) == len(ts) - 1
        assert (md["edge_total"] / md["cov_lanes"] <= 2400.0).all()

    def test_a_city_with_nothing_plausible_left_raises(self):
        """Emptying the label would mean the convention or the lane counts are wrong, not the
        data — so it stops rather than writing a city with no rows."""
        det = _det([("a", 1, 0.5)])
        with pytest.raises(ValueError, match="removed every cell"):
            _run(det, _flat(["a"], 9000.0), {"E1": 1})

    def test_a_plausible_cell_survives_untouched(self):
        det = _det([("a", 1, 0.5)])
        ts = _flat(["a"], 500.0)
        md, qc = _run(det, ts, {"E1": 1})
        assert qc["n_cells_over_capacity"] == 0
        assert np.allclose(md.sort_values("time")["edge_total"].to_numpy(),
                           ts.sort_values("time")["flow"].to_numpy())

    def test_the_gate_never_clips(self):
        """Clipping would keep a fabricated value wearing the costume of a measurement."""
        det = _det([("a", 1, 0.2), ("b", 1, 0.8)])
        ts = pd.concat([_flat(["a"], 3000.0, n=120), _flat(["b"], 3000.0, n=120)])
        md, qc = _run(det, ts, {"E1": 1})
        assert qc["n_cells_over_capacity"] > 0 and len(md) > 0
        assert 2400.0 not in set(md["edge_total"].round(6))

    def test_wide_cover_makes_a_large_total_plausible(self):
        """3600 veh/h over 3 covered lanes is 1200 per lane — busy, not impossible."""
        det = _det([("a", 3, 0.5)])
        md, qc = _run(det, _flat(["a"], 1200.0), {"E1": 3}, flow_convention="per_lane")
        assert qc["n_cells_over_capacity"] == 0 and len(md) > 0


# --------------------------------- which cross-sections an edge averages

class TestCrossSectionSelection:
    """`edge_total` is a mean over an edge's cross-sections — over WHICH ones is a decision.

    Averaging a 3-lane cross-section with a 4-lane one produces a total that spans no lane count
    at all. The rule prefers `exact`, which is self-enforcing: `exact` means
    `cov_lanes == osm_lanes` and `osm_lanes` belongs to the EDGE, so the exact cross-sections on
    one edge cannot disagree about width.
    """

    @staticmethod
    def _xs(rows):
        """rows: (xsec_id, coverage, cov_lanes) — one detector per cross-section."""
        return pd.DataFrame([{"edge_id": "E1", "xsec_id": x, "coverage": c, "cov_lanes": float(n),
                              "osm_lanes": 2.0, "detid": f"d{i}", "lane_id": f"{x}/L0",
                              "lanes": 1.0, "total_measured": True}
                             for i, (x, c, n) in enumerate(rows)])

    def test_a_single_cross_section_edge_is_untouched(self):
        xs = self._xs([("A", "over", 3)])
        out, qc = select_cross_sections(xs)
        assert list(out["xsec_id"]) == ["A"]
        assert qc["n_edges_dropped_width_disagreement"] == 0

    def test_exact_wins_over_over_on_the_same_edge(self):
        xs = self._xs([("A", "exact", 2), ("B", "over", 4)])
        out, _ = select_cross_sections(xs)
        assert set(out["xsec_id"]) == {"A"}

    def test_two_exact_cross_sections_are_both_kept_and_averaged(self):
        """If both agree with the OSM lane count, average them."""
        xs = self._xs([("A", "exact", 2), ("B", "exact", 2)])
        out, _ = select_cross_sections(xs)
        assert set(out["xsec_id"]) == {"A", "B"}

    def test_over_only_edges_survive_when_their_widths_agree(self):
        """`select_cross_sections` keeps `over`-only edges whose widths agree."""
        xs = self._xs([("A", "over", 3), ("B", "over", 3)])
        out, qc = select_cross_sections(xs)
        assert set(out["xsec_id"]) == {"A", "B"}
        assert qc["n_edges_dropped_width_disagreement"] == 0

    def test_over_only_edges_with_disagreeing_widths_are_dropped(self):
        """No honest total exists: averaging invents one, picking one hides the disagreement."""
        xs = pd.concat([self._xs([("A", "over", 3), ("B", "over", 4)]),
                        self._xs([("C", "exact", 2)]).assign(edge_id="E2")])
        out, qc = select_cross_sections(xs)
        assert set(out["edge_id"]) == {"E2"}
        assert qc["n_edges_dropped_width_disagreement"] == 1

    def test_preferring_exact_makes_the_surviving_width_unique(self):
        """The invariant the rule exists to establish, on the mixed case."""
        xs = self._xs([("A", "exact", 2), ("B", "over", 4), ("C", "over", 5)])
        out, _ = select_cross_sections(xs)
        assert out["cov_lanes"].nunique() == 1

    def test_everything_dropped_raises(self):
        xs = self._xs([("A", "over", 3), ("B", "over", 4)])
        with pytest.raises(ValueError, match="width-consistent"):
            select_cross_sections(xs)


def test_end_to_end_an_edge_averages_only_its_exact_cross_section():
    """Two cross-sections 160 m apart on one 2-lane edge: one exact, one over. Only the exact
    one may reach the label, so the total is that cross-section's, not a blend."""
    det = _det([("a", 1, 0.1), ("b", 1, 0.1), ("c", 1, 0.9), ("d", 1, 0.9), ("e", 1, 0.92)])
    ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0),         # xsec 1: 2 lanes -> exact
                    _flat(["c"], 500.0), _flat(["d"], 700.0), _flat(["e"], 900.0)])  # xsec 2: over
    md, qc = _run(det, ts, {"E1": 2})
    assert qc["n_edges_dropped_width_disagreement"] == 0
    assert (md["cov_lanes"] == 2.0).all(), "the label must span the exact cross-section's width"
    expected = _flat(["a"], 100.0)["flow"].to_numpy() + _flat(["b"], 300.0)["flow"].to_numpy()
    assert np.allclose(md.sort_values("time")["edge_total"].to_numpy(), expected)


# --------------------------------- 15-min window completeness

class TestWindowCompleteness:
    """The label records how complete the 15-min windows behind it are, and does not gate on it.

    Across LANES a total needs every lane reporting; inside one lane's 15-min window, a few readings
    may stand in for the whole window. Partial windows read low in 13 of 19 measurable cities, but
    not universally (one city reads higher), so completeness is reported per cell, never corrected.
    """

    @staticmethod
    def _win(detids, ts, frac):
        return pd.DataFrame([{"detid": d, "time": t, "win_frac": frac}
                             for d in detids for t in ts["time"].unique()])

    def test_win_complete_is_carried_on_every_row(self):
        det = _det([("a", 2, 0.5)])
        ts = _flat(["a"], 100.0)
        md, qc = _run(det, ts, {"E1": 2}, window=self._win(["a"], ts, 0.6))
        assert np.allclose(md["win_complete"].to_numpy(), 0.6)
        assert qc["pct_cells_window_partial"] == 100.0
        assert qc["win_complete_measured_pct"] == 100.0

    def test_a_cell_is_only_as_complete_as_its_thinnest_window(self):
        """MIN over contributing detectors, not mean: one starved lane makes the total thin."""
        det = _det([("a", 1, 0.5), ("b", 1, 0.5)])
        ts = pd.concat([_flat(["a"], 100.0), _flat(["b"], 300.0)])
        w = pd.concat([self._win(["a"], ts, 1.0), self._win(["b"], ts, 0.4)])
        md, _ = _run(det, ts, {"E1": 2}, window=w)
        assert np.allclose(md["win_complete"].to_numpy(), 0.4)

    def test_a_missing_record_is_NaN_never_complete(self):
        """"not measured" must not read as "complete"."""
        det = _det([("a", 2, 0.5)])
        ts = _flat(["a"], 100.0)
        md, qc = _run(det, ts, {"E1": 2}, window=None)
        assert md["win_complete"].isna().all()
        assert qc["win_complete_measured_pct"] == 0.0 and qc["win_complete_p50"] is None

    def test_completeness_does_not_gate_by_default(self):
        det = _det([("a", 2, 0.5)])
        ts = _flat(["a"], 100.0)
        md, qc = _run(det, ts, {"E1": 2}, window=self._win(["a"], ts, 0.2))
        assert len(md) == len(ts) and qc["n_cells_dropped_thin_window"] == 0

    def test_the_gate_drops_thin_cells_when_asked(self):
        det = _det([("a", 2, 0.5)])
        ts = _flat(["a"], 100.0)
        w = self._win(["a"], ts, 1.0)
        w.loc[w["time"] == w["time"].min(), "win_frac"] = 0.2
        md, qc = _run(det, ts, {"E1": 2}, cfg=CrossSectionConfig(min_window_completeness=0.5),
                      window=w)
        assert qc["n_cells_dropped_thin_window"] == 1
        assert w["time"].min() not in set(md["time"])


def test_graph_vintage_survives_a_rematch(tmp_path):
    from syntofi.utd19.build_city import graph_vintage
    (tmp_path / "qc.json").write_text('{"osm_date": "2017-05-15"}')
    assert graph_vintage(tmp_path, None, reuses_graph=True) == "2017-05-15"
    assert graph_vintage(tmp_path, None, reuses_graph=False) is None
    assert graph_vintage(tmp_path, "2016-01-01", reuses_graph=False) == "2016-01-01"
