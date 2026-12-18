"""Tests for matching UTD19 detectors to directed OSM road segments (`syntofi.utd19.detector_edge_match`).

Reads the built graphs of two UTD19 cities; skipped where they are absent (see conftest.py)."""
import pytest

from syntofi.utd19.detector_edge_match import (
    EdgeMatchConfig,
    angular_diff_deg,
    load_detectors,
    match_detectors,
    summarize,
)
from syntofi.utils.city_paths import city_dir as _resolve


class TestAngularDiff:
    @pytest.mark.parametrize("a,b,want", [
        (0, 0, 0), (10, 350, 20), (350, 10, 20), (0, 180, 180), (90, 270, 180), (45, 135, 90),
    ])
    def test_directed_wraparound(self, a, b, want):
        assert angular_diff_deg(a, b) == pytest.approx(want)

    def test_opposite_carriageway_is_maximally_far_not_zero(self):
        """A mod-180 comparison would call these identical, yet a two-way street's two directed
        segments share geometry and must be told apart by direction."""
        assert angular_diff_deg(0, 180) == pytest.approx(180)

    def test_never_exceeds_180(self):
        for a in range(0, 360, 7):
            for b in range(0, 360, 11):
                assert 0 <= angular_diff_deg(a, b) <= 180


class TestConfig:
    @pytest.mark.parametrize("field", ["cand_radius_m", "angle_max_deg", "densify_step_m"])
    def test_non_positive_rejected(self, field):
        with pytest.raises(ValueError, match=field):
            EdgeMatchConfig(**{field: 0.0})

    def test_angle_gate_of_180_is_rejected(self):
        with pytest.raises(ValueError, match="angle_max_deg"):
            EdgeMatchConfig(angle_max_deg=180.0)

    def test_defaults(self):
        cfg = EdgeMatchConfig()
        assert cfg.cand_radius_m == 20.0
        assert cfg.angle_max_deg == 60.0


class TestMatch:
    CITY = ("madrid", str(_resolve("madrid_2017_core")))

    @pytest.fixture(scope="class")
    def matched(self):
        from pathlib import Path
        return match_detectors(self.CITY[0], Path(self.CITY[1]), EdgeMatchConfig())

    def test_one_row_per_detector(self, matched):
        assert len(matched) == len(load_detectors(self.CITY[0]))

    def test_unmatched_rows_carry_no_edge_and_a_reason(self, matched):
        """A detector that could not be placed must not look placed."""
        bad = matched[matched["edge_id"].isna()]
        assert bad["node_idx"].isna().all()
        assert bad["reason"].notna().all()

    def test_matched_rows_are_close_and_aligned(self, matched):
        ok = matched[matched["edge_id"].notna()]
        assert (ok["dist_m"] <= EdgeMatchConfig().cand_radius_m).all()
        aligned = ok["angle_deg"].dropna()
        assert (aligned <= EdgeMatchConfig().angle_max_deg).all()
        assert aligned.median() < 15.0, "chosen edges should align closely with the link direction"

    def test_detectors_with_a_link_are_direction_verified(self, matched):
        withlink = matched[matched["linkid"].notna() & matched["edge_id"].notna()]
        assert not withlink["direction_unverified"].any()

    def test_summarize_is_internally_consistent(self, matched):
        s = summarize(matched)
        assert s["n_detectors"] == len(matched)
        assert 0 <= s["pct_matched"] <= 100

    def test_summarize_counts_reconcile_with_the_percentages(self, matched):
        """The roll-up over cities sums counts, so a count that disagrees with its own percentage
        would silently change the pooled totals."""
        s = summarize(matched)
        assert s["n_matched"] + s["n_unmatched_no_edge_in_radius"] \
            + s["n_unmatched_all_angles_rejected"] == s["n_detectors"]
        assert s["pct_matched"] == pytest.approx(100 * s["n_matched"] / s["n_detectors"], abs=0.05)


class TestAngleGateDoesRealWork:
    def test_widening_the_gate_admits_the_opposite_carriageway(self):
        """At 179° the gate is effectively off, so some detectors flip to a reversed edge. If this
        ever stops differing, the angle filter has stopped doing anything."""
        from pathlib import Path
        cdir = _resolve("madrid_2017_core")
        tight = match_detectors("madrid", cdir, EdgeMatchConfig(angle_max_deg=60.0))
        loose = match_detectors("madrid", cdir, EdgeMatchConfig(angle_max_deg=179.0))
        j = tight[["detid", "edge_id"]].merge(loose[["detid", "edge_id"]], on="detid",
                                              suffixes=("_t", "_l"))
        changed = (j["edge_id_t"] != j["edge_id_l"]).sum()
        assert changed > 0, "the angle gate should change some assignments"
