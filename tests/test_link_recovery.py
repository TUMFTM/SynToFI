"""Tests for `syntofi.utd19.link_recovery`: re-assigning UTD19 detectors whose published link id
points to the wrong road. Reads `data/UTD19/`; not collected where it is absent (see conftest.py)."""
import numpy as np
import pandas as pd
import pytest

from syntofi.utd19.link_recovery import (
    DIRECTION_SAFE_STATUSES,
    LinkRecoveryConfig,
    USABLE_STATUSES,
    _densify,
    _point_polyline_dist,
    recover_city,
    summarize,
)


class TestPointPolylineDist:
    def test_single_point_polyline(self):
        assert _point_polyline_dist(3.0, 4.0, np.array([0.0]), np.array([0.0])) == pytest.approx(5.0)

    def test_perpendicular_to_segment_body_not_vertex(self):
        """The reason the proximity index densifies: a long segment's body can be close
        while both its vertices are far."""
        X, Y = np.array([0.0, 1000.0]), np.array([0.0, 0.0])
        assert _point_polyline_dist(500.0, 7.0, X, Y) == pytest.approx(7.0)
        # nearest VERTEX is ~500 m away — a vertex-only index would wrongly reject this link
        assert min(np.hypot(500.0 - X, 7.0 - Y)) > 490.0

    def test_clamps_beyond_segment_ends(self):
        X, Y = np.array([0.0, 10.0]), np.array([0.0, 0.0])
        assert _point_polyline_dist(-3.0, 4.0, X, Y) == pytest.approx(5.0)

    def test_zero_length_segment_does_not_divide_by_zero(self):
        X, Y = np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, 0.0])
        assert _point_polyline_dist(0.0, 2.0, X, Y) == pytest.approx(2.0)


class TestDensify:
    def test_step_respected(self):
        pts = _densify(np.array([0.0, 100.0]), np.array([0.0, 0.0]), step_m=10.0)
        assert np.max(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))) <= 10.0 + 1e-9

    def test_single_point_passthrough(self):
        pts = _densify(np.array([2.0]), np.array([3.0]), step_m=10.0)
        assert pts.shape == (1, 2)

    def test_endpoints_preserved(self):
        pts = _densify(np.array([0.0, 30.0]), np.array([0.0, 40.0]), step_m=10.0)
        assert pts[0] == pytest.approx([0.0, 0.0])
        assert pts[-1] == pytest.approx([30.0, 40.0])


class TestConfig:
    @pytest.mark.parametrize("field", ["tol_len_m", "tol_pos_m", "proximity_radius_m",
                                       "densify_step_m", "group_radius_m"])
    def test_non_positive_rejected(self, field):
        with pytest.raises(ValueError, match=field):
            LinkRecoveryConfig(**{field: 0.0})

    def test_negative_margin_rejected(self):
        with pytest.raises(ValueError, match="margin_min"):
            LinkRecoveryConfig(margin_min=-0.1)

    def test_defaults_valid(self):
        assert LinkRecoveryConfig().tol_len_m > 0


class TestRecoverCity:
    """Integration on real UTD19 data — innsbruck is the smallest city (16 detectors)."""

    def test_unknown_city_raises_not_returns_empty(self):
        with pytest.raises(ValueError, match="no detectors"):
            recover_city("atlantis")

    def test_audit_has_one_row_per_detector_and_exhaustive_status(self):
        audit = recover_city("innsbruck")
        det = pd.read_csv("data/UTD19/detectors_public.csv")
        expected = det[(det.citycode == "innsbruck") & det.lat.notna() & det["long"].notna()]
        assert len(audit) == len(expected)
        known = set(USABLE_STATUSES) | {"unresolved", "no_candidate", "no_fingerprint"}
        assert set(audit["status"]) <= known

    def test_unusable_rows_never_carry_a_recovered_link(self):
        """A caller must not be able to read a link off a detector that could not be recovered."""
        audit = recover_city("innsbruck")
        bad = audit[~audit["status"].isin(USABLE_STATUSES)]
        assert bad["recovered_linkid"].isna().all()

    def test_usable_rows_always_carry_a_recovered_link(self):
        audit = recover_city("innsbruck")
        good = audit[audit["status"].isin(USABLE_STATUSES)]
        assert good["recovered_linkid"].notna().all()

    def test_direction_safe_is_a_strict_subset_of_usable(self):
        audit = recover_city("innsbruck")
        assert set(DIRECTION_SAFE_STATUSES) <= set(USABLE_STATUSES)
        assert (audit.loc[audit["direction_safe"], "status"]
                .isin(DIRECTION_SAFE_STATUSES).all())

    def test_healthy_city_keeps_published_links(self):
        """madrid's published linkid is trustworthy — recovery must not churn it."""
        audit = recover_city("madrid")
        assert summarize(audit)["pct_published_ok"] > 95.0

    def test_recovered_links_verify_geometrically(self):
        """bern is drift-corrupted; every recovered link must land on the detector's own road."""
        audit = recover_city("bern")
        rec = audit[audit["status"].isin(("recovered_unique", "recovered_consensus"))]
        assert len(rec) > 100
        assert rec["perp_dist_m"].median() < 10.0

    def test_proximity_filter_does_not_change_the_verdict(self):
        """The filter is a cost optimisation, not the thing doing the work."""
        on = summarize(recover_city("bern", LinkRecoveryConfig(use_proximity=True)))
        off = summarize(recover_city("bern", LinkRecoveryConfig(use_proximity=False)))
        assert abs(on["pct_usable"] - off["pct_usable"]) < 2.0


class TestSummarize:
    def test_counts_and_percentages(self):
        audit = pd.DataFrame({
            "status": ["published_ok", "recovered_unique", "unresolved", "no_candidate"],
            "perp_dist_m": [np.nan, 0.5, np.nan, np.nan],
        })
        s = summarize(audit)
        assert s["n_detectors"] == 4
        assert s["pct_published_ok"] == 25.0
        assert s["pct_usable"] == 50.0
        assert s["pct_unresolved"] == 25.0
        assert s["recovered_perp_p50_m"] == 0.5

    def test_no_recovered_rows_omits_verification_keys(self):
        s = summarize(pd.DataFrame({"status": ["published_ok"], "perp_dist_m": [np.nan]}))
        assert "recovered_perp_p50_m" not in s


class TestPerpSafetyGate:
    def test_gate_demotes_far_recoveries_but_spares_published(self):
        """A recovered link far from its detector is demoted; the authors' own assignment is not
        overridden on the strength of a threshold."""
        loose = recover_city("stuttgart", LinkRecoveryConfig(max_perp_m=1000.0))
        tight = recover_city("stuttgart", LinkRecoveryConfig(max_perp_m=5.0))
        assert (tight["status"] == "unresolved").sum() >= (loose["status"] == "unresolved").sum()
        assert ((tight["status"] == "published_ok").sum()
                == (loose["status"] == "published_ok").sum())

    def test_demoted_rows_lose_their_link(self):
        tight = recover_city("stuttgart", LinkRecoveryConfig(max_perp_m=5.0))
        assert tight.loc[tight["status"] == "unresolved", "recovered_linkid"].isna().all()

    def test_surviving_recoveries_respect_the_gate(self):
        cfg = LinkRecoveryConfig(max_perp_m=25.0)
        audit = recover_city("london", cfg)
        rec = audit[audit["status"].isin(USABLE_STATUSES) & (audit["status"] != "published_ok")]
        assert (rec["perp_dist_m"] <= cfg.max_perp_m).all()
