"""Detector direction and coherence checks in `syntofi.utd19.build_city`.

Direction risk: a direction-AMBIGUOUS snap (opposite segment within OPP_AMBIG_M) whose UTD19 link
polyline CONTRADICTS the assigned direction is dropped; unambiguous snaps are never touched, because
the link direction is not reliable on its own (some link polylines are digitized backwards)."""
import numpy as np
import pandas as pd
import pytest

from syntofi.utd19.build_city import direction_risk


def _metric(lat, lon):
    """Same global metric frame as _link_geoms/_detector_link_proximity (per-point latitude)."""
    R = 6371000.0
    return np.radians(lon) * np.cos(np.radians(lat)) * R, np.radians(lat) * R


def _fixture():
    # two shared-geometry opposite segments ~5 m apart (bearings 10° / 190°), plus a lone
    # segment far away (unambiguous)
    nodes = pd.DataFrame({
        "lat": [48.0, 48.00004, 48.2],
        "lon": [11.0, 11.0, 11.2],
        "chord_bearing_deg": [10.0, 190.0, 10.0],
    })
    dets = pd.DataFrame({
        "detid": ["a", "b", "c"],
        "linkid": ["1", "2", "3"],
        "lat": [48.0, 48.00002, 48.2],
        "long": [11.0, 11.0, 11.2],
        # all three snapped to a bearing-10° segment
        "chord_bearing_deg": [10.0, 10.0, 10.0],
    })
    # link 1 contradicts (bearing 190), link 2 agrees (10), link 3 contradicts but det c is
    # unambiguous → kept
    info = pd.DataFrame({"link_bearing": [190.0, 10.0, 190.0],
                         "straightness": [1.0, 1.0, 1.0]},
                        index=pd.Index(["1", "2", "3"], name="linkid"))
    xs, ys = _metric(dets["lat"].to_numpy(), dets["long"].to_numpy())
    points = pd.DataFrame({"linkid": ["1", "2", "3"], "x": xs, "y": ys})
    return dets, nodes, info, points


def test_drops_only_ambiguous_contradicted():
    dets, nodes, info, points = _fixture()
    kept, qc, ann = direction_risk(dets, nodes, info, points)
    assert set(kept["detid"]) == {"b", "c"}          # a = ambiguous ∧ contradicted → dropped
    assert qc["dir_highrisk_dropped_n"] == 1
    assert qc["dir_ambiguous_n"] == 2                # a and b sit between the opposite pair
    assert bool(kept.set_index("detid").loc["c", "dir_contradicted"])   # flagged, NOT dropped
    assert len(ann) == 3                             # annotation frame keeps ALL rows (provenance)
    assert bool(ann.set_index("detid").loc["a", "dir_highrisk"])


def test_no_links_means_no_drops():
    dets, nodes, _info, _points = _fixture()
    empty_info = pd.DataFrame(columns=["link_bearing", "straightness"])
    empty_points = pd.DataFrame(columns=["linkid", "x", "y"])
    kept, qc, _ann = direction_risk(dets, nodes, empty_info, empty_points)
    assert len(kept) == 3 and qc["dir_highrisk_dropped_n"] == 0


# ----------------------------------------------------------------------
# flow-coherence check: detectors on one segment are compared with each other, not with a model
# ----------------------------------------------------------------------

def _ts(specs: dict[str, np.ndarray]) -> pd.DataFrame:
    t = pd.date_range("2016-01-01", periods=len(next(iter(specs.values()))), freq="15min")
    return pd.concat([pd.DataFrame({"detid": d, "time": t, "flow": v})
                      for d, v in specs.items()], ignore_index=True)


def test_coherence_identifies_the_outlier_but_does_not_drop_it():
    """The coherence check is a diagnostic: the minority is identified, never deleted by default.

    Unrelated detectors (on segments >2 km apart) already reach a median correlation r of 0.76, and
    that null level differs between cities (about 0.6 to 0.87), so a fixed r cut cannot justify a
    deletion. Deletions come from `cross_section.contradicted_pair` (r < 0.40, below every city's
    null) and the cross-section-total gate. `drop_minority=True` deletes the minority on request.
    """
    from syntofi.utd19.build_city import coherence_gate
    rng = np.random.default_rng(0)
    base = 100 + 30 * np.sin(np.linspace(0, 40, 600)) + rng.normal(0, 2, 600)
    ts = _ts({"a": base + rng.normal(0, 3, 600), "b": base + rng.normal(0, 3, 600),
              "c": rng.permutation(base)})                       # c = shuffled → incoherent
    de = pd.DataFrame({"detid": ["a", "b", "c"], "edge_id": "e1",
                       "lanes": 1.0, "linkid": "1"})
    ann, qc = coherence_gate(ts, de)
    assert not ann["coh_fail"].any() and qc["coh_dropped_n"] == 0
    assert ann["coh_minority"].any(), "the disagreement must still be REPORTED"
    assert qc["coh_drop_minority"] is False

    ann2, qc2 = coherence_gate(ts, de, drop_minority=True)
    assert ann2.set_index("detid")["coh_fail"].tolist() == [False, False, True]
    assert qc2["coh_dropped_n"] == 1


def test_coherence_pair_disagreement_is_kept_and_flagged():
    """A 2-detector edge that disagrees is UNATTRIBUTABLE — keep both, flag the edge.

    "We cannot tell which is wrong" is not "both are wrong", and under the segment-total rule a
    dropped lane turns an `exact` cross-section into `under`, so dropping both would discard a whole
    segment. A clear majority, by contrast, makes the minority attributable (next test).
    """
    from syntofi.utd19.build_city import coherence_gate
    rng = np.random.default_rng(1)
    base = 100 + 30 * np.sin(np.linspace(0, 40, 600))
    ts = _ts({"a": base + rng.normal(0, 2, 600), "b": rng.permutation(base)})
    de = pd.DataFrame({"detid": ["a", "b"], "edge_id": "e1", "lanes": 1.0, "linkid": "1"})
    ann, qc = coherence_gate(ts, de)
    assert not ann["coh_fail"].any(), "no majority ⇒ nothing is attributable ⇒ nothing is dropped"
    assert ann["coh_unattributable"].all()
    assert qc["coh_unattributable_n"] == 2 and qc["coh_dropped_n"] == 0


def test_coherence_minority_is_attributable_but_only_dropped_on_request():
    """A clear majority makes the minority ATTRIBUTABLE — which is not the same as deletable.

    Attribution is sound; the correlation threshold is not (see
    `test_coherence_identifies_the_outlier...`), so the drop is opt-in. `coh_unattributable` must
    stay False either way: that flag means no majority exists (mostly "no pair agrees at all").
    """
    from syntofi.utd19.build_city import coherence_gate
    rng = np.random.default_rng(2)
    base = 100 + 30 * np.sin(np.linspace(0, 40, 600))
    ts = _ts({"a": base + rng.normal(0, 2, 600), "b": base + rng.normal(0, 2, 600),
              "c": rng.permutation(base)})
    de = pd.DataFrame({"detid": ["a", "b", "c"], "edge_id": "e1", "lanes": 1.0, "linkid": "1"})
    ann, qc = coherence_gate(ts, de)
    assert not ann["coh_fail"].any() and ann["coh_minority"].any()
    assert not ann["coh_unattributable"].any()
    assert set(coherence_gate(ts, de, drop_minority=True)[0].pipe(
        lambda d: d.loc[d["coh_fail"], "detid"])) == {"c"}


def test_coherence_short_overlap_unchecked():
    from syntofi.utd19.build_city import coherence_gate
    ts = _ts({"a": np.ones(50), "b": np.ones(50)})   # < COH_MIN_OVERLAP
    de = pd.DataFrame({"detid": ["a", "b"], "edge_id": "e1", "lanes": 1.0, "linkid": "1"})
    ann, qc = coherence_gate(ts, de)
    assert not ann["coh_checked"].any() and not ann["coh_fail"].any()
    assert qc["coherence_rate"] is None


def test_coherence_runs_on_short_span_cities():
    """A 300-timestamp pair MUST be compared (COH_MIN_OVERLAP=250).

    Some UTD19 cities have only a few hundred distinct timestamps in total, so a higher overlap
    minimum would disable the check there however good the data. A
    check that cannot fire is worse than none, because its absence reads as a passing
    `coherence_rate` of NaN.
    """
    from syntofi.utd19.build_city import coherence_gate, COH_MIN_OVERLAP
    assert COH_MIN_OVERLAP <= 300, "raising this above 300 disables the check in short-span cities"
    rng = np.random.default_rng(2)
    n = 300                                          # < 500, > COH_MIN_OVERLAP
    base = 100 + 30 * np.sin(np.linspace(0, 40, n))
    ts = _ts({"a": base + rng.normal(0, 2, n), "b": base + rng.normal(0, 2, n),
              "c": rng.permutation(base)})
    de = pd.DataFrame({"detid": ["a", "b", "c"], "edge_id": "e1", "lanes": 1.0, "linkid": "1"})
    ann, qc = coherence_gate(ts, de, drop_minority=True)
    assert qc["coh_checked_n"] == 3                  # compared at all
    assert ann.set_index("detid")["coh_fail"].tolist() == [False, False, True]


def test_link_proximity_is_perpendicular_not_nearest_vertex():
    """A detector ON the link line must read ~0 m even when the link's vertices are far apart.

    Distance is perpendicular to the line, never to the nearest vertex. UTD19 links carry few
    vertices, so a vertex distance would put detectors far from links they sit on.
    """
    from syntofi.utd19.build_city import _detector_link_proximity
    # link: a straight 200 m E-W line drawn with only its two endpoints
    pts = pd.DataFrame({"linkid": ["1", "1"], "x": [0.0, 200.0], "y": [0.0, 0.0]})
    # detector exactly ON the line at its MIDPOINT — 100 m from both vertices. The projection is
    # x = radians(long)*cos(lat)*R, so long must be chosen to land on x=100 m, not left at 0.
    mid_long = np.degrees(100.0 / 6371000.0)
    det = pd.DataFrame({"detid": ["a"], "linkid": ["1"], "lat": [0.0], "long": [mid_long]})
    d = _detector_link_proximity(det, pts)
    assert float(d.iloc[0]) < 1.0, (
        f"midpoint of a 2-vertex link read {float(d.iloc[0]):.1f} m — nearest-vertex would give ~100")


def test_link_proximity_still_flags_a_genuinely_distant_link():
    """Perpendicular distance must not blind the check: a link 1.5 km away still reads far."""
    from syntofi.utd19.build_city import _detector_link_proximity
    pts = pd.DataFrame({"linkid": ["1", "1"], "x": [0.0, 200.0], "y": [1500.0, 1500.0]})
    det = pd.DataFrame({"detid": ["a"], "linkid": ["1"], "lat": [0.0], "long": [0.0]})
    d = _detector_link_proximity(det, pts)
    assert float(d.iloc[0]) > 1000.0


# ----------------------------------------------------------------------
# link bearing must be GEODESIC, not computed in the x/y frame
# ----------------------------------------------------------------------

@pytest.mark.parametrize("lon,name", [(-118.26, "losangeles"), (121.53, "taipeh"),
                                      (144.97, "melbourne"), (-3.69, "madrid")])
def test_link_bearing_is_geodesic_not_sheared(lon, name):
    """A due-NORTH link must read ~0°, at every longitude.

    `arctan2` over `x = λ·cos(φ)·R, y = φ·R` projects each vertex at its own latitude. That map is
    not conformal: its shear `x' = x − (λ·sin φ)·y` rotates a bearing by `atan(|λ|·sin φ)` — 0
    east–west, maximal north–south, growing with |longitude|. At Los Angeles it reads a due-north
    link as 49°, and a 45° direction gate would then delete the detector.
    """
    from syntofi.utd19.build_city import _geodesic_bearing
    lat = 34.0
    dlat = 200.0 / 6371000.0 * 180.0 / np.pi          # ~200 m due north
    got = float(_geodesic_bearing(lat, lon, lat + dlat, lon))
    assert min(got, 360.0 - got) < 1.0, f"{name}: due-north link read {got:.1f}°, expected ~0°"

    # the sheared bearing, recomputed here so the test states what it guards against
    R = 6371000.0
    def _sheared(la1, lo1, la2, lo2):
        x1, y1 = np.radians(lo1) * np.cos(np.radians(la1)) * R, np.radians(la1) * R
        x2, y2 = np.radians(lo2) * np.cos(np.radians(la2)) * R, np.radians(la2) * R
        return float(np.degrees(np.arctan2(x2 - x1, y2 - y1)) % 360)
    bad = _sheared(lat, lon, lat + dlat, lon)
    predicted = np.degrees(np.arctan(abs(np.radians(lon) * np.sin(np.radians(lat)))))
    assert abs(min(bad, 360.0 - bad) - predicted) < 1.0     # the shear model is the explanation
    if abs(lon) > 100:                                      # and it would break a 45° gate
        assert min(bad, 360.0 - bad) > 40.0


def test_link_bearing_east_west_is_unaffected_by_shear():
    """The shear vanishes for east–west links.

    A zero bearing error on east–west links is therefore no evidence against the shear on
    north–south ones: it is the signature of a shear, not of a constant rotation.
    """
    from syntofi.utd19.build_city import _geodesic_bearing
    lat, lon = 34.0, -118.26
    dlon = 200.0 / (6371000.0 * np.cos(np.radians(lat))) * 180.0 / np.pi
    got = float(_geodesic_bearing(lat, lon, lat, lon + dlon))
    assert abs(got - 90.0) < 1.0

    R = 6371000.0
    x1, y1 = np.radians(lon) * np.cos(np.radians(lat)) * R, np.radians(lat) * R
    x2, y2 = np.radians(lon + dlon) * np.cos(np.radians(lat)) * R, np.radians(lat) * R
    sheared = float(np.degrees(np.arctan2(x2 - x1, y2 - y1)) % 360)
    assert abs(sheared - 90.0) < 1.0        # identical east–west: the shear is orientation-selective
