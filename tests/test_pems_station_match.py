"""The PeMS station→segment match: the direction gate, the widening, and the conservation drop.

Checks the three behaviours that would silently corrupt the LargeST comparison rather than fail it:
putting a station on the opposite carriageway, discarding a station because its own carriageway sat
just outside the tight radius, and averaging two stations that do not agree.

Plus the direction REFERENCE itself: the cardinal letter is route signing, so on a diagonal freeway
it rejects the right segment. `direction_ref="chain"` measures the heading instead, and the tests
below cover the case that separates the two — a road signed W that heads NNW.
"""
import numpy as np
import pandas as pd
import pytest

from syntofi.graph.geometry import angular_diff_deg, densify, local_xy, point_polyline_dist
from syntofi.largest.station_match import (DIR_BEARING, StationMatchConfig, collapse, conservation_gap,
                                    match_stations)


# --------------------------------------------------------------------- geometry
def test_angular_diff_is_directed_so_carriageways_are_not_identical():
    assert angular_diff_deg(0.0, 180.0) == pytest.approx(180.0)     # opposite, NOT 0
    assert angular_diff_deg(350.0, 10.0) == pytest.approx(20.0)     # wraparound
    assert angular_diff_deg(90.0, 90.0) == pytest.approx(0.0)


def test_point_polyline_dist_is_perpendicular_not_nearest_vertex():
    # A point above the midpoint of a long 2-vertex line: perpendicular 5, nearest vertex ~50.
    X, Y = np.array([0.0, 100.0]), np.array([0.0, 0.0])
    assert point_polyline_dist(50.0, 5.0, X, Y) == pytest.approx(5.0)


def test_densify_puts_points_within_step():
    d = densify(np.array([0.0, 100.0]), np.array([0.0, 0.0]), 5.0)
    assert np.max(np.diff(d[:, 0])) <= 5.0 + 1e-9


# --------------------------------------------------------------------- fixtures
def _city(tmp_path, segments):
    """segments: list of (node_idx, edge_id, road_type, bearing, [(lon,lat), ...])."""
    pd.DataFrame([{"node_idx": n, "osm_edge_id": e, "road_type": rt, "num_lanes": 3, "speed": 30.0,
                   "length": 500.0, "lon": g[0][0], "lat": g[0][1], "chord_bearing_deg": b}
                  for n, e, rt, b, g in segments]).to_csv(tmp_path / "graph_nodes.csv", index=False)
    pd.DataFrame({"node_idx": [s[0] for s in segments],
                  "geometry_lonlat": [[list(p) for p in s[4]] for s in segments]}
                 ).to_parquet(tmp_path / "edge_geometry.parquet")
    return tmp_path


def _station(sid, lat, lon, direction, fwy=None):
    return {"ID": sid, "Lat": lat, "Lng": lon, "Direction": direction,
            "Fwy": fwy or ("I5-" + direction), "Lanes": 4, "Type": "Mainline"}


# A north-south pair of carriageways ~20 m apart at San Diego's latitude.
LAT, LON = 32.80, -117.10
DLON_20M = 20.0 / (111_000.0 * np.cos(np.radians(LAT)))
NB = [(LON, LAT - 0.005), (LON, LAT + 0.005)]
SB = [(LON + DLON_20M, LAT + 0.005), (LON + DLON_20M, LAT - 0.005)]


def test_station_takes_its_own_carriageway_not_the_nearer_opposite(tmp_path):
    """The northbound station sits 5 m from the SOUTHBOUND line and 15 m from its own."""
    city = _city(tmp_path, [(0, "nb", "motorway", 0.0, NB), (1, "sb", "motorway", 180.0, SB)])
    st = pd.DataFrame([_station(1, LAT, LON + DLON_20M * 0.75, "N")])
    m = match_stations(st, city, StationMatchConfig())
    assert m.loc[0, "edge_id"] == "nb", "took the closer opposite carriageway"


def test_widening_fires_when_the_tight_radius_holds_only_wrong_direction(tmp_path):
    """Own carriageway just outside cand_radius_m, opposite one inside it."""
    city = _city(tmp_path, [(0, "nb", "motorway", 0.0, NB), (1, "sb", "motorway", 180.0, SB)])
    st = pd.DataFrame([_station(1, LAT, LON + DLON_20M, "N")])          # 0 m from sb, 20 m from nb
    m = match_stations(st, city, StationMatchConfig(cand_radius_m=10.0, cand_radius_wide_m=80.0))
    assert m.loc[0, "edge_id"] == "nb"
    assert bool(m.loc[0, "widened"]), "should have widened rather than dropped the station"


def test_no_usable_candidate_is_reported_not_guessed(tmp_path):
    city = _city(tmp_path, [(1, "sb", "motorway", 180.0, SB)])
    st = pd.DataFrame([_station(1, LAT, LON + DLON_20M, "N")])
    m = match_stations(st, city, StationMatchConfig())
    assert m.loc[0, "status"] == "dropped_direction"
    assert pd.isna(m.loc[0, "node_idx"]) and m.loc[0, "reason"]


def test_mainline_is_preferred_over_a_marginally_closer_ramp(tmp_path):
    ramp = [(LON + DLON_20M * 0.25, LAT - 0.005), (LON + DLON_20M * 0.25, LAT + 0.005)]
    city = _city(tmp_path, [(0, "main", "motorway", 0.0, NB), (1, "ramp", "motorway_link", 0.0, ramp)])
    st = pd.DataFrame([_station(1, LAT, LON + DLON_20M * 0.3, "N")])
    m = match_stations(st, city, StationMatchConfig())
    assert m.loc[0, "edge_id"] == "main"
    assert m.loc[0, "status"] == "ok_mainline_preferred"


# ------------------------------------------------------- direction reference (chain)
M_PER_DEG_LAT = np.radians(1.0) * 6_371_000.0
M_PER_DEG_LON = M_PER_DEG_LAT * np.cos(np.radians(LAT))


def _offset(lon, lat, bearing_deg, dist_m):
    """Move `dist_m` along `bearing_deg` (0 = north) from a lon/lat, in the test's local frame."""
    b = np.radians(bearing_deg)
    return (lon + dist_m * np.sin(b) / M_PER_DEG_LON, lat + dist_m * np.cos(b) / M_PER_DEG_LAT)


#: I-80 through the East Bay: signed W, actually heading NNW. 340° is 70° off the cardinal 270°,
#: i.e. outside the 60° gate — so the letter rejects the very segment the station sits on.
I80_BEARING = 340.0


def _i80_city(tmp_path):
    line = [_offset(LON, LAT, I80_BEARING, d) for d in (-2000.0, 2000.0)]
    return _city(tmp_path, [(0, "i80w", "motorway", I80_BEARING, line)])


def _i80_chain(n=5, step=500.0):
    """The station under test plus a chain of same-`Fwy` stations tracing the road ahead of it."""
    out = []
    for k in range(n):
        lon, lat = _offset(LON, LAT, I80_BEARING, k * step)
        out.append(_station(100 + k, lat, lon, "W", fwy="I80-W"))
    return pd.DataFrame(out)


def test_cardinal_reference_rejects_the_segment_a_diagonal_freeway_station_sits_on(tmp_path):
    """The I-80 case fails under the cardinal reference — the case `direction_ref="chain"` handles."""
    m = match_stations(_i80_chain(), _i80_city(tmp_path), StationMatchConfig())
    assert m.loc[0, "status"] == "dropped_direction"
    assert m.loc[0, "dir_ref"] == "cardinal"


def test_chain_reference_recovers_the_heading_and_keeps_the_station(tmp_path):
    """The same station, same graph, heading measured off the chain instead of read off the letter."""
    m = match_stations(_i80_chain(), _i80_city(tmp_path),
                       StationMatchConfig(direction_ref="chain"))
    assert m.loc[0, "status"] == "ok"
    assert m.loc[0, "edge_id"] == "i80w"
    assert m.loc[0, "dir_ref"] == "chain"
    assert m.loc[0, "target_deg"] == pytest.approx(I80_BEARING, abs=1.0)
    assert m.loc[0, "chain_aniso"] == pytest.approx(0.0, abs=1e-6), "a straight chain is one axis"


def test_the_min_separation_guard_is_what_makes_the_chain_work(tmp_path):
    """Without it the chain reads a cluster of co-located stations, not the road.

    Four stations sit within 40 m of the one under test, scattered ACROSS the carriageway — real
    PeMS geometry at an interchange. They are the four nearest same-`Fwy` members, so an unguarded
    chain takes its axis from their scatter and lands ~90° from the road.
    """
    st = _i80_chain()
    cluster = [_station(200 + k, *reversed(_offset(LON, LAT, I80_BEARING + 90.0, d)), "W",
                        fwy="I80-W") for k, d in enumerate((-35.0, -15.0, 15.0, 35.0))]
    st = pd.concat([st, pd.DataFrame(cluster)], ignore_index=True)
    city = _i80_city(tmp_path)

    guarded = match_stations(st, city, StationMatchConfig(direction_ref="chain"))
    assert guarded.loc[0, "target_deg"] == pytest.approx(I80_BEARING, abs=1.0)
    assert guarded.loc[0, "status"] == "ok"

    unguarded = match_stations(st, city, StationMatchConfig(direction_ref="chain",
                                                           chain_min_sep_m=1.0))
    assert angular_diff_deg(unguarded.loc[0, "target_deg"], I80_BEARING) > 60.0
    assert unguarded.loc[0, "status"] == "dropped_direction", "the guard is load-bearing"


def test_a_fwy_group_too_small_to_form_a_chain_falls_back_and_says_so(tmp_path):
    """SR11-E has exactly one station in District 11. Degradation, but labelled, never silent."""
    city = _city(tmp_path, [(0, "nb", "motorway", 0.0, NB), (1, "sb", "motorway", 180.0, SB)])
    st = pd.DataFrame([_station(1, LAT, LON + DLON_20M * 0.75, "N", fwy="SR11-N")])
    m = match_stations(st, city, StationMatchConfig(direction_ref="chain"))
    assert m.loc[0, "dir_ref"] == "cardinal_fallback"
    assert m.loc[0, "edge_id"] == "nb", "the fallback still matches, on the signed letter"
    assert m.loc[0, "chain_n"] == 0


def test_chain_reference_without_the_fwy_column_raises(tmp_path):
    st = pd.DataFrame([_station(1, LAT, LON, "N")]).drop(columns=["Fwy"])
    with pytest.raises(ValueError, match="Fwy"):
        match_stations(st, _i80_city(tmp_path), StationMatchConfig(direction_ref="chain"))


def test_direction_ref_is_validated(tmp_path):
    with pytest.raises(ValueError, match="direction_ref"):
        StationMatchConfig(direction_ref="compass")


# --------------------------------------------------------------------- collapse
def _match_frame(pairs):
    return pd.DataFrame([{"station_id": s, "node_idx": n, "edge_id": f"e{n}", "status": "ok",
                          "dist_m": 1.0, "angle_deg": 1.0, "widened": False} for s, n in pairs])


def test_agreeing_stations_are_averaged_not_summed():
    idx = pd.date_range("2019-05-01", periods=4, freq="5min")
    panel = pd.DataFrame({10: [100.0] * 4, 11: [110.0] * 4}, index=idx)
    node_panel, nodes = collapse(_match_frame([(10, 5), (11, 5)]), panel)
    assert node_panel[5].tolist() == [105.0] * 4, "summing would double-count the cross-section"
    assert nodes.loc[0, "n_stations"] == 2


def test_disagreeing_stations_drop_the_segment_rather_than_average_it():
    idx = pd.date_range("2019-05-01", periods=4, freq="5min")
    panel = pd.DataFrame({10: [100.0] * 4, 11: [900.0] * 4}, index=idx)   # gap = 1.6
    node_panel, nodes = collapse(_match_frame([(10, 5), (11, 5)]), panel)
    assert 5 not in node_panel.columns and nodes.empty


def test_never_co_reporting_stations_cannot_be_certified_so_are_dropped():
    """NaN would compare False against the threshold and slip through — it must not."""
    idx = pd.date_range("2019-05-01", periods=4, freq="5min")
    panel = pd.DataFrame({10: [100.0, 100.0, np.nan, np.nan], 11: [np.nan, np.nan, 100.0, 100.0]},
                         index=idx)
    gaps = conservation_gap(_match_frame([(10, 5), (11, 5)]), panel)
    assert not np.isfinite(gaps.loc[0, "gap_median"]) and gaps.loc[0, "n_compared"] == 0
    node_panel, _ = collapse(_match_frame([(10, 5), (11, 5)]), panel)
    assert 5 not in node_panel.columns
