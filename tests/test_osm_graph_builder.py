"""Network-free tests for the osmnx→dual-graph transform: turns, junction types, NaN defaults."""
import numpy as np
import pandas as pd

from syntofi.graph import from_osm as ogb


def _toy_gdfs():
    """3 junctions (2 = signalized, 3 = dead-end) and 3 directed segments: 1→2, 2→3, 2→1."""
    gnodes = pd.DataFrame(
        {"street_count": [3, 4, 1], "highway": [np.nan, "traffic_signals", np.nan]},
        index=[1, 2, 3])
    gedges = pd.DataFrame({
        "u": [1, 2, 2], "v": [2, 3, 1], "key": [0, 0, 0],
        "highway": ["primary", "residential", "primary"],
        "lanes": [2, np.nan, 2], "maxspeed": ["50", np.nan, "50"], "length": [100.0, 50.0, 100.0]})
    return gnodes, gedges


def test_first_normalises_list_and_nan():
    assert ogb._first(["a", "b"]) == "a"
    assert ogb._first([]) is None
    assert ogb._first(np.nan) is None
    assert ogb._first("primary") == "primary"


def test_nan_attrs_fall_back_to_defaults():
    nodes, _ = ogb._dual_from_gdfs(*_toy_gdfs())
    assert not nodes["speed"].isna().any() and (nodes["speed"] > 0).all()   # no NaN poison
    assert not nodes["num_lanes"].isna().any()
    seg_res = nodes[nodes["osm_edge_id"] == "2-3-0"].iloc[0]               # residential, untagged
    assert seg_res["num_lanes"] == ogb._DEFAULT_LANES
    assert abs(seg_res["speed"] - ogb._SPEED_KMH["residential"] / 3.6) < 1e-6
    seg_pri = nodes[nodes["osm_edge_id"] == "1-2-0"].iloc[0]               # primary, maxspeed 50
    # lanes=2 is the OSM two-way TOTAL; per-direction (no oneway tag → two-way) = 1
    assert seg_pri["num_lanes"] == 1 and abs(seg_pri["speed"] - 50 / 3.6) < 1e-6


def test_parse_lanes_per_direction_semantics():
    """The lanes tag halves on two-way ways; oneway keeps the total; directional tags win outright."""
    assert ogb._parse_lanes("2", "primary", oneway=False) == 1     # 2-lane two-way → 1 per direction
    assert ogb._parse_lanes("2", "primary", oneway=True) == 2      # oneway keeps all lanes
    assert ogb._parse_lanes("3", "primary", oneway=False) == 2     # half-up: 3 → 2
    assert ogb._parse_lanes("4", "primary", oneway=False, dir_lanes="3") == 3   # exact directional tag
    assert ogb._parse_lanes(np.nan, "residential", oneway=False) == ogb._LANES.get("residential", 1)


def test_turns_and_junction_types():
    nodes, edges = ogb._dual_from_gdfs(*_toy_gdfs())
    assert len(nodes) == 3
    idx = dict(zip(nodes["osm_edge_id"], nodes["node_idx"]))
    # the one turn is 1→2 then 2→3 at signalized junction 2; the 2→1 U-turn is dropped
    assert len(edges) == 1
    t = edges.iloc[0]
    assert t["source_node_idx"] == idx["1-2-0"] and t["target_node_idx"] == idx["2-3-0"]
    assert t["osm_junction_id"] == 2 and t["osm_junction_type"] == "traffic_light"
    # schema is exactly what the feature builders and the synthetic-flow generator consume
    assert set(edges.columns) == {"source_node_idx", "target_node_idx", "osm_junction_id", "osm_junction_type"}
    assert set(ogb.NODE_COLS).issubset(nodes.columns)
