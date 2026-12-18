"""Offline tests for building the 20 x 20 km OSM graphs of the pretraining cities (`syntofi.graph.build_world_city`).

Covers the pure pieces: the geodesic square, the strongly-connected-component (SCC) diagnostic, the
tag-coverage proxy, and the two nested boxes that `pretrain_split --scope tile` depends on. The osmnx
download itself is not exercised here.
"""
import numpy as np
import pandas as pd
import pytest

from syntofi.graph.build_world_city import DEFAULT_BUFFER_KM, _scc_fraction, _tag_coverage
from syntofi.graph.from_osm import _LANES, _SPEED_KMH, square_bbox


def test_square_bbox_is_square_in_metres_at_every_latitude():
    """Longitude degrees must be scaled by cos(lat), else a 20 km box is 15 km wide in Helsinki."""
    for lat in (0.0, 41.16, 53.22, 60.17, -37.81):
        west, south, east, north = square_bbox(lat, 8.0, 20.0)
        ew_km = (east - west) * 111.32 * np.cos(np.radians(lat))
        ns_km = (north - south) * 111.32
        assert abs(ew_km - 20.0) < 0.25, f"lat {lat}: {ew_km} km wide"
        assert abs(ns_km - 20.0) < 0.25, f"lat {lat}: {ns_km} km tall"
        assert abs(ew_km - ns_km) < 1e-6                      # square, not merely correct-ish


def test_square_bbox_is_centred():
    west, south, east, north = square_bbox(41.1579, -8.6291, 20.0)
    assert abs((west + east) / 2 - (-8.6291)) < 1e-9
    assert abs((south + north) / 2 - 41.1579) < 1e-9


@pytest.mark.parametrize("lat,lon,side", [(0, 0, 0), (0, 0, -1), (95, 0, 20), (0, 181, 20)])
def test_square_bbox_rejects_bad_input(lat, lon, side):
    """No silent clamping — a nonsense domain must raise, not quietly build the wrong city."""
    with pytest.raises(ValueError):
        square_bbox(lat, lon, side)


def test_download_box_is_the_domain_plus_the_ring_on_each_side():
    """Two nested boxes: synthetic flows are generated and scored in the domain; the download adds a
    buffer ring so that strong connectivity is not cut at the domain edge."""
    lat, lon, extent = 53.2194, 6.5665, 20.0
    domain = square_bbox(lat, lon, extent)
    download = square_bbox(lat, lon, extent + 2.0 * DEFAULT_BUFFER_KM)
    assert download[0] < domain[0] and download[1] < domain[1]        # strictly contains
    assert download[2] > domain[2] and download[3] > domain[3]
    ring_km = (domain[0] - download[0]) * 111.0 * np.cos(np.radians(lat))
    assert abs(ring_km - DEFAULT_BUFFER_KM) < 0.01                    # one ring width per side


def test_scc_fraction_on_a_cycle_and_a_chain():
    # 3-node directed cycle: every node is mutually reachable → whole graph is one SCC
    cycle = pd.DataFrame({"source_node_idx": [0, 1, 2], "target_node_idx": [1, 2, 0]})
    assert _scc_fraction(3, cycle) == 1.0
    # a 3-cycle plus two dangling one-way stubs: only the cycle is strongly connected
    severed = pd.DataFrame({"source_node_idx": [0, 1, 2, 2, 3],
                            "target_node_idx": [1, 2, 0, 3, 4]})
    assert _scc_fraction(5, severed) == pytest.approx(3 / 5)


def test_scc_fraction_raises_on_empty_graph():
    with pytest.raises(ValueError):
        _scc_fraction(0, pd.DataFrame({"source_node_idx": [], "target_node_idx": []}))


def test_tag_coverage_proxy_is_a_lower_bound():
    """Segments carrying the class default read as untagged; anything else counts as tagged."""
    nodes = pd.DataFrame({
        "road_type": ["primary", "primary", "residential", "residential"],
        # first primary keeps the class default speed, second is explicitly different
        "speed": [_SPEED_KMH["primary"] / 3.6, 90 / 3.6,
                  _SPEED_KMH["residential"] / 3.6, _SPEED_KMH["residential"] / 3.6],
        # one residential has a non-default lane count
        "num_lanes": [_LANES["primary"], _LANES["primary"], _LANES["residential"], 3],
    })
    cov = _tag_coverage(nodes)
    assert cov["speed_tagged_pct_lowerbound"] == 25.0        # 1 of 4 differs from its default
    assert cov["lanes_tagged_pct_lowerbound"] == 25.0
    assert cov["road_class_mix_pct"] == {"primary": 50.0, "residential": 50.0}


def test_tag_coverage_all_defaults_reads_as_zero():
    nodes = pd.DataFrame({"road_type": ["tertiary"] * 3,
                          "speed": [_SPEED_KMH["tertiary"] / 3.6] * 3,
                          "num_lanes": [_LANES["tertiary"]] * 3})
    cov = _tag_coverage(nodes)
    assert cov["speed_tagged_pct_lowerbound"] == 0.0
    assert cov["lanes_tagged_pct_lowerbound"] == 0.0
