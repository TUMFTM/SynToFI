"""`zone_scope="domain"` — only routable nodes inside `domain_bbox` may carry demand.

`build_world_city` records `domain_bbox` as the domain in which demand cells, gateways and the
scored tiles are laid out; the 0.5 km ring around it only keeps the road network connected and is
never scored.

Narrowing the DEMAND set must never touch gateway detection, which reads the routable core.
"""
import json
from dataclasses import replace

import numpy as np
import pytest

from syntofi.config import SimConfig
from syntofi.synthetic.h3_zones import _demand_nodes

#: a 1 x 1 degree domain; nodes 0-2 sit inside it, node 3 out in the connectivity ring
BOX = [0.0, 0.0, 1.0, 1.0]
LON = np.array([0.5, 0.6, 0.7, 1.9])
LAT = np.array([0.5, 0.6, 0.7, 1.9])
SCC = np.array([0, 1, 2, 3])


def _city(tmp_path, box=BOX, key="domain_bbox"):
    """A minimal city dir carrying just the qc.json the filter reads.

    `SimConfig.cities_dir` is `workspace/data/cities`, and `city_dir` groups `*_20km` under bank/.
    """
    d = tmp_path / "data" / "cities" / "bank" / "probe_20km"
    d.mkdir(parents=True)
    (d / "qc.json").write_text(json.dumps({key: box} if box is not None else {}))
    return replace(SimConfig(), workspace=tmp_path)


def test_domain_drops_the_ring_node(tmp_path):
    cfg = _city(tmp_path)
    np.testing.assert_array_equal(_demand_nodes("probe_20km", SCC, LON, LAT, cfg), [0, 1, 2])


def test_domain_accepts_a_comma_string_bbox(tmp_path):
    """qc.json carries domain_bbox as a list for some builds and a string for others."""
    cfg = _city(tmp_path, box="0.0,0.0,1.0,1.0")
    np.testing.assert_array_equal(_demand_nodes("probe_20km", SCC, LON, LAT, cfg), [0, 1, 2])


def test_missing_domain_bbox_raises_rather_than_falling_back(tmp_path):
    """UTD19 city graphs do not record the key; a silent fallback would mix two demand definitions
    in one bank."""
    cfg = _city(tmp_path, box=None)
    with pytest.raises(ValueError, match="domain_bbox"):
        _demand_nodes("probe_20km", SCC, LON, LAT, cfg)


def test_a_domain_containing_no_routable_node_raises(tmp_path):
    cfg = _city(tmp_path, box=[80.0, 80.0, 81.0, 81.0])
    with pytest.raises(ValueError, match="inside domain_bbox"):
        _demand_nodes("probe_20km", SCC, LON, LAT, cfg)


def test_the_filter_cannot_promote_a_ring_node_into_a_gateway():
    """`_detect_gateways` reads the routable core, and gateways are exactly the stubs OUTSIDE it.
    If the narrowed demand set were passed there instead, every ring
    node would become a gateway candidate — inventing external stations along the buffer."""
    import inspect

    from syntofi.synthetic import h3_zones

    src = inspect.getsource(h3_zones.H3Grid.build)
    assert "_detect_gateways(net, scc, cfg)" in src, \
        "gateway detection must read the untouched routable core, never the demand subset"
    assert "for node in demand_nodes" in src, \
        "cells must be built from the demand subset"
