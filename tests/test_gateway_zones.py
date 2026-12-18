"""Gateway ("external station") zones: detection, θ-mass scaling, demand feasibility, loading.

Boundary motorway stubs get zero flow under internal-only origin-destination (OD) demand, although
in reality they carry inbound, outbound and through traffic. Gateways add it: entry stubs
(in-degree 0, reach the core) become origin-only zones, exit stubs (out-degree 0, reachable
from the core) destination-only; masses ∝ lanes × class weight, totals fixed to γ × internal.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from syntofi.config import SimConfig
from syntofi.synthetic.assignment import SegmentNetwork, spt_draw
from syntofi.synthetic.demand import extend_theta_gateways, gravity_demand, sample_theta
from syntofi.synthetic.sim_bank import _assemble_spt

pytest.importorskip("h3")
from syntofi.synthetic.h3_zones import H3Grid  # noqa: E402
from syntofi.utils.city_paths import new_city_dir


def _route(net, grid, T, rng, cfg, sigma):
    """The bank's routing path: one spawned stream per draw, `spt_draw` each, then `_assemble_spt`
    (mean over draws + junction-conservation check) → segment flow."""
    draws = [spt_draw(net, grid, T, cfg, sigma, r) for r in rng.spawn(cfg.n_route_draws)]
    return _assemble_spt(net, grid, T, {"sigma_tt": sigma}, draws)[1]


def _stub_network(n_core: int = 12) -> tuple[SegmentNetwork, int, int, int]:
    """Ring core (one SCC) + motorway entry stub, motorway exit stub, residential dead-end.

    Returns (net, entry_idx, exit_idx, resid_stub_idx)."""
    rng = np.random.default_rng(3)
    n = n_core + 3
    entry, exit_, resid = n_core, n_core + 1, n_core + 2
    road_type = ["residential"] * n_core + ["motorway", "motorway", "residential"]
    # consistent u-v-k junctions: ring seg i = junction i → (i+1)%n_core; entry feeds junction 0;
    # exit stub follows seg4 (to_junction 5); residual stub follows seg5 (to_junction 6)
    osm_ids = [f"{i}-{(i + 1) % n_core}-0" for i in range(n_core)] + ["ein-0-0", "5-eout-0",
                                                                       "6-eres-0"]
    nodes = pd.DataFrame({
        "node_idx": range(n), "length": [100.0] * n, "speed": [10.0] * n,
        "num_lanes": [1] * n_core + [3, 3, 1], "road_type": road_type,
        "osm_edge_id": osm_ids,
        "lon": -3.70 + rng.uniform(0, 0.03, n), "lat": 40.41 + rng.uniform(0, 0.03, n),
        "chord_bearing_deg": [0.0] * n,                      # every turn straight (0.5 s)
    })
    ring = pd.DataFrame({"source_node_idx": list(range(n_core - 1)) + [n_core - 1],
                         "target_node_idx": list(range(1, n_core)) + [0]})
    stubs = pd.DataFrame({"source_node_idx": [entry, 4, 5],
                          "target_node_idx": [0, exit_, resid]})
    net = SegmentNetwork(nodes, pd.concat([ring, stubs], ignore_index=True),
                         SimConfig(driving_side="right"))
    return net, entry, exit_, resid


def _grid(net: SegmentNetwork, cfg: SimConfig) -> H3Grid:
    with tempfile.TemporaryDirectory() as td:
        cfg.workspace = Path(td)                             # caches + city files out of data/
        cfg.__post_init__()                                  # re-derive paths off the tmp root
        cdir = new_city_dir("testcity", cfg.cities_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "qc.json").write_text(json.dumps({"domain_bbox": [-3.71, 40.40, -3.66, 40.45]}))
        n = net.n
        pd.DataFrame({"node_idx": range(n), "geometry_lonlat": [
            [[lo, la], [lo + 0.001, la]] for lo, la in
            zip(net.nodes_df["lon"], net.nodes_df["lat"])],
        }).to_parquet(cdir / "edge_geometry.parquet", index=False)   # door model needs shapes
        return H3Grid.build("testcity", net, cfg)


def test_gateway_detection_and_direction():
    net, entry, exit_, resid = _stub_network()
    grid = _grid(net, SimConfig(assignment="spt", bank_tag="test"))
    assert set(grid.gateway_nodes) == {entry, exit_}          # residential stub is NOT a gateway
    assert grid.n_gateways == 2 and grid.n_zones == grid.n_cells + 2
    is_orig = dict(zip(grid.gateway_nodes, grid.gateway_is_origin))
    assert is_orig[entry] and not is_orig[exit_]
    assert (grid.gateway_weight == 3 * 3.0).all()             # lanes 3 × motorway weight 3.0
    assert grid.node_zone[entry] >= grid.n_cells              # gateways get their own zone
    assert grid.node_zone[resid] == -1


def test_gateway_masses_scaled_and_directional():
    net, entry, exit_, _ = _stub_network()
    cfg = SimConfig(assignment="spt", bank_tag="test", gateway_share_range=(0.4, 0.4))
    grid = _grid(net, cfg)
    rng = np.random.default_rng(0)
    theta = sample_theta(cfg, grid.n_cells, rng)
    internal_P, internal_A = theta.P.sum(), theta.A.sum()
    theta = extend_theta_gateways(theta, grid, cfg, rng)
    assert theta.gateway_share == pytest.approx(0.4)
    gw_P, gw_A = theta.P[grid.n_cells:], theta.A[grid.n_cells:]
    np.testing.assert_allclose(gw_P.sum(), 0.4 * internal_P)  # γ-pinned totals
    np.testing.assert_allclose(gw_A.sum(), 0.4 * internal_A)
    z_entry = grid.node_zone[entry] - grid.n_cells
    z_exit = grid.node_zone[exit_] - grid.n_cells
    assert gw_P[z_entry] > 0 and gw_A[z_entry] == 0           # entry: origin-only
    assert gw_A[z_exit] > 0 and gw_P[z_exit] == 0             # exit: destination-only

    T = gravity_demand(theta, grid, min_trip_dist_m=0.0)
    assert np.isfinite(T).all()
    assert T[:, grid.node_zone[entry]].sum() == 0             # nothing routes INTO an entry
    assert T[grid.node_zone[exit_], :].sum() == 0             # nothing departs FROM an exit
    assert T[grid.node_zone[entry], grid.node_zone[exit_]] > 0   # through traffic exists


def test_gateway_stubs_carry_flow():
    net, entry, exit_, _ = _stub_network()
    cfg = SimConfig(assignment="spt", bank_tag="test", n_route_draws=4,
                    gateway_share_range=(0.5, 0.5))
    grid = _grid(net, cfg)
    rng = np.random.default_rng(1)
    theta = extend_theta_gateways(sample_theta(cfg, grid.n_cells, rng), grid, cfg, rng)
    flow = _route(net, grid, gravity_demand(theta, grid, 0.0), rng, cfg, sigma=0.1)
    assert flow[entry] > 0 and flow[exit_] > 0                # boundary motorways carry flow

    rng2 = np.random.default_rng(1)                           # determinism incl. gateway draws
    theta2 = extend_theta_gateways(sample_theta(cfg, grid.n_cells, rng2), grid, cfg, rng2)
    flow2 = _route(net, grid, gravity_demand(theta2, grid, 0.0), rng2, cfg, sigma=0.1)
    np.testing.assert_array_equal(flow, flow2)


def test_min_trip_dist_screens_short_pairs():
    net, *_ = _stub_network()
    cfg = SimConfig(assignment="spt", bank_tag="test")
    grid = _grid(net, cfg)
    theta = extend_theta_gateways(sample_theta(cfg, grid.n_cells, np.random.default_rng(2)),
                                  grid, cfg, np.random.default_rng(2))
    T0 = gravity_demand(theta, grid, min_trip_dist_m=0.0)
    T = gravity_demand(theta, grid, min_trip_dist_m=250.0)   # ring edges are 100 m → 1–2 hop
    short = (grid.d_ij < 250.0) & np.isfinite(grid.d_ij)
    np.fill_diagonal(short, False)
    assert short.any(), "test net must contain a sub-threshold pair"
    assert (T[short] == 0).all()                              # screened
    assert T0[short].sum() > 0                                # ...and it was real demand before
    np.testing.assert_allclose(T.sum(), theta.total_volume)   # volume conserved (renormalized)


def test_lane_weighting_scales_cell_masses():
    from syntofi.synthetic.demand import apply_lane_weighting
    net, *_ = _stub_network()
    grid = _grid(net, SimConfig(assignment="spt", bank_tag="test"))
    assert grid.cell_lane_weight.mean() == pytest.approx(1.0)
    theta0 = sample_theta(SimConfig(), grid.n_cells, np.random.default_rng(5))
    theta = apply_lane_weighting(theta0, grid)
    np.testing.assert_allclose(theta.P, theta0.P * grid.cell_lane_weight)
    with pytest.raises(ValueError, match="before extend_theta_gateways"):
        cfg = SimConfig(assignment="spt", bank_tag="test")
        apply_lane_weighting(extend_theta_gateways(theta0, grid, cfg,
                                                   np.random.default_rng(5)), grid)
