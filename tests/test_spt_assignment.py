"""SPT (stochastic perturbed-times) assignment: determinism, dispersion, conservation, H3 zones.

Per routing draw, segment travel times are perturbed multiplicatively and trip endpoints
re-sampled without replacement per cell, weighted by clipped street length; flow = mean over draws.
These tests check: (1) seed determinism, (2) the perturbation actually diversifies routes on a
network with parallel alternatives, (3) demand conservation onto origin/destination edges,
(4) H3Grid partitions the SCC, (5) config plumbing/validation.
"""
import numpy as np
import pandas as pd
import pytest

from syntofi.config import SimConfig
from syntofi.synthetic.assignment import SegmentNetwork, spt_draw
from syntofi.synthetic.sim_bank import _assemble_spt
from syntofi.utils.city_paths import new_city_dir


def _diamond_network() -> SegmentNetwork:
    """Two parallel routes of EQUAL free-flow time: 0→1→3 and 0→2→3 (all 100 m @ 10 m/s).

    With unperturbed times the tie is broken deterministically; with perturbation each draw
    picks whichever branch drew the shorter time — over draws BOTH branches carry flow.
    """
    nodes = pd.DataFrame({
        "node_idx": range(4), "length": [100.0] * 4, "speed": [10.0] * 4,
        "num_lanes": [1] * 4, "road_type": ["residential"] * 4,
        # junctions A-B / B-C / B-C / C-D: seg0 feeds B, both branches join at C, seg3 leaves C
        # (parallel B→C edges k=0,1) — consistent u-v-k so audit_conservation can parse it
        "osm_edge_id": ["A-B-0", "B-C-0", "B-C-1", "C-D-0"],
        "chord_bearing_deg": [0.0] * 4,                  # every turn straight: 0.5 s each
    })
    edges = pd.DataFrame({"source_node_idx": [0, 0, 1, 2], "target_node_idx": [1, 2, 3, 3]})
    return SegmentNetwork(nodes, edges, SimConfig(driving_side="right"))


class _TwoCellGrid:
    """Minimal H3Grid stand-in: cell 0 = {edge 0}, cell 1 = {edge 3}; branches are transit."""
    n_zones = 2
    n_cells = 2
    members = [np.array([0]), np.array([3])]
    c_ij = np.array([[0.0, 300.0], [300.0, 0.0]])   # 5 min between the two cells
    d_ij = np.array([[0.0, 3000.0], [3000.0, 0.0]])  # 3 km

    def sample_endpoints(self, k: int, rng: np.random.Generator):
        picks = [rng.choice(m, size=min(k, len(m)), replace=False) for m in self.members]
        return np.concatenate(picks), np.repeat(np.arange(2), [len(p) for p in picks])


def _T(vol: float = 12.0) -> np.ndarray:
    T = np.zeros((2, 2))
    T[0, 1] = vol
    return T


def _route(net, grid, T, rng, cfg, sigma):
    """The bank's routing path: one spawned stream per draw, `spt_draw` each, then `_assemble_spt`
    (mean over draws + junction-conservation check) → segment flow."""
    draws = [spt_draw(net, grid, T, cfg, sigma, r) for r in rng.spawn(cfg.n_route_draws)]
    return _assemble_spt(net, grid, T, {"sigma_tt": sigma}, draws)[1]


def test_spt_deterministic_from_seed():
    net, grid = _diamond_network(), _TwoCellGrid()
    cfg = SimConfig(assignment="spt", n_route_draws=4)
    f1 = _route(net, grid, _T(), np.random.default_rng(7), cfg, sigma=0.2)
    f2 = _route(net, grid, _T(), np.random.default_rng(7), cfg, sigma=0.2)
    np.testing.assert_array_equal(f1, f2)


def test_spt_disperses_over_parallel_routes():
    net, grid = _diamond_network(), _TwoCellGrid()
    cfg = SimConfig(assignment="spt", n_route_draws=64)
    flow = _route(net, grid, _T(), np.random.default_rng(0), cfg, sigma=0.3)
    assert flow[1] > 0 and flow[2] > 0          # BOTH branches carry flow across draws
    np.testing.assert_allclose(flow[1] + flow[2], 12.0)   # branch flows partition the demand


def test_spt_conserves_demand_on_endpoints():
    net, grid = _diamond_network(), _TwoCellGrid()
    cfg = SimConfig(assignment="spt", n_route_draws=8)
    flow = _route(net, grid, _T(12.0), np.random.default_rng(1), cfg, sigma=0.1)
    np.testing.assert_allclose(flow[0], 12.0)   # origin edge carries all its trips, every draw
    np.testing.assert_allclose(flow[3], 12.0)   # destination edge likewise


def test_audit_conservation_catches_corrupted_flow():
    from syntofi.synthetic.assignment import audit_conservation
    net = _diamond_network()
    orig = np.array([12.0, 0, 0, 0]); dest = np.array([0, 0, 0, 12.0])
    audit_conservation(net, np.array([12.0, 6.0, 6.0, 12.0]), orig, dest)   # valid → no raise
    with pytest.raises(RuntimeError, match="conservation violated"):
        audit_conservation(net, np.array([12.0, 6.0, 6.0, 5.0]), orig, dest)  # sink leaks flow


def test_diversity_gate_flags_collapse_and_passes_diverse():
    """Bank diversity check: median pairwise centred R² across demand scenarios. A bank whose
    residual flow fields share one structured pattern (collapse) must exceed the threshold;
    independent fields must pass."""
    from syntofi.synthetic.sim_bank import _scenario_diversity, DIVERSITY_MAX_CENTERED_R2
    rng = np.random.default_rng(0)
    E, A, B = 200, rng.random(200) + 0.1, rng.random(200)
    collapse = A[None, :] + np.outer(rng.uniform(0.5, 2.0, 20), B)   # residuals all ∝ B → correlated
    assert _scenario_diversity(collapse)["median_centered_r2"] > DIVERSITY_MAX_CENTERED_R2
    indep = rng.random((20, E)) + 0.01                              # independent → uncorrelated residuals
    assert _scenario_diversity(indep)["median_centered_r2"] <= DIVERSITY_MAX_CENTERED_R2


def _ring_city(td, n: int = 40, motorway_nodes: tuple = ()):
    """Synthetic ring city in a tmp workspace, with edge_geometry.parquet (the door model
    needs true shapes, no fallback) and a qc.json domain_bbox around it — returns (cfg, net).
    Bearings turn 9 deg per segment, so every turn is 'straight' (0.5 s)."""
    import json
    from pathlib import Path
    rng = np.random.default_rng(0)
    road_type = ["motorway" if i in motorway_nodes else "residential" for i in range(n)]
    nodes = pd.DataFrame({
        "node_idx": range(n), "length": [100.0] * n, "speed": [10.0] * n,
        "num_lanes": [1] * n, "road_type": road_type,
        "lon": -3.70 + rng.uniform(0, 0.03, n), "lat": 40.41 + rng.uniform(0, 0.03, n),
        "chord_bearing_deg": np.arange(n) * 9.0 % 360.0,
    })
    edges = pd.DataFrame({"source_node_idx": list(range(n - 1)) + [n - 1],
                          "target_node_idx": list(range(1, n)) + [0]})   # ring → one SCC
    cfg = SimConfig(workspace=Path(td), h3_res=8, bank_tag="test", driving_side="right")
    cdir = new_city_dir("testcity", cfg.cities_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "qc.json").write_text(json.dumps({"domain_bbox": [-3.71, 40.40, -3.66, 40.45]}))
    geoms = pd.DataFrame({"node_idx": range(n), "geometry_lonlat": [
        [[lo, la], [lo + 0.001, la]] for lo, la in zip(nodes["lon"], nodes["lat"])]})
    geoms.to_parquet(cdir / "edge_geometry.parquet", index=False)
    return cfg, SegmentNetwork(nodes, edges, cfg)


def test_h3grid_partitions_scc(tmp_path):
    pytest.importorskip("h3")
    from syntofi.synthetic.h3_zones import H3Grid
    cfg, net = _ring_city(tmp_path)
    grid = H3Grid.build("testcity", net, cfg)
    assert (grid.node_zone >= 0).all()                       # ring = one SCC → all zoned
    assert sum(len(m) for m in grid.members) == 40           # partition, no dupes
    assert len({int(x) for m in grid.members for x in m}) == 40
    conn, zone = grid.sample_endpoints(3, np.random.default_rng(0))
    assert len(conn) == len(zone)
    zones_with_doors = [z for z in range(grid.n_zones) if len(grid.door_members[z])]
    assert (np.bincount(zone, minlength=grid.n_zones)[zones_with_doors] >= 1).all()


def test_door_model_excludes_motorways(tmp_path):
    """Motorway segments are never doors (trip endpoints) — flow reaches them only through routing."""
    pytest.importorskip("h3")
    from syntofi.synthetic.h3_zones import H3Grid
    mset = {0, 1, 2, 3, 4}
    cfg, net = _ring_city(tmp_path, motorway_nodes=tuple(mset))
    grid = H3Grid.build("testcity", net, cfg)
    all_doors = {int(x) for m in grid.door_members for x in m}
    assert all_doors.isdisjoint(mset)                        # eligibility
    rng = np.random.default_rng(1)
    for _ in range(20):
        conn, _ = grid.sample_endpoints(4, rng)
        assert mset.isdisjoint(conn.tolist())                # never sampled as endpoints


def test_doorless_zone_demand_is_masked(tmp_path):
    """A zone with no eligible door mass gets zero demand — explicitly, not silently lost."""
    pytest.importorskip("h3")
    from syntofi.synthetic.demand import mask_doorless
    from syntofi.synthetic.h3_zones import H3Grid
    cfg, net = _ring_city(tmp_path)
    grid = H3Grid.build("testcity", net, cfg)
    if not grid.doorless.any():                              # force one doorless zone
        grid.doorless = grid.doorless.copy(); grid.doorless[0] = True
    T = np.ones((grid.n_zones, grid.n_zones))
    Tm = mask_doorless(T, grid)
    z = int(np.flatnonzero(grid.doorless)[0])
    assert Tm[z, :].sum() == 0 and Tm[:, z].sum() == 0
    assert Tm.sum() < T.sum()                                # masked, and visibly so


def test_mask_doorless_pads_gateway_zones():
    """T spans cells+gateways but grid.doorless covers only the cells; gateways (appended after
    the cells) are external stations, never doorless, so a shorter mask is padded with False.
    A city can have more gateways than cells, so the mask length must not be assumed to match T."""
    from syntofi.synthetic.demand import mask_doorless

    class _Grid:                       # 3 cells (cell 1 doorless) + 2 gateway zones
        doorless = np.array([False, True, False])

    T = np.ones((5, 5))
    Tm = mask_doorless(T, _Grid())
    assert Tm[1, :].sum() == 0 and Tm[:, 1].sum() == 0       # doorless cell zeroed
    assert Tm[3, :].sum() > 0 and Tm[4, :].sum() > 0         # gateway zones untouched


def test_chunked_loading_matches_unchunked():
    """Chunking is a pure memory optimization: same flows up to float summation order."""
    from syntofi.synthetic.assignment import all_or_nothing
    net = _diamond_network()
    conn = np.array([0, 3])
    D = np.zeros((2, 2)); D[0, 1] = 12.0
    f_one = all_or_nothing(net, net.t0.copy(), conn, D, chunk=1)
    f_all = all_or_nothing(net, net.t0.copy(), conn, D, chunk=10 ** 9)
    np.testing.assert_allclose(f_one, f_all, rtol=1e-12)


def test_simconfig_accepts_spt():
    assert SimConfig(assignment="spt").n_route_draws == 10
    with pytest.raises(ValueError, match="assignment"):
        SimConfig(assignment="nope")


def test_trip_distance_metric(tmp_path):
    """Turn costs are seconds. The paper's banks measure the min-trip distance in metres PLUS turn seconds
    (`length_m_plus_turn_s`). On the ring each turn is 'straight' (0.5 s): d_ij is whole 100 m segments plus 0.5 per
    turn; c_ij keeps the turn seconds too."""
    pytest.importorskip("h3")
    from syntofi.synthetic.h3_zones import H3Grid
    cfg, net = _ring_city(tmp_path)
    assert np.allclose(net.turn_cost, 0.5)
    grid = H3Grid.build("testcity", net, cfg)
    off = ~np.eye(len(grid.d_ij), dtype=bool)
    metres = grid.d_ij // 100.0 * 100.0
    hops = metres / 100.0 - 1                                    # turns on each rep→rep path
    assert np.allclose(grid.d_ij[off], metres[off] + 0.5 * hops[off])
    assert np.allclose(grid.c_ij[off], 10.0 * (hops[off] + 1) + 0.5 * hops[off])
