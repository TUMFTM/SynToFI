"""H3 hexagonal origin-destination (OD) zones and boundary gateways for the synthetic-flow generator.

- ``H3Grid`` exposes ``n_zones``, ``node_zone``, ``representatives`` and the zone-to-zone costs
  ``c_ij``/``d_ij`` used by ``demand.sample_theta``/``gravity_demand``. Cells are H3 hexagons at
  ``SimConfig.h3_res`` (res 8 ≈ 0.74 km²).
- Door model: each cell keeps a list of eligible trip endpoints (doors), re-sampled every routing
  draw with probability ∝ street length inside the cell; motorway and ramp segments are never
  doors, because trips cannot start or end on them.
- Gateways: boundary roads outside the routable core become external zones that add through-traffic.
- Internal cells use domain nodes in the largest strongly connected component (SCC). External
  gateway zones represent boundary entry/exit stubs; infeasible gateway OD directions are masked.
- Caches (``cij``, ``door_w`` Parquet files) go to the city's bank directory under ``data/sim/``.
"""
import json
import logging
from dataclasses import dataclass

import numpy as np

from syntofi.config import SimConfig
from syntofi.synthetic.assignment import SegmentNetwork
from syntofi.synthetic.demand import _free_flow_cij

logger = logging.getLogger(__name__)

_H3_CIJ_CACHE_VERSION = 2   # cache key version: gateway zones are appended to the representatives
_DOOR_CACHE_VERSION = 1     # cache key version of the door model: clipped-length weights, no motorway/ramp
# Road groups that can never be trip doors — a trip cannot start or end ON a motorway or
# ramp; they receive flow through routing only.
_DOOR_EXCLUDED_GROUPS = ("motorway_trunk", "link_ramp")


def _door_weights(city: str, net: SegmentNetwork, cells: list, members: list,
                  cfg: SimConfig) -> tuple[list, list]:
    """Per H3 cell: eligible door segments + sampling weights ∝ street length INSIDE the cell.

    Eligibility excludes ``_DOOR_EXCLUDED_GROUPS``. The weight is each segment's polyline
    clipped to the cell polygon (a long segment whose midpoint lies in the cell contributes
    only its in-cell portion — full length would overweight segments that merely pass
    through). Requires the build's ``edge_geometry.parquet`` — NO fallback to full length.
    Cached per (city, h3_res, excluded groups)."""
    import h3
    import pandas as pd
    from shapely.geometry import LineString, Polygon

    from syntofi.config import ModelConfig
    from syntofi.synthetic.vocab import encode_road_type
    from syntofi.utils.io_utils import parquet_cache_path, read_parquet_cache

    n_cells = len(cells)
    params = {"v": _DOOR_CACHE_VERSION, "city": city, "h3_res": cfg.h3_res,
              "excluded": list(_DOOR_EXCLUDED_GROUPS), "n_cells": n_cells}
    cache = parquet_cache_path(cfg.city_sim_dir(city), "door_w", params)
    hit = read_parquet_cache(cache)
    if hit is None:
        geom_path = cfg.city_dir(city) / "edge_geometry.parquet"
        if not geom_path.exists():
            raise FileNotFoundError(
                f"{geom_path} missing — door weights need true segment shapes (rebuild the "
                f"city with build_world_city); clipped-length weights have NO fallback")
        g = pd.read_parquet(geom_path).sort_values("node_idx")
        if len(g) != net.n:
            raise ValueError(f"{geom_path}: {len(g)} geometries for {net.n} nodes")
        paths = g["geometry_lonlat"].to_numpy()
        wm = ModelConfig()
        gidx = encode_road_type(net.nodes_df["road_type"], wm)
        excluded = np.isin(gidx, [wm.group_order.index(x) for x in _DOOR_EXCLUDED_GROUPS])
        rows = []
        for z in range(n_cells):
            clat, _clon = h3.cell_to_latlng(cells[z])
            kx = 111320.0 * np.cos(np.radians(clat))   # lon°→m at cell latitude; lat°→m below
            poly = Polygon([(lng * kx, lat * 111320.0) for lat, lng in h3.cell_to_boundary(cells[z])])
            for node in members[z]:
                if excluded[node]:
                    continue
                pts = [(float(p[0]) * kx, float(p[1]) * 111320.0) for p in paths[node]]
                if len(pts) < 2:          # a point has no in-cell length, like clipped == 0 below
                    continue
                clipped = LineString(pts).intersection(poly).length
                if clipped > 0:
                    rows.append((z, int(node), float(clipped)))
        hit = pd.DataFrame(rows, columns=["cell", "node_idx", "weight"])
        hit.to_parquet(cache, index=False)
        logger.info("%s: door weights built — %d doors over %d cells → %s",
                    city, len(hit), n_cells, cache.name)
    dm, dw = [], []
    for z in range(n_cells):
        sub = hit[hit["cell"] == z]
        m = sub["node_idx"].to_numpy(np.int64)
        w = sub["weight"].to_numpy(np.float64)
        dm.append(m)
        dw.append(w / w.sum() if w.sum() > 0 else w)   # empty: a doorless cell (flagged by build)
    return dm, dw


def _bfs_hits(indptr: np.ndarray, indices: np.ndarray, start: int, target: np.ndarray,
              max_hops: int = 200) -> bool:
    """Does a directed BFS over the CSR adjacency from `start` reach any node with target=True?
    Bounded at `max_hops` frontier expansions (boundary stubs are short chains)."""
    frontier = [start]
    seen = {start}
    for _ in range(max_hops):
        nxt = []
        for u in frontier:
            for v in indices[indptr[u]:indptr[u + 1]]:
                if target[v]:
                    return True
                if v not in seen:
                    seen.add(int(v))
                    nxt.append(int(v))
        if not nxt:
            return False
        frontier = nxt
    return False


def _demand_nodes(city: str, scc: np.ndarray, lon: np.ndarray, lat: np.ndarray,
                  cfg: SimConfig) -> np.ndarray:
    """Routable nodes that may carry demand: those inside the city's `domain_bbox`.

    The 0.5 km connectivity ring outside the domain carries routed flow but no trip ends, as
    `build_world_city` defines it; trip ends there would double-count the gateway cordon. Raises
    when the key is absent.

    Gateways are NOT affected and must not be: `_detect_gateways` selects from `~in_core`, i.e.
    exactly the boundary stubs outside the routable core, while cells are built from this set — the
    two are disjoint by construction.
    """
    qc_path = cfg.city_dir(city) / "qc.json"
    if not qc_path.is_file():
        raise ValueError(f"zone_scope='domain' needs {qc_path} to read domain_bbox")
    box = json.loads(qc_path.read_text()).get("domain_bbox")
    if box is None:
        raise ValueError(f"{city}: qc.json has no 'domain_bbox', so the demand domain is undefined")
    west, south, east, north = (float(v) for v in
                                (box.split(",") if isinstance(box, str) else box))
    inside = ((lon[scc] >= west) & (lon[scc] <= east)
              & (lat[scc] >= south) & (lat[scc] <= north))
    kept = scc[inside]
    if not len(kept):
        raise ValueError(f"{city}: no routable node lies inside domain_bbox {box} — the graph and "
                         f"the recorded domain disagree")
    logger.info("%s: zone_scope=domain keeps %d/%d routable nodes for demand (%d in the "
                "connectivity ring become conduit-only)", city, len(kept), len(scc),
                len(scc) - len(kept))
    return kept


def _detect_gateways(net: SegmentNetwork, scc: np.ndarray,
                     cfg: SimConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """External stations: boundary stubs of the gateway classes, outside the routable core.

    Entry gateway = in-degree 0 (the road enters the map here) AND can reach the core →
    origin-only. Exit gateway = out-degree 0 AND reachable from the core → destination-only.
    Weight (relative external mass) = num_lanes × class weight. Deterministic (ascending ids).
    Returns (nodes, is_origin, weight)."""
    rt = net.nodes_df["road_type"].astype(str).to_numpy()
    lanes = net.nodes_df["num_lanes"].to_numpy(dtype=np.float64)
    in_core = np.zeros(net.n, dtype=bool)
    in_core[scc] = True
    indeg = np.bincount(net.cols, minlength=net.n)
    outdeg = np.bincount(net.rows, minlength=net.n)

    fwd = net._csr(net.t0)
    rev = fwd.T.tocsr()
    entries, exits = [], []
    for i in np.flatnonzero(~in_core):
        if rt[i] not in cfg.gateway_class_weight:
            continue
        if indeg[i] == 0 and outdeg[i] > 0 and _bfs_hits(fwd.indptr, fwd.indices, int(i), in_core):
            entries.append(int(i))
        elif outdeg[i] == 0 and indeg[i] > 0 and _bfs_hits(rev.indptr, rev.indices, int(i), in_core):
            exits.append(int(i))
    nodes = np.array(entries + exits, dtype=np.int64)
    is_origin = np.array([True] * len(entries) + [False] * len(exits), dtype=bool)
    weight = lanes[nodes] * np.array([cfg.gateway_class_weight[rt[i]] for i in nodes])
    logger.info("gateways: %d entry + %d exit stubs (classes %s)", len(entries), len(exits),
                sorted({rt[i] for i in nodes}) if len(nodes) else "—")
    return nodes, is_origin, weight


@dataclass
class H3Grid:
    """H3-cell zones over a city + gateway zones: member lists + cached zone costs."""
    city: str
    cells: list                  # zone ids: sorted H3 cells, then "gw_in:{n}"/"gw_out:{n}"
    members: list                # per zone: np.ndarray of member dual nodes (ascending)
    representatives: np.ndarray  # (n_zones,) member nearest the cell centroid (gateways: itself)
    node_zone: np.ndarray        # (n_nodes,) zone of each dual node; -1 if outside the internal domain cells and gateways
    c_ij: np.ndarray             # (n_zones, n_zones) free-flow travel time between reps, s;
                                 # inf only on demand-infeasible gateway directions
    d_ij: np.ndarray             # (n_zones, n_zones) length_m_plus_turn_s between reps: segment metres plus turn seconds
                                 # (same structure; drives the min_trip_dist_m demand screen)
    n_cells: int                 # number of internal H3 zones (gateways occupy n_cells..n_zones)
    cell_lane_weight: np.ndarray  # (n_cells,) Σ num_lanes over member edges, mean-normalized
    gateway_nodes: np.ndarray    # (n_gw,) dual node of each gateway zone
    gateway_is_origin: np.ndarray  # (n_gw,) True = entry stub (origin-only)
    gateway_weight: np.ndarray   # (n_gw,) capacity proxy: lanes × class weight
    door_members: list           # per zone: eligible door segments (no motorway/ramp)
    door_weights: list           # per zone: door probabilities ∝ street length INSIDE the cell
    doorless: np.ndarray         # (n_cells,) True = no eligible door mass → zone gets NO demand

    @property
    def n_zones(self) -> int:
        return len(self.cells)

    @property
    def n_gateways(self) -> int:
        return len(self.gateway_nodes)

    @classmethod
    def build(cls, city: str, net: SegmentNetwork, cfg: SimConfig) -> "H3Grid":
        import h3

        nodes = net.nodes_df
        scc = net.largest_scc_nodes()
        if len(scc) < net.n:
            logger.info("%s: %d/%d dual nodes outside the largest SCC — excluded from zones",
                        city, net.n - len(scc), net.n)
        lon = nodes["lon"].to_numpy(dtype=np.float64)
        lat = nodes["lat"].to_numpy(dtype=np.float64)
        # A SEPARATE set, deliberately: `scc` still defines the routable core that
        # `_detect_gateways` reads, so narrowing the demand set can never promote a ring node into a
        # gateway. Only which nodes may carry trip ends changes.
        demand_nodes = _demand_nodes(city, scc, lon, lat, cfg)

        by_cell: dict[str, list[int]] = {}
        for node in demand_nodes:                            # ascending → deterministic
            cell = h3.latlng_to_cell(lat[node], lon[node], cfg.h3_res)
            by_cell.setdefault(cell, []).append(int(node))

        cells = sorted(by_cell)
        members, reps = [], []
        node_zone = np.full(net.n, -1, dtype=np.int64)
        for z, cell in enumerate(cells):
            m = np.array(by_cell[cell], dtype=np.int64)
            node_zone[m] = z
            clat, clon = h3.cell_to_latlng(cell)
            d2 = (lat[m] - clat) ** 2 + ((lon[m] - clon) * np.cos(np.radians(clat))) ** 2
            members.append(m)
            reps.append(int(m[np.argmin(d2)]))
        reps = np.array(reps, dtype=np.int64)
        n_cells = len(cells)
        lanes = nodes["num_lanes"].to_numpy(dtype=np.float64)
        cell_lane_weight = np.array([lanes[m].sum() for m in members])
        cell_lane_weight /= cell_lane_weight.mean()

        door_members, door_weights = _door_weights(city, net, cells, members, cfg)
        doorless = np.array([len(w) == 0 or w.sum() <= 0 for w in door_weights], dtype=bool)
        if doorless.any():
            logger.warning("%s: %d/%d cells have NO eligible door mass (motorway/ramp-only or "
                           "zero in-cell length) — they receive ZERO demand (recorded)",
                           city, int(doorless.sum()), n_cells)

        gw_nodes, gw_origin, gw_weight = _detect_gateways(net, scc, cfg)
        for g, orig in zip(gw_nodes, gw_origin):
            node_zone[g] = len(cells)
            cells.append(f"gw_{'in' if orig else 'out'}:{int(g)}")
            members.append(np.array([g], dtype=np.int64))
            door_members.append(np.array([g], dtype=np.int64))   # a gateway IS its own door
            door_weights.append(np.array([1.0]))
        reps = np.concatenate([reps, gw_nodes])

        # routing settings in the key: c_ij is seconds including the turn costs, so a cache written
        # under one turn model must not serve another (the fixed settings stay in the key unchanged)
        routing = [cfg.turn_cost_model, cfg.driving_side, cfg.turn_cost_scale,
                   cfg.junction_cost_model, cfg.signal_penalty_s, cfg.yield_penalty_s]
        c_ij = _free_flow_cij(city, net, reps, cfg,
                              params={"v": _H3_CIJ_CACHE_VERSION, "kind": "h3", "city": city,
                                      "h3_res": cfg.h3_res,
                                      "gateways": [int(g) for g in gw_nodes],
                                      "routing": routing})
        d_ij = _free_flow_cij(city, net, reps, cfg,
                              params={"v": _H3_CIJ_CACHE_VERSION, "kind": "h3_dij", "city": city,
                                      "h3_res": cfg.h3_res,
                                      "gateways": [int(g) for g in gw_nodes],
                                      "metric": cfg.trip_dist_metric},
                              weights=net.nodes_df["length"].to_numpy(dtype=np.float64))
        # finiteness required exactly where demand can flow: (cell | entry) → (cell | exit)
        o_ok = np.r_[np.ones(n_cells, dtype=bool), gw_origin]
        d_ok = np.r_[np.ones(n_cells, dtype=bool), ~gw_origin]
        bad = ~np.isfinite(c_ij[np.ix_(o_ok, d_ok)])
        if bad.any():
            raise RuntimeError(f"{city}: {int(bad.sum())} demand-feasible zone pairs have "
                               f"non-finite free-flow cost — a gateway stub does not actually "
                               f"connect to the core (detection bug)")
        sizes = np.array([len(m) for m in members[:n_cells]])
        logger.info("%s: %d H3 cells (res %d) + %d gateways, members/cell p50/p95 = %d/%d, "
                    "c_ij median %.1f min", city, n_cells, cfg.h3_res, len(gw_nodes),
                    int(np.median(sizes)), int(np.quantile(sizes, 0.95)),
                    float(np.median(c_ij[np.isfinite(c_ij) & (c_ij > 0)])) / 60.0)
        return cls(city=city, cells=cells, members=members, representatives=reps,
                   node_zone=node_zone, c_ij=c_ij, d_ij=d_ij, n_cells=n_cells,
                   cell_lane_weight=cell_lane_weight, gateway_nodes=gw_nodes,
                   gateway_is_origin=gw_origin, gateway_weight=gw_weight,
                   door_members=door_members, door_weights=door_weights, doorless=doorless)

    def sample_endpoints(self, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Per zone, min(k, positive-weight doors) endpoint edges drawn WITHOUT replacement,
        with probability ∝ in-cell street length (door model — motorways/ramps are never
        doors). Doorless zones yield no picks; their demand is zeroed upstream
        (``demand.mask_doorless``). Called once per routing draw — the re-sampling is what lets
        every eligible edge eventually carry endpoint traffic."""
        picks, zones = [], []
        for z, (m, w) in enumerate(zip(self.door_members, self.door_weights)):
            size = min(k, int(np.count_nonzero(w)))
            if size == 0:
                continue
            picks.append(rng.choice(m, size=size, replace=False, p=w))
            zones.append(np.full(size, z, dtype=np.int64))
        conn_nodes = np.concatenate(picks)
        conn_zone = np.concatenate(zones)
        return conn_nodes, conn_zone

