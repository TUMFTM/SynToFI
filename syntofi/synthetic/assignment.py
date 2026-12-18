"""Route the demand of one demand scenario onto the road graph: the assignment step of the synthetic-flow generator.

- Shortest-path (``spt``) assignment on the dual graph (road segment = node, turn = edge): free-flow
  times perturbed per routing draw, all-or-nothing loading, flow = mean over draws.
- Costs live on segments: the weight of turn u→v is the travel time of segment v plus a fixed turn
  cost, and the origin segment's own time is added once, so standard edge-weighted Dijkstra applies.
- Inputs: ``graph_nodes.csv`` / ``graph_edges.csv`` of a city (free-flow time t0 = length/speed in
  m and m/s). Capacity = lanes × per-lane default; it only feeds the bank log's v/c share (no
  congestion feedback).
- Library module, called by ``syntofi.synthetic.sim_bank``; serves the paper's description of the
  synthetic flows (route choice and turn costs).
"""
import logging

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from syntofi.config import SimConfig, ModelConfig
from syntofi.synthetic.vocab import encode_road_type

logger = logging.getLogger(__name__)


class SegmentNetwork:
    """Dual graph with free-flow times, capacities, turn costs and shortest paths.

    Node order is ``node_idx`` (contiguous 0..N-1, validated). Dual edges are deduplicated and
    self-loops dropped (they can never lie on a shortest path; weights are strictly positive).
    """

    def __init__(self, nodes_df: pd.DataFrame, edges_df: pd.DataFrame, cfg: SimConfig) -> None:
        feature_cfg = ModelConfig()                                    # the fixed road-group vocabulary
        nodes_df = nodes_df.sort_values("node_idx").reset_index(drop=True)
        self.n = len(nodes_df)
        if not np.array_equal(nodes_df["node_idx"].to_numpy(), np.arange(self.n)):
            raise ValueError("node_idx is not contiguous 0..N-1")

        length = nodes_df["length"].to_numpy(dtype=np.float64)
        speed = nodes_df["speed"].to_numpy(dtype=np.float64)          # m/s (builder convention)
        lanes = nodes_df["num_lanes"].to_numpy(dtype=np.float64)
        if (length <= 0).any() or (speed <= 0).any():
            raise ValueError(f"non-positive length/speed on {(length <= 0).sum()}/"
                             f"{(speed <= 0).sum()} segments — cannot form free-flow times")
        if (lanes < 1).any():
            raise ValueError(f"num_lanes < 1 on {(lanes < 1).sum()} segments")
        self.t0 = length / speed                                       # seconds

        group_idx = encode_road_type(nodes_df["road_type"], feature_cfg)
        per_lane = np.array([cfg.capacity_per_lane[g] for g in feature_cfg.group_order])
        self.capacity = lanes * per_lane[group_idx]                    # veh/h, strictly > 0

        pairs = edges_df[["source_node_idx", "target_node_idx"]].to_numpy(dtype=np.int64)
        pairs = np.unique(pairs, axis=0)                               # csr would SUM duplicates
        loops = pairs[:, 0] == pairs[:, 1]
        if loops.any():
            logger.info("dropping %d self-loop dual edges", int(loops.sum()))
            pairs = pairs[~loops]
        self.rows, self.cols = pairs[:, 0], pairs[:, 1]
        self.cfg = cfg
        self.nodes_df = nodes_df
        self.turn_cost = turn_costs(nodes_df, self.rows, self.cols, cfg)      # seconds per dual edge

    @classmethod
    def load_city(cls, city: str, cfg: SimConfig) -> "SegmentNetwork":
        cdir = cfg.city_dir(city)
        nodes_df = pd.read_csv(cdir / "graph_nodes.csv", dtype={"osm_edge_id": str})
        edges_df = pd.read_csv(cdir / "graph_edges.csv")
        return cls(nodes_df, edges_df, cfg)

    def _csr(self, t: np.ndarray) -> csr_matrix:
        return csr_matrix((t[self.cols] + self.turn_cost, (self.rows, self.cols)),
                          shape=(self.n, self.n))

    def shortest(self, t: np.ndarray, sources: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Multi-source Dijkstra at segment costs ``t`` plus turn seconds → (dist, predecessors).

        ``dist[k, v]`` excludes the source segment's own cost t[sources[k]] (added once by
        callers); it includes the destination's via the last edge weight. The turn seconds are
        added whatever ``t`` is — the recorded min-trip distance is metres PLUS turn seconds.
        """
        return dijkstra(self._csr(t), directed=True, indices=sources, return_predecessors=True)

    def largest_scc_nodes(self) -> np.ndarray:
        """Node ids of the largest strongly connected component (ascending)."""
        _, labels = connected_components(self._csr(self.t0), directed=True, connection="strong")
        return np.flatnonzero(labels == np.bincount(labels).argmax())


#: Turn costs in SECONDS from the auto-costing model of the Valhalla routing engine (src/sif/autocost.cc).
#: "favourable" = the turn that does not cross oncoming traffic (right where one drives on the
#: right); "unfavourable" = the one that does. Valhalla ships two mirror-image arrays for exactly
#: this reason. Its road-density multiplier is not applied, to keep one cost factor.
VALHALLA_TURN_COSTS = {"straight": 0.5, "slight": 0.75, "favourable": 1.0,
                       "favourable_sharp": 1.5, "unfavourable": 2.5,
                       "unfavourable_sharp": 3.5, "reverse": 9.5}
#: Angle bands, in degrees of deviation from straight ahead. These cutoffs are this code's choice,
#: not taken from Valhalla.
TURN_BANDS = (10.0, 45.0, 135.0, 170.0)     # straight | slight | turn | sharp | reverse


def turn_costs(nodes_df: pd.DataFrame, rows: np.ndarray, cols: np.ndarray,
               cfg: SimConfig) -> np.ndarray:
    """Fixed per-turn cost in seconds for every dual edge (Valhalla's table, unscaled).

    ``cfg.turn_cost_scale`` is not applied: it is fixed at 1.0 and recorded in the bank fingerprint
    only. Scale-free: the cost never depends on flow, so segment flow stays exactly linear in the demand
    level and the flow shares the model trains on do not depend on it.

    Raises in the two cases where a cost cannot be trusted: a graph without bearings cannot
    classify a turn, and an unknown driving side would invert the penalty.
    """
    if cfg.driving_side not in ("left", "right"):
        raise ValueError(f"driving_side is {cfg.driving_side!r} — "
                         f"derive it with `-m syntofi.graph.driving_side`; a wrong side inverts the "
                         f"penalty instead of weakening it")
    if "chord_bearing_deg" not in nodes_df.columns:
        raise ValueError("turn costs need chord_bearing_deg; this graph has no bearings, and a "
                         "default would invent a turn geometry that is not there")

    b = nodes_df["chord_bearing_deg"].to_numpy(dtype=np.float64)
    d = -((-(b[cols] - b[rows]) + 180.0) % 360.0 - 180.0)   # (-180, 180], + = RIGHT turn
    a = np.abs(d)
    straight, slight, turn, sharp = TURN_BANDS
    # positive d is a right turn (`python -m syntofi.graph.driving_side` checks this sign against an
    # independent bearing); a right turn crosses oncoming traffic only where one drives on the LEFT
    unfavourable = (d > 0) if cfg.driving_side == "left" else (d < 0)
    c = np.full(len(d), VALHALLA_TURN_COSTS["reverse"])
    c = np.where(a <= sharp,
                 np.where(unfavourable, VALHALLA_TURN_COSTS["unfavourable_sharp"],
                          VALHALLA_TURN_COSTS["favourable_sharp"]), c)
    c = np.where(a <= turn,
                 np.where(unfavourable, VALHALLA_TURN_COSTS["unfavourable"],
                          VALHALLA_TURN_COSTS["favourable"]), c)
    c = np.where(a <= slight, VALHALLA_TURN_COSTS["slight"], c)
    c = np.where(a <= straight, VALHALLA_TURN_COSTS["straight"], c)
    logger.info("turn costs (%s, %s-hand): mean %.2f s over %d turns, %.1f%% unfavourable",
                cfg.turn_cost_model, cfg.driving_side, float(c.mean()),
                len(c), 100.0 * float(unfavourable.mean()))
    return c


def _load_on_paths(n: int, dist: np.ndarray, pred: np.ndarray, conn_nodes: np.ndarray,
                   D: np.ndarray) -> np.ndarray:
    """Accumulate the OD matrix ``D`` onto precomputed shortest paths → per-node flow.

    Every segment on a used path carries the demand, origin and destination segments included.
    Accumulation walks all predecessor chains in parallel (vectorized over OD pairs).
    """
    oi, dj = np.nonzero(D > 0.0)
    if not np.isfinite(dist[oi, conn_nodes[dj]]).all():
        raise RuntimeError("positive demand between unreachable connectors — connectors must "
                           "lie in one SCC, which H3Grid.build guarantees for the graph it was built on")
    flow = np.zeros(n)
    cur, org, wt = conn_nodes[dj].copy(), oi, D[oi, dj]
    while cur.size:
        np.add.at(flow, cur, wt)
        nxt = pred[org, cur]          # -9999 at each chain's own origin → chain done
        keep = nxt >= 0
        cur, org, wt = nxt[keep], org[keep], wt[keep]
    return flow


def all_or_nothing(net: SegmentNetwork, t: np.ndarray, conn_nodes: np.ndarray,
                   D: np.ndarray, chunk: int | None = None) -> np.ndarray:
    """Load the connector-level OD matrix ``D`` on shortest paths at times ``t`` → node flow.

    Chunked over ORIGIN sources: each batch's full everywhere-trees are computed, its rows of
    ``D`` are dropped onto the flow accumulator, and the trees are discarded before the next
    batch. Destinations are never restricted — every tree spans the whole network.

    ``chunk=None`` takes the size from ``net.cfg.source_chunk`` (a pure memory dial — any value
    gives identical flow up to float summation order, so this never changes a result).
    """
    if chunk is None:
        chunk = net.cfg.source_chunk
    if chunk < 1:
        raise ValueError(f"source chunk must be >= 1, got {chunk}")
    csr = net._csr(t)
    flow = np.zeros(net.n)
    for s0 in range(0, len(conn_nodes), chunk):
        sl = slice(s0, min(s0 + chunk, len(conn_nodes)))
        dist, pred = dijkstra(csr, directed=True, indices=conn_nodes[sl],
                              return_predecessors=True)
        flow += _load_on_paths(net.n, dist, pred, conn_nodes, D[sl])
    return flow


def _segment_junctions(net: SegmentNetwork) -> tuple[np.ndarray, np.ndarray]:
    """(from_junction, to_junction) per segment, parsed from ``osm_edge_id`` = "{u}-{v}-{k}"
    (the builder's OSM segment id format). Raises on any other shape — the conservation check
    must never run on guessed topology."""
    parts = net.nodes_df["osm_edge_id"].astype(str).str.split("-")
    n_parts = parts.map(len)
    if (n_parts != 3).any():
        bad = net.nodes_df.loc[n_parts != 3, "osm_edge_id"].iloc[0]
        raise ValueError(f"cannot parse junctions from osm_edge_id {bad!r} (want 'u-v-k')")
    return parts.str[0].to_numpy(), parts.str[1].to_numpy()


def audit_conservation(net: SegmentNetwork, flow: np.ndarray, orig: np.ndarray,
                       dest: np.ndarray, rel_tol: float = 1e-6) -> None:
    """Check flow conservation, a hard invariant of the generator: at every junction J,
    ``inflow(J) − outflow(J) + originating(J) − terminating(J) = 0`` where originating demand
    appears on segments leaving J and terminating demand disappears on segments entering J.
    This is the flow rule the graph network is meant to learn, so the generator must satisfy it exactly."""
    u, v = _segment_junctions(net)
    inflow = pd.Series(flow).groupby(v).sum()
    outflow = pd.Series(flow).groupby(u).sum()
    o_at = pd.Series(orig).groupby(u).sum()
    s_at = pd.Series(dest).groupby(v).sum()
    j = pd.concat([inflow, outflow, o_at, s_at], axis=1).fillna(0.0)
    j.columns = ["inflow", "outflow", "orig", "dest"]
    imbalance = (j["inflow"] - j["outflow"] + j["orig"] - j["dest"]).abs()
    scale = j.abs().max(axis=1).clip(lower=1.0)
    viol = imbalance > rel_tol * scale + 1e-6
    if viol.any():
        worst = (imbalance / scale).idxmax()
        raise RuntimeError(
            f"flow conservation violated at {int(viol.sum())}/{len(j)} junctions — worst at "
            f"junction {worst}: imbalance {imbalance[worst]:.4f} vs scale {scale[worst]:.1f} "
            f"(loading bug; the invariant the GNN learns from must hold exactly)")


def _wpct(values: np.ndarray, weights: np.ndarray, qs=(0.25, 0.5, 0.75)) -> list[float]:
    """Weighted percentiles of ``values`` (weights = demand). Empty → NaNs."""
    if values.size == 0 or weights.sum() <= 0:
        return [float("nan")] * len(qs)
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w) - 0.5 * w
    cum /= w.sum()
    return [float(np.interp(q, cum, v)) for q in qs]


def _trip_stats(T: np.ndarray, grid) -> dict:
    """Realized demand-weighted trip distribution from the zone OD ``T`` and cached zone costs.

    Splits demand into internal (cell↔cell), in_out (gateway↔cell), and through (gateway↔gateway)
    and reports demand-weighted p25/50/75 trip time (min) and network length (km). This is the
    *intended-trip* distribution (θ · gravity), independent of the routing perturbation; it is
    recorded per demand scenario to check that trip times are realistic."""
    n_cells = grid.n_cells
    oi, dj = np.nonzero(T > 0)
    if oi.size == 0:
        raise ValueError("empty OD matrix — no trips to summarize")
    w = T[oi, dj]
    t_min = grid.c_ij[oi, dj] / 60.0
    is_gw_o, is_gw_d = oi >= n_cells, dj >= n_cells
    cat = np.where(is_gw_o & is_gw_d, "through",
                   np.where(is_gw_o | is_gw_d, "in_out", "internal"))
    total = float(w.sum())
    return {"trip_time_min_p25_50_75": _wpct(t_min, w),
            "demand_share": {c: float(w[cat == c].sum() / total)
                             for c in ("internal", "in_out", "through")},
            # d_ij is metres plus turn seconds (trip_dist_metric), so this length includes the turns
            "trip_len_km_p25_50_75": _wpct(grid.d_ij[oi, dj] / 1000.0, w)}


def route_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance i.i.d. perturbation per road segment (``tt_noise_mode="edge"``, the only mode
    ``SimConfig`` accepts; ``tt_noise_rho`` is recorded in the bank fingerprint only).

    Draws exactly ``rng.standard_normal(n)`` and nothing else, so the random stream, and with it
    every generated bank, is reproducible bit for bit.
    """
    return rng.standard_normal(n)


def spt_draw(net: SegmentNetwork, grid, T: np.ndarray, cfg: SimConfig, sigma: float,
             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ONE perturbed-times routing draw → (flow, orig, dest) for that draw.

    The unit of parallel work in the bank (one task per demand scenario and draw): multiply every
    segment's free-flow time by ``exp(sigma·N(0,1))``, sample this draw's doors (trip endpoints, ∝
    in-cell street length, never motorways or ramps), split the zone OD over them and load it
    all-or-nothing (chunked). ``orig``/``dest`` are the demand that starts/ends on each segment, for
    the junction-conservation check. ``sim_bank`` averages the draws of a scenario."""
    from syntofi.synthetic.demand import od_over_connectors

    t = net.t0 * np.exp(sigma * route_noise(net.n, rng))
    conn_nodes, conn_zone = grid.sample_endpoints(cfg.endpoints_per_cell, rng)
    D = od_over_connectors(T, conn_zone)
    if not np.isclose(D.sum(), T.sum(), rtol=1e-9):
        raise RuntimeError(f"demand lost at the connector split: T {T.sum():.3f} → D "
                           f"{D.sum():.3f} — a zone with demand has no doors; T must pass "
                           f"demand.mask_doorless first")
    orig = np.zeros(net.n); dest = np.zeros(net.n)
    np.add.at(orig, conn_nodes, D.sum(axis=1))
    np.add.at(dest, conn_nodes, D.sum(axis=0))
    return all_or_nothing(net, t, conn_nodes, D), orig, dest

