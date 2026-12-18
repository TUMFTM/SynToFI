"""Write a LargeST district in KITS's input format, without changing KITS's code.

* Run: `python -m syntofi.largest.kits_export --city <city> --district <n> --graph routing|kernel --out <dir>`
  (step 2 of `scripts/largest/README.md`). Reads `data/cities/pems/<city>/{panel_nodes,nodes}.parquet`
  and `data/pems/ca_rn_adj.npy`; writes `PEMS07_wrapped.csv`, `PEMS07.csv` and `kits_columns.json`.

KITS's `pems07` path reads two files and caches a third:
  * `PEMS07_wrapped.csv` — `timestamps,0,1,…,N-1`, **0 encodes missing** (`replace(0, nan)` on load),
    and the index is **overwritten** by `pd.date_range(first, last, freq='5T')`, so the row count
    must equal that range exactly.
  * `PEMS07.csv` — a `(from, to, cost)` DIRECTED distance edge list over those same column ids.
  * `pems07_dist.npy` — a cache of the dense distance matrix. The loader prefers it silently, so
    a stale one makes new data run against an old graph. The launchers delete it on every copy.

The files go into KITS's own `datasets/pems07/` directory instead of a newly registered dataset name.
Registering one would mean editing `lib/__init__.py`, `lib/datasets/__init__.py` and `train.py`; this
way KITS runs with a one-line patch (`scripts/largest/kits/train.patch`), so its published code is what
is compared. It also keeps KITS's hardcoded `minmax(0, 1500)` scaler, which fits: `write` raises if a
district's 5-minute flows exceed 1500.

**Two sensor graphs, and which one is the fair test of KITS.** KITS is metric-blind — it applies
`exp(-(d/σ)²)` + a 0.1 threshold to whatever distance matrix it is given — but **every dataset it
ships uses road-network (driving) distance** (METR-LA/PEMS-BAY via DCRNN's `distances_*.csv`, PEMS07 via
a road-adjacency edge list), on which opposite carriageways are far apart and never connect.
`ca_rn_adj` is instead a **euclidean** kernel (two stations on opposite carriageways a few tens of
metres apart have similarity 1.0), which is why it wires the two sides of the median together. So the
two graphs differ in one factor, euclidean versus driving distance:

* `graph="kernel"` (`node_costs`) — LargeST's own published adjacency `ca_rn_adj.npy`, restricted to
  the district's block. It is a *kernel*, not distances, and LargeST does not publish the formula
  behind it (`generate_sd_dataset.ipynb` only subsets `ca_rn_adj`, and the repo has no
  `generate_adj.py`). The inversion therefore assumes the standard `a = exp(-(d/σ)²)` form.
  The assumption costs little: KITS re-derives its own `σ' = std(costs)` and re-applies its own
  Gaussian, so **any monotone-decreasing cost becomes a similarity with the same edge ranking.** A wrong
  constant cannot reorder the graph; it only moves where the 0.1 threshold falls, which is logged.

  **This graph is not wired like KITS's own PEMS07, and the difference matters.** The kernel is
  spatial and direction-blind, so it connects the two carriageways of a divided freeway (a northbound
  and a southbound station sit a few tens of metres apart across the median). A sizeable share of its
  edges, before and after KITS's threshold, joins opposite carriageways, which carry
  anti-correlated flow and have no physical connection. PEMS07 wires each sensor only to its immediate
  up- and downstream neighbour (directed chains per carriageway), so it never has such an edge.

* `graph="routing"` (`routing_costs`) — same road-following topology, only same-carriageway pairs (no
  median crossing), each node joined to its nearest neighbours along its carriageway with cost = the
  **along-road** distance; KITS's own kernel and threshold then keep a few near same-direction
  neighbours. This gives the moderate-degree, direction-respecting structure of KITS's own
  METR-LA/PEMS-BAY graphs at roughly the same density, so it changes only euclidean to driving
  distance. It is the KITS graph reported in the paper; `kernel` is kept because IGNNK
  (`ignnk_export`) is run on both graphs.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.graph.geometry import local_xy
from syntofi.largest import panel as P
from syntofi.utils.city_paths import city_dir
from syntofi.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)

CITY = "san_diego_2019_pems"
CA_ADJ = Path("data/pems/ca_rn_adj.npy")
OUT = Path("data/runs/largest_sd/kits_input")
#: KITS's own threshold, applied after its own kernel. Used here only to REPORT the resulting
#: density, never to filter — filtering stays entirely inside KITS's code.
KITS_ADJ_THRESHOLD = 0.1
#: PEMS07's mean degree after KITS's threshold (measured on KITS's PEMS07 files). The yardstick for
#: whether the graph handed to KITS is in the regime KITS was tuned on.
PEMS07_MEAN_DEGREE = 0.89


def node_costs(nodes: pd.DataFrame, district: int = P.DISTRICT,
               ca_adj: Path = CA_ADJ) -> pd.DataFrame:
    """LargeST's published adjacency → a (from, to, cost) edge list over canonical segment nodes.

    Station-level similarity is collapsed to node level by taking the **maximum** similarity across
    each pair of groups, i.e. the minimum distance — two segments are as close as their closest
    stations.
    """
    meta = P.stations(district)
    pos = {int(sid): i for i, sid in enumerate(meta["ID"])}          # station id → D11 block index
    idx2 = meta["ID2"].to_numpy()
    A = np.asarray(np.load(ca_adj, mmap_mode="r")[np.ix_(idx2, idx2)], dtype=np.float64)

    groups = [[pos[int(s)] for s in str(row).split(",")] for row in nodes["stations"]]
    n = len(groups)
    M = np.zeros((n, n))
    for i, gi in enumerate(groups):
        rows = A[gi]                                   # |gi| x n_stations
        for j, gj in enumerate(groups):
            if i != j:
                M[i, j] = rows[:, gj].max()
    np.fill_diagonal(M, 0.0)

    src, dst = np.nonzero(M)
    a = M[src, dst]
    cost = np.sqrt(-np.log(np.clip(a, 1e-12, 1.0 - 1e-12)))
    edges = pd.DataFrame({"from": src, "to": dst, "cost": cost})

    # Report the density KITS will actually see, by replaying its own kernel + threshold.
    sigma = float(cost.std())
    kept = int((np.exp(-((cost / sigma) ** 2)) >= KITS_ADJ_THRESHOLD).sum())
    logger.info("sensor graph: %d nodes, %d directed edges (mean out-degree %.1f); after KITS's own "
                "kernel at thr=%.2f, %d edges survive → mean degree %.1f (PEMS07: %.2f)",
                n, len(edges), len(edges) / n, KITS_ADJ_THRESHOLD, kept, kept / n,
                PEMS07_MEAN_DEGREE)
    if kept / n > 10 * PEMS07_MEAN_DEGREE:
        logger.warning("the graph handed to KITS is >10x denser than PEMS07's. That favours KITS "
                       "(more neighbours to aggregate), so it is a conservative choice, to be stated "
                       "with the results")
    return edges


def _carriageway_geometry(nodes: pd.DataFrame, district: int):
    """Basis for the road-following graph. Returns (fwy, x, y, order_by_fwy, cum_by_fwy):

    each node's dominant `Fwy` (route+direction) and local-metre position, and per carriageway the
    node order **along the road** (principal axis) plus the cumulative **along-road** distance at each
    ordered node (path length that follows the sensor chain, not a straight line). Opposite carriageways
    are different `Fwy` groups, so nothing here can ever join them. A carriageway with a single node
    has no neighbour to join and is left out of the two dicts (that node gets no edge).
    """
    meta = P.stations(district)
    sid = meta.set_index(meta["ID"].astype(int))
    lat, lon, fwy = [], [], []
    for row in nodes["stations"]:
        sub = sid.loc[[int(s) for s in str(row).split(",")]]
        lat.append(float(sub["Lat"].mean()))
        lon.append(float(sub["Lng"].mean()))
        fwy.append(str(sub["Fwy"].mode().iloc[0]))          # dominant carriageway of the collapsed node
    lat, lon, fwy = np.array(lat), np.array(lon), np.array(fwy)
    lat0 = float(np.radians(lat.mean()))
    x, y = local_xy(lat, lon, lat0)

    order_by_fwy, cum_by_fwy = {}, {}
    for f in np.unique(fwy):
        g = np.flatnonzero(fwy == f)
        if len(g) < 2:
            continue
        pts = np.column_stack([x[g], y[g]])
        vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2]
        order = g[np.argsort((pts - pts.mean(0)) @ vt[0])]   # position along the carriageway axis
        gaps = np.hypot(np.diff(x[order]), np.diff(y[order]))
        order_by_fwy[f] = order
        cum_by_fwy[f] = np.concatenate([[0.0], np.cumsum(gaps)])  # along-road distance at each node
    return fwy, x, y, order_by_fwy, cum_by_fwy


def _report_kits_degree(name: str, edges: pd.DataFrame, n: int, extra: str = "") -> None:
    sigma = float(edges["cost"].std())
    kept = int((np.exp(-((edges["cost"] / sigma) ** 2)) >= KITS_ADJ_THRESHOLD).sum())
    logger.info("%s graph: %d nodes, %d directed edges (mean degree %.1f); after KITS's kernel at "
                "thr=%.2f, %d survive → mean degree %.2f (PEMS07: %.2f)%s",
                name, n, len(edges), len(edges) / n, KITS_ADJ_THRESHOLD, kept, kept / n,
                PEMS07_MEAN_DEGREE, extra)


def routing_costs(nodes: pd.DataFrame, district: int = P.DISTRICT, knn: int = 5) -> pd.DataFrame:
    """Per-carriageway along-road distance graph — differs from the euclidean `node_costs` in one factor.

    Only same-carriageway pairs, so no median crossing. Each node is joined to its `knn` nearest
    **along-road** neighbours (path length along the carriageway, not straight-line), cost = that
    distance. KITS then applies its own `exp(-(d/σ)²)` + 0.1 threshold, leaving each node a few near
    same-direction neighbours — the moderate-degree, direction-respecting structure of KITS's own
    METR-LA / PEMS-BAY graphs, which are built on driving distance. `knn` is set so the post-threshold
    degree is close to the euclidean `kernel` graph's, so only the distance changes. `ca_rn_adj` joins
    nearby opposite carriageways at similarity 1.0; along-road distance never pairs them at all.
    """
    fwy, x, y, order_by_fwy, cum_by_fwy = _carriageway_geometry(nodes, district)
    rows = []
    for f, order in order_by_fwy.items():
        cum = cum_by_fwy[f]
        for i in range(len(order)):
            d = np.abs(cum - cum[i])
            near = np.argsort(d)[1:knn + 1]                  # skip self at position 0
            for j in near:
                rows.append((int(order[i]), int(order[j]), float(d[j])))
    edges = pd.DataFrame(rows, columns=["from", "to", "cost"]).drop_duplicates(["from", "to"])
    _report_kits_degree("routing", edges, len(nodes), f"; {len(order_by_fwy)} carriageways, knn={knn}")
    return edges


def write(city: str = CITY, out: Path = OUT, district: int = P.DISTRICT, graph: str = "routing") -> dict:
    """Write the two KITS input files plus the positional bridge. Returns a summary dict.

    `graph` selects the sensor graph: "routing" (along-road distance, the reported KITS graph) or
    "kernel" (LargeST's euclidean `ca_rn_adj`). See the module docstring.
    """
    cdir = city_dir(city)
    flows = pd.read_parquet(cdir / "panel_nodes.parquet")
    nodes = pd.read_parquet(cdir / "nodes.parquet")
    if list(flows.columns) != nodes["node_idx"].tolist():
        raise ValueError("panel_nodes columns and nodes.parquet disagree on node order — the "
                         "positional bridge to KITS would be wrong")

    out.mkdir(parents=True, exist_ok=True)
    # KITS reads 0 as missing. Genuine zeros become missing too; the canonical cell set applies the
    # same exclusion to every method, so all are scored on identical cells.
    wide = flows.copy()
    wide.columns = range(len(wide.columns))
    n_nan = int(wide.isna().to_numpy().sum())
    n_zero = int((wide.to_numpy() == 0).sum())
    wide = wide.fillna(0.0)
    wide.index.name = "timestamps"
    wide.to_csv(out / "PEMS07_wrapped.csv")

    builders = {"kernel": node_costs, "routing": routing_costs}
    if graph not in builders:
        raise ValueError(f"graph must be one of {sorted(builders)}, got {graph!r}")
    edges = builders[graph](nodes, district)
    edges.to_csv(out / "PEMS07.csv", index=False)
    (out / "kits_columns.json").write_text(json.dumps(
        {"city": city, "graph": graph, "column_to_node_idx": nodes["node_idx"].tolist(),
         "column_to_edge_id": nodes["edge_id"].tolist(),
         "n_slots": int(len(wide)), "freq": "5min",
         "start": str(flows.index[0]), "end": str(flows.index[-1])}, indent=2))

    summary = {"n_nodes": int(wide.shape[1]), "n_slots": int(len(wide)), "n_edges": int(len(edges)),
               "graph": graph,
               "pct_nan": round(100 * n_nan / wide.size, 3),
               "pct_zero_genuine": round(100 * n_zero / wide.size, 3),
               "max_flow": float(wide.to_numpy().max())}
    logger.info("wrote %s | %s", out, summary)
    if summary["max_flow"] > 1500:
        raise ValueError(f"max flow {summary['max_flow']:.0f} exceeds the minmax ceiling of 1500 "
                         "hardcoded in KITS's pems07 branch — the scaler would saturate silently")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", default=CITY)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--district", type=int, default=P.DISTRICT,
                    help="Caltrans district the city's stations come from (11 = San Diego, 4 = Bay Area)")
    ap.add_argument("--graph", choices=("routing", "kernel"), default="routing",
                    help="sensor graph: 'routing' = along-road distance (the structure of KITS's own "
                         "datasets; reported in the paper), 'kernel' = LargeST ca_rn_adj (euclidean)")
    args = ap.parse_args()
    write(args.city, args.out, args.district, args.graph)


if __name__ == "__main__":
    setup_logging("kits_export")
    main()
