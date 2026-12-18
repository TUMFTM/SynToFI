"""Write a LargeST district in IGNNK's input format, and map IGNNK's predictions back onto the cell set.

* Run per (graph, cell set) by `scripts/largest/run_ignnk.sh` (step 7 of `scripts/largest/README.md`):
  `python -m syntofi.largest.ignnk_export --mode write|extract --graph routing|kernel --tag a05_s1 --out <path>`.
* IGNNK (Wu et al., AAAI 2021, `github.com/Kaimaoge/IGNNK`) is an inductive kriging model: it learns to
  reconstruct randomly masked nodes of sampled subgraphs over a **distance-kernel sensor adjacency**.
  That is the graph family KITS uses, so the euclidean-versus-driving-distance choice applies too and
  the builders of `kits_export` are reused.

IGNNK's own `load_pems_data` reads a distance edge list and builds `W = exp(-(d/std)^2)`, zeroed below
0.1, exactly as KITS does. It is therefore given a DISTANCE edge list, not a ready kernel, so its own
loader builds the same effective graph KITS sees. `write` produces four files over **positional ids
`0..N-1`**, so IGNNK scores the SAME held-out detectors as every other method:

* `panel.npy`    — the N x T flow matrix (nodes x time), NaN->0 (0 = missing, as IGNNK's own
                   `inputs_omask[inputs == 0] = 0` treats it).
* `distance.csv` — a `from,to,cost` edge list from the chosen `kits_export` graph builder.
* `test_node.npy`— the cell set's held-out detectors as positions.
* `params.txt`   — `test_first n_test n_o n_m e_max`: the frozen 7/1/2 train/validation/test window,
                   the per-run subgraph size (IGNNK's default n_o=150 exceeds the observed set at
                   high alpha, so n_o and n_m are sized to K = N - n_held), and `e_max`, IGNNK's input
                   scale. `e_max` is the panel maximum over all nodes and times, held-out test cells
                   included; as one scale constant it can only favour IGNNK slightly.

`extract` maps IGNNK's saved test predictions onto the cell set and writes
`preds_ignnk_<graph>_<tag>.parquet` in the same format as every other method, so
`syntofi.eval.largest_report` scores it with the same checks. The changes to IGNNK's training script
are listed in `scripts/largest/apply_ignnk_deviations.py`.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.largest import kits_export as KE
from syntofi.largest import panel as P
from syntofi.provenance import provenance
from syntofi.utils.city_paths import city_dir
from syntofi.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)

CITY = "san_diego_2019_pems"
CELLS = Path("data/runs/largest_sd")
PREDS = CELLS / "preds"
GRAPH_BUILDERS = {"kernel": KE.node_costs, "routing": KE.routing_costs}
#: IGNNK's default sampled-subgraph size and mask share (its METR-LA / PEMS settings). Sized DOWN
#: per run when the observed set K = N - n_held is smaller (high alpha), never up.
IGNNK_N_O_DEFAULT = 150
IGNNK_N_M_FRAC = 1.0 / 3.0            # its default 50/150


def _subgraph_size(known: int) -> tuple[int, int]:
    """n_o (sampled subgraph size) and n_m (masked within it) for a run with `known` observed nodes.

    IGNNK samples n_o nodes from the known set each batch and masks n_m of them; n_o must not exceed
    the known set, so it is clamped down at high alpha. Keeps IGNNK's native values where they fit.
    """
    if known < 2:
        raise ValueError(f"known set has {known} nodes — too few for IGNNK's masked reconstruction")
    n_o = min(IGNNK_N_O_DEFAULT, known)
    n_m = min(round(n_o * IGNNK_N_M_FRAC), n_o - 1)
    return int(n_o), max(1, int(n_m))


def write_inputs(city: str, district: int, graph: str, tag: str, out: Path,
                 cells_dir: Path = CELLS) -> dict:
    """Write panel.npy + distance.csv + test_node.npy + params.txt for one (graph, tag) into `out`."""
    if graph not in GRAPH_BUILDERS:
        raise ValueError(f"graph must be one of {sorted(GRAPH_BUILDERS)}, got {graph!r}")
    out.mkdir(parents=True, exist_ok=True)
    cdir = city_dir(city)
    flows = pd.read_parquet(cdir / "panel_nodes.parquet")           # DatetimeIndex x node_idx
    nodes = pd.read_parquet(cdir / "nodes.parquet")
    if list(flows.columns) != nodes["node_idx"].tolist():
        raise ValueError("panel_nodes columns and nodes.parquet disagree on node order — the "
                         "positional bridge to IGNNK would be wrong")
    node_order = flows.columns.to_numpy()                            # positional i <-> node_idx
    pos_of = {int(nid): i for i, nid in enumerate(node_order)}

    # panel.npy — (nodes x time), NaN->0 (IGNNK's inputs_omask treats 0 as missing)
    X = np.nan_to_num(flows.to_numpy(dtype=np.float64).T, nan=0.0)   # (N, T)
    e_max = int(np.ceil(X.max()))
    if e_max <= 0:
        raise ValueError("panel is all non-positive after NaN->0 — IGNNK would mask everything")
    np.save(out / "panel.npy", X.astype(np.float32))

    # distance.csv — from,to,cost over the same positional ids; IGNNK's loader kernelises it
    edges = GRAPH_BUILDERS[graph](nodes, district)
    edges.to_csv(out / "distance.csv", index=False)

    # test_node.npy — the frozen held-out sensors, as positions
    cells = pd.read_parquet(cells_dir / f"cellset_{tag}.parquet")
    held = np.sort(cells["node_idx"].unique())
    test_pos = np.array([pos_of[int(n)] for n in held], dtype=np.int64)
    np.save(out / "test_node.npy", test_pos)

    # params.txt — frozen 7/1/2 window + per-run subgraph size
    n_slots = len(flows)
    test_slots = np.sort(cells["t_idx"].unique())
    test_first = int(test_slots.min())
    n_test = int(n_slots - test_first)
    n_o, n_m = _subgraph_size(len(node_order) - len(test_pos))
    (out / "params.txt").write_text(f"{test_first} {n_test} {n_o} {n_m} {e_max}\n")
    logger.info("%s/%s: %d nodes, %d held (K=%d), %d edges, test slots %d..%d, n_o=%d n_m=%d e_max=%d",
                graph, tag, len(node_order), len(held), len(node_order) - len(held), len(edges),
                test_first, int(test_slots.max()), n_o, n_m, e_max)
    return {"test_first": test_first, "n_test": n_test, "n_o": n_o, "n_m": n_m, "e_max": e_max}


def extract_preds(graph: str, tag: str, pred_npz: Path, out: Path = PREDS, seed: int = 0,
                  cells_dir: Path = CELLS, city: str = CITY) -> dict:
    """Map IGNNK's saved test predictions onto the frozen cells -> preds_ignnk_<graph>_<tag>.parquet.

    `pred_npz` (written by the patched IGNNK_train.py) carries: `pred` (n_held x n_test),
    `test_pos` (positional ids, matching test_node.npy) and `t_idx` (absolute slot index per column).
    """
    z = np.load(pred_npz)
    pred, test_pos, t_idx = z["pred"], z["test_pos"], z["t_idx"]
    cells = pd.read_parquet(cells_dir / f"cellset_{tag}.parquet")
    flows_cols = pd.read_parquet(city_dir(city) / "panel_nodes.parquet").columns.to_numpy()
    node_of = {int(p): int(flows_cols[int(p)]) for p in test_pos}       # position -> node_idx

    df = pd.DataFrame(pred, index=[node_of[int(p)] for p in test_pos], columns=t_idx)
    long = df.stack().rename("y_pred").reset_index()
    long.columns = ["node_idx", "t_idx", "y_pred"]
    m = cells.merge(long, on=["node_idx", "t_idx"], how="left", validate="1:1")
    if m["y_pred"].isna().any():
        raise ValueError(f"{tag}: {int(m['y_pred'].isna().sum())} cells missing from IGNNK preds")
    m["y_true_seen"] = m["y_true"]
    out.mkdir(parents=True, exist_ok=True)
    stem = f"preds_ignnk_{graph}_{tag}"
    m[["cell_uid", "y_pred", "y_true_seen"]].to_parquet(out / f"{stem}.parquet", index=False)
    nmae = float(np.abs(m["y_pred"] - m["y_true"]).sum() / m["y_true"].sum())
    # Provenance sidecar. IGNNK does no model selection (it trains a fixed max_iter and keeps the
    # final weights), so there is no validation score and no validation/test leak (unlike KITS).
    (out / f"{stem}.json").write_text(json.dumps(
        {"arm": f"ignnk_{graph}", "graph": graph, "tag": tag, "seed": seed,
         "cellset": f"cellset_{tag}.parquet", "flow_nmae": round(nmae, 4),
         "best_val_flow_nmae": None, **provenance()}, indent=2))
    logger.info("ignnk_%s %s: flow-nMAE %.4f", graph, tag, nmae)
    return {"tag": tag, "graph": graph, "flow_nmae": round(nmae, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("write", "extract"), required=True)
    ap.add_argument("--graph", choices=tuple(GRAPH_BUILDERS), required=True)
    ap.add_argument("--tag", required=True, help="e.g. a05_s1")
    ap.add_argument("--out", type=Path, help="write: input dir; extract: pred .npz path")
    ap.add_argument("--seed", type=int, default=0, help="extract: seed to stamp in the sidecar")
    ap.add_argument("--city", default=CITY)
    ap.add_argument("--district", type=int, default=P.DISTRICT)
    ap.add_argument("--cells", type=Path, default=CELLS,
                    help="cellset dir (default SD; data/runs/largest_gba for Bay Area)")
    ap.add_argument("--preds", type=Path, default=None,
                    help="extract: output preds dir (default: <cells>/preds)")
    args = ap.parse_args()
    preds_dir = args.preds if args.preds is not None else args.cells / "preds"
    if args.mode == "write":
        write_inputs(args.city, args.district, args.graph, args.tag, args.out, cells_dir=args.cells)
    else:
        extract_preds(args.graph, args.tag, args.out, out=preds_dir, seed=args.seed,
                      cells_dir=args.cells, city=args.city)


if __name__ == "__main__":
    setup_logging("ignnk_export")
    main()
