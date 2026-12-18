"""The canonical cell set: the one file per (alpha, seed) that lists every scored (detector, time step).

* Run: `python -m syntofi.largest.cells --state-dir <eval>/kits_state --out <eval> --city <city>`
  (step 4 of `scripts/largest/README.md`). Reads KITS's hold-out dumps (`kits_state/<tag>.npz`, from
  `scripts/largest/kits_extract_state.py`) and the district's panel; writes `cellset_<tag>.parquet`
  and `cellset_manifest.json`.
* A comparison is only fair if both methods are scored on the same cells, so every method is scored
  against this file and must predict exactly its rows. Here alpha is KITS's share of held-out detectors.

KITS decides conditions 1-2 in its own code and they are read, never re-derived; conditions 3-5 are
ours and are applied once, to every method. A cell is scored iff:

1. its node is in KITS's realized held-out set for this seed - read from `dataset.eval_mask`, not
   recomputed from `np.random.rand`;
2. its time step is covered by KITS's **test** windows - read from `dm.test_slice`, not recomputed
   from `splitter()`;
3. the truth is present (not NaN);
4. the truth is **non-zero** - KITS's `masked_*` metrics set `mask[y == 0] = 0` and its loader reads
   0 as missing, so a zero cell is invisible to KITS and is excluded for every method;
5. the node survived matching and the conservation gate (`nodes.parquet`).

`y_true` is stored in the file so each prediction file can be checked against the truth *it* used;
that catches a unit slip or a column permutation, which comparing cell ids alone cannot see.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.utils.city_paths import city_dir
from syntofi.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)

CITY = "san_diego_2019_pems"
STATE = Path("data/runs/largest_sd/kits_state")
OUT = Path("data/runs/largest_sd")


def _uid(seed: int, node_idx: np.ndarray, t_idx: np.ndarray) -> np.ndarray:
    """Stable 64-bit key over (seed, node, timestep) — the only join key either side may use."""
    raw = (np.asarray(node_idx, dtype=np.int64) << 32) ^ np.asarray(t_idx, dtype=np.int64)
    salt = np.int64(int(hashlib.blake2b(str(seed).encode(), digest_size=8).hexdigest(), 16)
                    & 0x7FFFFFFFFFFFFFFF)
    return (raw ^ salt).astype(np.uint64)


def build(state_npz: Path, city: str = CITY) -> pd.DataFrame:
    """One (alpha, seed) cell set from a `kits_extract_state.py` dump."""
    z = np.load(state_npz, allow_pickle=True)
    meta = json.loads(str(z["meta"][0]))
    cdir = city_dir(city)
    nodes = pd.read_parquet(cdir / "nodes.parquet")
    flows = pd.read_parquet(cdir / "panel_nodes.parquet")

    if list(flows.columns) != nodes["node_idx"].tolist():
        raise ValueError("panel_nodes and nodes.parquet disagree on node order")
    if int(meta["n_nodes"]) != len(nodes) or int(meta["n_steps"]) != len(flows):
        raise ValueError(f"{state_npz.name}: KITS saw {meta['n_nodes']}x{meta['n_steps']}, the "
                         f"panel is {len(nodes)}x{len(flows)} — they read different data")
    # KITS's columns are positions 0..N-1, written by kits_export in nodes.parquet order. Its output
    # carries no node ids, so this check is the only guard against a silent permutation.
    if [int(c) for c in z["columns"]] != list(range(len(nodes))):
        raise ValueError("KITS's column order is not 0..N-1 — the positional bridge is broken")

    held = np.asarray(z["held_out_cols"], dtype=int)          # positions, = row index of nodes
    test_t = np.asarray(z["test_steps"], dtype=int)
    y = flows.to_numpy(np.float32)[np.ix_(test_t, held)]

    tt, cc = np.meshgrid(test_t, np.arange(len(held)), indexing="ij")
    keep = np.isfinite(y) & (y != 0)
    n_nan = int((~np.isfinite(y)).sum())
    n_zero = int((np.isfinite(y) & (y == 0)).sum())

    kits_col = held[cc[keep]]
    node_idx = nodes["node_idx"].to_numpy()[kits_col]
    t_idx = tt[keep]
    df = pd.DataFrame({
        "cell_uid": _uid(int(meta["seed"]), node_idx, t_idx),
        "seed": np.int16(meta["seed"]), "alpha": np.float32(meta["miss_rate"]),
        "node_idx": node_idx.astype(np.int32),
        "edge_id": nodes["edge_id"].to_numpy()[kits_col],
        "kits_col": kits_col.astype(np.int16),
        "t_idx": t_idx.astype(np.int32), "time": flows.index.to_numpy()[t_idx],
        "y_true": y[keep].astype(np.float32),
    })
    if df["cell_uid"].duplicated().any():
        raise ValueError("cell_uid collision — the key is not unique over (node, timestep)")

    logger.info("a=%.2f s=%d: %d held-out nodes x %d test steps = %d cells "
                "(dropped %d NaN, %d zero -> %.2f%% of the block)", meta["miss_rate"], meta["seed"],
                len(held), len(test_t), len(df), n_nan, n_zero, 100 * (n_nan + n_zero) / y.size)
    df.attrs["meta"] = {**meta, "n_cells": int(len(df)), "n_dropped_nan": n_nan,
                        "n_dropped_zero": n_zero, "n_test_steps": int(len(test_t)),
                        "test_step_first": int(test_t.min()), "test_step_last": int(test_t.max())}
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", type=Path, default=STATE)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--city", default=CITY)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for npz in sorted(args.state_dir.glob("*.npz")):
        path = args.out / f"cellset_{npz.stem}.parquet"
        df = build(npz, args.city)
        if path.exists():
            # Write-once, but skip rather than raise, so a new alpha can be added without redrawing
            # the existing ones. The existing file is never overwritten; it is checked against what
            # would be written now, because a difference means the panel changed under a frozen cell set.
            have = pd.read_parquet(path, columns=["cell_uid"])
            if len(have) != len(df) or not have["cell_uid"].equals(df["cell_uid"]):
                raise ValueError(f"{path.name} exists but no longer matches what the current panel "
                                 "and state would produce — the inputs moved under a frozen cell set")
            logger.info("%s already exists and still matches — kept as is", path.name)
        else:
            df.to_parquet(path, index=False)
        manifest[npz.stem] = df.attrs["meta"]
    (args.out / "cellset_manifest.json").write_text(json.dumps(manifest, indent=2))
    total = sum(m["n_cells"] for m in manifest.values())
    logger.info("wrote %d cell sets, %d cells total → %s", len(manifest), total, args.out)


if __name__ == "__main__":
    setup_logging("pems_cells")
    main()
