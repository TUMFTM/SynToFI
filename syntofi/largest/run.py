"""Fine-tune the SynToFI prior on one LargeST district and predict exactly the canonical cell set.

* Run per (run configuration, graph, cell set) by `scripts/largest/run_syntofi.sh` (step 6 of
  `scripts/largest/README.md`): `python -m syntofi.largest.run --cellset <cellset_tag.parquet>
  --state <kits_state/tag.npz> --arm syntofi_lr3e4 --city <city> --out <eval>/preds [--subgraph freeway]`.
* Writes `preds_<arm>[__freeway]_<tag>.{parquet,json}` and the fine-tuned weights under `<out>/models/`.

The evaluation design is KITS's, adopted as is: KITS's seeded Bernoulli draw decides which detectors are
unobserved, its chronological splitter decides the test window, and `syntofi/largest/cells.py` freezes
both into one file that every method is scored against. This module reads that file, injects it into
`FinetuneData` through the two override hooks, and fine-tunes the `syntofi` variant
(`syntofi/model/variants.py`), so a LargeST number and a UTD19 number come from the same model. Two
learning rates are run; `largest_report` picks one per cell set on validation.

**SynToFI gets less information than KITS in two places:**

* *Model selection.* KITS early-stops on its held-out nodes at validation times, so it sees the test
  detectors, only at earlier times. Here early stopping uses a slice of the **observed** detectors, so
  no test detector enters training or selection at all.
* *Temporal context.* KITS sees 24 lagged steps at every observed node; SynToFI sees one snapshot plus
  calendar and slot-of-week history.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.largest.station_match import FREEWAY_CLASSES
from syntofi.model.variants import resolve
from syntofi.utils.logging_utils import setup_logging
from syntofi.utils.device import CHOICES as DEVICES, resolve_device

logger = logging.getLogger(__name__)

#: The two LargeST districts as PeMS city builds.
CITIES = ("bay_area_2019_pems", "san_diego_2019_pems")
#: Share of the OBSERVED sensors withheld for early stopping. They are never scored; their only job
#: is to give model selection a signal that does not touch a test sensor.
VAL_SENSOR_FRAC = 0.15


def _protocol(cellset: pd.DataFrame, state_npz: Path, d) -> tuple[dict, np.ndarray, dict]:
    """(roles per seed, time-role array, in-memory split) from KITS's own realized hold-out draw."""
    z = np.load(state_npz, allow_pickle=True)
    meta = json.loads(str(z["meta"][0]))
    seed = int(meta["seed"])

    pos = pd.Series(np.arange(len(d.sensor_ids)), index=pd.Index(d.sensor_ids))
    held = pos.reindex(pd.Index(cellset["edge_id"].unique())).to_numpy()
    if np.isnan(held).any():
        raise ValueError("a cell-set edge_id is absent from model_dataset — graph and cells disagree")
    held = held.astype(np.int64)
    observed = np.setdiff1d(np.arange(len(d.sensor_ids)), held)

    # Early-stopping slice, carved out of the OBSERVED sensors only.
    rng = np.random.default_rng([seed, 2, 11])
    n_val = max(2, int(round(VAL_SENSOR_FRAC * len(observed))))
    val_sensors = np.sort(rng.choice(observed, size=n_val, replace=False))
    train_sensors = np.setdiff1d(observed, val_sensors)
    roles = {seed: {"train": train_sensors, "val": val_sensors, "test": held}}

    time_role = np.full(len(d.times), "train", dtype=object)
    time_role[np.asarray(z["val_steps"], dtype=int)] = "val"
    time_role[np.asarray(z["test_steps"], dtype=int)] = "test"

    test_times = [str(t) for t in np.asarray(d.times)[np.asarray(z["test_steps"], dtype=int)]]
    val_times = [str(t) for t in np.asarray(d.times)[np.asarray(z["val_steps"], dtype=int)][::16]]
    k = len(train_sensors)
    split = {"protocol": "b2_kits_adopted", "seed": seed, "city": d.city, "regime": "external",
             "ks": [k], "decider_ks": [k], "n_draws": 1,
             "val_times": val_times, "test_times": test_times,
             "reveal_sets": {f"{seed}:{k}:0": train_sensors.tolist()},
             "sensor_roles": {"source": str(state_npz), "counts":
                              {r: int(len(v)) for r, v in roles[seed].items()}}}
    logger.info("protocol a=%.2f s=%d: %d observed (%d train + %d val-select) / %d held out; "
                "%d test snapshots, %d val snapshots", meta["miss_rate"], seed, len(observed),
                len(train_sensors), len(val_sensors), len(held), len(test_times), len(val_times))
    return roles, time_role, split


def restrict_to_freeway(d):
    """Drop every non-freeway segment, keeping the sensors and the REAL turns between them.

    Tests whether the urban street network helps on freeway detectors: the graph shrinks to the
    freeway segments and the turns between them, and every detector survives. The node features
    keep the FULL-graph z-scores (rows are subset, never refit), so only the GRAPH changes and the
    runs compare cell for cell with the full-network runs.
    """
    # the classes the station match admits, so every detector's segment is kept (checked below)
    keep = np.isin(d.road_class, FREEWAY_CLASSES)
    idx = np.flatnonzero(keep)
    remap = -np.ones(d.n, dtype=np.int64)
    remap[idx] = np.arange(len(idx))
    src, dst = d.edge_index_np
    e_keep = keep[src] & keep[dst]
    if not np.isin(d.sensor_node, idx).all():
        raise ValueError("a sensor sits off the freeway subgraph — the restriction would drop a label")

    d.edge_index_np = np.stack([remap[src[e_keep]], remap[dst[e_keep]]])
    if d.turn_feats is not None:
        d.turn_feats = d.turn_feats[e_keep]
    d.x = d.x[idx]
    d.road_class = d.road_class[idx]
    d.class_idx = d.class_idx[idx]
    d.sensor_node = remap[d.sensor_node]
    d.n = len(idx)
    d.node_remap = remap          # original node_idx -> new row, -1 where dropped
    logger.info("restricted to freeway: %d segments, %d turns, %d sensors",
                d.n, d.edge_index_np.shape[1], len(d.sensor_node))
    return d


def load(cellset_path: Path, state_npz: Path, city: str, subgraph: str | None = None):
    """FinetuneData wired to KITS's hold-out and split, plus the in-memory split."""
    from syntofi.model.finetune_data import FinetuneData

    cells = pd.read_parquet(cellset_path, columns=["edge_id", "time", "node_idx"])
    seed = int(json.loads(str(np.load(state_npz, allow_pickle=True)["meta"][0]))["seed"])
    # A first pass with derived roles only to learn sensor_ids/times, then rebuild with the real
    # ones. Cheap next to training, and it keeps the override contract honest: the overrides are
    # indices into THIS object's sensor_ids, so they cannot be built before it exists.
    probe = FinetuneData(city=city, seeds=[seed], min_dense_frac=0.0)
    roles, time_role, split = _protocol(cells, state_npz, probe)
    d = FinetuneData(city=city, seeds=[seed], min_dense_frac=0.0, roles_override=roles,
                       time_roles_override=time_role)
    if subgraph == "freeway":
        d = restrict_to_freeway(d)
    elif subgraph is not None:
        raise ValueError(f"unknown --subgraph {subgraph!r}")
    return d, split, seed


#: File stem of the SynToFI prior: mask seed n (cellset_*_s<n>) fine-tunes prior seed 41 + n
#: (`prior_for_cells`), so the three mask seeds use the three pretraining seeds 42-44.
PRIOR = "syntofi"
#: The two run configurations of the paper: the `syntofi` variant at two fine-tuning learning rates.
#: The dict KEYS are the artifact names on disk (`preds_{key}[__freeway]_*.parquet`).
ARMS = {
    "syntofi_lr3e4": dict(arm="syntofi", steps=12000, lr=3e-4),
    "syntofi_lr1e4": dict(arm="syntofi", steps=12000, lr=1e-4),
}


def _predict_model(tr, d, split, seed: int) -> np.ndarray:
    """(n_test_times, n_nodes) from a trained model, all observed sensors revealed at every snapshot."""
    import torch

    k = split["ks"][-1]
    rev = torch.tensor(np.asarray(split["reveal_sets"][f"{seed}:{k}:0"], dtype=np.int64),
                       device=tr.dev)
    tr.model.eval()
    out = np.empty((len(split["test_times"]), d.n), dtype=np.float32)
    with torch.no_grad():
        for i, ts in enumerate(split["test_times"]):
            pred, _ = tr._forward(d.time_pos[ts], rev)
            out[i] = pred.detach().cpu().numpy()
    return out


def prior_for_cells(cellset_path: Path) -> str:
    """Mask seed n (cellset_*_s<n>) loads prior seed 41 + n."""
    mask_seed = int(cellset_path.stem.rsplit("_s", 1)[1])
    if mask_seed not in (1, 2, 3):
        raise ValueError(f"{cellset_path.name}: mask seed {mask_seed} has no paired prior seed")
    return f"data/priors/{PRIOR}_s{41 + mask_seed}.pt"


def run(cellset_path: Path, state_npz: Path, arm: str, city: str, out_dir: Path,
        device: str = "cuda", subgraph: str | None = None) -> Path:
    """Fine-tune one run configuration and write its predictions for exactly the canonical cell set."""
    from syntofi.provenance import provenance
    from syntofi.model.finetune import Finetuner

    spec = ARMS[arm]
    canonical = resolve(spec["arm"])          # raises unless the name is a variant in variants.py
    d, split, seed = load(cellset_path, state_npz, city, subgraph=subgraph)
    cells = pd.read_parquet(cellset_path)
    init_from = prior_for_cells(cellset_path)
    # The architecture (depth, residual skip) is read from the prior's checkpoint and wins over
    # `num_layers` here.
    tr = Finetuner(
        d, split, seed, model_kind="gnn", device=device, encoder="flowsplit_turn",
        edge_mode="dirbidir", num_layers=15, hidden=256, embed=128,
        calendar=True, history=True, anchor="ratio", grad_checkpoint=True, val_every=250,
        patience=8, lr=spec["lr"], steps=spec["steps"], init_from=init_from)
    suffix = "" if subgraph is None else f"__{subgraph}"
    tr.fit(out_dir / "curves" / f"{arm}{suffix}_{cellset_path.stem}.jsonl")
    grid = _predict_model(tr, d, split, seed)
    best_val = float(tr.best_val)

    # Join predictions onto the cell set by (time, node). A cell whose prediction is missing is an
    # error, not a row to drop: every method must cover every cell of the cell set.
    row = {ts: i for i, ts in enumerate(split["test_times"])}
    ri = cells["time"].astype(str).map(row).to_numpy()
    if np.isnan(ri.astype(float)).any():
        raise ValueError("a cell timestamp is outside this arm's test snapshots")
    col = cells["node_idx"].to_numpy()
    if hasattr(d, "node_remap"):                 # the graph was restricted; map to its new rows
        col = d.node_remap[col]
        if (col < 0).any():
            raise ValueError("a scored cell's segment was dropped by --subgraph")
    preds = grid[ri.astype(int), col]
    if not np.isfinite(preds).all():
        raise ValueError(f"{arm}: {int((~np.isfinite(preds)).sum())} non-finite predictions")

    out = pd.DataFrame({"cell_uid": cells["cell_uid"], "y_pred": np.clip(preds, 0.0, None)
                        .astype(np.float32), "y_true_seen": cells["y_true"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = cellset_path.stem.replace("cellset_", "")
    path = out_dir / f"preds_{arm}{suffix}_{tag}.parquet"
    out.to_parquet(path, index=False)
    meta = {"arm": arm, "canonical_arm": spec["arm"], "model_kind": canonical.model_kind,
            "pretrained": canonical.pretrained,
            "cellset": cellset_path.name, "n_cells": int(len(out)),
            "steps": spec["steps"], "lr": spec["lr"], "init_from": init_from,
            "best_val_flow_nmae": best_val, "seed": seed,
            **provenance()}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    tr.save_ckpt(out_dir / "models" / f"{arm}{suffix}_{tag}.pt", spec)
    logger.info("%s → %s (%d cells, val %.4f)", arm, path.name, len(out), best_val)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cellset", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--city", choices=CITIES, required=True,
                    help="the PeMS city the cells belong to")
    ap.add_argument("--device", default="auto", choices=DEVICES)
    ap.add_argument("--out", type=Path, required=True, help="predictions dir, <cells dir>/preds")
    ap.add_argument("--subgraph", choices=("freeway",), default=None,
                    help="restrict the graph to freeway segments; default = the full road network")
    args = ap.parse_args()
    args.device = resolve_device(args.device)
    run(args.cellset, args.state, args.arm, args.city, args.out, args.device, subgraph=args.subgraph)


if __name__ == "__main__":
    setup_logging("largest.run")
    main()
