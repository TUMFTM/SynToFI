"""Read KITS's realized hold-out and split out of KITS, without training and without editing it.

Every method must be scored on the identical (node, time step) cells. The fairest way to get there is to
let KITS draw the hold-out with its own code and adopt it, instead of imposing another split on KITS.
So this script imports KITS's package, builds its dataset exactly as `train.py` does, and dumps
(`--out <eval>/kits_state/<tag>.npz`, read by `syntofi.largest.cells`):

  * `eval_mask`  — which nodes KITS's seeded Bernoulli draw made unobserved (whole columns, all time)
  * the train / val / test **window** index sets, expanded to time-step indices
  * the column order and a hash of the input files

It **trains nothing** and writes nothing into the KITS tree, so KITS uses only the documented patch
(`scripts/largest/kits/train.patch`).

Runs inside the KITS conda env (torch 1.8.1 / cu10.2), from the KITS checkout with PYTHONPATH set to it;
`scripts/largest/prepare_cells.sh` calls it for every (alpha, seed) of the paper.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--miss-rate", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--val-len", type=float, default=0.1)
    ap.add_argument("--test-len", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import pytorch_lightning as pl
    from lib import datasets, datasets_path
    from lib.data.imputation_dataset import GraphImputationDataset

    # seed_everything BEFORE building the dataset: it seeds the numpy RNG that sample_mask draws the
    # unobserved node set from, so this ordering is what makes the mask reproducible. Only KITS's
    # pems07_point path is used; another dataset would mean editing the KITS tree.
    pl.seed_everything(args.seed)
    dataset = datasets.MissingValuesPems07(p_fault=0.0, p_noise=args.miss_rate, mode="road")

    torch_dataset = GraphImputationDataset(*dataset.numpy(return_idx=True),
                                           mask=dataset.training_mask,
                                           eval_mask=dataset.eval_mask,
                                           window=args.window, stride=args.stride)
    train_idxs, val_idxs, test_idxs = dataset.splitter(
        torch_dataset, val_len=args.val_len, test_len=args.test_len, window=args.window)

    # Window indices -> timestep indices, the same expansion the datamodule does for its slices.
    def steps(idxs):
        return np.unique(torch_dataset.expand_indices(np.asarray(idxs), merge=True))

    eval_mask = np.asarray(dataset.eval_mask)
    held_out = np.flatnonzero(eval_mask.any(axis=0))
    # KITS's own resolved path, not a reconstructed one — lib/__init__.py joins it to the repo root.
    ddir = datasets_path["pems07"]

    np.savez_compressed(
        args.out,
        eval_mask=eval_mask.astype(np.uint8),
        mask=np.asarray(dataset.mask).astype(np.uint8),
        held_out_cols=held_out.astype(np.int32),
        train_steps=steps(train_idxs).astype(np.int32),
        val_steps=steps(val_idxs).astype(np.int32),
        test_steps=steps(test_idxs).astype(np.int32),
        columns=np.asarray([str(c) for c in dataset.df.columns]),
        index=np.asarray([str(t) for t in dataset.df.index]),
        meta=np.asarray([json.dumps({
            "seed": args.seed, "miss_rate": args.miss_rate, "window": args.window,
            "n_nodes": int(eval_mask.shape[1]), "n_steps": int(eval_mask.shape[0]),
            "n_held_out": int(held_out.size),
            "realized_alpha": round(float(held_out.size) / eval_mask.shape[1], 4),
            "wrapped_sha256": sha256(os.path.join(ddir, "PEMS07_wrapped.csv")),
            "edges_sha256": sha256(os.path.join(ddir, "PEMS07.csv")),
        })]))
    print(json.loads(np.load(args.out, allow_pickle=True)["meta"][0]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
