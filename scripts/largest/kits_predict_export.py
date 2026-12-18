"""Export a trained KITS model's per-cell predictions, keyed by the canonical `cell_uid` columns.

Repeats the tail of KITS's `train.py` exactly — same datamodule, same `predict_loader`, same
`prediction_dataframe(..., aggregate_by=['mean'])` overlap averaging, same raw units — and then joins onto
the cell set instead of printing five aggregates. KITS's code is untouched: this file imports it.

It also **recomputes KITS's five metrics (plus RMSE) from the same arrays** and stores them beside the
predictions (`their_metrics`). `syntofi.eval.largest_report` checks MAE, MRE and RMSE against them to
4 decimals, the precision KITS prints.

Runs inside the KITS conda env, from the KITS checkout with PYTHONPATH set to it;
`scripts/largest/run_kits.sh` calls it after each training run and writes
`<eval>/kits_preds_routing/<tag>.{npz,json}`.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logdir", required=True, help="the run's log dir (holds its best checkpoint)")
    ap.add_argument("--miss-rate", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--val-len", type=float, default=0.1)
    ap.add_argument("--test-len", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=2, help="inference chunking only; the loader "
                    "concatenates every batch before metrics, so this cannot move a number")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import pytorch_lightning as pl
    from lib import datasets, fillers
    from lib.nn import models
    from lib.data.imputation_dataset import GraphImputationDataset
    from lib.data.datamodule import SpatioTemporalDataModule
    from lib.utils import numpy_metrics
    from lib.utils.utils import prediction_dataframe

    pl.seed_everything(args.seed)
    dataset = datasets.MissingValuesPems07(p_fault=0.0, p_noise=args.miss_rate, mode="road")
    torch_dataset = GraphImputationDataset(*dataset.numpy(return_idx=True),
                                           mask=dataset.training_mask, eval_mask=dataset.eval_mask,
                                           window=args.window, stride=args.stride)
    tr, va, te = dataset.splitter(torch_dataset, val_len=args.val_len, test_len=args.test_len,
                                  window=args.window)
    dm = SpatioTemporalDataModule(torch_dataset, train_idxs=tr, val_idxs=va, test_idxs=te,
                                  batch_size=args.batch_size, scaling_type="minmax",
                                  scaling_axis="global")   # KITS's pems07 YAML value
    dm.setup(min=0, max=1500)

    ckpt = None
    for root, _dirs, files in os.walk(args.logdir):
        for f in files:
            if f.endswith(".ckpt"):
                ckpt = os.path.join(root, f)
    if ckpt is None:
        raise FileNotFoundError(f"no .ckpt under {args.logdir}")

    model_cls, filler_cls = models.KITS, fillers.GCNCycVirtualFiller
    blob = torch.load(ckpt, lambda s, l: s)
    # The checkpoint stores the model hparams PL saved at fit time (adj, d_in, d_hidden, args), so
    # the model is rebuilt from ITS OWN recorded configuration rather than from a guess at what
    # train.py passed. `adj` is taken from the checkpoint too: it is the graph this run was trained
    # on, and rebuilding it from the CSVs would silently differ if the edge list changed.
    hp = dict(blob["hyper_parameters"])
    model_kwargs = {k: hp[k] for k in ("adj", "d_in", "d_hidden", "args") if k in hp}
    filler = filler_cls(model_class=model_cls, model_kwargs=model_kwargs,
                        optim_class=torch.optim.Adam, optim_kwargs={"lr": 0.0002},
                        loss_fn=torch.nn.L1Loss(), scaled_target=True)
    filler.load_state_dict(blob["state_dict"])
    filler.freeze(); filler.eval()
    if torch.cuda.is_available():
        filler.cuda()

    with torch.no_grad():
        _y_true, y_hat, _mask = filler.predict_loader(dm.test_dataloader(), return_mask=True)
    y_hat = y_hat.detach().squeeze(-1).cpu().numpy()

    eval_mask = dataset.eval_mask[dm.test_slice]
    df_true = dataset.df.iloc[dm.test_slice]
    index = dm.torch_dataset.data_timestamps(dm.testset.indices, flatten=False)["horizon"]
    df_hat = prediction_dataframe(y_hat, index, dataset.df.columns, aggregate_by=["mean"])[0]

    # KITS's own printed numbers, recomputed here from the same arrays, as the reference to match.
    ref = {name: float(fn(df_hat.values, df_true.values, eval_mask.copy()))
           for name, fn in (("mae", numpy_metrics.masked_mae), ("mape", numpy_metrics.masked_mape),
                            ("mre", numpy_metrics.masked_mre), ("mse", numpy_metrics.masked_mse),
                            ("r2", numpy_metrics.masked_r2))}
    ref["rmse"] = float(np.sqrt(ref["mse"]))

    # Long form: one row per (test timestep, node), values in raw units.
    t0 = int(np.asarray(dm.test_slice).min())
    rows, cols = np.nonzero(np.asarray(eval_mask))
    out = pd.DataFrame({"t_idx": (rows + t0).astype(np.int32),
                        "kits_col": cols.astype(np.int16),
                        "y_pred": df_hat.values[rows, cols].astype(np.float32),
                        "y_true_kits": df_true.values[rows, cols].astype(np.float32)})
    out = out[out["y_true_kits"] != 0]        # KITS's masked_* drop y == 0; the cell set does too
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # .npz, not .parquet: the KITS conda env has neither pyarrow nor fastparquet, and installing them
    # would change the environment KITS runs in.
    np.savez_compressed(args.out, t_idx=out["t_idx"].to_numpy(), kits_col=out["kits_col"].to_numpy(),
                        y_pred=out["y_pred"].to_numpy(), y_true_kits=out["y_true_kits"].to_numpy())
    with open(str(args.out).replace(".npz", ".json"), "w") as fh:
        json.dump({"seed": args.seed, "miss_rate": args.miss_rate, "checkpoint": ckpt,
                   "their_metrics": ref, "n_rows": int(len(out))}, fh, indent=2)
    print(json.dumps(ref, indent=2))
    print(f"wrote {args.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
