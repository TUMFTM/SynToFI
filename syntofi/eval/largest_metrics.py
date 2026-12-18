"""KITS's metrics and ours, computed by one module over one cell set, for the LargeST comparison.

* Both SynToFI and KITS are scored here on the same cells (`syntofi/largest/cells.py`), so the two sides
  cannot differ by metric code. No row is filtered; a non-finite prediction is a failed model and raises.
* KITS's masked MRE (`Σ|ŷ−y| / Σ(y·mask)`) and our flow-nMAE (`Σ|ŷ−y| / Σy`) are the same quantity on
  non-negative truth; both are emitted and checked equal.
* Zero-truth cells are excluded once, in the cell set, as KITS's loader reads 0 as missing.
* MAPE is reported, never compared on: KITS's published MAPE did not reproduce from their checkpoint or
  from a retrain, and dividing by each truth lets near-zero flows dominate it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def both_families(y_true: np.ndarray, y_pred: np.ndarray, node: np.ndarray) -> dict[str, float]:
    """Every metric of KITS and of SynToFI over the cells given. `node` groups cells for KITS's R²."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch {y_true.shape} vs {y_pred.shape}")
    if not np.isfinite(y_pred).all():
        raise ValueError(f"{int((~np.isfinite(y_pred)).sum())} non-finite predictions — a failed "
                         "model, not missing cells; refusing to score it")
    if (y_true <= 0).any():
        raise ValueError("a zero or negative truth reached the metrics — the cell set should have "
                         "excluded it, because their masked_* drop y == 0")

    err = np.abs(y_pred - y_true)
    sq = (y_pred - y_true) ** 2
    # KITS's R² normalises by the variance about each detector series' own mean, so the per-node mean
    # is its analogue in this long table.
    mu = pd.Series(y_true).groupby(np.asarray(node)).transform("mean").to_numpy()
    ss_res, ss_tot = sq.sum(), ((y_true - mu) ** 2).sum()

    out = {
        "kits_mae": float(err.mean()),
        "kits_mape": float((err / (y_true + 1e-8)).mean()),
        "kits_mre": float(err.sum() / (y_true.sum() + 1e-8)),
        "kits_rmse": float(np.sqrt(sq.mean())),
        "kits_r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "flow_nmae": float(err.sum() / y_true.sum()),
        "mae": float(err.mean()),
        "mape_med": float(np.median(err / y_true)),
        "r2_global": float(1.0 - ss_res / ((y_true - y_true.mean()) ** 2).sum()),
        "n_cells": int(len(y_true)),
    }
    if not np.isclose(out["kits_mre"], out["flow_nmae"], rtol=1e-9):
        raise ValueError(f"their MRE {out['kits_mre']} and our flow-nMAE {out['flow_nmae']} differ "
                         "— they are the same functional, so this is an implementation bug")
    return out


def per_snapshot(cells: pd.DataFrame, y_pred: np.ndarray) -> pd.Series:
    """Pooled flow-nMAE per evaluation snapshot (time step), the pairing unit of the Wilcoxon test.

    The unit is a snapshot, not a segment, because a segment's error is not independent of its
    neighbours'; the UTD19 evaluation pairs the same way.
    """
    df = pd.DataFrame({"t": cells["t_idx"].to_numpy(), "y": cells["y_true"].to_numpy(np.float64),
                       "e": np.abs(np.asarray(y_pred, dtype=np.float64)
                                   - cells["y_true"].to_numpy(np.float64))})
    g = df.groupby("t")[["e", "y"]].sum()
    return g["e"] / g["y"]


def paired(cells: pd.DataFrame, pred_a: np.ndarray, pred_b: np.ndarray,
           name_a: str, name_b: str) -> dict:
    """Paired Wilcoxon signed-rank test on per-snapshot pooled flow-nMAE. Positive delta = `name_a` better."""
    from scipy.stats import wilcoxon

    a, b = per_snapshot(cells, pred_a), per_snapshot(cells, pred_b)
    if not a.index.equals(b.index):
        raise ValueError("the two arms cover different snapshots — they are not comparable")
    d = b - a                                    # > 0 where a has the smaller error
    stat, p = wilcoxon(d) if (d != 0).any() else (float("nan"), 1.0)
    return {"a": name_a, "b": name_b, "n_snapshots": int(len(d)),
            "median_delta": float(d.median()), "wins_a": int((d > 0).sum()),
            "p_value": float(p), "statistic": float(stat)}
