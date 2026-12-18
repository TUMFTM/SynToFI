"""Z-score statistics shared by the feature normalizers (`syntofi.synthetic.normalization`).

`NormStats` holds per-column mean/std; `_fit_cols` fits them. The flow target is not normalized here:
each model normalizes it on train detectors only, so held-out detectors never inform it.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class NormStats:
    """Per-column mean/std for z-scoring."""
    mean: dict[str, float]
    std: dict[str, float]


def _fit_cols(df: pd.DataFrame, cols: list[str]) -> NormStats:
    mean: dict[str, float] = {}
    std: dict[str, float] = {}
    for c in cols:
        v = df[c].to_numpy(dtype=np.float64)
        s = float(np.nanstd(v))
        # A constant feature (zero variance) maps to all zeros: divide by 1 instead of producing NaN.
        mean[c] = float(np.nanmean(v))
        std[c] = s if np.isfinite(s) and s != 0.0 else 1.0
    return NormStats(mean, std)
