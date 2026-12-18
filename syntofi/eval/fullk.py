"""Full-reveal predictions per (run directory, variant): k_full = every training detector of the fold revealed.

The paper's headline flow-nMAE is scored at the full reveal; the k grid below it is the detector-count curve.
* Paper jobs re-score every variant into `data/runs/fullk/<rel>/preds_<variant>.parquet`, all folds.
* Archived inputs may instead contain stored full folds plus `fullk/refit/<rel>/` for short folds.
  The reader combines those rows only when the common re-score file is absent.
* `k` is set to the fold's k_full everywhere; one draw (0). A cell that cannot be completed raises.
* `with_kfull`: the stored reveal grid with each fold's rows at k >= k_full (reveal capped at the training set) replaced
  by the k_full rows, so the per-fold max k is k_full and the detector-count curve ends at "all training detectors".
* Library module, used by every report that reads predictions.
"""
import json
from pathlib import Path

import pandas as pd

EVAL = Path("data/runs")
COLS = ["seed", "init_seed", "time", "k", "draw", "sensor", "y_true", "y_pred"]


def k_full(stored_dir: Path) -> dict[int, int]:
    """Per-fold k_full of a run directory, from its re-score's `full_reveal.json`."""
    path = EVAL / "fullk" / stored_dir.relative_to(EVAL) / "full_reveal.json"
    return {int(f): k for f, k in json.loads(path.read_text())["full_reveal_k"].items()}


def kfull_preds(stored_dir: Path, artifact: str) -> pd.DataFrame:
    rel = stored_dir.relative_to(EVAL)
    rescored = EVAL / "fullk" / rel / f"preds_{artifact}.parquet"
    if rescored.is_file():
        return pd.read_parquet(rescored, columns=COLS).query("draw == 0")
    kf = k_full(stored_dir)
    stored = pd.read_parquet(stored_dir / f"preds_{artifact}.parquet", columns=COLS)
    top = stored.groupby("seed")["k"].max()
    full = [f for f, k in top.items() if kf[f] <= k]
    rows = stored[stored.seed.isin(full) & (stored.draw == 0) & (stored.k == stored.seed.map(top))]
    short = sorted(set(top.index) - set(full))
    if short:
        refit = EVAL / "fullk" / "refit" / rel / f"preds_{artifact}.parquet"
        if not refit.is_file():
            raise FileNotFoundError(f"{stored_dir} {artifact}: short folds {short} have no re-score ({refit})")
        r = pd.read_parquet(refit, columns=COLS).query("draw == 0")
        if sorted(r.seed.unique()) != short:
            raise ValueError(f"{refit}: folds {sorted(r.seed.unique())}, expected short folds {short}")
        rows = pd.concat([rows, r], ignore_index=True)
    return rows.assign(k=rows.seed.map(kf))


def with_kfull(stored_dir: Path, artifact: str) -> pd.DataFrame:
    """Stored rows below each fold's k_full + the k_full rows."""
    kf = k_full(stored_dir)
    stored = pd.read_parquet(stored_dir / f"preds_{artifact}.parquet", columns=COLS)
    grid = stored[stored.k < stored.seed.map(kf)]
    return pd.concat([grid, kfull_preds(stored_dir, artifact)], ignore_index=True)
