"""Score one LargeST district: SynToFI against KITS, IGNNK and kriging, from stored predictions.

* Reads the district's cell sets (`cellset_*.parquet`), each method's predictions (`preds/`) and KITS's
  exported predictions (`kits_preds_routing/`); writes `<cells>/<cells name>_report.json`, which
  `syntofi.eval.largest_matrix` turns into the LargeST tables.
* Every number is recomputed from the predictions. Three checks run first and raise on failure:
  - cell identity: each method's predictions cover exactly the cell set (same `cell_uid` set and
    row count). A missing cell is an error, not a dropped row.
  - truth identity: the truth each side used equals the canonical `y_true`. This catches a unit slip
    (veh/5 min vs veh/h) or a column permutation, which set identity alone cannot see.
  - metric identity: our MAE, MRE and RMSE reproduce the numbers KITS's own
    `numpy_metrics` produced on the same arrays, to 4 decimals (stored beside KITS's predictions by
    `scripts/largest/kits_predict_export.py`).
* Required for every cell set: KITS's export and both learning-rate candidates of each SynToFI variant
  (`CLAIM_ARMS`); IGNNK for the comparison against it. Every other `preds_*` file found is scored too.

Run:
    python -m syntofi.eval.largest_report --cells data/runs/largest_sd
    python -m syntofi.eval.largest_report --cells data/runs/largest_gba
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.eval.largest_metrics import both_families, paired
from syntofi.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)

#: KITS runs on the routing (driving-distance) graph, as on KITS's own datasets (METR-LA, PEMS-BAY).
KITS_DIR = "kits_preds_routing"
#: KITS's train.py prints 4 decimals, so its metrics can be matched only to that precision.
METRIC_TOL = 5e-5


def load_arm(cells: pd.DataFrame, path: Path) -> np.ndarray:
    """One arm's predictions, aligned to the cell set. Raises unless it covers it exactly."""
    p = pd.read_parquet(path)
    if len(p) != len(cells):
        raise ValueError(f"cell identity, {path.name}: {len(p)} predictions for {len(cells)} cells")
    m = cells[["cell_uid", "y_true"]].merge(p, on="cell_uid", how="left", validate="1:1")
    if m["y_pred"].isna().any():
        raise ValueError(f"cell identity, {path.name}: {int(m['y_pred'].isna().sum())} cells have no prediction")
    if "y_true_seen" in m and not np.allclose(m["y_true_seen"], m["y_true"], rtol=0, atol=0):
        bad = int((m["y_true_seen"] != m["y_true"]).sum())
        raise ValueError(f"truth identity, {path.name}: {bad} cells disagree on the truth")
    return m["y_pred"].to_numpy(np.float64)


def _load_kits(cells: pd.DataFrame, tag: str, kits_dir: Path) -> tuple[np.ndarray, dict]:
    """KITS's predictions joined onto the cell set via (t_idx, kits_col), plus their own metrics."""
    path = kits_dir / f"{tag}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path}: no KITS export for cell set {tag} "
                                "(scripts/largest/kits_predict_export.py)")
    z = np.load(path)
    p = pd.DataFrame({k: z[k] for k in ("t_idx", "kits_col", "y_pred", "y_true_kits")})
    m = cells.merge(p, on=["t_idx", "kits_col"], how="left", validate="1:1")
    if m["y_pred"].isna().any():
        raise ValueError(f"cell identity, {path.name}: {int(m['y_pred'].isna().sum())} cells missing from "
                         "the KITS export")
    if not np.allclose(m["y_true_kits"], m["y_true"], rtol=1e-6, atol=1e-3):
        worst = float(np.abs(m["y_true_kits"] - m["y_true"]).max())
        raise ValueError(f"truth identity, {path.name}: KITS's truth differs from the canonical truth by up "
                         f"to {worst:.4f}")
    ref = json.loads((kits_dir / f"{tag}.json").read_text())["their_metrics"]
    return m["y_pred"].to_numpy(np.float64), ref


#: SynToFI's learning rate is chosen per cell set from two candidates, on validation: `largest.run`
#: holds out a slice of the observed detectors for early stopping and records `best_val_flow_nmae`.
#: Those detectors are disjoint from the test set, so the choice never sees test error.
CLAIM_ARMS = {"ours_full": ("syntofi_lr3e4", "syntofi_lr1e4"),
              "ours_freeway": ("syntofi_lr3e4__freeway", "syntofi_lr1e4__freeway")}


def select_on_val(preds_dir: Path, tag: str, candidates: tuple[str, ...]) -> tuple[str, dict]:
    """The sweep member with the best validation score. Returns (arm, every candidate's score)."""
    val = {}
    for arm in candidates:
        side = preds_dir / f"preds_{arm}_{tag}.json"
        if not side.exists():
            raise FileNotFoundError(f"{side}: learning-rate candidate {arm} has no run record")
        v = json.loads(side.read_text()).get("best_val_flow_nmae")
        if v is None or not np.isfinite(v):
            raise ValueError(f"{side.name}: no finite best_val_flow_nmae. The learning rate is selected "
                             "on validation, so a run without a validation score cannot be used")
        val[arm] = float(v)
    return min(val, key=val.get), val


def _summary(table: pd.DataFrame) -> list[dict]:
    """Mean/std/count per (arm, alpha), flattened — a MultiIndex column is not JSON-serialisable."""
    s = (table.groupby(["arm", "alpha"])[["kits_mae", "kits_mre", "flow_nmae"]]
         .agg(["mean", "std", "count"]).round(4))
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index().to_dict("records")


def _compare(report: dict, ours: str, theirs: str = "kits") -> dict:
    """Two arms on the tags BOTH have scored, per α and pooled. Positive delta = `ours` better.

    Every α row carries its own `n`: if a comparator misses some cell sets, averaging unequal seed sets
    would mix a seed difference into the method difference.
    """
    t = pd.DataFrame(report["per_run"])
    wide = t.pivot_table(index=["tag", "alpha"], columns="arm", values="kits_mre")
    missing = [a for a in (ours, theirs) if a not in wide.columns]
    if missing:
        raise ValueError(f"no scored run of {missing}")
    # Index by the real column names: renaming `theirs` to a fixed label could collide with the `kits`
    # column and turn `w[col]` into a DataFrame.
    w = wide.dropna(subset=[ours, theirs]).reset_index()
    d = w[theirs] - w[ours]
    per_alpha = [{"alpha": round(float(a), 3), "n": int(len(g)),
                  "ours": round(float(g[ours].mean()), 4),
                  "theirs": round(float(g[theirs].mean()), 4),
                  "wins": int((g[theirs] > g[ours]).sum()),
                  "mean_delta": round(float((g[theirs] - g[ours]).mean()), 4)}
                 for a, g in w.groupby("alpha")]
    return {"ours": ours, "theirs": theirs, "n_paired": int(len(w)), "wins": int((d > 0).sum()),
            "mean_delta": round(float(d.mean()), 4),
            "mean_pct": round(float((d / w[theirs] * 100).mean()), 1),
            "per_alpha": per_alpha,
            "per_tag_pct": {tag: round(float(pct), 1)
                            for tag, pct in zip(w["tag"], d / w[theirs] * 100)}}


#: IGNNK runs on two graph constructions (kernel, routing); it is reported at its best graph per cell set, so
#: no comparison rests on giving it its worse graph. KITS has one fixed graph (`KITS_DIR`).
_GRAPH_ARM = re.compile(r"^(ignnk)_(kernel|routing)$")


def _append_best_arms(rows: list[dict]) -> list[dict]:
    """For each (cell set, comparator) append an `<fam>_best` row: the graph construction with the
    lowest MRE on that cell set."""
    df = pd.DataFrame(rows)
    df["_fam"] = df["arm"].map(lambda a: (m.group(1) if (m := _GRAPH_ARM.match(a)) else None))
    fam = df[df["_fam"].notna()]
    extra = []
    for (_tag, base), g in fam.groupby(["tag", "_fam"]):
        best = g.loc[g["kits_mre"].idxmin()].drop(labels=["_fam"]).to_dict()
        best["arm"] = f"{base}_best"
        extra.append(best)
    return rows + extra


def build(cells_dir: Path) -> dict:
    """The district report: per-run metrics, learning-rate choices, metric checks and paired tests."""
    from syntofi.provenance import provenance

    preds_dir, kits_dir = cells_dir / "preds", cells_dir / KITS_DIR
    cell_sets = sorted(cells_dir.glob("cellset_*.parquet"))
    if not cell_sets:
        raise FileNotFoundError(f"{cells_dir}: no cellset_*.parquet")
    rows, pairs, checks, picks = [], [], [], []
    for cs in cell_sets:
        tag = cs.stem.replace("cellset_", "")
        cells = pd.read_parquet(cs)
        alpha, seed = float(cells["alpha"].iloc[0]), int(cells["seed"].iloc[0])
        arms: dict[str, np.ndarray] = {}

        for pf in sorted(preds_dir.glob(f"preds_*_{tag}.parquet")):
            arms[pf.stem.replace("preds_", "").replace(f"_{tag}", "")] = load_arm(cells, pf)

        for claim, cands in CLAIM_ARMS.items():
            chosen, val = select_on_val(preds_dir, tag, cands)
            if chosen not in arms:
                raise FileNotFoundError(f"{preds_dir}: no preds_{chosen}_{tag}.parquet for the selected {claim}")
            arms[claim] = arms[chosen]
            picks.append({"tag": tag, "alpha": alpha, "claim": claim, "chosen": chosen,
                          "val_flow_nmae": {k: round(v, 4) for k, v in val.items()}})

        arms["kits"], ref = _load_kits(cells, tag, kits_dir)
        ours = both_families(cells["y_true"].to_numpy(), arms["kits"], cells["node_idx"].to_numpy())
        drift = {k: abs(ours[f"kits_{k}"] - ref[k]) for k in ("mae", "mre", "rmse")}
        checks.append({"tag": tag, "max_drift": max(drift.values()), **drift})
        if max(drift.values()) > METRIC_TOL:
            raise ValueError(f"metric identity, {tag}: our metric module and KITS's disagree by {drift} on "
                             "identical arrays")

        for name, y in arms.items():
            rows.append({"tag": tag, "alpha": alpha, "seed": seed, "arm": name,
                         **both_families(cells["y_true"].to_numpy(), y,
                                         cells["node_idx"].to_numpy())})
        for name, y in arms.items():
            if name != "kits":
                pairs.append({"tag": tag, "alpha": alpha, "seed": seed,
                              **paired(cells, y, arms["kits"], name, "kits")})

    rows = _append_best_arms(rows)          # ignnk_best (best graph per cell set)
    table = pd.DataFrame(rows)
    report = {"provenance": provenance(),
              "metric_identity_checks": checks, "claim_arm_selection": picks,
              "per_run": rows, "paired_vs_kits": pairs,
              "summary": _summary(table)}
    report["head_to_head"] = {c: _compare(report, c) for c in ("ours_full", "ours_freeway")}
    # SynToFI vs IGNNK at its best graph.
    report["vs_ignnk_best"] = {arm: _compare(report, arm, "ignnk_best")
                               for arm in ("ours_full", "ours_freeway")}
    logger.info("scored %d (arm, alpha, seed) runs across %d cell sets; %d metric-identity checks "
                "passed", len(rows), table["tag"].nunique(), len(checks))
    piv = table.pivot_table(index=["alpha", "seed"], columns="arm", values="kits_mre")
    logger.info("MRE (= our flow-nMAE) by alpha x seed:\n%s", piv.round(4).to_string())
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cells", type=Path, required=True, help="the district's cell-set dir")
    args = ap.parse_args()
    out = args.cells / f"{args.cells.name}_report.json"
    out.write_text(json.dumps(build(args.cells), indent=2, default=str))
    logger.info("wrote %s", out)


if __name__ == "__main__":
    setup_logging("largest_report")
    main()
