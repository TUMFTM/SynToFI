"""Secondary metrics, error breakdowns, residual intervals and per-detector errors on stored predictions.

Descriptive only: no test, no re-selection of variants or cities. Reads `preds_<variant>.parquet` of every UTD19
city (`--split-root`); feeds `results_figures` (the error-breakdown figure and the per-detector error distribution).

* **Secondary metrics** per (variant, city): flow-nMAE, MAE, RMSE, MAPE over true flow >= 50 veh/h, R²,
  %GEH < 5 (GEH on each snapshot's hourly rate).
* **Error breakdown** per (variant, city, axis, bin): flow-nMAE and row count. Axes: road class (4 groups),
  time of day, day type, true-flow quintile (edges per city), coverage (k index). Hop distance: `hops_report`.
* **Cross-fold residual intervals** per (variant, city): a fold-f row gets ŷ ± q, q = the adjusted empirical
  (1 − α) quantile of |y − ŷ| over the same variant's rows of the OTHER folds with the same k and road-class
  group. Not CV+ (no distribution-free coverage guarantee). Reported under the key `conformal`: empirical coverage
  and Σ 2q / Σ y, at α = 0.2 and 0.1.
* **Per-detector error**: per held-out detector and k, its own flow-nMAE over its test snapshots, for the share of
  roads within an accuracy target. A detector whose test truth sums to 0 has no nMAE; it is excluded and counted.
* Rows with k > 0 only. Secondary metrics, intervals and the class/period/day/flow breakdowns use the full reveal
  (k = every training detector, `syntofi.eval.fullk`); the k axis and the per-detector error keep the whole grid.
  Times are the stored local timestamps.
* Writes `<out>.json` (summary, provenance), `<out>_breakdown.parquet` (per-city bin table) and
  `<out>_sensors.parquet` (per-detector error).

    python -m syntofi.eval.analysis_report
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.provenance import provenance
from syntofi.eval.fullk import with_kfull
from syntofi.eval.paper_report import NON_PRIOR, UTD19_ROOT, paper_cities
from syntofi.model.variants import VARIANTS

OUT = Path("data/reports/paper_p1_analysis")
MAPE_MIN_FLOW = 50.0
GEH_OK = 5.0
ALPHAS = (0.2, 0.1)
CLASS_GROUPS = {"motorway": "motorway_trunk", "motorway_link": "motorway_trunk", "trunk": "motorway_trunk",
                "trunk_link": "motorway_trunk", "ramp": "motorway_trunk",
                "primary": "primary", "primary_link": "primary",
                "secondary": "secondary", "secondary_link": "secondary"}
#: Local hour → period, [start, end) hours.
PERIODS = (("am_peak", 7, 10), ("off_peak", 10, 16), ("pm_peak", 16, 19), ("off_peak", 19, 22))


def class_group(road_type: str) -> str:
    """Four groups; everything below secondary is one group."""
    return CLASS_GROUPS.get(road_type, "tertiary_below")


def period(hour: np.ndarray) -> np.ndarray:
    out = np.full(len(hour), "night", dtype=object)
    for name, start, end in PERIODS:
        out[(hour >= start) & (hour < end)] = name
    return out


def geh(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """GEH = √(2 (p − y)² / (p + y)); both zero is an exact match, GEH 0."""
    s = p + y
    return np.sqrt(np.divide(2 * (p - y) ** 2, s, out=np.zeros_like(s), where=s > 0))


def metrics(df: pd.DataFrame) -> dict:
    y, p = df["y_true"].to_numpy(float), df["y_pred"].to_numpy(float)
    err = p - y
    big = y >= MAPE_MIN_FLOW
    return {"flow_nmae": float(np.abs(err).sum() / y.sum()),
            "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "mape_ge50": float(np.mean(np.abs(err[big]) / y[big])) if big.any() else float("nan"),
            "r2": float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "pct_geh_lt5": float(np.mean(geh(p, y) < GEH_OK)),
            "n": int(len(df))}


def sensor_classes(city: str) -> np.ndarray:
    """Road-class group of every labelled detector, in the fine-tuning data's detector order."""
    from syntofi.model.finetune_data import FinetuneData

    d = FinetuneData(city, cv5=True)
    return np.array([class_group(r) for r in d.road_class[d.sensor_node]])


def covariates(cls: np.ndarray, rows: pd.DataFrame, ks: np.ndarray) -> pd.DataFrame:
    """Row covariates: road-class group, period, day type, `full` (full reveal: every training detector) and k index
    (position in the city's grid `ks` below the full reveal; full rows take the last index, len(ks) + 1)."""
    t = pd.to_datetime(rows["time"])
    full = (rows["k"] == rows.groupby("seed")["k"].transform("max")).to_numpy()
    return rows.assign(road_class=cls[rows["sensor"].to_numpy()],
                       period=period(t.dt.hour.to_numpy()),
                       day_type=np.where(t.dt.dayofweek >= 5, "weekend", "weekday"),
                       k_index=np.where(full, len(ks) + 1, np.searchsorted(ks, rows["k"].to_numpy()) + 1),
                       full=full)


def breakdown(rows: pd.DataFrame, flow_edges: np.ndarray) -> pd.DataFrame:
    """flow-nMAE and row count per (axis, bin) for one variant in one city: k_index over the grid, the rest at full reveal."""
    rows = rows.assign(flow_q=np.searchsorted(flow_edges, rows["y_true"].to_numpy(), side="right"),
                       abs_err=(rows["y_pred"] - rows["y_true"]).abs())
    parts = []
    for axis in ("road_class", "period", "day_type", "flow_q", "k_index"):
        g = (rows if axis == "k_index" else rows[rows["full"]]).groupby(axis)
        sums = g[["abs_err", "y_true"]].sum()
        parts.append(pd.DataFrame({"axis": axis, "bin": sums.index.astype(str),
                                   "flow_nmae": (sums["abs_err"] / sums["y_true"]).to_numpy(),
                                   "rows": g.size().to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def residual_intervals(rows: pd.DataFrame) -> dict:
    """Residual intervals calibrated on the other folds, matched by k index and class group. A class whose
    detectors all sit in one fold has no other-fold residuals: its rows get no interval and are counted
    (`uncalibrated_rows`, e.g. a city with a single motorway detector); coverage and width are over the rest."""
    res = np.abs(rows["y_pred"].to_numpy(float) - rows["y_true"].to_numpy(float))
    out = {f"alpha_{a}": {"covered": 0, "width": 0.0} for a in ALPHAS}
    n, total, skipped = 0, 0.0, 0
    for (_, _), g in rows.assign(res=res).groupby(["k_index", "road_class"]):
        folds = {f: x for f, x in g.groupby("seed")}
        if len(folds) < 2:
            skipped += len(g)
            continue
        for f, own in folds.items():
            cal = np.concatenate([x["res"].to_numpy() for o, x in folds.items() if o != f])
            n, total = n + len(own), total + float(own["y_true"].sum())
            for a in ALPHAS:
                q = np.quantile(cal, min(1.0, np.ceil((len(cal) + 1) * (1 - a)) / len(cal)), method="higher")
                out[f"alpha_{a}"]["covered"] += int((own["res"] <= q).sum())
                out[f"alpha_{a}"]["width"] += 2 * q * len(own)
    if n == 0:
        raise ValueError("no row has calibration rows in another fold")
    return {k: {"coverage": v["covered"] / n, "rel_width": v["width"] / total} for k, v in out.items()} | {
        "uncalibrated_rows": skipped}


def sensor_nmae(rows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Per (k index, detector): flow-nMAE over that detector's test snapshots; plus the count of zero-truth detectors."""
    g = rows.assign(abs_err=(rows["y_pred"] - rows["y_true"]).abs()).groupby(["k_index", "sensor", "road_class"])
    s = g[["abs_err", "y_true"]].sum().reset_index()
    zero = s["y_true"] <= 0
    s = s[~zero]
    return s.assign(nmae=s["abs_err"] / s["y_true"])[["k_index", "sensor", "road_class", "nmae"]], int(zero.sum())


def arm_rows(pred_dir: Path, arm: str) -> pd.DataFrame:
    df = with_kfull(pred_dir, arm)
    return df[df["k"] > 0].reset_index(drop=True)


def city_pass(city: str, pred_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """(per-variant metrics and intervals, bin table, per-detector table) for every variant on disk in one city.
    One variant in memory at a time (the largest city holds ~170 M rows over all variants): the first loop reads the
    k grid and the truth rows, the second scores."""
    arms = [a for a in VARIANTS if (pred_dir / f"preds_{a}.parquet").is_file()]
    if not arms:
        raise FileNotFoundError(f"{city}: no predictions in {pred_dir}")
    below, truth = [], []
    for arm in arms:
        df = arm_rows(pred_dir, arm)
        below.append(df.loc[df["k"] < df.groupby("seed")["k"].transform("max"), "k"].unique())
        truth.append(df[["seed", "time", "sensor", "y_true"]].drop_duplicates())
    ks = np.unique(np.concatenate(below))
    truth = pd.concat(truth).drop_duplicates()
    flow_edges = np.quantile(truth["y_true"].to_numpy(float), [0.2, 0.4, 0.6, 0.8])
    cls = sensor_classes(city)
    summary, bins, sensors = {}, [], []
    for arm in arms:
        rows = covariates(cls, arm_rows(pred_dir, arm), ks)
        per_sensor, n_zero = sensor_nmae(rows)
        full = rows[rows["full"]]
        summary[arm] = {"metrics": metrics(full), "conformal": residual_intervals(full), "zero_truth_sensors": n_zero}
        bins.append(breakdown(rows, flow_edges).assign(city=city, arm=arm))
        sensors.append(per_sensor.assign(city=city, arm=arm))
    return summary, pd.concat(bins, ignore_index=True), pd.concat(sensors, ignore_index=True)


def across_cities(bins: pd.DataFrame, overall: pd.DataFrame) -> dict:
    """Median over cities per (variant, axis, bin), and per-bin gaps to SynToFI (positive = SynToFI better)."""
    piv = bins.pivot_table(index=["axis", "bin", "city"], columns="arm", values="flow_nmae")
    out = {"median_flow_nmae": {}, "n_cities": {}}
    for arm in piv.columns:
        med = piv[arm].groupby(level=["axis", "bin"]).median()
        out["median_flow_nmae"][arm] = {f"{a}:{b}": round(float(v), 5) for (a, b), v in med.items()}
        out["n_cities"][arm] = int(piv[arm].groupby(level="city").count().gt(0).sum())
    claim = "syntofi"
    missing = sorted({claim, "turngnn", *NON_PRIOR} - set(piv.columns))
    if missing:
        raise ValueError(f"no predictions of {missing}: the gaps to SynToFI need them")
    for name, ctrl in (("scratch_minus_claim", piv["turngnn"]),
                       ("best_non_prior_minus_claim", best_non_prior(piv, overall))):
        gap = (ctrl - piv[claim]).groupby(level=["axis", "bin"]).median()
        out[name] = {f"{a}:{b}": round(float(v), 5) for (a, b), v in gap.items()}
    return out


def best_non_prior(piv: pd.DataFrame, overall: pd.DataFrame) -> pd.Series:
    """Per (axis, bin, city): the bin score of that city's best variant without a prior (lowest overall flow-nMAE)."""
    pick = overall[list(NON_PRIOR)].idxmin(axis=1)
    return pd.Series([piv.at[i, pick[i[2]]] for i in piv.index], index=piv.index)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-root", type=Path, default=UTD19_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    cities = paper_cities()
    dirs = {c: args.split_root / c for c in cities}
    summary, bins, sensors = {}, [], []
    for city, pred_dir in dirs.items():
        summary[city], b, n = city_pass(city, pred_dir)
        bins.append(b)
        sensors.append(n)
    bins = pd.concat(bins, ignore_index=True)
    overall = pd.DataFrame({c: {a: v["metrics"]["flow_nmae"] for a, v in s.items()} for c, s in summary.items()}).T
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bins.to_parquet(args.out.with_name(args.out.name + "_breakdown.parquet"), index=False)
    pd.concat(sensors, ignore_index=True).to_parquet(args.out.with_name(args.out.name + "_sensors.parquet"), index=False)
    report = {"inputs": {"split_root": str(args.split_root), "separate_subdir": "p1"},
              "cities": sorted(summary), "per_city": summary,
              "across_cities": across_cities(bins, overall), "provenance": provenance()}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(f"{args.out}.json: {len(summary)} cities")


if __name__ == "__main__":
    main()
