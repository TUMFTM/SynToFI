"""Paired per-city contrasts between model variants on UTD19 (Sec. 6), computed from stored predictions.

* Score: pooled flow-nMAE (sum |error| / sum truth) per city and variant at full reveal, i.e. every training detector of
  the fold revealed as input (k_full, `syntofi.eval.fullk`). The city is the unit of every comparison.
* Each contrast is a per-city difference in flow-nMAE (positive = variant under test better), read descriptively:
  wins, one-sided sign test, median difference. A contrast whose variants are not all on disk is `pending`; a variant
  present in only some cities raises, so no contrast is read off a partial set of cities.
* Writes `data/reports/paper_p1_report.json` (scores, contrasts, provenance) and `paper_p1_sums.parquet`: error and
  truth sums per (city, variant, fold, init_seed, k, hour), from which `results_figures` computes every pooled
  flow-nMAE. `stored_top_k` repeats scores and contrasts at the largest k of the stored reveal grid.

    python -m syntofi.eval.paper_report
    python -m syntofi.eval.paper_report --block         # spatial block hold-out (data/runs/b1) -> paper_b1_sums.parquet
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from syntofi.provenance import provenance
from syntofi.eval.fullk import with_kfull
from syntofi.model.variants import VARIANTS

UTD19_ROOT = Path("data/runs/p1")
OUT = Path("data/reports/paper_p1_report.json")
SUMS = OUT.with_name("paper_p1_sums.parquet")
BLOCK_ROOT, BLOCK_SUMS = Path("data/runs/b1"), OUT.with_name("paper_b1_sums.parquet")
NON_PRIOR = ("historical_profile", "xgboost", "mlp", "graphsage", "turngnn", "dirsage")
#: Bern and Taipei: reserved as a hold-out pair and not reported. Their roads are outside the multi-city pretraining bank.
TOPOLOGY_UNSEEN_EVERYWHERE = ("taipeh_2017_core", "bern_2016_core")


def paper_cities() -> list[str]:
    """The paper's real-data cities: the UTD19 roster minus Bern and Taipei (reserved hold-out pair, not reported)."""
    utd19 = json.loads(Path("configs/paper_roster.json").read_text())["utd19"]
    return [c for c in utd19 if c not in TOPOLOGY_UNSEEN_EVERYWHERE]


def city_sums(d: Path, full_reveal: bool = True) -> pd.DataFrame:
    """Error and truth sums over k > 0 per (variant, fold, init_seed, k, hour) for every variant on disk in one city.

    `full` marks the largest k: k_full, every training detector revealed (`syntofi.eval.fullk.with_kfull`), or, with
    `full_reveal=False`, the largest k of the stored reveal grid."""
    rows = []
    for arm in VARIANTS:
        path = d / f"preds_{arm}.parquet"
        if not path.is_file():              # optional: a contrast whose variants are absent is `pending`
            continue
        df = with_kfull(d, arm) if full_reveal else pd.read_parquet(path)
        df = df[df["k"] > 0]
        df = df.assign(full=df["k"] == df.groupby("seed")["k"].transform("max"))
        hours = pd.to_datetime(pd.Series(df["time"].unique())).dt.hour
        df = df.assign(hour=df["time"].map(dict(zip(df["time"].unique(), hours))),
                       err=(df["y_pred"] - df["y_true"]).abs())
        g = df.groupby(["seed", "init_seed", "k", "full", "hour"])[["err", "y_true"]].sum().reset_index()
        rows.append(g.rename(columns={"seed": "fold"}).assign(arm=arm))
    if not rows:
        raise FileNotFoundError(f"{d}: no predictions")
    return pd.concat(rows, ignore_index=True)


def all_sums(root: Path = UTD19_ROOT, cities: list[str] | None = None,
             full_reveal: bool = True) -> pd.DataFrame:
    if cities is None:
        cities = paper_cities()
    dirs = {c: root / c for c in cities}
    return pd.concat([city_sums(d, full_reveal).assign(city=c) for c, d in dirs.items()], ignore_index=True)


def headline(sums: pd.DataFrame) -> pd.DataFrame:
    """The full-reveal rows (k = all training detectors): what every headline score and contrast is computed on."""
    return sums[sums["full"]]


def nmae(sums: pd.DataFrame, by: list[str]) -> pd.Series:
    """Pooled flow-nMAE (sum |error| / sum truth) per group."""
    g = sums.groupby(by)[["err", "y_true"]].sum()
    return g["err"] / g["y_true"]


def partial_arms(table: pd.DataFrame) -> dict[str, list[str]]:
    """variant -> cities it is missing in, for every variant not run in every city."""
    return {a: sorted(table.index[table[a].isna()]) for a in table.columns if table[a].isna().any()}


def check_paired(sums: pd.DataFrame) -> None:
    """Every (city, variant) has all 5 folds, and all variants of a city score the same truth per (fold, init seed):
    a variant missing a cell or a row would otherwise pool over a different set of rows."""
    if sums[["err", "y_true"]].isna().any().any():
        raise ValueError("error sums contain NaN (a NaN prediction would shrink the numerator only)")
    folds = sums.groupby(["city", "arm"])["fold"].unique().map(lambda f: sorted(int(x) for x in f))
    short = folds[folds.map(len) != 5]
    if len(short):
        raise ValueError(f"(city, arm) without all 5 folds: {short.to_dict()}")
    truth = sums.groupby(["city", "fold", "init_seed", "arm"])["y_true"].sum()
    spread = truth.groupby(["city", "fold", "init_seed"]).agg(lambda v: v.max() - v.min()) / \
        truth.groupby(["city", "fold", "init_seed"]).max()
    if (spread > 1e-9).any():
        raise ValueError(f"arms score different truth sums: {spread[spread > 1e-9].head().to_dict()}")


def scores(sums: pd.DataFrame) -> pd.DataFrame:
    """city x variant pooled flow-nMAE; a variant present in only some cities raises."""
    table = nmae(sums, ["city", "arm"]).unstack("arm")
    partial = [a for a in table.columns if table[a].isna().any()]
    if partial:
        raise ValueError(f"arm(s) present for only some cities: "
                         f"{ {a: sorted(table.index[table[a].isna()]) for a in partial} }")
    return table


def summary(delta: pd.Series) -> dict:
    """Descriptive readout of a per-city Δ (positive = variant under test better): wins, one-sided sign test, median."""
    wins, nonzero = int((delta > 0).sum()), int((delta != 0).sum())
    return {"n": int(delta.size), "wins": wins,
            "sign_test_p": float(binomtest(wins, nonzero, 0.5, alternative="greater").pvalue) if nonzero else 1.0,
            "median_delta": float(delta.median()),
            "per_city": {c: round(float(v), 5) for c, v in delta.items()}}


def have(table: pd.DataFrame, *arms: str) -> bool:
    return all(a in table.columns for a in arms)


def contrasts(table: pd.DataFrame, non_prior: tuple[str, ...] = NON_PRIOR) -> dict[str, pd.Series | None]:
    """Per-city flow-nMAE differences, positive when the variant under test is better.

    Compare SynToFI with the best non-prior model, architecture-specific prior gains,
    transfer and smaller-bank priors, shuffled flows, and own-city priors, over the paper's cities: Bern and Taipei
    (reserved hold-out pair, not reported) are dropped first. A contrast is pending until all its variants exist."""
    table = table.drop(index=[c for c in TOPOLOGY_UNSEEN_EVERYWHERE if c in table.index])
    utd = table
    gain = lambda t, scratch, prior: t[scratch] - t[prior]
    out = {"claim": (utd[list(non_prior)].min(axis=1) - utd["syntofi"])
           if have(utd, *non_prior, "syntofi") else None}
    ok = have(utd, "turngnn", "syntofi", "mlp", "mlp_prior")
    out["gnn_prior_gain"] = gain(utd, "turngnn", "syntofi") if ok else None
    out["gnn_minus_mlp_prior_gain"] = (gain(utd, "turngnn", "syntofi")
                                    - gain(utd, "mlp", "mlp_prior")) if ok else None
    ok = have(utd, "turngnn", "syntofi", "dirsage", "dirsage_prior")
    out["sage_prior_gain"] = gain(utd, "dirsage", "dirsage_prior") if ok else None
    out["turn_minus_sage_prior_gain"] = (gain(utd, "turngnn", "syntofi")
                                      - gain(utd, "dirsage", "dirsage_prior")) if ok else None
    out["transfer"] = (table["syntofi_transfer"] - table["syntofi"]   # positive = seeing the city's flows helps
                          if have(table, "syntofi_transfer", "syntofi") else None)
    for size in (30, 10):                                                 # positive = fewer cities worse
        arm = f"syntofi_{size}city"
        out[f"breadth_{size}"] = (table[arm] - table["syntofi_transfer"]
                                     if have(table, arm, "syntofi_transfer") else None)
    out["shuffled_flow"] = (table["syntofi_shuffled"] - table["syntofi"]   # positive = real flow better
                      if have(table, "syntofi_shuffled", "syntofi") else None)
    ok = have(table, "syntofi_owncity", "syntofi")
    out["owncity"] = table["syntofi_owncity"] - table["syntofi"] if ok else None   # positive = many cities help
    out["owncity_claim"] = (utd[list(non_prior)].min(axis=1) - utd["syntofi_owncity"]
                               if have(utd, *non_prior, "syntofi_owncity") else None)
    return out | retune_contrasts(utd, non_prior)


def retune_contrasts(utd: pd.DataFrame, non_prior: tuple[str, ...]) -> dict[str, pd.Series | None]:
    """Contrasts with TurnGNN from scratch at tuned hyperparameters (`turngnn_lrsel`, `turngnn_best`): the gain from
    the prior against `lrsel`, the claim contrast with `best` among the comparators, and each against XGBoost and MLP."""
    lrsel, best = "turngnn_lrsel", "turngnn_best"
    out = {"retune_gnn_gain_lrsel": (utd[lrsel] - utd["syntofi"]
                                     if have(utd, lrsel, "syntofi") else None),
           "retune_claim_with_best": (utd[[*non_prior, best]].min(axis=1) - utd["syntofi"]
                                      if have(utd, *non_prior, best, "syntofi") else None)}
    for twin in (lrsel, best):                                            # positive = tuned TurnGNN better
        for base in ("xgboost", "mlp"):
            out[f"retune_{twin.removeprefix('turngnn_')}_vs_{base}"] = (utd[base] - utd[twin]
                                                                           if have(utd, twin, base) else None)
    return out


def readout(table: pd.DataFrame, non_prior: tuple[str, ...] = NON_PRIOR) -> dict:
    return {name: "pending" if d is None else summary(d) for name, d in contrasts(table, non_prior).items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--block", action="store_true", help="read the spatial block hold-out (data/runs/b1) instead of the sensor folds")
    args = ap.parse_args()
    if args.block:
        all_sums(BLOCK_ROOT, sorted(p.name for p in BLOCK_ROOT.iterdir())).to_parquet(BLOCK_SUMS)
        return
    sums = all_sums()
    sums.to_parquet(SUMS)
    full = nmae(headline(sums), ["city", "arm"]).unstack("arm")
    check_paired(headline(sums))
    table = scores(headline(sums))
    stored = nmae(headline(all_sums(full_reveal=False)), ["city", "arm"]).unstack("arm")[table.columns]
    non_prior = NON_PRIOR
    report = {"headline": "full_reveal", "preliminary": False, "pending_arms": partial_arms(full), "claim_comparators": list(non_prior),
              "scores": table.round(5).to_dict(orient="index"), "contrasts": readout(table, non_prior),
              "stored_top_k": {"scores": stored.round(5).to_dict(orient="index"),
                               "contrasts": readout(stored, non_prior)},
              "provenance": provenance()}
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for name, r in report["contrasts"].items():
        print(name, r if isinstance(r, str) else {k: v for k, v in r.items() if k != "per_city"})


if __name__ == "__main__":
    main()
