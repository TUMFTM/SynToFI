"""Sensitivity of the claim contrast to two label rules, on the stored UTD19 full-reveal predictions. Exploratory.

* Re-pools the prediction rows of `paper_report` on label subsets; no training, inference, label or graph change.
* Direction: a segment (`edge_id`) is `amb_any` if at least one of its retained matched detectors is `ambiguous_kept` in
  `match_table.parquet` (a segment of opposite bearing lies within `OPP_AMBIG_M` and the link direction does not
  contradict the match; `build_city.direction_risk`), `amb_all` if all of them are.
  Subsets: `all`, `drop_amb_any`, `drop_amb_all`, `only_amb_any`.
* Lanes: a city is `legacy_lane` if its status in `data/reports/lane_audit.json` is not `ok`: the cached OSM replay cannot
  verify its lane counts. Excluding these cities tests sensitivity to audit verifiability; a non-ok
  status does not establish that the graph includes non-car lanes.
* Every requested variant must exist in every city, and every `y_true` must match `model_dataset` at its
  (time, segment); otherwise it raises.
* Writes sums, scores, paired per-fold cells, per-city contrasts, `summary.json`, `provenance.json` and the macros
  `params.tex` (segment and city counts) into `--out`.

    python -m syntofi.eval.label_sensitivity --out <dir>
"""
import argparse
import json
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.eval.fullk import EVAL, kfull_preds
from syntofi.eval.paper_report import NON_PRIOR, TOPOLOGY_UNSEEN_EVERYWHERE as SEALED, UTD19_ROOT, nmae, summary
from syntofi.utils.city_paths import city_dir

ARMS = (*NON_PRIOR, "syntofi_zeroshot", "syntofi")
SUBSETS = ("all", "drop_amb_any", "drop_amb_all", "only_amb_any")
LANE_AUDIT = Path("data/reports/lane_audit.json")


def git_output(*args: str) -> bytes:
    """Code provenance, including when the data directory is outside the checkout."""
    return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parents[2])


def legacy_lane(cities: list[str]) -> dict[str, bool]:
    """city -> True if cached OSM replay cannot verify its lane counts (audit status not `ok`)."""
    status = {r["city"]: r["status"] for r in json.loads(LANE_AUDIT.read_text())["results"]}
    missing = sorted(set(cities) - set(status))
    if missing:
        raise ValueError(f"cities absent from {LANE_AUDIT}: {missing}")
    return {c: status[c] != "ok" for c in cities}


def edge_flags(match: pd.DataFrame, labelled: pd.Index) -> pd.DataFrame:
    """Per labelled segment: `amb_any` / `amb_all` over its retained matched (ok, ambiguous_kept) detectors."""
    m = match.assign(edge_id=match["edge_id"].astype(str))
    m = m[m["edge_id"].isin(labelled) & m["status"].isin(("ok", "ambiguous_kept"))]
    uncovered = sorted(set(labelled) - set(m["edge_id"]))
    if uncovered:
        raise ValueError(f"labelled edges without a retained matched detector: {uncovered[:5]} ({len(uncovered)})")
    amb = (m["status"] == "ambiguous_kept").groupby(m["edge_id"])
    return pd.DataFrame({"amb_any": amb.any(), "amb_all": amb.all()}).reindex(labelled)


def labels(city: str) -> pd.DataFrame:
    """[time x edge_id] labels, columns in the order whose position is the `sensor` index of the predictions
    (as `finetune_data._load_labels` builds it)."""
    from syntofi.utils.labels import label_col
    md = pd.read_parquet(city_dir(city, Path("data/cities")) / "model_dataset.parquet")
    wide = md.pivot_table(index="time", columns="edge_id", values=label_col(md), aggfunc="mean").sort_index()
    wide.index, wide.columns = wide.index.astype(str), wide.columns.astype(str)
    return wide


def full_rows(df: pd.DataFrame, path: str, wide: pd.DataFrame) -> pd.DataFrame:
    """Full-reveal rows (`syntofi.eval.fullk.kfull_preds`) with their edge_id; raises if any y_true disagrees with the
    label table."""
    if df.empty:
        raise ValueError(f"{path}: no k_full prediction rows")
    sensors = df["sensor"].to_numpy()
    if not np.issubdtype(sensors.dtype, np.integer) or (sensors < 0).any() or (sensors >= wide.shape[1]).any():
        raise ValueError(f"{path}: invalid sensor index")
    times = wide.index.get_indexer(df["time"])
    if (times < 0).any():
        raise ValueError(f"{path}: timestamp absent from label table")
    if not np.isfinite(df[["y_true", "y_pred"]].to_numpy()).all():
        raise ValueError(f"{path}: non-finite prediction or truth")
    truth = wide.to_numpy()[times, sensors]
    if not np.allclose(truth, df["y_true"].to_numpy(), rtol=1e-6, atol=1e-6):
        raise ValueError(f"{path}: y_true does not match model_dataset at (time, sensor)")
    return df.assign(edge_id=wide.columns.to_numpy()[df["sensor"].to_numpy()],
                     err=(df["y_pred"] - df["y_true"]).abs())


def city_sums(city: str, arms: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(error and truth sums per variant, fold, init_seed, amb_any, amb_all; per-segment flags)."""
    d = city_dir(city, Path("data/cities"))
    wide = labels(city)
    flags = edge_flags(pd.read_parquet(d / "match_table.parquet"), wide.columns)
    split_path = Path("data/splits") / city / f"{city}_cv5_split_p1.json"
    split = json.loads(split_path.read_text())
    out, reference = [], None
    for arm in arms:
        path = f"{UTD19_ROOT / city} {arm}"
        df = full_rows(kfull_preds(UTD19_ROOT / city, arm), path, wide).join(flags, on="edge_id")
        for seed, rows in df.groupby("init_seed"):
            if set(rows["seed"]) != set(range(split["n_folds"])):
                raise ValueError(f"{path}: incomplete sensor folds for init seed {seed}")
            # Every (variant, init seed) must score the same cells as the first one, so subsets pool paired rows.
            key = ["seed", "time", "k", "sensor"]
            counts = rows.groupby(key).size().sort_index()
            signature = hashlib.sha256(pd.util.hash_pandas_object(counts).to_numpy().tobytes()).hexdigest()
            if reference is None:
                reference = signature
            elif signature != reference:
                raise ValueError(f"{path}: unpaired evaluation cells for init seed {seed}")
        g = df.groupby(["seed", "init_seed", "amb_any", "amb_all"])[["err", "y_true"]].sum().reset_index()
        out.append(g.rename(columns={"seed": "fold"}).assign(arm=arm))
    return pd.concat(out, ignore_index=True).assign(city=city), flags.assign(city=city)


def subset(sums: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rows of one label subset: `all`, `only_<flag>` or `drop_<flag>`."""
    if name == "all":
        return sums
    if name.startswith("only_"):
        return sums[sums[name.removeprefix("only_")]]
    return sums[~sums[name.removeprefix("drop_")]]


def require_arms(root: Path, cities: list[str], arms: tuple[str, ...]) -> None:
    absent = {a: [c for c in cities if not (root / c / f"preds_{a}.parquet").is_file()] for a in arms}
    absent = {a: cs for a, cs in absent.items() if cs}
    if absent:
        raise FileNotFoundError(f"requested arm(s) absent: {absent}")


def scores(sums: pd.DataFrame) -> pd.DataFrame:
    """Long table: pooled flow-nMAE and share of the total truth kept, per (subset, city, variant)."""
    rows = []
    total = sums.groupby(["city", "arm"])["y_true"].sum()
    for name in SUBSETS:
        s = subset(sums, name)
        rows.append(pd.DataFrame({"nmae": nmae(s, ["city", "arm"]),
                                  "truth_share": s.groupby(["city", "arm"])["y_true"].sum() / total})
                    .reset_index().assign(subset=name))
    return pd.concat(rows, ignore_index=True)


def cells(sums: pd.DataFrame) -> pd.DataFrame:
    """Paired per (city, variant, fold, init_seed): flow-nMAE on all rows against each subset of the same rows."""
    key = ["city", "arm", "fold", "init_seed"]
    t = pd.concat({n: nmae(subset(sums, n), key) for n in SUBSETS}, axis=1).reset_index()
    for n in SUBSETS[1:]:
        t[f"delta_{n}"] = t[n] - t["all"]
    return t


def claim_contrast(table: pd.DataFrame) -> pd.Series:
    """Per-city claim contrast exactly as `paper_report.contrasts` `claim` (positive = SynToFI better)."""
    return table[list(NON_PRIOR)].min(axis=1) - table["syntofi"]


def claim_variants(sc: pd.DataFrame, legacy: dict[str, bool]) -> tuple[pd.DataFrame, dict]:
    """The claim contrast per label subset, over all cities and without the `legacy_lane` cities."""
    per_city, readout = {}, {}
    for name in SUBSETS:
        delta = claim_contrast(sc[sc["subset"] == name].pivot(index="city", columns="arm", values="nmae"))
        per_city[name] = delta
        for cities, tag in ((list(delta.index), "all_cities"),
                            ([c for c in delta.index if not legacy[c]], "drop_legacy_lane")):
            readout[f"{name}|{tag}"] = summary(delta.loc[cities])
    return pd.DataFrame(per_city).assign(legacy_lane=pd.Series(legacy)), readout


def check_against_report(sc: pd.DataFrame, report: Path) -> float:
    """Max |Δ| between the `all` subset and the recorded `paper_p1_report.json` scores (rounded to 5 dp)."""
    rec = pd.DataFrame(json.loads(report.read_text())["scores"]).T
    mine = sc[sc["subset"] == "all"].pivot(index="city", columns="arm", values="nmae")
    diff = (mine - rec.loc[mine.index, mine.columns].astype(float)).abs().to_numpy().max()
    if diff > 1e-5:
        raise ValueError(f"`all` subset departs from {report} by {diff:.2e}")
    return float(diff)



def paper_outputs(out_dir: Path, flags: pd.DataFrame, legacy: dict, result: dict) -> None:
    """`params.tex` (segments flagged, legacy-lane cities) and, when the claim contrast was computed, the exploratory
    table `label_sensitivity.tex`."""
    params = {"labelAuditEdges": len(flags), "labelAuditAmbAny": int(flags["amb_any"].sum()),
              "labelAuditAmbAll": int(flags["amb_all"].sum()), "labelAuditLegacyCities": sum(legacy.values())}
    (out_dir / "params.tex").write_text("".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in params.items()))
    if "claim" not in result:
        return
    rows = []
    for key, label in (("all|all_cities", "All retained labels"),
                       ("drop_amb_any|all_cities", "Exclude ambiguous-direction segments"),
                       ("all|drop_legacy_lane", "Exclude legacy-lane cities"),
                       ("drop_amb_any|drop_legacy_lane", "Both exclusions")):
        r = result["claim"][key]
        rows.append(f"{label} & {r['wins']}/{r['n']} & {r['median_delta']:.3f}" + r"\\" + "\n")
    (out_dir / "label_sensitivity.tex").write_text(
        r"\begin{table}[tbp]\centering\small" + "\n"
        + r"\caption{Exploratory label sensitivity of stored predictions.}" + "\n"
        + r"\label{tab:label_sensitivity}" + "\n"
        + r"\begin{tabular}{@{}lrr@{}}\toprule" + "\n"
        + r"Subset & Cities with positive gain & Median flow-nMAE gain\\\midrule" + "\n"
        + "".join(rows) + r"\bottomrule\end{tabular}\end{table}" + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    a = ap.parse_args()
    cities = [c for c in json.loads(Path("configs/paper_roster.json").read_text())["utd19"] if c not in SEALED]
    arms = tuple(a.arms)
    require_arms(UTD19_ROOT, cities, arms)
    legacy = legacy_lane(cities)
    parts = [city_sums(c, arms) for c in cities]
    sums = pd.concat([p[0] for p in parts], ignore_index=True)
    flags = pd.concat([p[1] for p in parts]).rename_axis("edge_id").reset_index()
    sc = scores(sums)
    inputs = [Path("configs/paper_roster.json"), LANE_AUDIT, Path("data/reports/paper_p1_report.json"),
              Path("syntofi/eval/label_sensitivity.py")]
    for city in cities:
        inputs += [city_dir(city, Path("data/cities")) / f for f in ("model_dataset.parquet", "match_table.parquet")]
        inputs.append(Path("data/splits") / city / f"{city}_cv5_split_p1.json")
        inputs += [UTD19_ROOT / city / f"preds_{arm}.parquet" for arm in arms]
        inputs += sorted(p for d in ("fullk", "fullk/refit") for p in (EVAL / d / UTD19_ROOT.relative_to(EVAL) / city).glob(
            "*.parquet") if p.stem.removeprefix("preds_") in {a for a in arms})
        inputs += sorted((UTD19_ROOT / city).glob("train_*.json"))
    hashes = {}
    for path in inputs:
        with path.open("rb") as handle:
            hashes[str(path)] = hashlib.file_digest(handle, "sha256").hexdigest()
    provenance = {"generator": "syntofi.eval.label_sensitivity", "input_sha256": hashes,
                  "commit": git_output("rev-parse", "HEAD").decode().strip(),
                  "dirty_patch_sha256": hashlib.sha256(git_output("diff", "HEAD", "--binary")).hexdigest(),
                  "folds": sorted(int(v) for v in sums["fold"].unique()),
                  "init_seeds": sorted(int(v) for v in sums["init_seed"].unique())}
    a.out.mkdir(parents=True, exist_ok=True)
    sums.to_parquet(a.out / "sums.parquet")
    flags.groupby("city")[["amb_any", "amb_all"]].agg(["sum", "size"]).to_csv(a.out / "edge_flags.csv")
    sc.to_csv(a.out / "scores.csv", index=False)
    cells(sums).to_csv(a.out / "cells.csv", index=False)
    out = {"status": "exploratory, not registered", "arms": arms,
           "cities": cities, "legacy_lane": sorted(c for c, v in legacy.items() if v)}
    if set(NON_PRIOR) | {"syntofi"} <= set(arms):
        per_city, out["claim"] = claim_variants(sc, legacy)
        per_city.to_csv(a.out / "r1_per_city.csv")
        out["max_abs_diff_vs_paper_p1_report"] = check_against_report(sc, Path("data/reports/paper_p1_report.json"))
    (a.out / "summary.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    (a.out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    paper_outputs(a.out, flags, legacy, out)
    print(json.dumps({k: v for k, v in out.get("claim", {}).items()}, default=str)[:3000])


if __name__ == "__main__":
    main()
