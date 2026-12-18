"""UTD19 error on test days whose weekday (or weekday/weekend type) was absent from the N training days.

* Reads the training-days runs (N = 1, 3, 7 days) at full reveal (every training detector revealed); writes
  `paper_p1_weekday.json` beside the runs and `paper/figures/data/weekday/params.tex` (the weekday sentence of
  the training-days results). Descriptive: no training, no significance tests.
* Per city: pooled flow-nMAE on seen vs unseen test-day groups, per variant; the prior gain (TurnGNN minus SynToFI)
  per group. Cities lacking one group are listed as excluded, never filled.
* Training dates come from `FinetuneData.train_slots(N, fold)`; the historical profile uses its city-wide history dates.
* Run: `python -m syntofi.eval.weekday_report`
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.eval.fullk import EVAL, kfull_preds
from syntofi.eval.paper_report import nmae, paper_cities
from syntofi.eval.substudy_report import ARMS, CLAIM, SCRATCH, run_dirs
from syntofi.model.finetune import _sha256, check_fold_scheme
from syntofi.model.finetune_data import FinetuneData
from syntofi.provenance import provenance
from syntofi.utils.city_paths import dataset

OUT = EVAL / "paper_p1_weekday.json"
LEVELS = (1, 3, 7)
ROSTER = Path("configs/paper_roster.json")
KEYS = ["seed", "time", "k", "draw", "sensor"]
GROUPS = {"weekday_seen": ("seen", "unseen"),
          "weekpart_seen": ("seen", "unseen"),
          "weekpart": ("weekday", "weekend")}



def label_days(test_times, training_times) -> pd.DataFrame:
    """Per test timestamp: whether its weekday and its weekday/weekend type occur among the training dates."""
    test, train = pd.DatetimeIndex(test_times), pd.DatetimeIndex(training_times)
    if not len(test) or not len(train) or test.hasnans or train.hasnans:
        raise ValueError("Training and test timestamps must be nonempty and contain no missing dates")
    dow, train_dow = test.dayofweek, train.dayofweek
    return pd.DataFrame({"date": test.normalize().astype(str),
                         "weekday_seen": np.where(dow.isin(train_dow), "seen", "unseen"),
                         "weekpart_seen": np.where(np.isin(dow >= 5, train_dow >= 5), "seen", "unseen"),
                         "weekpart": np.where(dow >= 5, "weekend", "weekday")})


def remember(paths, hashes: dict) -> None:
    """Record the SHA-256 of each input once (for provenance). Missing files raise."""
    for path in paths:
        if str(path) not in hashes:
            hashes[str(path)] = _sha256(path)


def prediction_sources(directory: Path, arm: str) -> list[Path]:
    """The prediction files `kfull_preds` reads, including refits of models without stored weights."""
    name = f"preds_{arm}.parquet"
    rel = directory.relative_to(EVAL)
    rescored = EVAL / "fullk" / rel / name
    if rescored.is_file():
        return [rescored]
    paths = [directory / name]
    refit = EVAL / "fullk/refit" / rel / name
    if refit.is_file():
        paths.append(refit)
    return paths


def load_split(directory: Path, data: FinetuneData, hashes: dict) -> dict:
    """Load the saved full-reveal split and check it against its checksum and the detector partition."""
    path = EVAL / "fullk" / directory.relative_to(EVAL) / "full_reveal.json"
    record = json.loads(path.read_text())
    split_path = Path(record["split"])
    remember([path, split_path], hashes)
    if hashes[str(split_path)] != record["split_sha256"]:
        raise ValueError(f"{path}: split checksum differs")
    split = json.loads(split_path.read_text())
    check_fold_scheme(data, split)
    if split["city"] != data.city or not split["cv5"] or split["tag"] != "p1":
        raise ValueError(f"{path}: expected the city's pinned 5-fold paper split")
    expected = {str(f): len(r["train"]) for f, r in data.roles.items()}
    if record["full_reveal_k"] != expected:
        raise ValueError(f"{path}: full reveal does not match training sensors")
    return split


def predictions(directory: Path, arm: str, data: FinetuneData, split: dict) -> pd.DataFrame:
    """One variant's full-reveal predictions, checked for seed, reveal, test membership and finite values."""
    frame = kfull_preds(directory, arm)
    if set(frame.init_seed) != {0} or set(frame.seed) != set(data.roles):
        raise ValueError(f"{directory}/{arm}: expected every fold and only init seed 0")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"{directory}/{arm}: missing or duplicate prediction keys")
    # Missing ground truth is excluded, never filled or used in the denominator.
    frame = frame.loc[frame.y_true.notna()].copy()
    if not np.isfinite(frame[["y_true", "y_pred"]].to_numpy()).all() or (frame.y_true < 0).any():
        raise ValueError(f"{directory}/{arm}: invalid truth or prediction")
    for fold, roles in data.roles.items():
        rows = frame.loc[frame.seed == fold]
        if set(rows.time) != set(split["test_times"]) or not rows.sensor.isin(roles["test"]).all():
            raise ValueError(f"{directory}/{arm}/{fold}: test split differs")
        if not rows.k.eq(len(roles["train"])).all() or not rows.draw.eq(0).all():
            raise ValueError(f"{directory}/{arm}/{fold}: expected full reveal and draw 0")
    return frame.sort_values(KEYS).reset_index(drop=True)


def city_level(data: FinetuneData, level: int, directory: Path, hashes: dict) -> dict:
    """Per test-day group: flow-nMAE of every variant, the seen/unseen gap and the prior gain for one city and N."""
    split = load_split(directory, data, hashes)
    parts, training, metadata = [], {}, {}
    profile_days = pd.DatetimeIndex(data.times[data.train_slots(level)]).normalize().unique()
    for fold in data.roles:
        training[fold] = pd.DatetimeIndex(data.times[data.train_slots(level, fold)]).normalize().unique()
    reference = None
    for arm in ARMS:
        remember(prediction_sources(directory, arm), hashes)
        if arm in (CLAIM, SCRATCH):
            path = directory / f"train_{arm}.json"
            remember([path], hashes)
            meta = json.loads(path.read_text())
            if (int(meta["hp"]["history_days"]) != level or meta["init_seeds"] != [0]
                    or set(meta["seeds"]) != set(data.roles)):
                raise ValueError(f"{path}: training configuration differs from the training-days study")
            metadata[arm] = meta["provenance"]
        frame = predictions(directory, arm, data, split)
        truth = frame[KEYS + ["y_true"]]
        if reference is not None and not truth.equals(reference):
            raise ValueError(f"{directory}/{arm}: arms do not share prediction keys and truth")
        reference = truth
        for fold, rows in frame.groupby("seed"):
            days = profile_days if arm == "historical_profile" else training[fold]
            labels = label_days(rows.time, days).set_axis(rows.index)
            parts.append(rows.join(labels).assign(arm=arm, err=(rows.y_pred - rows.y_true).abs()))
    scored = pd.concat(parts, ignore_index=True)
    out = {"training_days": {str(f): days.astype(str).tolist() for f, days in training.items()},
           "profile_training_days": profile_days.astype(str).tolist(),
           "profile_dates_differ_folds": [f for f, days in training.items() if not days.equals(profile_days)],
           "training_provenance": metadata, "groups": {}}
    for group, (left, right) in GROUPS.items():
        totals = scored.groupby(["arm", group]).y_true.sum()
        if (totals <= 0).any():
            raise ValueError(f"{directory}/{group}: nonpositive truth denominator")
        table = nmae(scored, ["arm", group]).unstack(group)
        values = {a: table.loc[a].dropna().to_dict() for a in ARMS}
        missing = {a: [g for g in (left, right) if g not in values[a]] for a in ARMS}
        gap = {a: v[right] - v[left] for a, v in values.items() if not missing[a]}
        counts = {}
        for arm in ARMS:
            rows = scored.loc[scored.arm == arm]
            counts[arm] = rows.groupby(["seed", group]).date.nunique().unstack(fill_value=0).to_dict(orient="index")
        result = {"missing_groups": missing, "test_days_by_fold": counts, "nmae": values, "gap": gap}
        if CLAIM in gap and SCRATCH in gap:
            gain = {g: values[SCRATCH][g] - values[CLAIM][g] for g in (left, right)}
            result.update(gain=gain, gain_difference=gain[right] - gain[left])
        result["gap_difference"] = {a: gap[CLAIM] - gap[a] for a in (SCRATCH, "historical_profile")
                                    if CLAIM in gap and a in gap}
        out["groups"][group] = result
    return out


def population(rows: dict, selected: list[str]) -> dict:
    """Which cities enter a comparison and which are excluded; an empty comparison is reported, not raised."""
    return {"n": len(selected), "cities": sorted(selected), "n_excluded": len(rows) - len(selected),
            "excluded": {c: r["missing_groups"] for c, r in rows.items() if c not in selected},
            "status": "estimable" if selected else "not_estimable: no city has both test-day groups"}


def summarise(cities: dict, group: str) -> dict:
    """Each variant's median seen/unseen gap and the paired contrasts over the cities that have both groups."""
    rows = {c: r["groups"][group] for c, r in cities.items()}
    result = {"arms": {}, "gap_comparisons": {}}
    left, right = GROUPS[group]
    for arm in ARMS:
        selected = [c for c, r in rows.items() if arm in r["gap"]]
        record = population(rows, selected)
        if selected:
            record.update(nmae_median={g: float(np.median([rows[c]["nmae"][arm][g] for c in selected]))
                                      for g in (left, right)},
                          gap_median=float(np.median([rows[c]["gap"][arm] for c in selected])))
        result["arms"][arm] = record
    for arm in (SCRATCH, "historical_profile"):
        selected = [c for c, r in rows.items() if arm in r["gap_difference"]]
        record = population(rows, selected)
        if selected:
            record["median"] = float(np.median([rows[c]["gap_difference"][arm] for c in selected]))
        result["gap_comparisons"][arm] = record
    selected = [c for c, r in rows.items() if "gain" in r]
    gain = population(rows, selected)
    if selected:
        gain.update(median={g: float(np.median([rows[c]["gain"][g] for c in selected])) for g in (left, right)},
                    difference_median=float(np.median([rows[c]["gain_difference"] for c in selected])))
    return result | {"prior_gain": gain}


def write_params(report: dict) -> None:
    """Macros of the manuscript's weekday sentence, at the smallest number of training days."""
    level = LEVELS[0]
    result = report["levels"][str(level)]["utd19"]["weekday_seen"]
    if result["prior_gain"]["status"] != "estimable":
        raise ValueError("The manuscript weekday sentence has no eligible cities")
    values = {"weekdayDays": str(level), "weekdayCities": str(result["prior_gain"]["n"]),
              "weekdayGap": f"{result['arms'][CLAIM]['gap_median']:.3f}",
              "weekdayScratchGap": f"{result['arms'][SCRATCH]['gap_median']:.3f}"}
    directory = Path("paper/figures/data/weekday")
    directory.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by syntofi.eval.weekday_report.",
             f"% Report SHA256: {_sha256(OUT)}"]
    lines += [rf"\newcommand{{\{key}}}{{{value}}}" for key, value in values.items()]
    (directory / "params.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    hashes, records = {}, {str(n): {} for n in LEVELS}
    remember([ROSTER, Path(__file__), Path("syntofi/model/finetune_data.py"),
              Path("syntofi/model/finetune.py"), Path("syntofi/eval/fullk.py"),
              Path("syntofi/eval/paper_report.py"), Path("syntofi/eval/substudy_report.py")], hashes)
    dirs = run_dirs("days")
    cities = paper_cities()
    if {c for c, _ in dirs} != set(cities):
        raise ValueError("Training-days directories do not match the paper's cities")
    ineligible = {str(n): [] for n in LEVELS}
    for city in cities:
        data = FinetuneData(city, cv5=True)
        root = dataset(city).graph_root
        remember([root / "model_dataset.parquet", root / "graph_nodes.csv", root / "graph_edges.csv"], hashes)
        usable = pd.DatetimeIndex(data.times[data.train_slots(None)]).normalize().nunique()
        for level in LEVELS:
            if level >= usable:
                if (city, level) in dirs:
                    raise ValueError(f"{city}/d{level}: the study requires N < usable training days")
                ineligible[str(level)].append(city)
                continue
            if (city, level) not in dirs:
                raise FileNotFoundError(f"{city}/d{level}: missing training-days run")
            records[str(level)][city] = city_level(data, level, dirs[city, level], hashes)
        print(f"Read {city}", flush=True)
    levels = {}
    for level, rows in records.items():
        levels[level] = {"cities": rows, "not_run_insufficient_history": ineligible[level],
                         "utd19": {g: summarise(rows, g) for g in GROUPS}}
    report = {"metric": "pooled flow-nMAE at k_full, draw 0",
              "init_seeds": [0], "prior_seed": 42, "folds": sorted(data.roles),
              "group_contrasts": {g: f"{b} minus {a}" for g, (a, b) in GROUPS.items()},
              "gain": "TurnGNN minus SynToFI, positive favours SynToFI",
              "gap_difference": "SynToFI gap minus comparator gap, negative favours SynToFI",
              "labelling": "Fold-specific training pool for learned arms; city-wide history dates for historical profile.",
              "levels": levels, "provenance": provenance(), "input_sha256": hashes}
    OUT.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    write_params(report)
    print(OUT)


if __name__ == "__main__":
    main()
