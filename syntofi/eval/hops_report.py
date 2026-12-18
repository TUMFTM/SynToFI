"""Error by hop distance to the nearest revealed detector (error-breakdown figure, panel a, via `results_figures`).

* Reads `preds_<variant>.parquet` per city at every k > 0 up to the full reveal (`syntofi.eval.fullk`).
* Distance per scored row: undirected (primary), revealed → target, target → revealed, on the dual graph
  (road segment = node, turn = edge).
* Revealed set = the pinned paper reveal set clamped to detectors labelled at that time, as the model saw it.
* Contrasts per hop bin (Δ in flow-nMAE, positive = SynToFI side better): `D1_best_nonprior` SynToFI against the
  city's best variant without a prior, `D2_prior_gain` the prior's gain over TurnGNN from scratch,
  `D3_turn_minus_sage` that gain minus the DirSAGE prior's gain.
* Writes `data/reports/paper_p1_hops_report.json` with commit provenance; caches distances in `hops_<tag>.parquet`
  beside the predictions. Descriptive, no test.

    python -m syntofi.eval.hops_report
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.provenance import provenance
from syntofi.eval.fullk import with_kfull
from syntofi.eval.paper_report import NON_PRIOR, UTD19_ROOT, paper_cities

OUT = Path("data/reports/paper_p1_hops_report.json")
KEY = ["seed", "time", "k", "draw", "sensor"]
#: Bin lower edges; a bin runs to the next edge. inf = unreachable from any revealed segment.
EDGES = (0, 1, 2, 3, 5, 9, 17, 26, np.inf)
LABELS = ("0", "1", "2", "3-4", "5-8", "9-16", "17-25", "26+", "unreachable")
MIN_ROWS = 300
#: Δ = Σ control − Σ variant (positive = variant side better). `D3_turn_minus_sage` = (scratch − prior) − (DirSAGE
#: scratch − DirSAGE prior), rearranged into two sums. `D1_best_nonprior`'s control depends on the city, so it is
#: built in `contrasts`.
CONTRASTS = {"D2_prior_gain": (("turngnn",), ("syntofi",)),
             "D3_turn_minus_sage": (("turngnn", "dirsage_prior"), ("syntofi", "dirsage"))}


def hop_bin(h: np.ndarray) -> np.ndarray:
    return np.asarray(LABELS, dtype=object)[np.searchsorted(EDGES, h, side="right") - 1]


def distances(n: int, src: np.ndarray, dst: np.ndarray, sources: np.ndarray) -> dict[str, np.ndarray]:
    """Hop distance from the nearest source segment to every segment; inf where unreachable. A scored k > 0 unit
    whose revealed detectors are all unlabelled at that time has no source: every row is unreachable (counted as
    `units_without_revealed_label`)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    g = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    if not len(sources):
        return {c: np.full(n, np.inf) for c in ("hops", "hops_up", "hops_down")}
    run = lambda m, directed: dijkstra(m, directed=directed, indices=sources, unweighted=True, min_only=True)
    return {"hops": run(g, False), "hops_up": run(g, True), "hops_down": run(g.T.tocsr(), True)}


def city_hops(city: str, keys: pd.DataFrame, tag: str | None = "p1") -> pd.DataFrame:
    """Distances for every (unit, detector) row in `keys`; one graph search per distinct revealed set."""
    from syntofi.model import finetune as cl
    from syntofi.model.finetune_data import FinetuneData

    cl.CITY, cl.OUT = city, cl.out_dir(city)
    split = cl.load_split(tag, cv5=True)
    d = FinetuneData(city, cv5=True)
    cl.check_fold_scheme(d, split)
    split = cl.with_full_reveal(split, d.roles)
    src, dst = d.edge_index_np
    cache: dict[tuple, dict[str, np.ndarray]] = {}
    frames = []
    for (seed, time, k, draw), rows in keys.groupby(["seed", "time", "k", "draw"], sort=False):
        rev, _ = d._clamped(d.time_pos[time], cl.reveal_of(split, seed, k, draw))
        nodes = tuple(sorted(set(d.sensor_node[rev].tolist())))
        if nodes not in cache:
            cache[nodes] = distances(d.n, src, dst, np.array(nodes, dtype=np.int64))
        target = d.sensor_node[rows["sensor"].to_numpy(np.int64)]
        frames.append(rows.assign(**{c: v[target] for c, v in cache[nodes].items()}, no_source=not nodes))
    return pd.concat(frames, ignore_index=True)


def binned(preds: pd.DataFrame, hops: pd.DataFrame) -> pd.DataFrame:
    """bin → (flow_nmae, rows) for one variant in one city, k > 0, on the primary undirected distance."""
    df = preds[preds["k"] > 0].merge(hops[KEY + ["hops"]], on=KEY, how="left", validate="many_to_one")
    if df["hops"].isna().any():
        raise ValueError(f"{int(df['hops'].isna().sum())} scored rows have no hop distance")
    df["bin"] = hop_bin(df["hops"].to_numpy(float))
    df["abs_err"] = (df["y_pred"] - df["y_true"]).abs()
    g = df.groupby("bin")
    return pd.DataFrame({"flow_nmae": g["abs_err"].sum() / g["y_true"].sum(), "rows": g.size()})


def city_table(pred_dir: Path, city: str, tag: str | None = "p1") -> tuple[dict[str, pd.DataFrame], pd.Series, int]:
    """Variant → binned frame, row share, and the count of units without a labelled revealed detector.
    A missing control leaves its contrast pending; missing SynToFI predictions raise."""
    preds = {}
    for arm in (*NON_PRIOR, "syntofi", "dirsage_prior"):
        if (pred_dir / f"preds_{arm}.parquet").is_file():
            preds[arm] = with_kfull(pred_dir, arm)
    if "syntofi" not in preds:
        raise FileNotFoundError(f"{city}: required claim predictions missing in {pred_dir} (SynToFI); hop report incomplete")
    cache = pred_dir / f"hops_{'untagged' if tag is None else tag}.parquet"
    claim = preds["syntofi"]
    keys = claim.loc[claim["k"] > 0, KEY].drop_duplicates()
    hops = pd.read_parquet(cache) if cache.is_file() else None
    todo = keys if hops is None else keys.merge(hops[KEY], on=KEY, how="left", indicator=True).query(
        "_merge == 'left_only'")[KEY]
    if len(todo):     # extend the distance cache with the missing units; stored units are never recomputed
        hops = pd.concat([hops, city_hops(city, todo, tag)], ignore_index=True)
        hops.to_parquet(cache, index=False)
    tables = {arm: binned(p, hops) for arm, p in preds.items()}
    share = tables["syntofi"]["rows"] / tables["syntofi"]["rows"].sum()
    sourceless = hops[hops["no_source"]].merge(keys, on=KEY)[["seed", "time", "k", "draw"]].drop_duplicates()
    return tables, share, len(sourceless)


def gap(tables: dict[str, pd.DataFrame], control: tuple, arm: tuple) -> pd.Series | None:
    """Σ control − Σ variant flow-nMAE per bin; None if a variant is missing, NaN where any has < MIN_ROWS rows."""
    if not all(a in tables for a in (*control, *arm)):
        return None
    total = lambda arms: sum(tables[a]["flow_nmae"] for a in arms)
    rows = pd.concat([tables[a]["rows"] for a in (*control, *arm)], axis=1).min(axis=1)
    return (total(control) - total(arm)).where(rows >= MIN_ROWS)


def contrasts(tables: dict[str, pd.DataFrame], overall: dict[str, float]) -> dict[str, pd.Series | None]:
    out = {name: gap(tables, *arms) for name, arms in CONTRASTS.items()}
    best = min(NON_PRIOR, key=overall.get) if all(a in overall for a in NON_PRIOR) else None
    out["D1_best_nonprior"] = None if best is None else gap(tables, (best,), ("syntofi",))
    return out


def summarise(per_city: dict[str, dict[str, pd.Series | None]]) -> dict:
    """Per contrast and bin over UTD19 cities: n, positive, median Δ."""
    out = {}
    for name in ("D1_best_nonprior", "D2_prior_gain", "D3_turn_minus_sage"):
        cols = {c: s for c, r in per_city.items() if (s := r.get(name)) is not None}
        if not cols or len(cols) != len(per_city):
            out[name] = "pending"
            continue
        t = pd.DataFrame(cols).reindex(LABELS)
        out[name] = {b: {"n": int(row.notna().sum()), "positive": int((row > 0).sum()),
                         "median_delta": None if row.notna().sum() == 0 else round(float(row.median()), 5)}
                     for b, row in t.iterrows()}
    return out


def overall_nmae(pred_dir: Path, arm: str) -> float:
    df = with_kfull(pred_dir, arm)
    df = df[df["k"] > 0]
    return float((df["y_pred"] - df["y_true"]).abs().sum() / df["y_true"].sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-root", type=Path, default=UTD19_ROOT)
    ap.add_argument("--split-tag", default="p1", help="split tag of the pinned split files; 'none' = the untagged 5-fold split")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--cities", nargs="*", default=None, help="city subset (test runs only); recorded in the report")
    args = ap.parse_args()
    tag = None if args.split_tag == "none" else args.split_tag
    dirs = {c: args.split_root / c for c in paper_cities()}
    if args.cities is not None:
        dirs = {c: dirs[c] for c in args.cities}
    per_city, curves, shares, sourceless = {}, {}, {}, {}
    for city, pred_dir in dirs.items():
        tables, share, sourceless[city] = city_table(pred_dir, city, tag)
        overall = {a: overall_nmae(pred_dir, a) for a in tables}
        per_city[city] = contrasts(tables, overall)
        curves[city] = {a: t.reindex(LABELS).round(5).to_dict(orient="index") for a, t in tables.items()}
        shares[city] = share.reindex(LABELS).fillna(0.0).round(4).to_dict()
    report = {"inputs": {"split_root": str(args.split_root), "separate_subdir": "p1", "split_tag": tag,
                         "cities_requested": args.cities},
              "cities": sorted(per_city), "contrasts": summarise(per_city), "row_share": shares,
              "units_without_revealed_label": sourceless,
              "curves": curves, "provenance": provenance()}
    args.out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    for name, r in report["contrasts"].items():
        print(name, r)


if __name__ == "__main__":
    main()
