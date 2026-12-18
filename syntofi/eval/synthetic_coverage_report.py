"""Error against detector coverage on synthetic flows (synthetic-coverage figure). Descriptive, no thresholds.

* Reads fine-tuning runs on synthetic flows (`data/runs/synthetic/<city>/<level>/preds_<variant>.parquet`) and the
  real coverage runs (`data/runs/p1_cov`); writes `curves.csv`, `paired.csv`, `crossover.csv`, `real_curves.csv`,
  `real_missing.csv`, `figure.csv` and `params.tex` to `paper/figures/data/synthetic_coverage_report/`.
* Coverage level = % of segments with a detector. Metric = share-nMAE (`train_utils.share_nmae`, scale-free) of the
  test segments, averaged over (fold, demand scenario) snapshots. Level 0 = the zero-shot prior with no detector
  (k = 0); every other level uses every training detector revealed (the run's largest k).
* Per city and level each contrast is a paired difference (positive = SynToFI better); across cities: count of
  cities, median and a seeded bootstrap interval. Crossover = the smallest coverage at which the difference is no
  longer positive. Real runs are re-scored with share-nMAE beside the synthetic curves; folds that never trained
  are left out, missing cells are listed, never filled.
* Segments with zero flow in every demand scenario (outside the largest strongly connected component) are not
  scored; their share per city goes to `params.tex`.
* Run: `python -m syntofi.eval.synthetic_coverage_report`
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.eval.fullk import kfull_preds
from syntofi.eval.paper_report import TOPOLOGY_UNSEEN_EVERYWHERE as SEALED
from syntofi.eval.substudy_report import untrained_folds
from syntofi.model.train_utils import share_nmae
from syntofi.model.synthetic_finetune_data import read_flows, scenario_roles
from syntofi.utils.rosters import synthetic_coverage

SYN_ROOT = Path("data/runs/synthetic")
BANK_DIR = Path("data/sim/bank")
REAL_ROOT = Path("data/runs/p1_cov")
LEVELS = (0.1, 0.5, 1, 2, 5, 10, 20, 40, 70)
#: extra levels drawn in the figure only: FIGURE_ARMS only, no contrasts
ADDED_LEVELS = (30, 50, 60)
REAL_LEVELS = {"c0p1": 0.1, "c0p2": 0.2, "c0p5": 0.5, "c1": 1, "c2": 2}
PRIOR, SCRATCH = "syntofi", ("turngnn", "mlp")
EXT = ("graph_diffusion", "xgboost", "dirsage", "dirsage_prior")    # further comparators
ARMS = (PRIOR, *SCRATCH, *EXT)
ZEROSHOT, SAGE_ZEROSHOT = "syntofi_zeroshot", "dirsage_prior_zeroshot"
#: contrast -> per-(city, level) difference from the wide table. Each variant minus SynToFI (positive = SynToFI
#: better); `sage_gain` = DirSAGE minus the DirSAGE prior; `turn_minus_sage_gain` = TurnGNN's gain from its prior
#: minus DirSAGE's gain from its prior.
CONTRASTS = {**{a: (lambda w, a=a: w[a] - w[PRIOR]) for a in (*SCRATCH, *EXT)},
             "sage_gain": lambda w: w["dirsage"] - w["dirsage_prior"],
             "turn_minus_sage_gain": lambda w: (w["turngnn"] - w[PRIOR])
                                               - (w["dirsage"] - w["dirsage_prior"])}
N_BOOT, BOOT_SEED = 10_000, 2026
#: figure key -> variant in the synthetic-coverage figure: SynToFI, TurnGNN from scratch and the MLP.
FIGURE_ARMS = {"claim": PRIOR, "turngnn": "turngnn", "mlp": "mlp"}


def level_dir(level) -> str:
    """Run directory name of a coverage level, e.g. 0.5 -> `c0p5`."""
    return f"c{str(level).replace('.', 'p')}"


@lru_cache(maxsize=None)
def always_zero(city: str) -> frozenset[int]:
    """Bank segments (node_idx = synthetic sensor index) with zero flow in every scenario."""
    return frozenset(int(i) for i in _peak(city).index[_peak(city) == 0])


@lru_cache(maxsize=None)
def _peak(city: str) -> pd.Series:
    """Largest synthetic flow per bank segment over all demand scenarios."""
    return read_flows(BANK_DIR, city).groupby("node_idx")["flow"].max()


def unit_scores(preds: pd.DataFrame, level0: bool = False, drop: frozenset[int] = frozenset()) -> pd.DataFrame:
    """share-nMAE per (fold, init seed, time, draw) unit at the scored k; detectors in `drop` are not scored."""
    k = 0 if level0 else int(preds["k"].max())
    rows = preds[(preds["k"] == k) & ~preds["sensor"].isin(drop)]
    if rows.empty:
        raise ValueError(f"no rows at k={k}")
    out = [{"seed": s, "init_seed": i, "time": t, "draw": d, "share_nmae": share_nmae(g["y_true"].to_numpy(),
                                                                                    g["y_pred"].to_numpy())}
           for (s, i, t, d), g in rows.groupby(["seed", "init_seed", "time", "draw"])]
    return pd.DataFrame(out)


def city_level_value(path: Path, level0: bool = False) -> float:
    """Mean share-nMAE of one run; `path` = SYN_ROOT/<city>/<level>/preds_<variant>.parquet."""
    preds = pd.read_parquet(path)
    drop = always_zero(path.parents[1].name)
    if preds.loc[preds["sensor"].isin(drop), "y_true"].abs().max() > 0:
        raise ValueError(f"{path}: a segment that is zero in every bank scenario has a non-zero truth")
    return float(unit_scores(preds, level0, drop)["share_nmae"].mean())


def bootstrap_median(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Median of `x` and its 95 % bootstrap interval (resampling cities)."""
    x = np.asarray(x, float)
    meds = np.median(rng.choice(x, size=(N_BOOT, len(x)), replace=True), axis=1)
    return float(np.median(x)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def crossover(levels: list[float], delta: list[float]) -> float | None:
    """Smallest level where the difference is <= 0 (SynToFI no longer better), interpolated linearly in log level."""
    for i, (lv, d) in enumerate(zip(levels, delta)):
        if d <= 0:
            if i == 0:
                return float(lv)
            lo, dlo = np.log(levels[i - 1]), delta[i - 1]
            return float(np.exp(lo + (np.log(lv) - lo) * dlo / (dlo - d)))
    return None


def synthetic_table(cities: list[str]) -> pd.DataFrame:
    """share-nMAE per (city, level, variant) on synthetic flows."""
    rows = []
    for city in cities:
        for arm in (ZEROSHOT, SAGE_ZEROSHOT):
            rows.append({"city": city, "level": 0.0, "arm": arm,
                         "share_nmae": city_level_value(SYN_ROOT / city / "c0" / f"preds_{arm}.parquet", True)})
        for lv in LEVELS:
            for arm in ARMS:
                rows.append({"city": city, "level": float(lv), "arm": arm,
                             "share_nmae": city_level_value(SYN_ROOT / city / level_dir(lv) / f"preds_{arm}.parquet")})
        for lv in ADDED_LEVELS:
            for arm in FIGURE_ARMS.values():
                rows.append({"city": city, "level": float(lv), "arm": arm,
                             "share_nmae": city_level_value(SYN_ROOT / city / level_dir(lv) / f"preds_{arm}.parquet")})
    return pd.DataFrame(rows)


def real_table(cities: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """share-nMAE per (city, level, variant) on the real coverage runs, and the missing cells."""
    rows, missing = [], []
    for city in cities:
        for cdir, lv in REAL_LEVELS.items():
            for arm in (PRIOR, *SCRATCH):
                d = REAL_ROOT / city / cdir
                if (d / f"preds_{arm}.parquet").is_file():
                    bad = untrained_folds(d)
                    if bad >= set(range(5)):
                        missing.append({"city": city, "level": lv, "arm": arm})
                        continue
                    preds = kfull_preds(d, arm)
                    v = float(unit_scores(preds[~preds["seed"].isin(bad)])["share_nmae"].mean())
                    rows.append({"city": city, "level": lv, "arm": arm, "share_nmae": v})
                else:
                    missing.append({"city": city, "level": lv, "arm": arm})
    return pd.DataFrame(rows), pd.DataFrame(missing)


def paired(tab: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per level and contrast: the difference over cities (positive = SynToFI better); per-city crossovers."""
    rng = np.random.default_rng(BOOT_SEED)
    wide = tab[tab["level"] > 0].pivot_table(index=["city", "level"], columns="arm", values="share_nmae")
    rows, cross = [], []
    for arm, fn in CONTRASTS.items():
        delta = fn(wide)
        med_curve = []
        for lv in LEVELS:
            d = delta.loc[(slice(None), float(lv))].to_numpy()
            med, lo, hi = bootstrap_median(d, rng)
            rows.append({"arm": arm, "level": lv, "n_cities": len(d), "prior_better": int((d > 0).sum()),
                         "median_delta": med, "ci_lo": lo, "ci_hi": hi})
            med_curve.append(med)
        cross.append({"city": "MEDIAN", "arm": arm, "crossover_pct": crossover(list(LEVELS), med_curve)})
        for city in wide.index.get_level_values("city").unique():
            dc = [float(delta.loc[(city, float(lv))]) for lv in LEVELS]
            cross.append({"city": city, "arm": arm, "crossover_pct": crossover(list(LEVELS), dc)})
    return pd.DataFrame(rows), pd.DataFrame(cross)


def figure_frame(syn: pd.DataFrame) -> pd.DataFrame:
    """Per level > 0, median and quartiles over cities of each FIGURE_ARMS arm."""
    q = lambda g, key: pd.DataFrame({f"{key}_med": g.median(), f"{key}_q1": g.quantile(.25), f"{key}_q3": g.quantile(.75)})
    s = pd.concat([q(syn[syn["arm"] == arm].groupby("level")["share_nmae"], key) for key, arm in FIGURE_ARMS.items()], axis=1)
    return s.drop(index=0.0, errors="ignore").rename_axis("x").reset_index()


def write_params(out: Path, cities: list[str], cross: pd.DataFrame, pr: pd.DataFrame, fig: pd.DataFrame) -> None:
    """LaTeX macros for the manuscript text: medians at the lowest and highest level, crossovers, zero-flow share."""
    n_scen = {read_flows(BANK_DIR, c)["episode"].nunique() for c in cities}
    if len(n_scen) != 1:
        raise ValueError(f"cities differ in scenario count: {n_scen}")
    roles = pd.Series(scenario_roles(n_scen.pop())).value_counts()
    m = {"synCovCities": len(cities), "synCovLevels": len(LEVELS), "synCovFolds": 5, "synCovScen": int(roles.sum()),
         "synCovSplit": "/".join(str(int(roles[r])) for r in ("train", "val", "test"))}
    for lv, tag in ((min(LEVELS), "Low"), (max(LEVELS), "High")):    # figure medians quoted in the text
        row = fig[fig["x"] == lv].iloc[0]
        m[f"synCovLevel{tag}"] = f"{lv:g}"
        for key in FIGURE_ARMS:
            m[f"synCov{key.capitalize()}{tag}"] = f"{row[f'{key}_med']:.2f}"
    for arm, tag in (("turngnn", "Gnn"), ("mlp", "Mlp"), ("graph_diffusion", "Diff"),
                     ("xgboost", "Xgb"), ("dirsage", "Sage"), ("sage_gain", "SageGain"),
                     ("turn_minus_sage_gain", "TurnSage")):
        v = cross[(cross["city"] == "MEDIAN") & (cross["arm"] == arm)]["crossover_pct"].iloc[0]
        m[f"synCovCross{tag}"] = "none" if pd.isna(v) else f"{v:.1f}"
        row = pr[(pr["arm"] == arm) & (pr["level"] == 1)].iloc[0]
        m[f"synCovOnePctBetter{tag}"] = f"{int(row['prior_better'])}/{int(row['n_cities'])}"
    zero = [100 * len(always_zero(c)) / len(_peak(c)) for c in cities]
    m |= {"synCovZeroMin": f"{min(zero):.0f}", "synCovZeroMax": f"{max(zero):.0f}"}
    (out / "params.tex").write_text("\n".join(
        f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("paper/figures/data/synthetic_coverage_report"))
    args = ap.parse_args()
    syn_cities = synthetic_coverage()
    args.out.mkdir(parents=True, exist_ok=True)
    syn = synthetic_table(syn_cities)
    pr, cross = paired(syn)
    real, missing = real_table([c for c in json.loads(Path("configs/paper_roster.json").read_text())["utd19"]
                                if c not in SEALED])
    syn.to_csv(args.out / "curves.csv", index=False)
    pr.to_csv(args.out / "paired.csv", index=False)
    cross.to_csv(args.out / "crossover.csv", index=False)
    real.to_csv(args.out / "real_curves.csv", index=False)
    missing.to_csv(args.out / "real_missing.csv", index=False)
    fig = figure_frame(syn)
    fig.to_csv(args.out / "figure.csv", index=False, float_format="%.5f")
    write_params(args.out, syn_cities, cross, pr, fig)
    print(f"{len(syn_cities)} cities, {len(syn)} synthetic cells, {len(real)} real cells "
          f"({len(missing)} real cells missing) -> {args.out}")


if __name__ == "__main__":
    main()
