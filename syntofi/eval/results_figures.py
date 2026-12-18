"""Plot data and macros for the results section (Sec. 6) and the per-city table, from report outputs. Recomputes no score.

* Reads report outputs, never predictions: `paper_report` (error sums), `analysis_report` (metrics, breakdown and
  per-detector parquet), `hops_report`, `conservation_report`, `substudy_report` and the LargeST reports of
  `largest_matrix`.
* Writes `paper/figures/data/results/`: one CSV per figure panel, `nmae_table.tex` (the flow-nMAE table), `params.tex`
  (the numbers the prose cites, status macros) and `provenance.json` (input paths and sha256). Axes, labels and
  legends are drawn by pgfplots. LargeST spread = min-max over the 3 mask seeds.
* Fixed reference: every results figure compares SynToFI against one model, the same in every city: the variant
  without prior with the lowest median flow-nMAE over the in-bank cities (UTD19 cities whose network is among the
  pretraining cities), among the variants run in every city. `reference_arm` raises unless that is REFERENCE (the MLP).
  The per-city best variant appears only in the tables and in `comparators.csv`.
* Inputs must be the complete paper runs (`data/runs/p1`) and the LargeST matrix must use the
  shipped prior. Incompatible or incomplete inputs raise; status macros are empty.

    python -m syntofi.eval.paper_report
    python -m syntofi.eval.paper_report --block
    python -m syntofi.eval.analysis_report && python -m syntofi.eval.hops_report
    python -m syntofi.eval.results_figures
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.eval.cities_table import fmt_pct
from syntofi.eval.conservation_report import OUT as CONSERVATION
from syntofi.eval.paper_report import (BLOCK_SUMS, NON_PRIOR, OUT as REPORT, SUMS, TOPOLOGY_UNSEEN_EVERYWHERE as SEALED, headline,
                                   nmae, summary)
from syntofi.eval.largest_matrix import REPORTS as LARGEST_REPORTS
from syntofi.eval.substudy_report import SUMS as SUBSTUDY_SUMS
from syntofi.utils.city_paths import display_name

ROOT = Path(".")
OUT = ROOT / "paper/figures/data/results"
FINAL_SPLIT_ROOT = "data/runs/p1"
SHIPPING_PRIOR = "syntofi"
CLAIM = "syntofi"
#: The fixed reference of every results figure; `reference_arm` checks the selection rule.
REFERENCE = "mlp"
#: Labelled detectors and road segments per city (cities_table): the coverage that orders the gain-vs-MLP figure.
CITY_ROWS = ROOT / "paper/figures/data/cities/provenance.json"
#: City-bootstrap resamples for the interval of the median gain (gain-vs-MLP figure).
N_BOOT = 10_000
#: Junction-conservation figure columns (every junction); `CONS_MAPPED` (junctions mapped to the synthetic twin)
#: feeds prose macros only.
CONS_ALL = ("uniform_field", "graphsage", "syntofi_zeroshot", CLAIM)
CONS_MAPPED = ("sim_truth", "syntofi_zeroshot", CLAIM)
#: Planner's accuracy target: a detector is "good enough" if its own flow-nMAE <= TARGET.
TARGET = 0.20
CDF_GRID = np.round(np.arange(0, 1.0001, 0.01), 2)
CLASS_ORDER = ("motorway_trunk", "primary", "secondary", "tertiary_below")
HOP_ORDER = ("0", "1", "2", "3-4", "5-8", "9-16", "17-25", "26+")
#: Variants of the comparison in table order (flow-nMAE table columns). Value = CSV column prefix.
MODEL_COMPARISON = {"historical_profile": "hist", "xgboost": "xgb", "mlp": "mlp", "graphsage": "sage",
          "dirsage": "dirsage", "turngnn": "turngnn", "mlp_prior": "mlpprior", "dirsage_prior": "sageprior",
          "syntofi_zeroshot": "zero", CLAIM: "claim"}
#: UTD19 sub-study prose macros: x position of level "all" (the main runs) on the training-days axis.
ALL_X = {"days": 60}
#: New-city and error-breakdown figures (Sec. 6.4): SynToFI's flow-nMAE, the UTD19 cities as median and
#: quartiles (ordered axes) or dots and a median bar (categories).
#: Training-days levels drawn: one UTD19 city set, the cities with SynToFI at every drawn level and "all" (higher levels are
#: reached by fewer than half the cities).
UTD_LEVELS = {"days": (1.0, 3.0, 7.0, 14.0)}
#: Model-comparison figure (Sec. 6.1, 6.2): every model as (CSV key, variant, x position); groups: references without prior,
#: then each network from scratch beside the same network fine-tuned from its prior.
MODELS = (("hist", "historical_profile", -0.4), ("xgb", "xgboost", 1.1), ("sage", "graphsage", 2.3),
          ("mlp", "mlp", 3.6), ("mlpprior", "mlp_prior", 4.7),
          ("dirsage", "dirsage", 5.9), ("sageprior", "dirsage_prior", 7.0),
          ("turngnn", "turngnn", 8.2), ("claim", CLAIM, 9.3))      # spacing for 10 pt tick labels
#: Prior-bank figure (Sec. 6.3, UTD19): TurnGNN fine-tuned from each prior, x = position: no prior, shuffled flows,
#: the city's own twin, 10 / 30 / all pretraining cities without the evaluated cities, all pretraining cities.
PRIOR_ORDER = ("turngnn", "syntofi_shuffled", "syntofi_owncity", "syntofi_10city", "syntofi_30city", "syntofi_transfer", CLAIM)
#: LargeST CSV column prefix -> arm in the per-run reports (methods registered in `largest_matrix.ROWS`).
LARGEST_ARMS = {"ours": "ours_full", "kits": "kits", "ignnk": "ignnk_best", "okriging": "okriging"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def city_label(city: str) -> str:
    return display_name(city)


def in_bank(cities) -> list[str]:
    """UTD19 cities whose network is among the pretraining cities: all but Bern and Taipei (reserved hold-out pair, not reported)."""
    return [c for c in cities if c not in SEALED]


def fmt(v: float) -> str:
    return "--" if pd.isna(v) else f"{v:.3f}".removeprefix("0")


def model_comparison_table(sums: pd.DataFrame) -> str:
    """Flow-nMAE table body: city x variant flow-nMAE (best per row bold), Δ % of SynToFI against the best variant
    without prior; median, mean rank, seed and fold SD."""
    t = nmae(sums, ["city", "arm"]).unstack("arm").reindex(columns=list(MODEL_COMPARISON))
    sd = nmae(sums, ["city", "arm", "init_seed"]).groupby(["city", "arm"]).std().unstack("arm")
    best = t[[a for a in NON_PRIOR if a in t]].min(axis=1)
    delta = 100 * (best - t[CLAIM]) / best
    utd = sorted(t.index, key=city_label)

    def line(name, vals, d, bold=True):
        low = np.nanmin(vals.to_numpy(float))
        cells = [rf"\textbf{{{fmt(v)}}}" if bold and v == low else fmt(v) for v in vals]
        return " & ".join([name, *cells, "--" if pd.isna(d) else f"${d:+.1f}$"]) + r" \\"

    rank = t.loc[utd].rank(axis=1).mean()
    seed_sd = sd.loc[utd].median().reindex(list(MODEL_COMPARISON))
    seed_sd[[a for a in MODEL_COMPARISON if sums[sums["arm"] == a]["init_seed"].nunique() <= 1]] = np.nan
    fold_sd = nmae(sums, ["city", "arm", "fold"]).groupby(["city", "arm"]).std().unstack("arm").loc[utd].median()
    head = [r"\begin{tabular}{l*{10}{r}r}", r"\toprule",
            r" & \multicolumn{6}{c}{No prior} & \multicolumn{4}{c}{Synthetic-flow prior} & \\",
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-11}",
            r" & Class & & & & & & MLP & DirSAGE & \methodname{} & & \\",
            r"City & avg. & XGB & MLP & SAGE & DirSAGE & TurnGNN & + prior & + prior & zero-shot & \armClaim{} & $\Delta$\,\% \\", r"\midrule"]
    body = [line(city_label(c), t.loc[c], delta[c]) for c in utd]
    foot = [r"\midrule", line(f"Median ({len(utd)} cities)", t.loc[utd].median(), delta[utd].median()),
            " & ".join(["Mean rank", *[f"{v:.1f}" if not pd.isna(v) else "--" for v in rank.reindex(list(MODEL_COMPARISON))], ""]) + r" \\",
            line("Seed SD (median)", seed_sd, np.nan, bold=False),
            line("Fold SD (median)", fold_sd.reindex(list(MODEL_COMPARISON)), np.nan, bold=False),
            r"\bottomrule", r"\end{tabular}"]
    return "\n".join(head + body + foot) + "\n"


def wide(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Side-by-side columns `<key>_<col>` of unequal length (pgfplots skips the NaN padding)."""
    return pd.concat([df.reset_index(drop=True).add_prefix(f"{k}_") for k, df in parts.items()], axis=1)


def coverage() -> pd.Series:
    """city -> labelled detectors per road segment (%), from the cities table. Training detectors are a fixed share of them,
    so the order is the order of training coverage."""
    rows = pd.DataFrame(json.loads(CITY_ROWS.read_text())["rows"]).set_index("city")
    return 100 * rows["detectors"] / rows["segments"]


def reference_arm(sums: pd.DataFrame) -> str:
    """The fixed reference: the variant without prior with the lowest median flow-nMAE over the in-bank cities, among
    the variants run in every city. Raises unless it is REFERENCE (the figures, captions and prose name it)."""
    t = nmae(sums[sums["city"].isin(in_bank(sums["city"].unique()))], ["city", "arm"]).unstack("arm")
    med = t[[a for a in NON_PRIOR if a in t and t[a].notna().all()]].median()
    if med.idxmin() != REFERENCE:
        raise ValueError(f"lowest median non-prior arm is {med.idxmin()}, not {REFERENCE}: {med.round(4).to_dict()}")
    return REFERENCE


def city_delta(sums: pd.DataFrame) -> pd.DataFrame:
    """Per city (index): error reduction (%) of SynToFI against the fixed REFERENCE, pooled and within each sensor fold
    (`d<fold>`, both scored on that fold's test detectors); `wins` = folds won; `cov` = detectors per segment (%)."""
    t = nmae(sums, ["city", "arm"]).unstack("arm")
    f = nmae(sums, ["city", "arm", "fold"])
    cov = coverage()
    rows = []
    for city in t.index:
        d = gain(f.loc[city, REFERENCE], f.loc[city, CLAIM])
        rows.append({"city": city, "pooled": gain(t.loc[city, REFERENCE], t.loc[city, CLAIM]), "cov": fmt_pct(cov[city]),
                     "wins": f"{int((d > 0).sum())}/{len(d)}"} | {f"d{fold}": v for fold, v in d.items()})
    return pd.DataFrame(rows).set_index("city")


def fold_delta(sums: pd.DataFrame) -> pd.DataFrame:
    """The gain-vs-MLP figure: `city_delta` for the in-bank UTD19 cities (sorted by coverage, highest on top).
    Bern and Taipei (reserved hold-out pair, not reported) raise here."""
    if set(SEALED) & set(sums["city"]):
        raise ValueError(f"fold_delta: Bern and Taipei {SEALED} are not reported")
    out = city_delta(sums)
    cov = coverage()
    bank = cov.reindex(out.index).sort_values().index
    order = list(bank)
    y = np.arange(len(bank), dtype=float)
    out = out.loc[order].assign(in_bank=[c in bank for c in order])
    return out.assign(label=[city_label(c) for c in out.index], y=y).reset_index(drop=True)


def gain(base, claim):
    """Error reduction (%) of `claim` against `base`; > 0 = `claim` better."""
    return 100 * (base - claim) / base


def spread(v: pd.DataFrame, key: str = "utd") -> pd.DataFrame:
    """Row-wise median, quartiles and count over the columns (one column per city)."""
    return pd.DataFrame({f"{key}_med": v.median(axis=1), f"{key}_q1": v.quantile(.25, axis=1),
                         f"{key}_q3": v.quantile(.75, axis=1), f"{key}_n": v.notna().sum(axis=1)})


def jitter(n: int, seed: int, half: float = 0.14) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-half, half, n)    # fixed seed: same figure every run


def claim_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["arm"] == CLAIM]


def days_panel(sub: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """New-city figure, panel a: SynToFI's flow-nMAE per training-days level (UTD_LEVELS, then "all" = the main runs) as
    `city_dots`: one UTD19 city set, the cities with SynToFI at every level."""
    t = nmae(claim_rows(sub[sub["axis"] == "days"]), ["level", "city"]).unstack("city")
    levels = [*UTD_LEVELS["days"], np.inf]
    utd = [c for c in t.columns if t.loc[levels, c].notna().all()]
    if not utd:
        raise ValueError(f"days: no UTD19 city has SynToFI at levels {levels}")
    return city_dots(t.loc[levels, utd], levels, "days")


def hours_panel(sums: pd.DataFrame) -> pd.DataFrame:
    """Error-breakdown figure, panel c: SynToFI's flow-nMAE per hour of day, UTD19 median and quartiles."""
    return spread(nmae(claim_rows(sums), ["hour", "city"]).unstack("city")).rename_axis("hour").reset_index()


def hops_panel(hops: dict) -> pd.DataFrame:
    """Error-breakdown figure, panel a: SynToFI's flow-nMAE per hop bin to the nearest revealed detector (x = bin position)."""
    order = list(HOP_ORDER[1:])
    t = pd.DataFrame({c: {b: v["flow_nmae"] for b, v in arms[CLAIM].items() if v.get("flow_nmae") is not None}
                      for c, arms in hops["curves"].items() if c not in SEALED}).reindex(order)
    return spread(t).assign(x=range(len(order))).rename_axis("bin").reset_index()


def city_dots(t: pd.DataFrame, order: list, stem: str) -> dict[str, pd.DataFrame]:
    """Categories (x = position in `order`): UTD19 cities as dots and their median as a bar.
    `t`: category x city flow-nMAE."""
    t = t.reindex(order)
    utd = list(t.columns)
    pts = t[utd].melt(ignore_index=False, value_name="y").dropna()
    x = np.array([order.index(b) for b in pts.index], dtype=float)
    return {f"{stem}_points": pd.DataFrame({"x": x + jitter(len(x), len(order), .12), "y": pts["y"].to_numpy()}),
            f"{stem}_bars": pd.DataFrame({"x": range(len(order)), "y": t[utd].median(axis=1).to_numpy()})}


def road_class_panel(bins: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Error-breakdown figure, panel b: SynToFI's flow-nMAE per road class (analysis_report, full k)."""
    b = bins[(bins["axis"] == "road_class") & (bins["arm"] == CLAIM)]
    return city_dots(b.pivot(index="bin", columns="city", values="flow_nmae"), list(CLASS_ORDER), "road_class")


def district_panel(sums: pd.DataFrame, block: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """New-city figure, panel d: SynToFI's flow-nMAE on random sensor folds (`data/runs/p1`) and on spatial blocks (`data/runs/b1`)."""
    t = pd.DataFrame({name: nmae(claim_rows(rows), ["city"]) for name, rows in (("random", sums), ("block", block))}).T
    return city_dots(t, ["random", "block"], "district")


def models_panel(sums: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Model-comparison figure: every model's flow-nMAE in the in-bank UTD19 cities (dots, `<key>_x`/`<key>_y`), the median bar and the
    number of cities in which SynToFI has the lower error (`wins`, empty for SynToFI itself)."""
    t = nmae(sums[sums["city"].isin(in_bank(sums["city"].unique()))], ["city", "arm"]).unstack("arm")
    missing = [arm for _, arm, _ in MODELS if arm not in t or t[arm].isna().any()]
    if missing:
        raise ValueError(f"models not run in every in-bank city: {missing}")
    dx = pd.Series(jitter(len(t), 5, .1), index=t.index)
    pts = wide({key: pd.DataFrame({"x": x + dx, "y": t[arm]}) for key, arm, x in MODELS})
    bars = pd.DataFrame([{"key": key, "x": x, "y": t[arm].median(),
                          "wins": "" if arm == CLAIM else f"{int((t[CLAIM] < t[arm]).sum())}/{len(t)}"} for key, arm, x in MODELS])
    return {"models_points": pts, "models_bars": bars}


def block_pairs(sums: pd.DataFrame, block: pd.DataFrame) -> pd.DataFrame:
    """Prose macros (UTD19): per-city error reduction (%) of SynToFI against the better of the two variants without prior
    that the spatial block hold-out ran, on random sensor folds (`random`) and on spatial blocks (`block`)."""
    ref = ["historical_profile", "turngnn"]
    tables = [nmae(rows, ["city", "arm"]).unstack("arm") for rows in (sums, block)]
    cities = [c for c in tables[1].index if c in tables[0].index]
    y = pd.DataFrame({x: gain(t.loc[cities, ref].min(axis=1), t.loc[cities, CLAIM]) for x, t in enumerate(tables)})
    return y.rename(columns={0: "random", 1: "block"}).rename_axis("city").reset_index()


def substudy_gain(sub: pd.DataFrame, axis: str) -> pd.DataFrame:
    """Prose macros: per level, median and quartiles over UTD19 cities of SynToFI's error reduction (%) against
    TurnGNN from scratch and XGBoost, paired per city; level "all" (the main runs, init seed 0) sits at ALL_X."""
    s = sub[sub["axis"] == axis]
    t = nmae(s, ["city", "level", "arm"]).unstack("arm")
    out = pd.concat([spread(gain(t[base], t[CLAIM]).unstack("city"), key)
                     for key, base in (("turngnn", "turngnn"), ("xgb", "xgboost"))], axis=1)
    return out.assign(x=[ALL_X[axis] if np.isinf(v) else v for v in out.index]).reset_index(drop=True)


def prior_bank(sums: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Prior-bank figure: per UTD19 city, flow-nMAE of TurnGNN fine-tuned from each prior (PRIOR_ORDER, x =
    position, jittered dots) and the median bar; `ref`, `hist`: the medians of the fixed REFERENCE and the historical
    profile."""
    t = nmae(sums, ["city", "arm"]).unstack("arm")
    y = t[list(PRIOR_ORDER)].T.reset_index(drop=True)
    pts = y.melt(var_name="city", value_name="y", ignore_index=False).rename_axis("x").reset_index()
    pts["x"] = pts["x"] + jitter(len(pts), 3, .12)
    bars = pd.DataFrame({"x": range(len(PRIOR_ORDER)), "y": y.median(axis=1),
                         "ref": t[REFERENCE].median(), "hist": t["historical_profile"].median()})
    return {"prior_points": pts[["x", "y"]], "prior_bars": bars}


def error_cdf(sensors: pd.DataFrame) -> pd.DataFrame:
    """Data of `\\resultsTargetShare` (Sec. 6.4): at full reveal, share of held-out detectors with own flow-nMAE <= e,
    for e on CDF_GRID, for SynToFI, the fixed REFERENCE and the historical profile; every UTD19 city weighs the same."""
    # full reveal = each city's largest k_index (analysis_report numbers it len(ks) + 1; the reveal grid varies by city)
    s = sensors
    s = s[s["k_index"] == s.groupby("city")["k_index"].transform("max")]
    pick = {"claim": s[s["arm"] == CLAIM], "ref": s[s["arm"] == REFERENCE],
            "hist": s[s["arm"] == "historical_profile"]}
    out = {"e": CDF_GRID}
    for key, g in pick.items():
        w = 1.0 / g.groupby("city")["sensor"].transform("size").to_numpy()
        w = w / w.sum()
        out[key] = [(w * (g["nmae"].to_numpy() <= e)).sum() for e in CDF_GRID]
    return pd.DataFrame(out)


def median_interval(v: pd.Series) -> tuple[float, float]:
    """95 % city-bootstrap percentile interval of the median of `v` (fixed seed)."""
    draws = np.random.default_rng(0).choice(v.to_numpy(float), (N_BOOT, len(v)))
    return tuple(np.percentile(np.median(draws, axis=1), [2.5, 97.5]))


def conservation(report: dict) -> dict[str, pd.DataFrame]:
    """Junction-conservation figure: city-median junction conservation violation ratio (CVR, %: how far inflow and
    outflow of a junction disagree) per variant, k > 0 snapshots. Per junction set: `<p>` one row per city (`<arm>_x`
    jittered around the variant index, `<arm>_y`) and `<p>_summary` the UTD19 median per variant. The figure draws
    `conservation_all`; `conservation_mapped` feeds the prose macros."""
    out = {}
    for name, part, arms in (("conservation_all", "all", CONS_ALL), ("conservation_mapped", "sim_mapped", CONS_MAPPED)):
        v = 100 * pd.DataFrame({a: report["city_median_cvr"][part][a] for a in arms})
        v = v[~v.index.isin(SEALED)]                                     # in-bank cities
        dx = jitter(len(v), len(arms))
        cols = {}
        for i, a in enumerate(arms):
            cols |= {f"{a.replace('_', '')}_x": i + dx, f"{a.replace('_', '')}_y": v[a].to_numpy()}
        out[name] = pd.DataFrame(cols | {"city": v.index})
        out[f"{name}_summary"] = pd.DataFrame({"x": range(len(arms)), "med": v.median().to_numpy()})   # UTD19 median
    return out


def largest() -> dict[str, pd.DataFrame]:
    """Per district: α × method flow-nMAE, mean and min/max over mask seeds, from the per-run benchmark reports."""
    out = {}
    for district, path in LARGEST_REPORTS.items():
        runs = pd.DataFrame(json.loads(path.read_text())["per_run"]).assign(alpha=lambda d: d["alpha"].round(2))
        g = runs.groupby(["arm", "alpha"])["flow_nmae"]
        seeds = g.size().unstack("alpha").reindex(list(LARGEST_ARMS.values()))
        if seeds.isna().any().any() or (seeds != 3).any().any():     # no silent gaps
            raise ValueError(f"{path}: every LargeST arm needs 3 mask seeds at every share:\n{seeds}")
        cols = {}
        for key, arm in LARGEST_ARMS.items():
            for suffix, stat in (("", "mean"), ("_lo", "min"), ("_hi", "max")):
                cols[key + suffix] = g.agg(stat).loc[arm]
        out["SD" if district.startswith("SD") else "GBA"] = pd.DataFrame(cols).rename_axis("alpha").reset_index()
    return out


def model_comparison_status(sums: pd.DataFrame, n_city: pd.Series) -> str:
    """Require every table variant in every city; preserve the empty paper status macro."""
    n = sums["city"].nunique()
    missing = [a for a in MODEL_COMPARISON if n_city.get(a, 0) < n]
    if missing:
        raise ValueError(f"model comparison is incomplete: {missing}")
    return ""


def paired(t: pd.DataFrame, base: str, arm: str) -> pd.Series:
    """Per-city Δ = flow-nMAE(base) − flow-nMAE(arm) (positive = `arm` better)."""
    missing = [a for a in (base, arm) if a not in t]
    if missing:
        raise ValueError(f"no scores of {missing}")
    return t[base] - t[arm]


def comparators(sums: pd.DataFrame, n_city: pd.Series) -> pd.DataFrame:
    """comparators.csv: SynToFI against each variant without prior as ONE fixed comparator in every in-bank UTD19 city,
    then the pre-specified per-city best variant without prior (chosen on the scored set). wins/n, one-sided sign-test
    p, median Δ (flow-nMAE, positive = SynToFI better) with its 95 % city-bootstrap interval, median relative Δ (%). A
    variant not run in every city is a row with `cities_run` and no statistics."""
    cities = in_bank(sums["city"].unique())
    t = nmae(sums[sums["city"].isin(cities)], ["city", "arm"]).unstack("arm")
    rows = []
    for arm in (*NON_PRIOR, "best"):
        if arm != "best" and (arm not in t or t[arm].isna().any()):
            rows.append({"comparator": arm, "cities_run": int(n_city.get(arm, 0))})
            continue
        base = t[[a for a in NON_PRIOR if a in t and t[a].notna().all()]].min(axis=1) if arm == "best" else t[arm]
        d = base - t[CLAIM]
        r = summary(d)
        lo, hi = median_interval(d)
        rows.append({"comparator": arm, "cities_run": len(cities), "n": r["n"], "wins": r["wins"], "sign_p": r["sign_test_p"],
                     "median_delta": r["median_delta"], "lo": lo, "hi": hi, "median_rel_pct": gain(base, t[CLAIM]).median()})
    return pd.DataFrame(rows)


def tex_p(p: float) -> str:
    """p-value as LaTeX math, two digits rounded UP so "p <= value" holds, e.g. 0.00129 -> 1.3\\times10^{-3}."""
    exp = int(np.floor(np.log10(p)))
    mant = np.ceil(p / 10.0 ** exp * 10) / 10
    if mant >= 10:                                                    # 9.96e-4 -> 10.0 -> 1.0e-3
        mant, exp = mant / 10, exp + 1
    return f"{mant:.1f}\\times10^{{{exp}}}"


def number_word(x: float) -> str:
    """Small whole numbers as words for prose ('one day')."""
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    if x != int(x) or not 0 <= x <= 10:
        raise ValueError(f"no word for {x}")
    return words[int(x)]


def and_list(names) -> str:
    """'A, B and C' for prose."""
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def reduction(delta: float) -> str:
    """A positive paired improvement (lower error) as an unsigned number; a negative one is not a reduction."""
    if delta <= 0:
        raise ValueError(f"expected an error reduction, got {delta:+.3f}")
    return f"{delta:.3f}"


def prose_macros(frames: dict[str, pd.DataFrame], sums: pd.DataFrame) -> list[str]:
    """Numbers the Sec. 6 prose cites, read from the exported frames (no new score): fixed comparators, the effects of
    prior and graph (2×2), zero-shot, block hold-out, hours, junction balance, LargeST cells."""
    t = nmae(sums[sums["city"].isin(in_bank(sums["city"].unique()))], ["city", "arm"]).unstack("arm")
    c = frames["comparators"].dropna(subset=["n"])
    fixed = c[c["comparator"] != "best"]
    fd = frames["fold_delta"].set_index("label")
    losers = fd[fd["in_bank"] & (fd["pooled"] <= 0)].index
    blk = frames["block_pairs"]
    hour = nmae(sums, ["city", "hour", "arm"]).unstack("arm")
    hrs = gain(hour[REFERENCE], hour[CLAIM]).unstack("city").median(axis=1)       # median error reduction (%) per hour
    cons = frames["conservation_all"]                    # counts: UTD19 only, never pooled
    mapped = frames["conservation_mapped_summary"]["med"]
    largest = [df for k, df in frames.items() if k.startswith("largest_")]
    ours = [(df["ours"] < df["kits"]).to_numpy() for df in largest]
    med = lambda d: f"{d.median():+.3f}"
    no_block = in_bank(sorted(set(t.index) - set(blk["city"])))
    if no_block:
        raise ValueError(f"in-bank cities without block hold-out runs: {no_block}")
    m = {"resultsCompMinWins": int(fixed["wins"].min()), "resultsCompN": int(fixed["n"].max()),
         "resultsCompRelMin": f"{fixed['median_rel_pct'].min():.1f}", "resultsCompRelMax": f"{fixed['median_rel_pct'].max():.1f}",
         "resultsLosers": and_list(losers), "resultsPriorEffectGraph": med(paired(t, "turngnn", CLAIM)),
         "resultsPriorEffectGraphAbs": reduction(paired(t, "turngnn", CLAIM).median()),
         "resultsGraphEffectScratch": med(paired(t, "mlp", "turngnn")),
         "resultsPriorEffectMlp": med(paired(t, "mlp", "mlp_prior")),
         "resultsMlpPriorWorse": int((paired(t, "mlp", "mlp_prior") < 0).sum()),
         "resultsScratchGraphWorse": int((paired(t, "mlp", "turngnn") < 0).sum()),
         "resultsZeroWins": int((paired(t, "historical_profile", "syntofi_zeroshot") > 0).sum()),
         "resultsBlockN": len(blk), "resultsBlockRandom": f"{blk['random'].median():.1f}",
         "resultsBlockMedian": f"{blk['block'].median():.1f}",
         "resultsHourMin": f"{hrs.min():.1f}", "resultsHourMinAt": int(hrs.idxmin()),
         "resultsHourMax": f"{hrs.max():.1f}", "resultsHourMaxAt": int(hrs.idxmax()),
         "consZero": f"{cons['syntofizeroshot_y'].median():.1f}", "consClaim": f"{cons['syntofi_y'].median():.1f}",
         "consUniform": f"{cons['uniformfield_y'].median():.1f}", "consSynth": f"{mapped.iloc[0]:.1f}", "consZeroMapped": f"{mapped.iloc[1]:.1f}",
         "consN": len(cons), "consClaimUp": int((cons["syntofi_y"] > cons["syntofizeroshot_y"]).sum()),
         "largestCellsWon": int(sum(o.sum() for o in ours)), "largestCells": int(sum(len(o) for o in ours)),
         "largestIgnnkWon": int(sum((df["ours"] < df["ignnk"]).sum() for df in largest)),
         "resultsInBankN": int(fd["in_bank"].sum()), "resultsUtdN": len(fd),
         "resultsCompMaxP": tex_p(fixed["sign_p"].max()),
         "resultsBlockNeg": " and ".join(city_label(c) for c in blk.query("block <= 0")["city"])}
    best = t[[a for a in NON_PRIOR if a in t and t[a].notna().all()]].idxmin(axis=1)
    m["resultsMlpBestN"] = int((best == REFERENCE).sum())
    rc = frames["road_class_bars"].set_index("x")["y"]
    for x, tag in enumerate(("Motorway", "Primary", "Secondary", "Tertiary")):
        m[f"resultsClass{tag}"] = f"{rc[x]:.2f}"
    h = frames["hours"].set_index("hour")["utd_med"]
    m |= {"resultsHourErrMax": f"{h.max():.2f}", "resultsHourErrMaxAt": int(h.idxmax()),
          "resultsHourErrMin": f"{h.min():.2f}", "resultsHourErrMinAt": int(h.idxmin())}
    null = paired(t, "turngnn", "syntofi_shuffled")                              # shuffled prior vs no prior (Sec. 6.3)
    if null.isna().any():
        raise ValueError(f"shuffled or scratch prior missing in {sorted(null.index[null.isna()])}")
    m |= {"resultsNullVsScratchWins": int((null > 0).sum()), "resultsNullVsScratchN": len(null),
          "resultsNullVsScratchMed": f"{null.median():+.3f}"}
    m["resultsClaimMedian"] = f"{t[CLAIM].median():.2f}"                         # in-bank UTD19 median flow-nMAE
    cdf = frames["error_cdf"].set_index("e")["claim"]
    m["resultsTargetShare"] = f"{100 * cdf[np.isclose(cdf.index, TARGET)].iloc[0]:.0f}"
    m["largestKrigWon"] = int(sum((df["ours"] < df["okriging"]).sum() for df in largest))
    runs = pd.concat(pd.DataFrame(json.loads(path.read_text())["per_run"]).assign(district=d) for d, path in LARGEST_REPORTS.items())
    masks = runs.assign(alpha=runs["alpha"].round(2)).pivot(index=["district", "alpha", "seed"], columns="arm",
                                                            values="flow_nmae")[["ours_full", "kits"]]   # raises on duplicates
    if masks.isna().any().any():
        raise ValueError(f"LargeST masks without both arms: {masks.index[masks.isna().any(axis=1)].tolist()}")
    m |= {"largestMaskWon": int((masks["ours_full"] < masks["kits"]).sum()), "largestMaskN": len(masks)}   # per mask, not means
    cells = pd.concat([frames["largest_SD"], frames["largest_GBA"]])                # 2 districts x 4 shares, mask means
    for arm in ("kits", "ignnk"):                                                     # error reduction of ours, % of theirs
        red = 100 * (1 - cells["ours"] / cells[arm])
        m[f"largestRed{arm.capitalize()}Mean"] = f"{red.mean():.0f}"
    dist = frames["district_bars"]["y"]                                        # random folds, spatial blocks (UTD19 median)
    m |= {"resultsDistrictErrRandom": f"{dist.iloc[0]:.2f}", "resultsDistrictErrBlock": f"{dist.iloc[1]:.2f}"}
    days = frames["days_bars"]["y"]                                            # 1 day ... all days (UTD19 median)
    m |= {"subDaysErrOne": f"{days.iloc[0]:.2f}", "subDaysErrAll": f"{days.iloc[-1]:.2f}"}
    hp = frames["hops"].set_index("bin")["utd_med"]
    m |= {"resultsHopsNear": f"{hp.iloc[0]:.2f}", "resultsHopsNearBin": hp.index[0],
          "resultsHopsFar": f"{hp.iloc[-1]:.2f}", "resultsHopsFarBin": hp.index[-1]}
    return [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]


#: report contrast -> macro stem: \\reg<stem>{Wins,N,P,Med} (paper_report sign: positive = arm under test better).
CONTRAST_MACROS = {"gnn_minus_mlp_prior_gain": "GnnMinusMlp", "sage_prior_gain": "SageGain", "turn_minus_sage_prior_gain": "TurnMinusSage",
              "transfer": "Transfer", "breadth_30": "BreadthThirty", "breadth_10": "BreadthTen", "shuffled_flow": "Null",
              "owncity": "Own", "owncity_claim": "OwnClaim"}


def without_sealed(c: dict) -> dict:
    """A contrast recounted over the in-bank UTD19 cities: without Bern and Taipei (reserved hold-out pair, not reported)."""
    return summary(pd.Series({k: v for k, v in c["per_city"].items() if k not in SEALED}))


def contrast_macros(report: dict) -> list[str]:
    """Wins, n, one-sided sign-test p and median Δ of each contrast the Sec. 6 prose cites, at full reveal,
    over the in-bank cities (`without_sealed`) with the 95 % city-bootstrap interval of the median; beside it the p at
    the largest stored k, so that a reading which depends on the reveal point is visible."""
    m = {}
    for key, stem in CONTRAST_MACROS.items():
        c, old = (without_sealed(r["contrasts"][key]) for r in (report, report["stored_top_k"]))
        lo, hi = median_interval(pd.Series(c["per_city"]))
        m |= {f"reg{stem}Wins": c["wins"], f"reg{stem}N": c["n"], f"reg{stem}P": f"{c['sign_test_p']:.3f}",
              f"reg{stem}Med": f"{c['median_delta']:+.3f}", f"reg{stem}Lo": f"{lo:+.3f}", f"reg{stem}Hi": f"{hi:+.3f}",
              f"reg{stem}StoredP": f"{old['sign_test_p']:.3f}", f"reg{stem}MedAbs": f"{abs(c['median_delta']):.3f}"}
    return [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]


#: TurnGNN from scratch at tuned hyperparameters: extra contrasts, at full reveal only.
RETUNE = {"retune_gnn_gain_lrsel": "RetuneGain", "retune_claim_with_best": "RetuneClaim",
          "retune_best_vs_mlp": "RetuneBestMlp", "retune_lrsel_vs_mlp": "RetuneLrselMlp"}


#: Sec. 6.3 prior variants against each city's best model without prior (the target city need not be in pretraining).
PRIOR_VARIANTS = {"syntofi_transfer": "Transfer", "syntofi_30city": "Thirty", "syntofi_10city": "Ten", "syntofi_owncity": "Own"}


def prior_variant_macros(t: pd.DataFrame, best: pd.Series) -> list[str]:
    """Wins, n and median error reduction (%) of each Sec. 6.3 prior variant against each city's best model without prior."""
    m = {}
    for arm, stem in PRIOR_VARIANTS.items():
        g = gain(best, t[arm]).dropna()
        m |= {f"variantBest{stem}Wins": int((g > 0).sum()), f"variantBest{stem}N": len(g),
              f"variantBest{stem}Gain": f"{g.median():.1f}"}
    return [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]


def model_bar_macros(bars: pd.DataFrame, cons: pd.DataFrame) -> list[str]:
    """Model-comparison figure medians and SynToFI's wins per model (models_bars), and the junction imbalance of GraphSAGE
    from scratch (Sec. 6.2)."""
    b = bars.set_index("key")
    m = {f"medModel{k.capitalize()}": f"{b.loc[k, 'y']:.2f}" for k in b.index}
    m |= {f"winsModel{k.capitalize()}": b.loc[k, "wins"] for k in b.index if isinstance(b.loc[k, "wins"], str) and b.loc[k, "wins"]}
    for k in b.index:                                                       # "15/20" also as prose counts
        if isinstance(b.loc[k, "wins"], str) and b.loc[k, "wins"]:
            won, n = b.loc[k, "wins"].split("/")
            m |= {f"winsModel{k.capitalize()}Won": int(won), f"winsModel{k.capitalize()}N": int(n)}
    m |= {"consSage": f"{cons['graphsage_y'].median():.1f}",
          "consClaimBelowSage": int((cons["syntofi_y"] < cons["graphsage_y"]).sum())}
    return [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]


def class_share_macros(sensors: pd.DataFrame) -> list[str]:
    """Share (%) of held-out UTD19 detectors per road class (error-breakdown figure, panel b), each detector counted once."""
    d = sensors.drop_duplicates(["city", "sensor"])
    share = 100 * d["road_class"].value_counts(normalize=True)
    tags = {"motorway_trunk": "Motorway", "primary": "Primary", "secondary": "Secondary", "tertiary_below": "Tertiary"}
    return [f"\\newcommand{{\\resultsClassShare{tag}}}{{{share[c]:.0f}}}" for c, tag in tags.items()]


def retune_macros(report: dict) -> list[str]:
    """Wins, n and median Δ of the tuned-TurnGNN contrasts over the in-bank cities (`without_sealed`)."""
    m = {}
    for key, stem in RETUNE.items():
        c = without_sealed(report["contrasts"][key])
        m |= {f"reg{stem}Wins": c["wins"], f"reg{stem}N": c["n"], f"reg{stem}Med": f"{c['median_delta']:+.3f}"}
    return [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]


def substudy_macros(gains: dict[str, pd.DataFrame]) -> list[str]:
    """UTD19: median error reduction (%) of SynToFI against TurnGNN from scratch at the scarcest level of each sub-study
    and at "all" (`gains`: `substudy_gain`)."""
    m = {}
    for axis, stem in (("days", "Days"),):
        f = gains[axis].sort_values("x")
        low, full = f.iloc[0], f[f["x"] == ALL_X[axis]].iloc[0]
        m |= {f"sub{stem}Low": f"{low['x']:g}", f"sub{stem}LowWord": number_word(low["x"]), f"sub{stem}LowGain": f"{low['turngnn_med']:.1f}", f"sub{stem}LowN": int(low["turngnn_n"]),
              f"sub{stem}AllGain": f"{full['turngnn_med']:.1f}"}
    return [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sums", type=Path, default=SUMS)
    ap.add_argument("--analysis", type=Path, default=Path("data/reports/paper_p1_analysis"))
    ap.add_argument("--hops", type=Path, default=Path("data/reports/paper_p1_hops_report.json"))
    ap.add_argument("--largest", type=Path, default=Path("data/reports/largest_matrix.json"))
    args = ap.parse_args()
    a_json, a_bins = args.analysis.with_suffix(".json"), args.analysis.with_name(args.analysis.name + "_breakdown.parquet")
    a_sens = args.analysis.with_name(args.analysis.name + "_sensors.parquet")
    analysis, bins, sensors = json.loads(a_json.read_text()), pd.read_parquet(a_bins), pd.read_parquet(a_sens)
    hops, matrix = json.loads(args.hops.read_text()), json.loads(args.largest.read_text())
    sums_all, report = pd.read_parquet(args.sums), json.loads(REPORT.read_text())
    n_city = sums_all.groupby("arm")["city"].nunique()
    if report["preliminary"] or report["pending_arms"]:
        raise ValueError(f"{REPORT}: incomplete report; generate all paper runs first")
    if report["contrasts"]["claim"] == "pending":
        raise ValueError(f"{REPORT}: claim contrast pending; run every variant without prior in every city first")
    if report["contrasts"]["sage_prior_gain"] == "pending":
        raise ValueError(f"{REPORT}: DirSAGE contrast pending; run DirSAGE with and without its prior in every city first")
    sums = headline(sums_all)
    sums = sums[~sums["city"].isin(SEALED)]
    bins, sensors = bins[~bins["city"].isin(SEALED)], sensors[~sensors["city"].isin(SEALED)]
    final = analysis["inputs"]["split_root"] == FINAL_SPLIT_ROOT
    hops_pending = hops["inputs"]["split_root"] != analysis["inputs"]["split_root"]
    if hops_pending:
        raise ValueError("hops and analysis reports read different prediction sets")
    largest_final = matrix["prior"] == SHIPPING_PRIOR
    if not final or not largest_final:
        raise ValueError("results require data/runs/p1 and the shipped LargeST prior")
    OUT.mkdir(parents=True, exist_ok=True)
    reference_arm(sums)
    block_all = headline(pd.read_parquet(BLOCK_SUMS))
    block = block_all[~block_all["city"].isin(SEALED)]
    frames = {"fold_delta": fold_delta(sums), "hours": hours_panel(sums),
              "error_cdf": error_cdf(sensors), "block_pairs": block_pairs(sums, block),
              "hops": hops_panel(hops)}
    frames |= road_class_panel(bins) | district_panel(sums, block) | models_panel(sums)
    frames |= {"comparators": comparators(sums, n_city)} | {f"largest_{d}": df for d, df in largest().items()}
    frames |= conservation(json.loads(CONSERVATION.read_text()))
    substudy = pd.read_parquet(SUBSTUDY_SUMS)
    substudy = substudy[~substudy["city"].isin(SEALED)]
    frames |= days_panel(substudy)
    frames |= prior_bank(sums)
    gains = {"days": substudy_gain(substudy, "days")}
    for name, df in frames.items():
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.5f", na_rep="nan")
    note = "% Written by syntofi.eval.results_figures; do not edit.\n"
    (OUT / "nmae_table.tex").write_text(note + model_comparison_table(sums))
    stamp = pending = lstamp = ""
    ref_gain = frames["fold_delta"].query("in_bank")["pooled"]
    ref_ci = median_interval(ref_gain)
    t = nmae(sums[sums["city"].isin(in_bank(sums["city"].unique()))], ["city", "arm"]).unstack("arm")
    utd_gain = gain(t[[a for a in NON_PRIOR if a in t and t[a].notna().all()]].min(axis=1), t[CLAIM])    # per-city best
    gain_ci = median_interval(utd_gain)
    params = [note.strip(),
              f"\\newcommand{{\\resultsStatus}}{{{stamp}}}",
              f"\\newcommand{{\\ladderStatus}}{{{model_comparison_status(sums, n_city)}}}",
              f"\\newcommand{{\\resultsPending}}{{{pending}}}",
              f"\\newcommand{{\\largestStatus}}{{{lstamp}}}",
              f"\\newcommand{{\\subDaysCities}}{{{int(frames['days_points']['x'].round().eq(0).sum())}}}",
              f"\\newcommand{{\\resultsGainMedian}}{{{utd_gain.median():.1f}}}",
              f"\\newcommand{{\\resultsGainLo}}{{{gain_ci[0]:.1f}}}",
              f"\\newcommand{{\\resultsGainHi}}{{{gain_ci[1]:.1f}}}",
              f"\\newcommand{{\\resultsGainWins}}{{{int((utd_gain > 0).sum())}}}",
              f"\\newcommand{{\\resultsGainN}}{{{len(utd_gain)}}}",
              f"\\newcommand{{\\resultsRefGainMedian}}{{{ref_gain.median():.1f}}}",
              f"\\newcommand{{\\resultsRefGainLo}}{{{ref_ci[0]:.1f}}}",
              f"\\newcommand{{\\resultsRefGainHi}}{{{ref_ci[1]:.1f}}}",
              f"\\newcommand{{\\resultsRefGainWins}}{{{int((ref_gain > 0).sum())}}}",
              f"\\newcommand{{\\resultsRefGainN}}{{{len(ref_gain)}}}",
              f"\\newcommand{{\\resultsTarget}}{{{round(100 * TARGET)}}}", *prose_macros(frames, sums),
              *contrast_macros(report), *retune_macros(report),
              *class_share_macros(sensors),
              *prior_variant_macros(t, t[[a for a in NON_PRIOR if a in t and t[a].notna().all()]].min(axis=1)),
              *model_bar_macros(frames["models_bars"], frames["conservation_all"]), *substudy_macros(gains)]
    (OUT / "params.tex").write_text("\n".join(params) + "\n")
    paths = (args.sums, BLOCK_SUMS, SUBSTUDY_SUMS, REPORT, CONSERVATION, CITY_ROWS,
             a_json, a_bins, a_sens, args.hops, args.largest, *LARGEST_REPORTS.values())
    (OUT / "provenance.json").write_text(json.dumps({"final": final, "largest_final": largest_final,
                                                     "dropped_partial_arms": {},
                                                     "inputs": {str(p.relative_to(ROOT) if p.is_absolute() else p): sha256(p) for p in paths},
                                                     "ladder_provenance": report["provenance"],
                                                     "analysis_provenance": analysis["provenance"]},
                                                    indent=1) + "\n")
    print(f"{OUT}: {', '.join(frames)}; FINAL")


if __name__ == "__main__":
    main()
