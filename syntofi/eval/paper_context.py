"""Context analyses beside the headline UTD19 results, all descriptive, from the stored full-reveal predictions.

* Report sections (key prefix A-E): `A_coverage` share of each city's labelled segments that its synthetic twin also
  contains (appendix on evaluation data); `B_claim_split` the claim contrast (SynToFI against the best variant
  without prior) by city group, with city-bootstrap intervals; `C_validation_choice` whether validation detectors
  pick the test-best variant; `D_cost` training time and `D2_city_cost` the hours to add a new city; `E_hourly`
  hourly flow-nMAE and GEH, the traffic-engineering fit statistic for hourly flows (GEH < 5 counts as a match).
* Reads `paper_p1_report.json` and `paper_p1_sums.parquet` (`syntofi.eval.paper_report`), predictions, graphs and
  training records; writes `data/reports/paper_p1_context.json` and the macros
  `paper/figures/data/paper_context/params.tex` (twin coverage; compute cost in Sec. 5).

    python -m syntofi.eval.paper_context
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from syntofi.eval.analysis_report import geh
from syntofi.eval.bank_twin import twin_name
from syntofi.eval.fullk import kfull_preds
from syntofi.eval.paper_report import (check_paired, NON_PRIOR, OUT as REPORT, SUMS, TOPOLOGY_UNSEEN_EVERYWHERE as SEALED, UTD19_ROOT,
                                   nmae, scores, summary)
from syntofi.graph.geometry import angular_diff_deg, densify, local_xy, point_polyline_dist
from syntofi.model.finetune_data import _load_labels
from syntofi.provenance import provenance
from syntofi.utils.rosters import pretraining as pretraining_roster

OUT = Path("data/reports/paper_p1_context.json")
PARAMS = Path("paper/figures/data/paper_context/params.tex")
CORE, BANK = Path("data/cities/core"), Path("data/cities/bank")
CLAIM = "syntofi"
VAL_CANDIDATES = ("mlp", "graphsage", "dirsage", "turngnn", CLAIM, "dirsage_prior",
                  "syntofi_zeroshot")
HOURLY_ARMS = (CLAIM, "mlp", "historical_profile")
MATCH_M, MATCH_DEG, GEH_OK = 10.0, 30.0, 5.0
BOOT, BOOT_SEED = 10_000, 0


def roster() -> list[str]:
    """Headline UTD19 cities: all but Bern and Taipei (reserved hold-out pair, not reported)."""
    return [c for c in json.loads(Path("configs/paper_roster.json").read_text())["utd19"] if c not in SEALED]


def base(city: str) -> str:
    """`zurich_2015_core` → `zurich`."""
    return city.rsplit("_", 2)[0]


# ── A. Twin coverage ─────────────────────────────────────────────────────────────────────────────────────

def segments(d: Path) -> pd.DataFrame:
    """Directed segments of one graph: OSM id, chord bearing and polyline (lat, lon)."""
    nodes = pd.read_csv(d / "graph_nodes.csv", dtype={"osm_edge_id": str})
    geom = pd.read_parquet(d / "edge_geometry.parquet")
    df = nodes[["node_idx", "osm_edge_id", "chord_bearing_deg"]].merge(geom, on="node_idx", validate="one_to_one")
    if len(df) != len(nodes):
        raise ValueError(f"{d}: {len(nodes) - len(df)} segments without geometry")
    return df


def midpoint(X: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    """Point at half the polyline's length."""
    seg = np.hypot(np.diff(X), np.diff(Y))
    if seg.sum() == 0:
        return float(X[0]), float(Y[0])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    half = cum[-1] / 2
    i = min(int(np.searchsorted(cum, half, side="right")) - 1, len(seg) - 1)
    t = (half - cum[i]) / seg[i] if seg[i] > 0 else 0.0
    return float(X[i] + t * (X[i + 1] - X[i])), float(Y[i] + t * (Y[i + 1] - Y[i]))


def xy_of(geom, lat0: float) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray([np.asarray(p, float) for p in geom])   # [[lon, lat], ...]
    return local_xy(pts[:, 1], pts[:, 0], lat0)


def geometric_match(labelled: pd.DataFrame, twin: pd.DataFrame, lat0: float) -> np.ndarray:
    """Per labelled segment: a twin segment within MATCH_M of its midpoint (perpendicular) and MATCH_DEG in bearing."""
    twin_xy = [xy_of(g, lat0) for g in twin["geometry_lonlat"]]
    pts, owner = [], []
    for j, (X, Y) in enumerate(twin_xy):
        p = densify(X, Y, MATCH_M / 2)
        pts.append(p)
        owner.append(np.full(len(p), j))
    tree, owner = cKDTree(np.vstack(pts)), np.concatenate(owner)
    bearing = twin["chord_bearing_deg"].to_numpy(float)
    hit = np.zeros(len(labelled), bool)
    for i, (g, b) in enumerate(zip(labelled["geometry_lonlat"], labelled["chord_bearing_deg"])):
        px, py = midpoint(*xy_of(g, lat0))
        cands = np.unique(owner[tree.query_ball_point([px, py], 2 * MATCH_M)])
        hit[i] = any(point_polyline_dist(px, py, *twin_xy[j]) <= MATCH_M and angular_diff_deg(b, bearing[j]) <= MATCH_DEG
                     for j in cands)
    return hit


def twin_of(city: str, twins: set[str]) -> str | None:
    """The city's twin among the pretraining cities: `<city>_20km` or a versioned `<city>_v<n>_20km` (London)."""
    found = [t for t in twins if re.fullmatch(rf"{base(city)}(_v\d+)?_20km", t)]
    if len(found) > 1:
        raise ValueError(f"{city}: several twins {found}")
    return found[0] if found else None


def coverage(city: str, twins: set[str]) -> dict:
    """Share of the city's labelled segments present in its twin in the pretraining cities (same OSM id, or
    geometric match)."""
    _, sensor_ids, _ = _load_labels(city, "osm_edge_id")
    core = segments(CORE / city)
    labelled = core[core["osm_edge_id"].isin(set(sensor_ids))]
    if len(labelled) != len(set(sensor_ids)):
        raise ValueError(f"{city}: {len(set(sensor_ids)) - len(labelled)} labelled segments missing from the graph")
    twin_name = twin_of(city, twins)
    if twin_name is None:
        return {"twin": None, "n_labelled": len(labelled), "exact": 0.0, "geometric": 0.0}
    twin = segments(BANK / twin_name)
    lat0 = np.radians(float(np.mean([p[1] for g in labelled["geometry_lonlat"] for p in g])))
    exact = labelled["osm_edge_id"].isin(set(twin["osm_edge_id"])).to_numpy()
    geo = geometric_match(labelled, twin, lat0)
    return {"twin": twin_name, "n_labelled": len(labelled), "exact": float(exact.mean()), "geometric": float(geo.mean()),
            "either": float((exact | geo).mean())}


# ── B. Claim contrast by city group ──────────────────────────────────────────────────────────────────────

def boot_median(delta: pd.Series) -> list[float]:
    """City-bootstrap 95 % percentile interval of the median."""
    rng = np.random.default_rng(BOOT_SEED)
    v = delta.to_numpy(float)
    meds = np.median(v[rng.integers(0, len(v), (BOOT, len(v)))], axis=1)
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def groups(cities: list[str], in_bank: set[str]) -> dict[str, list[str]]:
    days = {r["city"]: r["usable_days"] for r in json.loads(Path("configs/paper_roster.json").read_text())["census"]}
    med = float(np.median([days[c] for c in cities]))
    bank = [c for c in cities if c in in_bank]
    return {"all": cities, "in_bank": bank,
            **{base(c): [c] for c in cities if c not in in_bank},
            f"history_gt_{med:g}_days": [c for c in cities if days[c] > med],
            f"history_le_{med:g}_days": [c for c in cities if days[c] <= med]}


def split(delta: pd.Series, grp: dict[str, list[str]]) -> dict:
    out = {}
    for name, cs in grp.items():
        d = delta.loc[cs]
        out[name] = {"n": len(d), "wins": int((d > 0).sum()), "median_delta": float(d.median())}
        if len(d) >= 10:
            out[name]["median_ci95"] = boot_median(d)
    return out


def claim_pooled_over_k(sums: pd.DataFrame, cities: list[str]) -> dict:
    """The claim contrast pooled over every k > 0 instead of the full reveal (report key `registered_rule_pooled_k`).
    Paired: per city only the k values every variant has, so variants with a shorter reveal grid do not pool over a
    different set of rows."""
    s = sums[sums["city"].isin(cities)]
    common = s.groupby(["city", "arm"])["k"].agg(set).groupby("city").agg(lambda ks: set.intersection(*ks))
    s = s[[k in common[c] for c, k in zip(s["city"], s["k"])]]
    check_paired(s)
    table = scores(s)
    return summary(table[list(NON_PRIOR)].min(axis=1) - table[CLAIM])


# ── C. Validation choice ─────────────────────────────────────────────────────────────────────────────────

def val_score(city: str, arm: str) -> float:
    rec = json.loads((UTD19_ROOT / city / f"train_{arm}.json").read_text())
    return float(rec["val_fold_mean"])


def validation_choice(table: pd.DataFrame, cities: list[str]) -> dict:
    """Per city: the variant with the lowest validation error against the test-best one; regret = test flow-nMAE lost
    by choosing on validation; `claim_sign_agrees` = validation and test agree on whether SynToFI beats the rest."""
    per_city, learned_np = {}, [a for a in VAL_CANDIDATES if a in NON_PRIOR]
    for c in cities:
        val = pd.Series({a: val_score(c, a) for a in VAL_CANDIDATES})
        test = table.loc[c, list(VAL_CANDIDATES)]
        chosen, best = val.idxmin(), test.idxmin()
        per_city[c] = {"chosen": chosen, "test_best": best, "regret": round(float(test[chosen] - test[best]), 5),
                       "claim_sign_agrees": bool(np.sign(val[learned_np].min() - val[CLAIM])
                                                 == np.sign(test[learned_np].min() - test[CLAIM]))}
    pc = pd.DataFrame(per_city).T
    return {"n": len(cities), "wrong": int((pc["chosen"] != pc["test_best"]).sum()),
            "chosen_claim": int((pc["chosen"] == CLAIM).sum()),
            "claim_sign_agrees": int(pc["claim_sign_agrees"].sum()),
            "median_regret": float(pc["regret"].astype(float).median()),
            "max_regret": float(pc["regret"].astype(float).max()), "per_city": per_city}


# ── D. Cost ──────────────────────────────────────────────────────────────────────────────────────────────

def curve_seconds(curve: list[dict]) -> float:
    """Wall-clock seconds of a training curve. A run resumed as chained jobs restarts its clock in each job,
    so the time is summed over the jobs: the last point before each restart, plus the final point."""
    ends = [a["seconds"] for a, b in zip(curve, curve[1:]) if b["seconds"] < a["seconds"]]
    return sum(ends) + curve[-1]["seconds"]


def trainings(city: str, arm: str) -> pd.DataFrame:
    rec = json.loads((UTD19_ROOT / city / f"train_{arm}.json").read_text())
    gpu = rec["provenance"]["machine"]["gpu"]
    rows = [{"city": city, "arm": arm, "gpu": gpu, "cell": cell, "minutes": curve_seconds(curve) / 60,
             "steps": curve[-1]["step"]} for cell, curve in rec["curve_per_cell"].items()]
    if not rows:
        raise ValueError(f"{city}/{arm}: no training curves")
    return pd.DataFrame(rows)


def pretraining() -> dict:
    """Wall-clock of the three pinned SynToFI priors (`checksums/priors.json`), from each run's own record."""
    pins = json.loads(Path("checksums/priors.json").read_text())["files"]
    out = {}
    for f in sorted(f for f in pins if "syntofi_s" in f):
        rec = Path(f).with_suffix(".json")
        r = json.loads(rec.read_text())
        out[rec.name] = {"hours": round(curve_seconds(r["curve"]) / 3600, 1), "steps": r["curve"][-1]["step"]}
    if len(out) != 3:
        raise ValueError(f"expected 3 pinned priors, found {sorted(out)}")
    return out


def cost(cities: list[str]) -> dict:
    """Pretraining hours, median minutes per fine-tuning run per variant, and SynToFI's 15 runs per city."""
    learned = [a for a in VAL_CANDIDATES if a != "syntofi_zeroshot"]
    df = pd.concat([trainings(c, a) for c in cities for a in learned], ignore_index=True)
    by = df.groupby("arm")["minutes"].agg(["median", "count"]).round(2)
    claim = df[df["arm"] == CLAIM].groupby("city")["minutes"].sum()
    return {"pretraining": pretraining(), "median_minutes_per_training": {a: r.to_dict() for a, r in by.iterrows()},
            "claim_15_trainings_minutes": {"median_city": round(float(claim.median()), 1),
                                           "max_city": round(float(claim.max()), 1),
                                           "per_city": claim.round(1).to_dict()}}


# ── D2. Cost of adding a city ────────────────────────────────────────────────────────────────────────────

GRAPH_BUILD = Path("paper/figures/data/paper_context/graph_build_seconds.csv")   # measured wall-clock of the paper's UTD19 graph builds
#: way to add a city -> its steps: `transfer` fine-tunes the existing prior, `owncity` pretrains on the city's own
#: synthetic flows, `deployment` pretrains a multi-city prior that includes it; `finetune` uses PATH_ARM's variant.
PATHS = {"transfer": ("graph", "finetune"), "owncity": ("graph", "bank", "owncity_prior", "finetune"),
         "deployment": ("graph", "bank", "pretraining", "finetune")}
PATH_ARM = {"transfer": "syntofi_transfer", "owncity": "syntofi_owncity", "deployment": CLAIM}


def graph_build_hours() -> dict[str, float]:
    """Timed graph build per city (wall-clock hours). A failed timed build (exit != 0) has no time, so its city has no
    row in the cost table."""
    t = pd.read_csv(GRAPH_BUILD)
    return {r.city: r.wall_s / 3600 for r in t.itertuples() if r.exit == 0}


def bank_hours(twin: str) -> float:
    """Core-hours of the twin's 25 demand scenarios (sum of `wall_s`, routing draws included)."""
    return float(pd.read_parquet(f"data/sim/bank/{twin}_20km_spt/episodes.parquet")["wall_s"].sum()) / 3600


def prior_hours(stem: str) -> float:
    """GPU-hours of a prior's three seeds, from each run's own record."""
    recs = sorted(Path("data/priors").glob(f"{stem}_s4[234].json"))
    if len(recs) != 3:
        raise ValueError(f"{stem}: expected 3 seed records, found {[r.name for r in recs]}")
    return sum(curve_seconds(json.loads(r.read_text())["curve"]) for r in recs) / 3600


def city_cost(cities: list[str]) -> pd.DataFrame:
    """Per city, path and step: hours (graph and synthetic flows on CPU, priors and fine-tunes on GPU). Cities whose graph build failed
    are left out of every path (named in the JSON). Pretraining (3 seeds of the multi-city prior) is the same for every city."""
    graph = graph_build_hours()
    pretrain = prior_hours("syntofi")
    rows = []
    for city in cities:
        twin = twin_name(city)
        if twin.removesuffix("_v1") not in {g.removesuffix("_v1") for g in graph}:
            continue
        step = {"graph": graph[next(g for g in graph if g.removesuffix("_v1") == twin.removesuffix("_v1"))],
                "bank": bank_hours(twin), "owncity_prior": prior_hours(f"owncity_{twin}"), "pretraining": pretrain}
        for path, steps in PATHS.items():
            ft = trainings(city, PATH_ARM[path])["minutes"].sum() / 60
            rows += [{"city": city, "path": path, "step": s, "hours": ft if s == "finetune" else step[s]} for s in steps]
    return pd.DataFrame(rows)


# ── E. Hourly flows and GEH ──────────────────────────────────────────────────────────────────────────────

def hourly(city: str, arm: str) -> pd.DataFrame:
    """Full-k hourly flow per (fold, seed, segment, clock hour): mean of complete quarter-hours, or the hourly slot."""
    df = kfull_preds(UTD19_ROOT / city, arm)
    t = pd.to_datetime(df["time"])
    step = pd.Series(np.sort(t.unique())).diff().min()
    per_hour = int(pd.Timedelta(hours=1) / step)
    if per_hour not in (1, 4):
        raise ValueError(f"{city}: slot length {step} is neither 15 min nor 1 h")
    g = df.assign(hour=t.dt.floor("h")).groupby(["seed", "init_seed", "sensor", "hour"])
    agg = g[["y_true", "y_pred"]].mean().assign(n=g.size())
    return agg[agg["n"] == per_hour].reset_index()


def hourly_metrics(city: str) -> dict:
    out = {}
    for arm in HOURLY_ARMS:
        h = hourly(city, arm)
        if h.empty:   # the sampled test slots contain no complete clock hour: stated, not filled
            out[arm] = {"hourly_flow_nmae": None, "share_geh_lt5": None, "segment_hours": 0}
            continue
        y, p = h["y_true"].to_numpy(float), h["y_pred"].to_numpy(float)
        out[arm] = {"hourly_flow_nmae": float(np.abs(p - y).sum() / y.sum()),
                    "share_geh_lt5": float(np.mean(geh(p, y) < GEH_OK)), "segment_hours": int(len(h))}
    return out


def hourly_summary(per_city: dict) -> dict:
    """Cities with complete hours: SynToFI vs MLP on hourly flow-nMAE, and GEH < 5 shares per variant."""
    ok = {c: v for c, v in per_city.items() if v[CLAIM]["segment_hours"]}
    delta = pd.Series({c: v["mlp"]["hourly_flow_nmae"] - v[CLAIM]["hourly_flow_nmae"] for c, v in ok.items()})
    geh_share = {a: pd.Series({c: v[a]["share_geh_lt5"] for c, v in ok.items()}) for a in HOURLY_ARMS}
    return {"cities": len(ok), "no_complete_hour": sorted(set(per_city) - set(ok)),
            "claim_vs_mlp": {"wins": int((delta > 0).sum()), "median_delta": float(delta.median()),
                             "losers": sorted(delta.index[delta <= 0])},
            "geh_lt5_share": {a: {"median": float(g.median()), "min": float(g.min()), "max": float(g.max()),
                                  "cities_ge_85pct": int((g >= 0.85).sum())} for a, g in geh_share.items()}}


def city_cost_json(cities: list[str]) -> dict:
    """Hours per city, path and step (JSON only)."""
    cost = city_cost(cities)
    return {"cities": sorted(cost["city"].unique()), "left_out": sorted(set(cities) - set(cost["city"])),
            "hours": cost.round(4).to_dict(orient="records")}


def bank_total_hours() -> float:
    """Core-hours to generate the synthetic flows of all pretraining cities (the "syntofi" roster)."""
    return sum(bank_hours(c.removesuffix("_20km")) for c in pretraining_roster("syntofi"))


#: The GPU the paper names for the fine-tuning time; `--finetune-gpu` names another (the macro then times that GPU).
PAPER_FINETUNE_GPU = "NVIDIA GeForce RTX 5090"


def finetune_minutes(cities: list[str], gpu: str = PAPER_FINETUNE_GPU) -> float:
    """Median minutes of one SynToFI fine-tuning run on `gpu` (as `torch.cuda.get_device_name` gives it)."""
    runs = pd.concat([trainings(c, CLAIM) for c in cities])
    on_gpu = runs[runs["gpu"] == gpu]
    if on_gpu.empty:
        raise ValueError(f"no SynToFI fine-tuning run on {gpu!r}; the runs used {sorted(runs['gpu'].dropna().unique())}: "
                         "pass one of them as --finetune-gpu")
    return float(on_gpu["minutes"].median())


def prior_datasets() -> dict:
    """Priors of the pretraining-data study: cities per transfer roster and the step ceilings of the full and own-city
    priors, from the run records."""
    n = {k: len(pretraining_roster(r))
         for k, r in (("priorTransferCities", "transfer"), ("priorThirtyCities", "transfer30"), ("priorTenCities", "transfer10"))}
    steps = {}
    for key, glob in (("priorOwnSteps", "owncity_*_s4[234].json"), ("priorFullSteps", "syntofi_s4[234].json")):
        req = {json.loads(r.read_text())["steps_requested"] for r in Path("data/priors").glob(glob)}
        if len(req) != 1:
            raise ValueError(f"{glob}: expected one step ceiling, found {req}")
        ceiling = req.pop()
        steps[key] = f"{ceiling // 10**6}~million" if ceiling >= 10**6 and ceiling % 10**6 == 0 else f"{ceiling:,}".replace(",", "\\,")
    return n | steps | {"priorNullSteps": f"{null_prior_kept_step():,}".replace(",", "\\,")}


def kept_step(rec: dict) -> int:
    """Step whose weights a prior keeps: the validation round that set its recorded best."""
    if rec["select_on"] != "val":
        raise ValueError(f"select_on={rec['select_on']}: kept step is not the best validation round")
    hits = [p["step"] for p in rec["curve"] if p["val_nmae"] == rec["best_heldout_val_share_nmae"]]
    if not hits:
        raise ValueError("recorded best validation value is not on the curve")
    return hits[0]


def null_prior_kept_step() -> int:
    """Shuffled prior: validation never improved by the stopping threshold, so every seed kept its first round."""
    recs = sorted(Path("data/priors").glob("shuffled_s4[234].json"))
    steps = {kept_step(json.loads(r.read_text())) for r in recs}
    if len(recs) != 3 or len(steps) != 1:
        raise ValueError(f"shuffled prior: expected 3 seeds with one kept step, found {len(recs)} seeds, steps {steps}")
    return steps.pop()


def params(cov: dict, city_cost: dict, cities: list[str], finetune_gpu: str = PAPER_FINETUNE_GPU) -> str:
    """Manuscript macros: twin coverage range (%) over the cities with a twin; median hours per step (Sec. 5, compute)."""
    bank = [v for v in cov.values() if v["twin"]]
    pct = lambda key, f: round(100 * f(v[key] for v in bank))
    macros = {"ctxInBankCities": len(bank), "ctxCovGeoMin": pct("geometric", min), "ctxCovGeoMax": pct("geometric", max),
              "ctxCovExactMin": pct("exact", min), "ctxCovExactMax": pct("exact", max),
              "ctxMatchM": f"{MATCH_M:g}", "ctxMatchDeg": f"{MATCH_DEG:g}"}
    h = pd.DataFrame(city_cost["hours"]).groupby(["path", "step"])["hours"].median()
    # Per run: synthetic flows of one city (core-hours, 25 demand scenarios); one seed of the multi-city prior and of
    # an own-city prior (GPU-hours); all pretraining cities; one fine-tuning run on `finetune_gpu`.
    macros |= {"ctxCostBank": f"{h['deployment', 'bank']:.0f}", "ctxCostPretrain": f"{h['deployment', 'pretraining'] / 3:.0f}",
               "ctxCostOwnPrior": f"{h['owncity', 'owncity_prior'] / 3:.0f}",
               "ctxCostBankTotal": f"{bank_total_hours():,.0f}".replace(",", "\\,"),
               "ctxCostFinetuneMin": f"{finetune_minutes(cities, finetune_gpu):.0f}"} | prior_datasets()
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    return "% Written by syntofi.eval.paper_context; do not edit.\n" + "\n".join(lines) + "\n"


# ── Report ───────────────────────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finetune-gpu", default=PAPER_FINETUNE_GPU,
                    help="GPU whose fine-tuning runs give the fine-tuning time (default: the paper's)")
    args = ap.parse_args()
    cities = roster()
    twins = set(pretraining_roster("syntofi"))
    report = json.loads(REPORT.read_text())
    if report["headline"] != "full_reveal":
        raise ValueError(f"{REPORT}: not the k_full headline report")
    table = pd.DataFrame(report["scores"]).T.loc[cities]
    delta = pd.Series(report["contrasts"]["claim"]["per_city"]).loc[cities]
    vs_mlp = table["mlp"] - table[CLAIM]

    cov = {c: coverage(c, twins) for c in cities}
    in_bank = {c for c, v in cov.items() if v["twin"]}
    bank = sorted(in_bank)
    rho = spearmanr([cov[c]["geometric"] for c in bank], delta.loc[bank])
    grp = groups(cities, in_bank)
    sums = pd.read_parquet(SUMS)
    hourly_all = {c: hourly_metrics(c) for c in cities}
    out = {"A_coverage": {"per_city": cov, "spearman_geometric_vs_delta_in_bank":
                          {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": len(bank)}},
           "B_claim_split": {"vs_best_non_pretrained": split(delta, grp), "vs_mlp": split(vs_mlp, grp),
                          "groups": grp, "registered_rule_pooled_k": claim_pooled_over_k(sums, cities)},
           "C_validation_choice": validation_choice(table, cities),
           "D_cost": cost(cities),
           "D2_city_cost": city_cost_json(cities),
           "E_hourly": hourly_all,
           "E_hourly_summary": hourly_summary(hourly_all),
           "provenance": provenance()}
    OUT.write_text(json.dumps(out, indent=1, default=str) + "\n")
    PARAMS.parent.mkdir(parents=True, exist_ok=True)
    PARAMS.write_text(params(cov, out["D2_city_cost"], cities, args.finetune_gpu))
    print(OUT)


if __name__ == "__main__":
    main()
