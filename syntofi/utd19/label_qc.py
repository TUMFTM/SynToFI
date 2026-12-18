"""Three consistency checks on the labels themselves (diagnostics reported in the label appendix).

Everything upstream validates the *matching*: is the detector on this road, pointing this way,
covering these lanes. These checks validate the *series* that comes out: is a flow stable in
time, does it agree with its neighbours at a junction, does a motorway carry more than a side
street. `build_city` adds one more (within-edge conservation between two cross-sections).

Each check below is a **diagnostic, not a filter**, and each says how much of the corpus it can
actually see. That matters more than the values: two of the three are defined on a small minority
of edges, and a check that is undefined for most of the data cannot screen it, only characterise
it.

**1. Junction conservation.** In the dual graph a junction is the set of turns between the
segments that meet there, so the segments feeding it must carry what the segments leaving it
carry. Unlike the within-edge check
this crosses a junction, which is where a mis-assigned detector actually shows up — but it needs
EVERY incident segment measured at the same timestep, and detector coverage of the network is
sparse, so it is rare by construction rather than by bad luck.

**2. Temporal continuity.** Three properties a real loop's series has and a broken one does not:
it does not jump by an order of magnitude between adjacent quarter-hours; it is not mostly holes;
and it is busier by day than at night. The diurnal test is the strongest of the three because it
needs no threshold — a street with more traffic at 03:00 than at 17:00 is either mis-assigned or
broken, and no plausible city has many of them.

**3. Between-class levels.** Flows spread widely WITHIN a road class. This asks the complementary
question: are the class LEVELS ordered at all? A corpus where motorways do not out-carry
residential streets is not measuring what it thinks it is. Measured per timestep and pooled, so a
single odd hour cannot carry it.

Reads each built city's `model_dataset.parquet` and graph; writes `data/reports/label_qc.json`.

Run:  python -m syntofi.utd19.label_qc
      python -m syntofi.utd19.label_qc --cities madrid_2017_core zurich_2015_core
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OUT = Path("data/reports/label_qc.json")


@dataclass(frozen=True)
class LabelQcConfig:
    #: A junction cell counts only if every incident segment reports at that timestep. Relative
    #: imbalance `|in-out| / max(in,out)`; within this is "conserved".
    conservation_tol: float = 0.10
    #: Ignore junction cells whose throughput is below this — at 20 veh/h a single vehicle is a
    #: 5 % imbalance, so the ratio measures quantisation rather than conservation.
    conservation_min_flow: float = 50.0
    #: A step counts as a spike if it changes by more than this FACTOR from the previous sample
    #: in both directions (up then straight back down), which is what an instrument glitch looks
    #: like and what a rush hour does not.
    spike_factor: float = 5.0
    #: Spikes are only meaningful above a floor; 0 → 40 veh/h is a factor of infinity and means
    #: nothing.
    spike_min_flow: float = 50.0
    #: Night and day windows (hours, local clock as recorded).
    night: tuple[int, int] = (1, 5)
    day: tuple[int, int] = (7, 19)
    #: An edge needs this many observations in BOTH windows before its diurnal ratio is read.
    diurnal_min_obs: int = 20
    #: Road-class pairs are compared only when both classes have at least this many edges.
    #: With fewer edges the class median is not a measurement: at 5, a city's verdict could rest on
    #: three pairs drawn from classes of 5 and 7 edges, and one small class could decide most of the
    #: failures. At 30, cities whose classes are all tiny return NO comparable pairs at all, which is
    #: the honest outcome; that is why `pct_class_pairs_ordered` may be None and must never be read
    #: without `n_class_pairs_compared` beside it.
    class_min_edges: int = 30


# ----------------------------------------------------------------------
# 1. Junction conservation
# ----------------------------------------------------------------------

def junction_conservation(md: pd.DataFrame, edges: pd.DataFrame, n2e: dict,
                          cfg: LabelQcConfig) -> dict:
    """Do the segments entering a junction carry what the segments leaving it carry?

    Reported with its own coverage, because that is the headline: the check is undefined wherever
    a single incident segment is unmeasured, which is almost everywhere.
    """
    inc: dict[int, tuple[set, set]] = {}
    for r in edges.itertuples():
        j = int(r.osm_junction_id)
        a, b = inc.setdefault(j, (set(), set()))
        a.add(int(r.source_node_idx))
        b.add(int(r.target_node_idx))

    measured = set(md["edge_id"])
    usable = {}
    for j, (src, dst) in inc.items():
        # A through-junction (one in, one out) is the within-edge check in disguise: conservation
        # there is arithmetic, not evidence. Only branching junctions test anything.
        if len(src) + len(dst) < 3:
            continue
        s_e = {n2e[n] for n in src}
        d_e = {n2e[n] for n in dst}
        if s_e & d_e:
            continue
        if s_e <= measured and d_e <= measured:
            usable[j] = (sorted(s_e), sorted(d_e))

    out = {"n_junctions": len(inc), "n_junctions_branching": sum(
        1 for s, d in inc.values() if len(s) + len(d) >= 3), "n_junctions_fully_measured": len(usable)}
    if not usable:
        out |= {"n_cells": 0, "imbalance_p50": None, "pct_within_tol": None}
        return out

    piv = md.pivot_table(index="time", columns="edge_id", values="edge_total", aggfunc="mean")
    rows = []
    for j, (s_e, d_e) in usable.items():
        cols = [c for c in s_e + d_e if c in piv.columns]
        if len(cols) < len(s_e) + len(d_e):
            continue
        sub = piv[cols].dropna()
        if sub.empty:
            continue
        i_flow = sub[[c for c in s_e]].sum(axis=1)
        o_flow = sub[[c for c in d_e]].sum(axis=1)
        both = np.maximum(i_flow, o_flow)
        keep = both >= cfg.conservation_min_flow
        if not keep.any():
            continue
        rows.append(pd.DataFrame({"junction": j,
                                  "imb": (i_flow[keep] - o_flow[keep]).abs() / both[keep]}))
    if not rows:
        out |= {"n_cells": 0, "imbalance_p50": None, "pct_within_tol": None}
        return out
    allr = pd.concat(rows)
    out |= {"n_cells": int(len(allr)),
            "imbalance_p50": round(float(allr["imb"].median()), 4),
            "imbalance_p90": round(float(allr["imb"].quantile(0.90)), 4),
            "pct_within_tol": round(100.0 * float((allr["imb"] <= cfg.conservation_tol).mean()), 1)}
    return out


# ----------------------------------------------------------------------
# 2. Temporal continuity
# ----------------------------------------------------------------------

def temporal_continuity(md: pd.DataFrame, cfg: LabelQcConfig) -> dict:
    """Spikes, holes, and whether the road is busier by day than at night."""
    df = md.sort_values(["edge_id", "time"])
    g = df.groupby("edge_id")["edge_total"]
    prev, nxt = g.shift(1), g.shift(-1)
    base = np.maximum(prev, nxt)
    # An isolated spike returns to where it came from; a rush hour does not. Requiring BOTH
    # neighbours to be far below is what separates the two.
    spike = ((df["edge_total"] > cfg.spike_min_flow)
             & (base > 0) & (df["edge_total"] > cfg.spike_factor * base))

    hours = df["time"].dt.hour
    night = df[(hours >= cfg.night[0]) & (hours < cfg.night[1])].groupby("edge_id")["edge_total"]
    day = df[(hours >= cfg.day[0]) & (hours < cfg.day[1])].groupby("edge_id")["edge_total"]
    nm, dm = night.mean(), day.mean()
    # Only edges present in BOTH windows can have a ratio; align explicitly rather than letting
    # pandas broadcast two differently-indexed groupings against each other.
    idx = nm.index.intersection(dm.index)
    ok = ((night.size().reindex(idx) >= cfg.diurnal_min_obs)
          & (day.size().reindex(idx) >= cfg.diurnal_min_obs))
    ratio = (dm.reindex(idx) / nm.reindex(idx).replace(0, np.nan))[ok].dropna()

    # Grid completeness: of the (edge, timestep) cells the city COULD have, how many exist.
    n_edges, n_steps = df["edge_id"].nunique(), df["time"].nunique()
    return {
        "n_spikes": int(spike.sum()),
        "pct_spikes": round(100.0 * float(spike.mean()), 4),
        "n_edges_with_a_spike": int(df.loc[spike, "edge_id"].nunique()),
        "grid_completeness_pct": round(100.0 * len(df) / max(n_edges * n_steps, 1), 1),
        "n_edges_diurnal_testable": int(len(ratio)),
        "diurnal_day_over_night_p50": round(float(ratio.median()), 2) if len(ratio) else None,
        # The strongest single number here: an edge busier at night than by day is broken or
        # mis-assigned, and it needs no threshold to say so.
        "n_edges_busier_at_night": int((ratio < 1.0).sum()) if len(ratio) else 0,
        "pct_edges_busier_at_night": (round(100.0 * float((ratio < 1.0).mean()), 1)
                                      if len(ratio) else None),
    }


# ----------------------------------------------------------------------
# 3. Between-class levels
# ----------------------------------------------------------------------

def class_levels(md: pd.DataFrame, cfg: LabelQcConfig) -> dict:
    """Do bigger roads carry more? Per-lane, so the answer is about traffic and not about width.

    Within-class SPREAD and between-class ORDER are different failure modes: a corpus can have a
    clean ordering with huge within-class spread (fine: that is what makes imputation a real
    problem) or a tight spread with the ordering inverted (not fine: that is a labelling fault).
    """
    from syntofi.features.road_class import encode_frame

    df = md.copy()
    df["rank"] = encode_frame(df["road_type"])["road_class_rank"].to_numpy()
    df["per_lane"] = df["edge_total"] / df["cov_lanes"]

    per_edge = df.groupby(["edge_id", "rank"], as_index=False)["per_lane"].median()
    n_by_rank = per_edge.groupby("rank").size()
    med = per_edge.groupby("rank")["per_lane"].median()
    ranks = [r for r in sorted(med.index) if n_by_rank[r] >= cfg.class_min_edges]

    ordered = total = 0
    for i, lo in enumerate(ranks):
        for hi in ranks[i + 1:]:
            total += 1
            ordered += int(med[hi] >= med[lo])
    return {
        "median_veh_h_per_lane_by_class_rank": {int(r): round(float(med[r]), 1) for r in ranks},
        "n_edges_by_class_rank": {int(r): int(n_by_rank[r]) for r in ranks},
        "n_class_pairs_compared": total,
        "n_class_pairs_correctly_ordered": ordered,
        "pct_class_pairs_ordered": round(100.0 * ordered / total, 1) if total else None,
    }


# ----------------------------------------------------------------------

def city_qc(city: str, cfg: LabelQcConfig) -> dict:
    from syntofi.utils.city_paths import city_dir

    cdir = city_dir(city)
    md = pd.read_parquet(cdir / "model_dataset.parquet")
    if "cov_lanes" not in md.columns:
        raise ValueError(f"{city}: model_dataset.parquet has no `cov_lanes`; rebuild the labels "
                         f"with `syntofi.utd19.build_city`. Normalising by `num_lanes` instead "
                         f"would divide by the wrong lane count wherever coverage is not exact.")
    md["edge_id"] = md["edge_id"].astype(str)
    nodes = pd.read_csv(cdir / "graph_nodes.csv", dtype={"osm_edge_id": str})
    edges = pd.read_csv(cdir / "graph_edges.csv")
    n2e = nodes.set_index("node_idx")["osm_edge_id"].astype(str).to_dict()

    return {"city": city,
            "n_measured_edges": int(md["edge_id"].nunique()),
            "junction_conservation": junction_conservation(md, edges, n2e, cfg),
            "temporal": temporal_continuity(md, cfg),
            "class_levels": class_levels(md, cfg)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", nargs="*", default=None)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from syntofi.provenance import provenance
    from syntofi.utils.rosters import built_census
    from syntofi.utils.city_paths import city_dir

    cfg = LabelQcConfig()
    cities = args.cities or [c for c in built_census()
                             if (city_dir(c) / "model_dataset.parquet").is_file()]
    rows, failed = [], {}
    for c in cities:
        try:
            rows.append(city_qc(c, cfg))
        except (FileNotFoundError, ValueError, KeyError) as exc:
            logger.error("%s failed: %s", c, exc, exc_info=True)
            failed[c] = str(exc)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(cities)} cities failed: {failed}")

    flat = pd.DataFrame([{
        "city": r["city"].replace("_core", ""),
        "edges": r["n_measured_edges"],
        "junc_measured": r["junction_conservation"]["n_junctions_fully_measured"],
        "junc_cells": r["junction_conservation"]["n_cells"],
        "junc_imb_p50": r["junction_conservation"]["imbalance_p50"],
        "junc_within_10pct": r["junction_conservation"]["pct_within_tol"],
        "spikes_pct": r["temporal"]["pct_spikes"],
        "grid_pct": r["temporal"]["grid_completeness_pct"],
        "day_night": r["temporal"]["diurnal_day_over_night_p50"],
        "night_busier_pct": r["temporal"]["pct_edges_busier_at_night"],
        "class_ordered_pct": r["class_levels"]["pct_class_pairs_ordered"],
    } for r in rows])

    print("\n## Label QC — three checks on the labels themselves\n")
    print("junc_* = junction conservation (needs EVERY incident segment measured)")
    print("day_night = median edge's day mean / night mean · night_busier_pct = edges where that "
          "is < 1")
    print("class_ordered_pct = share of road-class pairs whose median per-lane flow is ordered\n")
    with pd.option_context("display.width", 220, "display.max_rows", 60):
        print(flat.sort_values("night_busier_pct", ascending=False).to_string(index=False))

    tot_cells = int(flat["junc_cells"].sum())
    print(f"\nPOOLED  junction conservation defined on {int(flat['junc_measured'].sum())} junctions "
          f"({tot_cells:,} cells) across {len(flat)} cities")
    print(f"        spikes {flat['spikes_pct'].mean():.4f}% of cells on average · "
          f"class ordering correct in {flat['class_ordered_pct'].mean():.1f}% of pairs")
    bad = flat[flat["night_busier_pct"] > 10]
    print(f"        cities with >10% of edges busier at night: "
          + (", ".join(f"{r.city} {r.night_busier_pct}%" for r in bad.itertuples()) or "none"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"provenance": provenance(), "config": vars(cfg),
                               "cities": rows}, indent=2, default=str))
    print(f"\n→ {out}")


if __name__ == "__main__":
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("label_qc")
    main()
