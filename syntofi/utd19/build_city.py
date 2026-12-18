"""Build one city's detector labels from UTD19 and an OSM dual graph (the label rules of the appendix).

Pipeline for one UTD19 citycode:
  1. extract detectors and 15-min flow from `data/UTD19/utd19_u.csv` (duckdb);
  2. build the OSM dual graph (road segment = node, turn = edge) around the detectors
     (`syntofi.graph.from_osm.build_dual_graph`);
  3. match each detector to a road segment (dropped beyond SNAP_MAX_M), then drop cross-street
     mis-matches (bearing check) and high-risk carriageway assignments (direction check);
  4. aggregate detectors into cross-sections (`aggregate_edge_totals`). The label `edge_total`
     [veh/h] is the measured TOTAL of a cross-section whose detected lanes equal the segment's OSM
     lane count (`exact` coverage), at timesteps where every lane reports. Whether UTD19's `lanes`
     multiplies `flow` is decided per city by `syntofi.utd19.flow_convention`; a cell above one
     lane's saturation flow is dropped as impossible;
  5. write `model_dataset.parquet` (edge_id, time, edge_total, cov_lanes + static segment
     attributes) and `qc.json`, which records what every filter removed.

The label is a total, never a per-lane rate; `syntofi.utils.labels` refuses files that carry the
per-lane columns `loop_count` / `lane_mean` as a label. A profiled dataset may carry `loop_count` as a
count per 15 min, not a rate.

Outputs: `data/cities/<group>/<city>/` (see `syntofi.utils.city_paths`).

Run:  python -m syntofi.utd19.build_city augsburg            # fresh (OSM download + bearing check)
      python -m syntofi.utd19.build_city augsburg --cached   # reuse graph + edge_map on disk
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.graph.from_osm import build_dual_graph, snap_points, square_bbox, write_city_graph

logger = logging.getLogger(__name__)
UTD19 = Path("data/UTD19")
SNAP_MAX_M = 50.0          # a detector farther than this from any road segment is dropped
BBOX_BUFFER_DEG = 0.01     # ~1.1 km padding around the detector extent for the OSM download
DEFAULT_RING_KM = 0.5      # connectivity ring outside an --extent-km domain
BEARING_MAX_DEG = 45.0     # mod-180 chord-bearing mismatch beyond this = mis-snap, drop detector

#: Saturation flow of one lane (veh/h). Signalised urban lanes top out near 1 800–2 000 and
#: uninterrupted ones near 2 200–2 400, so 2 400 is a CEILING rather than a typical value: a cell
#: above it is impossible on any road, not merely busy. Chosen high on purpose: this check
#: removes readings no road can produce; it does not trim a distribution.
MAX_VEH_H_LANE = 2400.0

#: How a city's `flow` column must be read. Decided per city by `syntofi.utd19.flow_convention`;
#: an `undecided` city is read as the manual claims (per lane) AND its verdict is recorded in
#: `qc.json`, so a consumer can exclude those cities without the data having been thrown away.
_FLOW_CONVENTIONS = ("per_lane", "lane_sum")
FLOW_CONVENTION_PATH = Path("configs/flow_convention.json")    # the verdicts the paper's labels were built with


def flow_convention_for(city: str) -> tuple[str, str]:
    """(convention to apply, verdict as measured) for a city, from `configs/flow_convention.json`.

    Returns the applied convention separately from the verdict because they differ for the cases
    that could not be decided: `not_applicable` cities have single-lane detectors, where the two
    readings are arithmetically identical, and `undecided` cities follow the UTD19 manual's
    `per_lane` claim. Both keep their real verdict in `qc.json`.
    """
    if not FLOW_CONVENTION_PATH.is_file():
        raise FileNotFoundError(
            f"{FLOW_CONVENTION_PATH} not found — it ships with the repository. "
            f"Whether `lanes` multiplies changes every label in a lane-sum city, so there is no "
            f"safe default to guess.")
    verdicts = {r["city"]: r["verdict"]
                for r in json.loads(FLOW_CONVENTION_PATH.read_text())["cities"]}
    if city not in verdicts:
        raise KeyError(f"{city} has no flow-convention verdict in {FLOW_CONVENTION_PATH}")
    verdict = verdicts[city]
    return ("lane_sum" if verdict == "lane_sum" else "per_lane"), verdict


def city_dir(city: str) -> Path:
    """Output dir for a city being BUILT — always the grouped layout (syntofi.utils.city_paths)."""
    from syntofi.utils.city_paths import new_city_dir
    return new_city_dir(city)


def _norm_linkid(s: pd.Series) -> pd.Series:
    """Canonical string linkids: '72.0' (detectors, float64) and '72' (links.csv, int64) must join.

    Numeric values → integer strings; non-numeric stay as raw strings (coerce-NaN is the intended
    sentinel for 'not numeric' here, not an error being swallowed); true NaNs stay NaN.
    """
    num = pd.to_numeric(s, errors="coerce")
    out = s.astype("string")
    ok = num.notna()
    out[ok] = num[ok].round().astype("int64").astype(str)
    out[s.isna()] = pd.NA
    return out


_DETECTOR_CITYCODE = {"losangeles": "losanageles"}  # detectors_public.csv-only typo


def extract_utd19_city(citycode: str, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(timeseries, detectors) for a UTD19 citycode; cached per city as parquet."""
    ts_path, det_path = out_dir / "timeseries.parquet", out_dir / "detectors.parquet"
    if ts_path.exists() and det_path.exists():
        return pd.read_parquet(ts_path), pd.read_parquet(det_path)
    import duckdb
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    # UTD19 `flow` is veh/h-lane (a RATE, lane-normalised; manual §7) → average over the 15-min
    # window, never sum. Drop error-flagged and null-flow rows. The error column has two per-city
    # conventions: most cities mark OK as NULL, but essen/bordeaux/zurich/bremen/london mark OK
    # as 0 (only error=1 means faulty anywhere in the dataset).
    ts = con.execute(
        "SELECT day, interval, detid, flow, occ "
        f"FROM read_csv_auto('{UTD19}/utd19_u.csv', header=True) "
        "WHERE city = ? AND flow IS NOT NULL AND (error IS NULL OR error = 0)", [citycode]).df()
    if ts.empty:
        raise ValueError(f"no UTD19 timeseries for city '{citycode}'")
    ts["time"] = (pd.to_datetime(ts["day"]) + pd.to_timedelta(ts["interval"], unit="s")).dt.floor("15min")
    ts = ts.groupby(["detid", "time"]).agg(flow=("flow", "mean"), occ=("occ", "mean")).reset_index()
    det = pd.read_csv(UTD19 / "detectors_public.csv")
    # UTD19's files disagree for LA: utd19_u.csv + links.csv say 'losangeles',
    # detectors_public.csv 'losanageles' (sic — typo in the published dataset).
    det = det[det["citycode"] == _DETECTOR_CITYCODE.get(citycode, citycode)].copy()
    if det.empty:
        raise ValueError(f"no detectors for city '{citycode}'")
    ts.to_parquet(ts_path, index=False)
    det.to_parquet(det_path, index=False)
    logger.info("extracted %s: %d timeseries rows, %d detectors", citycode, len(ts), len(det))
    return ts, det


# ----------------------------------------------------------------------
# Coverage-validated aggregation (pure; unit-tested)
# ----------------------------------------------------------------------

def select_cross_sections(keep: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Which cross-sections an edge's total is averaged over.

    `edge_total` is the MEAN over an edge's measured cross-sections. Averaging is wrong when they
    disagree about how wide the road is: a 3-lane cross-section and a 4-lane one on the same edge
    measure different quantities, and their mean spans no lane count at all.

    With only `exact` cross-sections admitted (the default), every admissible cross-section has
    `cov_lanes == osm_lanes` for its edge, so no edge can carry two widths and the function returns
    its input. The branches below apply when `admit_over=True`; `aggregate_edge_totals` asserts the
    invariant they establish.

    The rule, in order:

    1. **If any cross-section on the edge is `exact`, keep only the `exact` ones.** `exact` means
       `cov_lanes == osm_lanes`, and `osm_lanes` is a property of the EDGE, so every exact
       cross-section on one edge agrees on width.
    2. Otherwise keep what is admissible: an edge measured only by `over` cross-sections still has
       a real measurement.
    3. **If the surviving set still disagrees about width, drop the edge.** After step 1 that can
       only happen among `over` cross-sections, and there is no honest total to report: averaging
       would invent one and picking arbitrarily would hide the disagreement.

    Edges with a single cross-section, the large majority, are untouched by every branch.
    """
    n_edges_in = keep["edge_id"].nunique()
    if (keep["coverage"] == "exact").all():
        # exact-only: every cross-section's width IS its edge's `num_lanes`, so the selection has
        # nothing to choose and nothing to drop.
        return keep, {"n_edges_before_xsec_selection": int(n_edges_in),
                      "n_edges_dropped_width_disagreement": 0,
                      "n_xsec_dropped_not_exact": 0}
    chosen, dropped = [], []
    for edge, g in keep.groupby("edge_id", sort=False):
        xs_cov = g.drop_duplicates("xsec_id")
        if len(xs_cov) > 1 and (xs_cov["coverage"] == "exact").any():
            g = g[g["coverage"] == "exact"]
            xs_cov = g.drop_duplicates("xsec_id")
        if xs_cov["cov_lanes"].nunique() > 1:
            dropped.append(edge)
            continue
        chosen.append(g)
    if not chosen:
        raise ValueError("no edge has a width-consistent set of cross-sections")
    out = pd.concat(chosen)
    qc = {"n_edges_before_xsec_selection": int(n_edges_in),
          "n_edges_dropped_width_disagreement": len(dropped),
          "n_xsec_dropped_not_exact": int(keep["xsec_id"].nunique() - out["xsec_id"].nunique()
                                          - sum(keep[keep["edge_id"] == e]["xsec_id"].nunique()
                                                for e in dropped))}
    if dropped:
        logger.warning("dropped %d edges whose surviving cross-sections disagree on width — the "
                       "mean would span no single lane count: %s", len(dropped), dropped[:5])
    return out, qc


def aggregate_edge_totals(ts: pd.DataFrame, det_edge: pd.DataFrame, geom: dict,
                          osm_lanes: pd.Series, dir_unverified: set,
                          cfg, flow_convention: str = "per_lane",
                          window: pd.DataFrame | None = None
                          ) -> tuple[pd.DataFrame, dict]:
    """Edge TOTAL flow per timestep, from cross-sections whose total is actually MEASURED.

      * **grouping**: cross-sections come from `syntofi.utd19.cross_section`, i.e. clustered by
        arc-length position along the OSM EDGE, with duplicate lanes collapsed by flow
        conservation.
      * **target**: the label is the TOTAL, `Σ(flow×lanes)`, not a per-lane mean. The models
        work with totals because the total is the quantity conserved along the dual graph. No
        per-lane rate appears in the label, the revealed detector values, or any metric.

    **Only `exact` cross-sections are admissible.** `exact` is the one verdict where a second,
    independent source corroborates the measurement: the detectors and OSM's tagging agree on how
    many lanes the road has. `under` is discarded because reaching a total there means assuming the
    uninstrumented lanes carry the instrumented rate; `over` is discarded because nothing
    corroborates its width (see `CrossSectionConfig.admit_over`).

    Where an edge carries SEVERAL admissible cross-sections, `select_cross_sections` decides which
    of them the mean is taken over: `exact` wins, and a surviving width disagreement drops the
    edge rather than blending two different quantities.

    **`flow_convention` decides whether `lanes` multiplies.** The UTD19 manual (§7) says `flow` is
    already normalised per lane, so a lane group covering `lanes` lanes contributes `flow × lanes`.
    That claim fails in several cities (`syntofi.utd19.flow_convention`,
    `configs/flow_convention.json`): there `flow` is the total across the lanes the detector
    covers, and multiplying would apply the lane factor a SECOND time. Pass `"lane_sum"` for those
    and the reading is used as it stands. Cities whose detectors all span one lane are unaffected
    either way (`flow × 1 == flow`).

    **`MAX_VEH_H_LANE` is a plausibility check on the RESULT.** Nothing upstream bounds magnitude:
    the UTD19 `error` flag catches negative and infinite readings but not, for example, a one-lane
    detector reporting a five-figure veh/h. A rate above saturation is not a measurement, so the
    cell is dropped, never clipped to something plausible-looking.

    **`window`** is the 15-min window-completeness sidecar (`syntofi.utd19.window_completeness`), one row
    per (detid, time) with `win_frac` = readings that fed the mean / the city's cadence. Joined here
    so every cell carries `win_complete` — the MINIMUM over its contributing detectors, because a
    cell is only as complete as its thinnest window. `None` records `win_complete` as NaN rather
    than 1.0: "not measured" must never read as "complete". See
    `CrossSectionConfig.min_window_completeness` for why it reports rather than drops.

    Returns (md, qc) with md = (edge_id, time, edge_total, cov_lanes, win_complete); `edge_total` is
    veh/h across the whole cross-section and `cov_lanes` is how many lanes that total actually spans.
    """
    if flow_convention not in _FLOW_CONVENTIONS:
        raise ValueError(f"unknown flow_convention {flow_convention!r}; expected one of "
                         f"{sorted(_FLOW_CONVENTIONS)}. It decides whether `lanes` multiplies, so "
                         f"there is no safe default to fall back on.")
    from syntofi.utd19.cross_section import assign_cross_sections

    n_det_in = len(det_edge)
    series = {d: g.set_index("time")["flow"] for d, g in ts.groupby("detid")}
    xs = assign_cross_sections(det_edge, geom, dict(osm_lanes), series, dir_unverified, cfg)

    per_xsec = xs.drop_duplicates("xsec_id")
    keep = xs[xs["total_measured"]]
    if keep.empty:
        n_over = int((per_xsec["coverage"] == "over").sum())
        n_under = int((per_xsec["coverage"] == "under").sum())
        raise ValueError(
            f"no cross-section has a measured total: {n_under} `under` and {n_over} `over` of "
            f"{len(per_xsec)}, with admit_over={cfg.admit_over}. With only `exact` cross-sections "
            f"admitted, a city needs at least one cross-section whose detected lanes equal OSM's `num_lanes`; "
            f"an all-`over` city usually means its lane counts are wrong, not its detectors")
    keep, sel_qc = select_cross_sections(keep)

    # lane rate = mean over the lane's own detectors (duplicates averaged, counted once)
    m = ts.merge(keep[["detid", "edge_id", "xsec_id", "lane_id", "lanes"]], on="detid", how="inner")
    if window is not None:
        m = m.merge(window[["detid", "time", "win_frac"]], on=["detid", "time"], how="left")
        n_unmatched = int(m["win_frac"].isna().sum())
        if n_unmatched:
            # a reading with no completeness record is not a complete reading; leave it NaN and
            # count it, rather than defaulting it to 1.0
            logger.warning("window completeness: %d of %d readings have no sidecar row — recorded "
                           "as NaN, never as complete", n_unmatched, len(m))
    else:
        m["win_frac"] = np.nan
    lane = (m.groupby(["edge_id", "xsec_id", "lane_id", "time"])
              .agg(flow=("flow", "mean"), lanes=("lanes", "max"),
                   win=("win_frac", "min")).reset_index())
    # THE one line the flow convention touches: under `per_lane` the reading describes one lane and
    # must be scaled up to the lanes the group covers; under `lane_sum` it already describes all of
    # them and scaling would count the lane factor twice.
    lane["vol"] = (lane["flow"] * lane["lanes"] if flow_convention == "per_lane"
                   else lane["flow"])

    g = (lane.groupby(["edge_id", "xsec_id", "time"])
             .agg(vol=("vol", "sum"), n_present=("lane_id", "size"),
                  win=("win", "min")).reset_index())
    n_lanes = keep.groupby("xsec_id")["lane_id"].nunique()
    g["n_lanes"] = g["xsec_id"].map(n_lanes)
    # completeness: a cross-section total is only a total if EVERY one of its lanes reported
    complete = g["n_present"] == g["n_lanes"]
    if not complete.any():
        raise ValueError("no (cross-section, timestep) cell has all of its lanes reporting")
    cell_completeness = float(complete.mean())
    g = g[complete].copy()

    # ---- an edge whose cross-sections contradict each other about the LEVEL
    # `select_cross_sections` drops an edge whose cross-sections disagree about WIDTH; this checks
    # the TOTAL. An OSM edge runs junction to junction with no turns in or out, so two
    # cross-sections on it must carry equal totals — and the label is their MEAN, which a large gap
    # makes wrong for BOTH. Defined only on edges with two measured cross-sections, so it filters
    # those edges only and never screens a whole city. Why 0.50 and not 0.10:
    # `CrossSectionConfig.xsec_conservation_max`.
    pair = g.groupby(["edge_id", "time"])["vol"].agg(["size", "min", "max", "mean"])
    pair = pair[(pair["size"] >= 2) & (pair["mean"] > 0)]
    contradiction = {}
    if len(pair):
        gap = ((pair["max"] - pair["min"]) / pair["mean"]).groupby(level="edge_id").median()
        bad = set(gap.index[gap > cfg.xsec_conservation_max])
        contradiction = {"n_edges_conservation_checkable": int(len(gap)),
                         "n_edges_dropped_contradiction": len(bad),
                         "conservation_gap_p50": round(float(gap.median()), 4),
                         "pct_checkable_edges_over_10pct": round(100 * float((gap > 0.10).mean()), 1)}
        if bad:
            logger.warning("contradiction gate: dropping %d of %d conservation-checkable edges whose "
                           "cross-sections disagree by more than %.0f%% — no honest total exists, and "
                           "their mean is wrong for both: %s", len(bad), len(gap),
                           100 * cfg.xsec_conservation_max, sorted(bad)[:5])
            g = g[~g["edge_id"].isin(bad)].copy()
            if g.empty:
                raise ValueError("the contradiction gate removed every cell — every measured edge's "
                                 "cross-sections disagree, which points at the matching, not the data")
    else:
        contradiction = {"n_edges_conservation_checkable": 0, "n_edges_dropped_contradiction": 0,
                         "conservation_gap_p50": None, "pct_checkable_edges_over_10pct": None}

    md = g.groupby(["edge_id", "time"]).agg(edge_total=("vol", "mean"),
                                            win_complete=("win", "min")).reset_index()

    # How many lanes that total actually spans. With only `exact` admitted it equals `num_lanes`;
    # under `admit_over` an `over` cross-section spans more lanes than OSM tags. Carried on the
    # label because it is a property of the measurement, not of the road.
    cov_by_xsec = keep.drop_duplicates("xsec_id").set_index("xsec_id")["cov_lanes"]
    g_cov = g.assign(cov=g["xsec_id"].map(cov_by_xsec))
    per_edge = g_cov.groupby(["edge_id", "time"])["cov"].agg(["mean", "min", "max"])
    md = md.merge(per_edge["mean"].rename("cov_lanes"), on=["edge_id", "time"])
    # `select_cross_sections` guarantees every surviving edge averages cross-sections of ONE
    # width, so this must be zero. The assertion guards that invariant: a change to the selection
    # rule that broke it would otherwise produce blended-width totals silently.
    n_cov_disagree = int((per_edge["max"] > per_edge["min"]).sum())
    if n_cov_disagree:
        raise ValueError(
            f"{n_cov_disagree} (edge, time) cells still average cross-sections of DIFFERENT "
            f"widths after selection — `select_cross_sections` should have made that impossible, "
            f"so its rule and this aggregation disagree about what an edge's width is")

    # 15-min window completeness. REPORTED by default; `min_window_completeness > 0` drops the thin
    # cells. Off by default: a rate estimated from part of a window can still be a valid rate, and
    # the bias is a caveat to surface rather than a defect to silently delete.
    wc = md["win_complete"]
    win_qc = {"min_window_completeness": float(cfg.min_window_completeness),
              "win_complete_measured_pct": round(100.0 * float(wc.notna().mean()), 2),
              "win_complete_p50": None if wc.isna().all() else round(float(wc.median()), 4),
              "win_complete_p05": None if wc.isna().all() else round(float(wc.quantile(0.05)), 4),
              "pct_cells_window_partial": (None if wc.isna().all()
                                           else round(100.0 * float((wc < 1.0).mean()), 2)),
              "n_cells_dropped_thin_window": 0}
    if cfg.min_window_completeness > 0.0:
        thin = wc.notna() & (wc < cfg.min_window_completeness)
        if thin.any():
            win_qc["n_cells_dropped_thin_window"] = int(thin.sum())
            logger.warning("window gate: dropped %d of %d cells whose 15-min windows are below "
                           "%.0f%% complete", int(thin.sum()), len(md),
                           100 * cfg.min_window_completeness)
            md = md[~thin].reset_index(drop=True)
            if md.empty:
                raise ValueError("the window gate removed every cell — lower "
                                 "min_window_completeness or fix the ingest cadence")

    # Plausibility. A lane cannot carry more than saturation flow, however wide the road, so a cell
    # above it is not a measurement. Counted first, then dropped — never clipped, which would keep
    # a fabricated value that looks measured.
    per_lane_rate = md["edge_total"] / md["cov_lanes"]
    impossible = per_lane_rate > MAX_VEH_H_LANE
    plaus = {"max_veh_h_lane": MAX_VEH_H_LANE,
             "n_cells_over_capacity": int(impossible.sum()),
             "pct_cells_over_capacity": round(100.0 * float(impossible.mean()), 4),
             "n_edges_over_capacity": int(md.loc[impossible, "edge_id"].nunique()),
             "max_veh_h_lane_seen": round(float(per_lane_rate.max()), 1),
             "n_edges_lost_to_capacity_gate": 0}
    if impossible.any():
        before = set(md["edge_id"])
        md = md[~impossible].reset_index(drop=True)
        if md.empty:
            raise ValueError("the capacity gate removed every cell — the flow convention or the "
                             "lane counts are wrong, not the data")
        plaus["n_edges_lost_to_capacity_gate"] = len(before - set(md["edge_id"]))
        logger.warning("capacity gate: dropped %d of %d cells above %.0f veh/h/lane on %d edges "
                       "(%d edges lost entirely); worst was %.0f",
                       plaus["n_cells_over_capacity"], plaus["n_cells_over_capacity"] + len(md),
                       MAX_VEH_H_LANE, plaus["n_edges_over_capacity"],
                       plaus["n_edges_lost_to_capacity_gate"], plaus["max_veh_h_lane_seen"])

    # QC — conservation across cross-sections on ONE edge. An OSM edge runs junction to junction
    # with no turns in or out, so two measured cross-sections on it must carry EQUAL totals. This
    # is the one independent check the matching has (occupancy cannot serve: it is not conserved).
    multi = g.groupby(["edge_id", "time"])["vol"].agg(["size", "min", "max", "mean"])
    multi = multi[(multi["size"] >= 2) & (multi["mean"] > 0)]
    if len(multi):
        dis = (multi["max"] - multi["min"]) / multi["mean"]
        cons = {"xsec_conservation_cells": int(len(multi)),
                "xsec_conservation_p50": round(float(dis.median()), 4),
                "xsec_conservation_within_10pct": round(100.0 * float((dis <= 0.10).mean()), 1)}
    else:
        cons = {"xsec_conservation_cells": 0, "xsec_conservation_p50": None,
                "xsec_conservation_within_10pct": None}

    qc = {"flow_convention": flow_convention,
          **sel_qc,
          **contradiction,
          **win_qc,
          "n_cov_lanes_disagreements": n_cov_disagree,
          **plaus,
          "n_detectors_agg_in": n_det_in,
          "n_detectors_measured": int(keep["detid"].nunique()),
          "n_lanes": int(xs["lane_id"].nunique()),
          "n_lanes_collapsed": int((xs.groupby("lane_id")["detid"].nunique() > 1).sum()),
          "n_cross_sections": int(len(per_xsec)),
          "n_xsec_exact": int((per_xsec["coverage"] == "exact").sum()),
          "n_xsec_over": int((per_xsec["coverage"] == "over").sum()),
          "n_xsec_under_discarded": int((per_xsec["coverage"] == "under").sum()),
          "n_xsec_measured": int(per_xsec["total_measured"].sum()),
          # cross-sections whose own detectors correlate below every city's unrelated-pair null
          "n_xsec_contradicted": int(xs.attrs["n_xsec_contradicted"]),
          "coh_r_tail": float(cfg.coh_r_tail),
          "coh_drop_minority": bool(cfg.coh_drop_minority),
          "xsec_conservation_max": float(cfg.xsec_conservation_max),
          # what exact-only gives up in this city, so the cost never has to be re-derived
          "n_edges_over_only": int(
              set(per_xsec.loc[per_xsec["coverage"] == "over", "edge_id"])
              .difference(per_xsec.loc[per_xsec["coverage"] == "exact", "edge_id"]).__len__()),
          "n_undecided_pairs": int(xs.attrs["n_undecided_pairs"]),
          "n_merge_blocked_by_separation": int(xs.attrs["n_merge_blocked_by_separation"]),
          "admit_over": bool(cfg.admit_over),
          "cluster_max_sep_m": float(cfg.cluster_max_sep_m),
          "dup_bias_max": float(cfg.dup_bias_max),
          "dup_min_sep_m": float(cfg.dup_min_sep_m),
          "cell_completeness_pct": round(100 * cell_completeness, 1),
          "n_monitored_edges": int(md["edge_id"].nunique()),
          "n_rows": int(len(md)), **cons}
    logger.info("edge totals: %d edges, %d rows, %d/%d cross-sections measured "
                "(exact %d, over %d, under discarded %d)", qc["n_monitored_edges"], qc["n_rows"],
                qc["n_xsec_measured"], qc["n_cross_sections"], qc["n_xsec_exact"],
                qc["n_xsec_over"], qc["n_xsec_under_discarded"])
    return md, qc


# ----------------------------------------------------------------------
# Bearing QC (fresh builds; catches cross-street mis-snaps)
# ----------------------------------------------------------------------

STRAIGHTNESS_MIN = 0.90    # chord/path below this = curved link; its chord bearing is meaningless
LINK_PROX_MAX_M = 100.0    # polyline farther than this from the detector = wrong geometry, skip check


def _geodesic_bearing(lat1, lon1, lat2, lon2):
    """Initial great-circle azimuth, degrees clockwise from north, in [0, 360). Array-safe.

    Deliberately projection-free: it is the reference the OSM edges' own `chord_bearing_deg` (UTM
    derived) is comparable to, and it cannot inherit a projection's distortion (see `_link_geoms`).
    """
    f1, f2 = np.radians(np.asarray(lat1, dtype=float)), np.radians(np.asarray(lat2, dtype=float))
    dl = np.radians(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))
    y = np.sin(dl) * np.cos(f2)
    x = np.cos(f1) * np.sin(f2) - np.sin(f1) * np.cos(f2) * np.cos(dl)
    return np.degrees(np.arctan2(y, x)) % 360


def _link_geoms(citycode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """UTD19 link polylines → (per-link info [link_bearing, straightness], points [linkid, x, y]).

    Straightness = chord length / path length (a chord bearing is only comparable to the local
    road direction when the link is straight). The raw points are returned too, so callers can
    verify the polyline is actually CO-LOCATED with the detector — in some cities (hamburg, for
    one) the published link geometry sits far from its own detectors (see `link_recovery`), making
    any bearing test meaningless.

    **`link_bearing` is a GEODESIC azimuth, never `arctan2` over the `x`/`y` below.** Those
    project each vertex at **its own** latitude, which is not conformal: the Jacobian carries a
    shear `x' = x − (λ·sin φ)·y`, so a chord bearing would acquire a spurious rotation
    `atan(|λ|·sin φ)`, zero for east–west links and maximal for north–south ones, growing with
    |longitude| (λ in radians). Near the prime meridian the error vanishes; in Los Angeles or Taipei
    it reaches tens of degrees and would make the bearing check drop correct detectors.

    The `x`/`y` frame is kept in the per-vertex form on purpose. It feeds only *distances*
    (`_detector_link_proximity`, straightness), and an affine shear preserves incidence and maps
    straight lines to straight lines, so "the detector lies on its link" and `straightness == 1`
    are both exact, and the `LINK_PROX_MAX_M` threshold still separates on-link detectors from
    displaced link geometry.
    `_detector_link_proximity` must stay in the SAME frame as these points, or the two sides stop
    being comparable.
    """
    import duckdb
    lk = duckdb.connect().execute(
        f"SELECT linkid, long, lat, \"order\" FROM read_csv_auto('{UTD19}/links.csv', header=True) "
        "WHERE citycode = ?", [citycode]).df()
    if lk.empty:
        logger.warning("%s: links.csv has no rows for this citycode — bearing QC cannot run and "
                       "will be recorded UNMEASURED", citycode)
        return (pd.DataFrame(columns=["link_bearing", "straightness"]),
                pd.DataFrame(columns=["linkid", "x", "y"]))
    lk["linkid"] = _norm_linkid(lk["linkid"])
    lk = lk.sort_values(["linkid", "order"]).reset_index(drop=True)
    lat_r = np.radians(lk["lat"]); R = 6371000.0
    lk["x"] = np.radians(lk["long"]) * np.cos(lat_r) * R
    lk["y"] = lat_r * R
    seg = np.hypot(lk.groupby("linkid")["x"].diff(), lk.groupby("linkid")["y"].diff())
    path = seg.groupby(lk["linkid"]).sum()
    first, last = lk.groupby("linkid").first(), lk.groupby("linkid").last()
    chord = np.hypot(last["x"] - first["x"], last["y"] - first["y"])
    # index explicitly: the helper returns a bare ndarray, and letting pandas align it positionally
    # against the linkid-indexed straightness would be silent if the two ever ordered differently
    bearing = pd.Series(_geodesic_bearing(first["lat"], first["long"], last["lat"], last["long"]),
                        index=first.index)
    info = pd.DataFrame({"link_bearing": bearing,
                         "straightness": (chord / path.replace(0.0, np.nan)).fillna(1.0)})
    return info, lk[["linkid", "x", "y"]]


def _detector_link_proximity(snapped: pd.DataFrame, points: pd.DataFrame) -> pd.Series:
    """Per detector: PERPENDICULAR distance (m) to its own link's polyline (NaN = no polyline).

    **Perpendicular to the line, never nearest-vertex.** The distance to the polyline's *points*
    measures vertex sampling rather than offset: UTD19 links carry few vertices, so a detector
    lying exactly ON its link would report up to half the vertex spacing. Measured perpendicularly,
    a detector on its link is about 0 m away, while displaced link geometry stays visible.

    This feeds `LINK_PROX_MAX_M` in `bearing_qc`; a nearest-vertex distance would make that check
    reject correctly placed detectors on sparsely drawn links.
    """
    if points.empty:
        return pd.Series(np.nan, index=snapped.index)
    from syntofi.utd19.link_recovery import _point_polyline_dist   # local: no module-level cycle

    lat_r = np.radians(snapped["lat"]); R = 6371000.0
    px = (np.radians(snapped["long"]) * np.cos(lat_r) * R).to_numpy()
    py = (lat_r * R).to_numpy()
    key = _norm_linkid(snapped["linkid"]).to_numpy()
    poly = {k: (g["x"].to_numpy(), g["y"].to_numpy()) for k, g in points.groupby("linkid")}
    out = np.full(len(snapped), np.nan)
    for i in range(len(snapped)):
        g = poly.get(str(key[i]))
        if g is None or len(g[0]) == 0:
            continue
        if len(g[0]) == 1:                       # degenerate polyline → point distance is all there is
            out[i] = float(np.hypot(px[i] - g[0][0], py[i] - g[1][0]))
        else:
            out[i] = _point_polyline_dist(px[i], py[i], g[0], g[1])
    return pd.Series(out, index=snapped.index)


def bearing_qc(snapped: pd.DataFrame, link_info: pd.DataFrame,
               points: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Drop detectors whose snapped-edge chord bearing conflicts (mod 180°) with the UTD19 link chord.

    `snapped` needs `linkid`, `lat`, `long`, `chord_bearing_deg` (the snapped OSM edge's chord).
    Enforced ONLY where the comparison is meaningful:
      * the link polyline is CO-LOCATED with the detector (≤ LINK_PROX_MAX_M; see `_link_geoms`
        for cities whose published link geometry is displaced);
      * the link is straight enough for a chord to mean anything (≥ STRAIGHTNESS_MIN).
    Everything else is kept and counted as unchecked. mod-180 tolerates digitization direction; it
    cannot disambiguate dual-carriageway sides (documented limitation) — it catches perpendicular
    mis-snaps (cross streets).
    """
    s = snapped.copy()
    key = _norm_linkid(s["linkid"])
    s["_lb"] = key.map(link_info["link_bearing"]) if len(link_info) else np.nan
    s["_st"] = key.map(link_info["straightness"]) if len(link_info) else np.nan
    s["_prox"] = _detector_link_proximity(s, points)
    checked = (s["_lb"].notna() & s["chord_bearing_deg"].notna()
               & (s["_st"] >= STRAIGHTNESS_MIN) & (s["_prox"] <= LINK_PROX_MAX_M))
    d = (s["chord_bearing_deg"] - s["_lb"]).abs() % 180
    s["bearing_diff"] = np.minimum(d, 180 - d)
    fail = (checked & (s["bearing_diff"] > BEARING_MAX_DEG)).to_numpy()
    n_checked = int(checked.sum())
    # None (json null → NaN in a report) when nothing was checkable: 0.0 would read as a
    # perfect failure rate, and only NaN/missing reads as UNMEASURED.
    qc = {"bearing_checked_pct": round(100 * float(checked.mean()), 1) if len(s) else 0.0,
          "bearing_fail_n": int(fail.sum()),
          "bearing_fail_pct_of_checked":
              round(100 * float(fail.sum()) / n_checked, 1) if n_checked else None}
    if n_checked == 0:
        logger.warning("bearing QC checked 0 of %d detectors — axis is UNMEASURED for this city",
                       len(s))
    s = s.drop(columns=["_lb", "_st", "_prox"])
    s["bearing_fail"] = fail
    # `bearing_diff` is computed wherever the arithmetic works, but only `checked` rows are
    # ELIGIBLE to fail, so any summary of bearing_diff must condition on this mask, or it mixes in
    # the curved/far-polyline rows the check deliberately abstains on.
    s["bearing_checked"] = checked.to_numpy()
    return s.loc[~fail].copy(), qc, s


OPP_AMBIG_M = 15.0      # an opposite-direction segment within this distance = ambiguous snap
REV_WINDOW = 45.0       # directed link-vs-segment bearing within ±45° of 180° = contradicted


def direction_risk(snapped: pd.DataFrame, nodes: pd.DataFrame, link_info: pd.DataFrame,
                   points: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Drop HIGH-RISK direction assignments (a data-quality filter).

    A snap is direction-AMBIGUOUS when a nearly-opposite segment lies within ``OPP_AMBIG_M``
    (shared-geometry two-way street: distance cannot pick the side). Where the UTD19 link
    polyline is checkable (same conditions as ``bearing_qc``), its DIRECTED bearing gives a vote:
    an assignment that is both ambiguous and contradicted by the link is dropped.
    The link direction alone is NOT an oracle — some polylines are digitized against driving
    direction — so unambiguous snaps are never touched, and uncontradicted ambiguous ones are kept
    (flagged in the returned frame).

    Returns (kept rows, qc, every row annotated)."""
    from scipy.spatial import cKDTree
    s = snapped.copy()
    lat0 = np.radians(nodes["lat"].mean())
    R = 6371000.0
    nxy = np.column_stack([np.radians(nodes["lon"].to_numpy()) * np.cos(lat0) * R,
                           np.radians(nodes["lat"].to_numpy()) * R])
    dxy = np.column_stack([np.radians(s["long"].to_numpy()) * np.cos(lat0) * R,
                           np.radians(s["lat"].to_numpy()) * R])
    dist, idx = cKDTree(nxy).query(dxy, k=min(25, len(nodes)))
    nb = nodes["chord_bearing_deg"].to_numpy()
    bd = (nb[idx] - s["chord_bearing_deg"].to_numpy()[:, None]) % 360
    opp = (bd >= 180 - REV_WINDOW) & (bd <= 180 + REV_WINDOW)
    s["opp_dist_m"] = np.where(opp.any(1),
                               np.take_along_axis(dist, np.argmax(opp, 1)[:, None], 1).squeeze(1),
                               np.inf)
    key = _norm_linkid(s["linkid"])
    lb = key.map(link_info["link_bearing"]) if len(link_info) else pd.Series(np.nan, index=s.index)
    st = key.map(link_info["straightness"]) if len(link_info) else pd.Series(np.nan, index=s.index)
    prox = _detector_link_proximity(s, points)
    checkable = (lb.notna() & s["chord_bearing_deg"].notna()
                 & (st >= STRAIGHTNESS_MIN) & (prox <= LINK_PROX_MAX_M))
    ddiff = (lb - s["chord_bearing_deg"]) % 360
    s["dir_contradicted"] = (checkable & (ddiff >= 180 - REV_WINDOW)
                             & (ddiff <= 180 + REV_WINDOW)).to_numpy()
    ambiguous = (s["opp_dist_m"] <= OPP_AMBIG_M).to_numpy()
    high_risk = ambiguous & s["dir_contradicted"].to_numpy()
    s["dir_ambiguous"] = ambiguous
    s["dir_highrisk"] = high_risk
    qc = {"dir_ambiguous_n": int(ambiguous.sum()),
          "dir_highrisk_dropped_n": int(high_risk.sum()),
          "dir_highrisk_pct_of_ambiguous": round(100 * float(high_risk.sum())
                                                 / max(int(ambiguous.sum()), 1), 1)}
    if high_risk.any():
        logger.warning("direction gate: dropping %d/%d ambiguous detectors whose UTD19 link "
                       "direction contradicts the assignment",
                       int(high_risk.sum()), int(ambiguous.sum()))
    return s.loc[~high_risk].copy(), qc, s


# Common timestamps required before a detector pair is comparable. Short-span cities have only a
# few hundred timestamps in total, so a higher bar would leave them unchecked however good their
# data. Pearson r on 250 paired points is well determined (SE ~ 1/sqrt(n) ~ 0.06 near r=0, far
# tighter near the 0.85 threshold).
COH_MIN_OVERLAP = 250
COH_R_MIN = 0.85        # below this median cohort correlation an assignment is incoherent


def coherence_gate(ts: pd.DataFrame, det_edge: pd.DataFrame,
                   drop_minority: bool = False) -> tuple[pd.DataFrame, dict]:
    """Flow-coherence DIAGNOSTIC: records which detectors on an edge disagree; drops none by default.

    **`drop_minority` is False by default.** Pearson r between two urban flow series is inflated
    by the shared diurnal cycle, so it cannot carry a deletion decision at any threshold:
    detectors on edges kilometres apart, certainly not the same stream, correlate nearly as well
    as pairs on one cross-section, and that unrelated-pair level differs by city, so one global
    cut is a different rule in each city.

    Two narrower checks take its place: `cross_section.contradicted_pair` drops a cross-section
    containing a pair below ``CrossSectionConfig.coh_r_tail``, and `aggregate_edge_totals` checks
    the cross-section TOTALS, whose physical constraint is exact and needs no calibration. This function keeps `coherence_rate` and the cohort structure reportable;
    ``drop_minority=True`` turns it into a filter.

    The mechanism: per edge with >=2 detectors sharing >= COH_MIN_OVERLAP timestamps, build the
    agreement graph (pairs with r >= COH_R_MIN) and find the largest connected group. A clear
    majority makes the minority attributably wrong (``coh_minority``); with no majority nothing is
    attributable (``coh_unattributable``). "No majority" is almost never a *tie* but *no pair
    agreeing at all*, mostly on two-detector edges.

    **``coherence_rate`` is NOT a matching-error rate; do not rank cities by it.** Each city's r
    distribution has its own shape, so the same cut means different things in each.

    **It groups by ``edge_id`` only and runs BEFORE ``aggregate_edge_totals``, so it knows nothing
    about cross-sections.** A disagreement may lie WITHIN one cross-section (where the physics is
    unambiguous) or across cross-sections (where driveways the `drive` filter drops can make a real
    difference). It cannot tell those apart; `contradicted_pair` runs inside the cross-section and
    therefore can.

    Returns (annotated det_edge [coherence_r = max cohort r, coh_checked, coh_fail], qc)."""
    de = det_edge.copy()
    de["coherence_r"] = np.nan
    de["coh_checked"] = False
    de["coh_fail"] = False
    de["coh_unattributable"] = False
    de["coh_minority"] = False
    series = {d: g.set_index("time")["flow"] for d, g in
              ts[ts["detid"].isin(de["detid"])].groupby("detid")}
    for edge_id, grp in de.groupby("edge_id"):
        dets = [d for d in grp["detid"] if d in series]
        if len(dets) < 2:
            continue
        wide = pd.concat({d: series[d] for d in dets}, axis=1, join="inner")
        if len(wide) < COH_MIN_OVERLAP:
            continue
        corr = wide.corr().to_numpy()
        np.fill_diagonal(corr, np.nan)
        best = np.nanmax(corr, axis=0)
        # connected components of the agreement graph (tiny n — label propagation suffices)
        agree = corr >= COH_R_MIN
        comp = np.arange(len(dets))
        for _ in range(len(dets)):
            for i in range(len(dets)):
                nb = np.where(agree[i])[0]
                if len(nb):
                    m = min(comp[i], comp[nb].min())
                    comp[i] = m
                    comp[nb] = m
        sizes = pd.Series(comp).value_counts()
        keep_comp = sizes.index[0] if (sizes.iloc[0] > 1
                                       and (len(sizes) == 1 or sizes.iloc[0] > sizes.iloc[1])) \
            else None
        if keep_comp is not None:
            minority = np.array([comp[i] != keep_comp for i in range(len(dets))])
            # RECORDED always, DROPPED only under `drop_minority` (default False): the r >= 0.85
            # agreement graph cannot support a deletion (see the null calibration above).
            fail = minority if drop_minority else np.zeros(len(dets), dtype=bool)
            if minority.any():
                de.loc[de["edge_id"] == edge_id, "coh_minority"] = True
        else:
            # No majority ⇒ nothing is attributable, so nothing is dropped even under
            # `drop_minority`: "we cannot tell which is wrong" is not "both are wrong". This
            # branch is almost never a tie but no pair agreeing at all.
            fail = np.zeros(len(dets), dtype=bool)
            de.loc[de["edge_id"] == edge_id, "coh_unattributable"] = True
        rows = de["edge_id"] == edge_id
        rmap = dict(zip(dets, best))
        de.loc[rows, "coherence_r"] = de.loc[rows, "detid"].map(rmap)
        de.loc[rows, "coh_checked"] = de.loc[rows, "detid"].isin(dets)
        failing = {d for d, f in zip(dets, fail) if f}
        if failing:
            logger.warning("coherence gate: edge %s — dropping %d/%d detectors "
                           "(max cohort r %s, agreement threshold %.2f)", edge_id,
                           len(failing), len(dets),
                           [round(float(rmap[d]), 3) for d in sorted(failing)], COH_R_MIN)
            de.loc[rows & de["detid"].isin(failing), "coh_fail"] = True
    checked = int(de["coh_checked"].sum())
    dropped = int(de["coh_fail"].sum())
    qc = {"coh_drop_minority": bool(drop_minority),
          "coh_checked_n": checked, "coh_dropped_n": dropped,
          "coh_unattributable_n": int(de["coh_unattributable"].sum()),
          "coh_minority_n": int(de["coh_minority"].sum()),   # reported, NOT dropped
          # With nothing dropped, `1 - dropped/checked` would be a constant 1.0. The diagnostic is
          # the share of checked detectors NOT sitting in a disagreeing cohort.
          "coherence_rate": (round(1.0 - int(de["coh_minority"].sum()) / checked, 4)
                             if checked else None)}
    return de, qc


# ----------------------------------------------------------------------
# Orchestrator
# ----------------------------------------------------------------------

def _validate_build_args(*, cached: bool, osm_date, bbox_override, buffer_km, extent_km,
                         link_repair: bool, rematch: bool) -> bool:
    """Reject argument combinations that cannot mean anything, and return the effective
    `link_repair`.

    `build_city` has three graph-acquisition modes — rematch (re-snap onto the persisted graph),
    cached (reuse the persisted graph as-is) and fresh (download from Overpass) — and most of its
    geometry arguments only apply to one of them. These guards are what keep the caller from
    silently getting a different mode than asked for; they raise rather than coerce.

    The single exception is `rematch` implying `link_repair`, which is logged and not silent: the
    matcher recovers links to get the bearing it filters on, so leaving it off would make the gates
    disagree with the matcher about the link.
    """
    if rematch and cached:
        raise ValueError("rematch and cached are mutually exclusive — cached INHERITS the snap that "
                         "rematch exists to recompute")
    if rematch and (osm_date is not None or bbox_override is not None or extent_km is not None
                    or buffer_km is not None):
        raise ValueError("rematch reuses the persisted graph, so it takes no geometry arguments "
                         "(osm_date / bbox_override / extent_km / buffer_km)")
    if rematch and not link_repair:
        # not a silent coercion: the matcher recovers links to get the bearing it filters on, so
        # leaving link_repair off would make the gates disagree with the matcher about the link.
        logger.info("rematch implies link_repair — enabling it")
        link_repair = True
    if osm_date is not None and cached:
        raise ValueError("osm_date requires a fresh build — a cached graph has unknown vintage")
    if bbox_override is not None and cached:
        raise ValueError("bbox_override requires a fresh build")
    if extent_km is not None and cached:
        raise ValueError("extent_km requires a fresh build")
    if extent_km is not None and bbox_override is not None:
        raise ValueError("extent_km and bbox_override are mutually exclusive — both set the study area")
    if buffer_km is not None and (cached or bbox_override is not None):
        raise ValueError("buffer_km requires a fresh detector-anchored build "
                         "(incompatible with cached / bbox_override)")
    return link_repair


def graph_vintage(cdir: Path, osm_date: str | None, reuses_graph: bool) -> str | None:
    """OSM date pin for qc.json. A build that reuses the persisted graph (rematch, cached) keeps that
    graph's pin, so a rebuilt label never loses the date of the graph it sits on. A graph built
    without a pin has no `osm_date` in its qc.json, and the rebuild records none either."""
    if osm_date is not None or not reuses_graph or not (cdir / "qc.json").is_file():
        return osm_date
    return json.loads((cdir / "qc.json").read_text()).get("osm_date")


def build_city(citycode: str, write: bool = True, cached: bool = False,
               osm_date: str | None = None, out_name: str | None = None,
               bbox_buffer_deg: float = BBOX_BUFFER_DEG,
               bbox_override: tuple[float, float, float, float] | None = None,
               buffer_km: float | None = None, extent_km: float | None = None,
               per_city_defaults: bool = False, link_repair: bool = False,
               rematch: bool = False) -> dict:
    """Build one city. `osm_date` (YYYY-MM-DD) uses the Overpass attic snapshot of that date.

    **`write=False` is NOT read-only.** It gates the graph/edge_map/model_dataset artifacts only.
    `extract_utd19_city` always runs first and writes its own extract cache
    (`timeseries.parquet` + `detectors.parquet`), re-querying UTD19 whenever they are not BOTH
    already present. On a city with detectors but no extracted timeseries that creates a
    `timeseries.parquet` that did not exist, so the city's label inputs change. Never point this
    function at a built city just to exercise a validation guard; unit-test the geometry instead
    (`tests/test_build_world_city.py`).

    `out_name` redirects all artifacts to data/cities/{out_name} (default: citycode) so a
    vintage-variant build can live next to the canonical one without touching it.
    `bbox_buffer_deg` pads the detector bbox — a larger pad (~0.03 ≈ 3.3 km) lets orbital
    motorways close OUTSIDE the study area and re-enter, pulling boundary highway stubs into
    the routable core (they are unroutable dead ends under the default ~1.1 km pad).
    `bbox_override` = explicit (west, south, east, north) replacing the detector-extent+buffer
    box entirely (fresh builds only) — for study areas not anchored to the detector extent,
    e.g. a large square around the city center. Must still contain the detectors.
    `buffer_km` = pad the detector extent by this many km on EACH side, converted to degrees
    per axis at the detectors' mean latitude (0.5 km builds the graph directly with a 500 m
    connectivity ring; overrides `bbox_buffer_deg`).
    `extent_km` = build a SQUARE domain of this side length centred on the detector extent's
    centroid, with `buffer_km` (default 0.5) as the connectivity ring outside it (the synthetic-flow
    bank uses 20 km). The detector extent must fit inside the domain, else the monitored core would
    fall outside the study area. Records both `domain_bbox` (where the scored tiling is laid out)
    and `bbox` (the download box).

    `link_repair` repairs UTD19's drift-corrupted detector→link join via
    `syntofi.utd19.link_recovery` before the QC gates run. Per detector: a published link that already
    satisfies the length+pos fingerprint is KEPT untouched (`published_ok` — so a healthy city
    cannot be churned); only a self-inconsistent one is re-searched. Recovered links feed bearing QC,
    but only `direction_safe` tiers feed `direction_risk`, because proximity tie-breaking can pick
    the wrong carriageway and that gate is precisely a carriageway decision.
    Defaults False.

    `rematch` RE-DERIVES the detector→edge assignment from the PERSISTED graph instead of
    inheriting `edge_map.csv`, then runs the same filter sequence as a fresh build. `--cached`
    cannot revisit a detector a filter already removed, because the removal is baked into
    `edge_map.csv`; `rematch` can.

    It needs no OSM download: `graph_nodes.csv` + `edge_geometry.parquet` already carry every edge's
    geometry and chord bearing, so the graph files stay **byte-identical** and the synthetic-flow
    banks built on them stay valid. A *fresh* rebuild would not reproduce these graphs, because OSM
    changes over time.

    The snap comes from `syntofi.utd19.detector_edge_match.match_detectors`: proximity ball, then a
    DIRECTED angle filter against the link bearing, then the closest survivor. That is deliberately a
    different and better rule than the plain nearest-edge `snap_points` used on the fresh path, which
    is direction-blind and therefore can pick the wrong carriageway of a two-way street. So a rematch **changes the assignment for surviving detectors too**, not only for the
    recovered ones — it is a recalculation, not a patch, and must be reported as one.

    `rematch` implies `link_repair`: `match_detectors` runs `link_recovery` internally to get the link
    bearing it filters on, so the repaired link is forced here too rather than left inconsistent
    between the matcher and the gates that follow it."""
    link_repair = _validate_build_args(cached=cached, osm_date=osm_date,
                                      bbox_override=bbox_override, buffer_km=buffer_km,
                                      extent_km=extent_km, link_repair=link_repair,
                                      rematch=rematch)
    cdir = city_dir(out_name or citycode)
    ts, det = extract_utd19_city(citycode, cdir)
    det = det.dropna(subset=["lat", "long"]).copy()
    det["detid"] = det["detid"].astype(str)
    ts["detid"] = ts["detid"].astype(str)
    qc: dict = {"city": citycode, "n_detectors": int(len(det)), "mode": "cached" if cached else "fresh"}
    vintage = graph_vintage(cdir, osm_date, reuses_graph=rematch or cached)
    if vintage is not None:
        qc["osm_date"] = vintage

    # ---- repair the published detector→link join before any filter consumes it ----
    # The published linkid is preserved for provenance; `linkid` becomes the one actually USED, and
    # `link_source` records which. A detector with no trustworthy link gets NaN; the filters then
    # skip it and count it unchecked, never as passing.
    det["published_linkid"] = det["linkid"]
    det["link_source"] = "published"
    det["direction_safe"] = True
    if link_repair:
        from syntofi.utd19.link_recovery import (DIRECTION_SAFE_STATUSES, LinkRecoveryConfig,
                                             USABLE_STATUSES, recover_city)
        audit = recover_city(citycode, LinkRecoveryConfig()).set_index("detid")
        det["link_source"] = det["detid"].map(audit["status"]).fillna("no_fingerprint")
        usable = det["link_source"].isin(USABLE_STATUSES)
        det["linkid"] = det["detid"].map(audit["recovered_linkid"]).where(usable)
        det["direction_safe"] = det["link_source"].isin(DIRECTION_SAFE_STATUSES)
        counts = det["link_source"].value_counts().to_dict()
        qc["link_status_counts"] = counts
        qc["n_direction_safe"] = int(det["direction_safe"].sum())
        logger.info("link repair: %s (%d direction-safe of %d)", counts,
                    int(det["direction_safe"].sum()), len(det))
    qc["link_repair"] = bool(link_repair)

    if rematch:
        # ---- re-snap from the PERSISTED graph, then the same gates as a fresh build ----
        need = ("graph_nodes.csv", "edge_geometry.parquet")
        missing = [f for f in need if not (cdir / f).is_file()]
        if missing:
            raise FileNotFoundError(f"{cdir}: rematch needs {missing} — it re-derives the snap from "
                                    "the persisted graph and cannot download one")
        from syntofi.utd19.detector_edge_match import EdgeMatchConfig, match_detectors

        nodes = pd.read_csv(cdir / "graph_nodes.csv", dtype={"osm_edge_id": str})
        qc["mode"] = "rematch"
        m = match_detectors(citycode, cdir, EdgeMatchConfig()).set_index("detid")
        # `match_detectors` reads detectors from the raw UTD19 table while `det` comes from the
        # per-city extract; reindex so a detector missing from either side is an explicit NaN
        # (→ dropped_snap below) rather than a silently shortened frame.
        mm = m.reindex(det["detid"].to_numpy())
        det = det.assign(node_idx=mm["node_idx"].to_numpy(), snap_dist=mm["dist_m"].to_numpy())
        det["node_idx"] = det["node_idx"].fillna(-1).astype(int)
        bearing_cols = ["chord_bearing_deg"] if "chord_bearing_deg" in nodes.columns else []
        det = det.merge(nodes[["node_idx", "osm_edge_id"] + bearing_cols], on="node_idx", how="left")
        qc["match_unmatched_n"] = int((det["node_idx"] < 0).sum())
        qc["match_direction_unverified_n"] = int(mm["direction_unverified"].fillna(True).sum())
        qc["match_cand_radius_m"] = EdgeMatchConfig().cand_radius_m
        qc["match_angle_max_deg"] = EdgeMatchConfig().angle_max_deg

        status = pd.Series("ok", index=det["detid"].to_numpy(), name="status")
        snap_ok = (det["node_idx"] >= 0) & (det["snap_dist"] <= SNAP_MAX_M)
        status[det.loc[~snap_ok, "detid"].to_numpy()] = "dropped_snap"
        snapped = det[snap_ok].copy()
        qc["n_snapped"] = int(len(snapped))
        qc["snap_pct"] = round(100 * len(snapped) / max(len(det), 1), 1)
        qc["snap_dist_p50_m"] = round(float(snapped["snap_dist"].median()), 1) if len(snapped) else None
        qc["snap_dist_p95_m"] = (round(float(snapped["snap_dist"].quantile(0.95)), 1)
                                 if len(snapped) else None)
        logger.info("rematched %d/%d detectors within %.0fm (median %s m)", len(snapped), len(det),
                    SNAP_MAX_M, qc["snap_dist_p50_m"])
        dir_ann = None
        if bearing_cols:
            info, points = _link_geoms(citycode)
            snapped, bqc, bear_ann = bearing_qc(snapped, info, points)
            status[bear_ann.loc[bear_ann["bearing_fail"], "detid"].to_numpy()] = "dropped_bearing"
            qc.update(bqc)
            dir_input = snapped.copy()
            dir_input.loc[~dir_input["direction_safe"].astype(bool), "linkid"] = np.nan
            kept, dqc, dir_ann = direction_risk(dir_input, nodes, info, points)
            snapped = snapped[snapped["detid"].isin(kept["detid"])].copy()
            status[dir_ann.loc[dir_ann["dir_highrisk"], "detid"].to_numpy()] = "dropped_direction"
            qc.update(dqc)
        edge_map = snapped[["detid", "osm_edge_id", "snap_dist"]].rename(
            columns={"osm_edge_id": "edge_id"})
        if write:
            # the graph is NOT rewritten, so its files keep their bytes
            edge_map.to_csv(cdir / "edge_map.csv", index=False)
    elif cached:
        missing = [f for f in ("graph_nodes.csv", "edge_map.csv") if not (cdir / f).is_file()]
        if missing:
            raise FileNotFoundError(f"{cdir}: --cached needs {missing}; build the city fresh first")
        nodes = pd.read_csv(cdir / "graph_nodes.csv", dtype={"osm_edge_id": str})
        edge_map = pd.read_csv(cdir / "edge_map.csv", dtype={"edge_id": str, "detid": str})
        qc["bearing_checked_pct"] = None      # the persisted edge_map is reused; no bearing check runs
        if "chord_bearing_deg" in nodes.columns:
            # the direction-risk gate needs only local files → applies on cached rebuilds too
            snapped = (edge_map.merge(det[["detid", "linkid", "lat", "long", "direction_safe"]],
                                      on="detid")
                       .merge(nodes[["osm_edge_id", "chord_bearing_deg"]]
                              .rename(columns={"osm_edge_id": "edge_id"}), on="edge_id"))
            info, points = _link_geoms(citycode)
            if link_repair:                      # same carriageway-safety rule as the fresh path
                snapped.loc[~snapped["direction_safe"].astype(bool), "linkid"] = np.nan
            kept, dqc, dir_ann = direction_risk(snapped, nodes, info, points)
            qc.update(dqc)
            edge_map = edge_map[edge_map["detid"].isin(kept["detid"])].copy()
        else:
            dir_ann = None
        # provenance (cached): a fresh build recorded snap/bearing drops; here a detector
        # absent from the persisted edge_map is honestly bucketed as pre-build
        status = pd.Series("ok", index=det["detid"].to_numpy(), name="status")
        status[~status.index.isin(edge_map["detid"])] = "dropped_prebuild"
        if dir_ann is not None:
            status[dir_ann.loc[dir_ann["dir_highrisk"], "detid"].to_numpy()] = "dropped_direction"
    else:
        if bbox_override is not None:
            west, south, east, north = bbox_override
            if not (west < det["long"].min() and east > det["long"].max()
                    and south < det["lat"].min() and north > det["lat"].max()):
                raise ValueError(f"bbox_override {bbox_override} does not contain the detector "
                                 f"extent — the monitored core must stay inside the study area")
        elif extent_km is not None:
            # Square domain centred on the detector extent's centroid, + a connectivity ring.
            # Containment is checked against the DOMAIN (not the padded download box): the
            # monitored core must sit inside the domain itself, not merely inside its ring.
            clat = float((det["lat"].min() + det["lat"].max()) / 2.0)
            clon = float((det["long"].min() + det["long"].max()) / 2.0)
            ring_km = DEFAULT_RING_KM if buffer_km is None else buffer_km
            domain = square_bbox(clat, clon, extent_km)
            if not (domain[0] < det["long"].min() and domain[2] > det["long"].max()
                    and domain[1] < det["lat"].min() and domain[3] > det["lat"].max()):
                raise ValueError(
                    f"a {extent_km} km domain centred on ({clat:.5f}, {clon:.5f}) does not contain "
                    f"{citycode}'s detector extent (lat {det['lat'].min():.5f}..{det['lat'].max():.5f}, "
                    f"lon {det['long'].min():.5f}..{det['long'].max():.5f}) — the monitored core must "
                    f"stay inside the domain; use a larger --extent-km")
            west, south, east, north = square_bbox(clat, clon, extent_km + 2.0 * ring_km)
            qc.update({"extent_km": extent_km, "buffer_km": ring_km,
                       "centre": [round(clat, 6), round(clon, 6)],
                       "domain_bbox": [round(float(v), 5) for v in domain]})
        else:
            if buffer_km is not None:
                pad_lat = buffer_km / 111.0
                pad_lng = buffer_km / (111.0 * np.cos(np.radians(float(det["lat"].mean()))))
                qc["buffer_km"] = buffer_km
            else:
                pad_lat = pad_lng = bbox_buffer_deg
            south, north = det["lat"].min() - pad_lat, det["lat"].max() + pad_lat
            west, east = det["long"].min() - pad_lng, det["long"].max() + pad_lng
        qc["bbox"] = [round(float(v), 5) for v in (west, south, east, north)]
        logger.info("osmnx bbox W%.4f S%.4f E%.4f N%.4f", west, south, east, north)
        nodes, edges, G, _ = build_dual_graph((west, south, east, north), osm_date=osm_date,
                                             per_city_defaults=per_city_defaults)
        if "per_city_class_defaults" in nodes.attrs:
            qc["per_city_class_defaults"] = nodes.attrs["per_city_class_defaults"]

        idx, dist = snap_points(G, nodes, det["lat"].to_numpy(), det["long"].to_numpy())
        bearing_cols = ["chord_bearing_deg"] if "chord_bearing_deg" in nodes.columns else []
        det = det.assign(node_idx=idx, snap_dist=dist).merge(
            nodes[["node_idx", "osm_edge_id"] + bearing_cols], on="node_idx", how="left")
        status = pd.Series("ok", index=det["detid"].to_numpy(), name="status")
        snap_ok = (det["node_idx"] >= 0) & (det["snap_dist"] <= SNAP_MAX_M)
        status[det.loc[~snap_ok, "detid"].to_numpy()] = "dropped_snap"
        snapped = det[snap_ok].copy()
        qc["n_snapped"] = int(len(snapped))
        qc["snap_pct"] = round(100 * len(snapped) / max(len(det), 1), 1)
        qc["snap_dist_p50_m"] = round(float(snapped["snap_dist"].median()), 1)
        qc["snap_dist_p95_m"] = round(float(snapped["snap_dist"].quantile(0.95)), 1)
        logger.info("snapped %d/%d detectors within %.0fm (median %.1fm)",
                    len(snapped), len(det), SNAP_MAX_M, snapped["snap_dist"].median())
        dir_ann = None
        if bearing_cols:
            info, points = _link_geoms(citycode)
            snapped, bqc, bear_ann = bearing_qc(snapped, info, points)
            status[bear_ann.loc[bear_ann["bearing_fail"], "detid"].to_numpy()] = "dropped_bearing"
            qc.update(bqc)
            # `direction_risk` is a carriageway decision, so it may only see links whose tier is
            # direction-safe; a tie-broken recovery could name the wrong side. Masking the linkid
            # (rather than dropping the row) keeps the detector in the ambiguity scan while making
            # its link vote abstain — the gate already treats a NaN linkid as "uncheckable".
            dir_input = snapped.copy()
            if link_repair:
                dir_input.loc[~dir_input["direction_safe"].astype(bool), "linkid"] = np.nan
            kept, dqc, dir_ann = direction_risk(dir_input, nodes, info, points)
            snapped = snapped[snapped["detid"].isin(kept["detid"])].copy()
            status[dir_ann.loc[dir_ann["dir_highrisk"], "detid"].to_numpy()] = "dropped_direction"
            qc.update(dqc)
        edge_map = snapped[["detid", "osm_edge_id", "snap_dist"]].rename(columns={"osm_edge_id": "edge_id"})
        if write:
            write_city_graph(cdir, nodes, edges)
            edge_map.to_csv(cdir / "edge_map.csv", index=False)

    # detector metadata for the aggregation: lanes covered + linkid
    # lat/long: cross-sections are geometric on the edge, so the detector's position is what the
    # grouping needs; `pos` (a distance along the LINK) plays no part in it.
    det_edge = edge_map[["detid", "edge_id"]].merge(
        det[["detid", "lanes", "linkid", "lat", "long"]], on="detid", how="left")
    det_edge["edge_id"] = det_edge["edge_id"].astype(str)

    # ONE config object for the whole label path, so the coherence diagnostic and the cross-section
    # rules cannot disagree about which label rules are being applied.
    from syntofi.utd19.cross_section import CrossSectionConfig
    xs_cfg = CrossSectionConfig()

    # flow-coherence DIAGNOSTIC (see `coherence_gate` for why it is not a filter). It records cohort
    # structure; it deletes nothing by default.
    det_edge, coh_qc = coherence_gate(ts, det_edge, drop_minority=xs_cfg.coh_drop_minority)
    qc.update(coh_qc)
    status[det_edge.loc[det_edge["coh_fail"], "detid"].to_numpy()] = "dropped_coherence"
    det_edge = det_edge[~det_edge["coh_fail"]].copy()

    osm_lanes = nodes.assign(_e=nodes["osm_edge_id"].astype(str)).set_index("_e")["num_lanes"]
    # cross-sections are geometric on the EDGE, so the aggregation needs the edge polylines and the
    # carriageway verdict — both already on disk by this point (fresh build and rematch alike).
    _eg = pd.read_parquet(cdir / "edge_geometry.parquet")
    _n2e = nodes.set_index("node_idx")["osm_edge_id"].astype(str).to_dict()
    geom = {_n2e[int(r.node_idx)]: np.asarray([[p[0], p[1]] for p in r.geometry_lonlat], dtype=float)
            for r in _eg.itertuples() if int(r.node_idx) in _n2e}
    if dir_ann is not None and "dir_ambiguous" in dir_ann.columns:
        _amb = dir_ann["dir_ambiguous"].astype("boolean").fillna(True)
        dir_unverified = set(dir_ann.loc[_amb, "detid"].astype(str))
    else:
        # no direction annotation at all ⇒ NO detector's carriageway is verified. Treating them as
        # verified would silently admit `over` sums that may pool the opposite carriageway. With
        # only `exact` admitted this affects only the recorded diagnostic, since the flag gates
        # `over` alone; it matters when `admit_over` is on.
        dir_unverified = set(det_edge["detid"].astype(str))
        logger.warning("no direction annotation — every detector counts as carriageway-unverified "
                       "(gates `over` only, which the exact-only rule already excludes)")
    convention, verdict = flow_convention_for(out_name or citycode)
    logger.info("flow convention: applying %s (measured verdict: %s)", convention, verdict)
    from syntofi.utd19.window_completeness import load as load_window
    md, agg_qc = aggregate_edge_totals(
        ts, det_edge[["detid", "edge_id", "lanes", "lat", "long"]], geom, osm_lanes, dir_unverified,
        cfg=xs_cfg, flow_convention=convention, window=load_window(cdir))
    qc.update(agg_qc)
    # The applied convention and the measured verdict are both recorded: they differ for the
    # cities that could not be decided, and a consumer must be able to exclude those without
    # re-deriving why.
    qc["flow_convention_verdict"] = verdict

    # match table: ONE row per detector, full provenance (feeds the detector-matching figure and
    # the label statistics)
    # `linkid` is the link actually USED; `published_linkid` + `link_source` preserve provenance.
    # Recording the source here stops two builds looking identical while resting on different
    # link assignments.
    match = det[["detid", "lat", "long", "linkid", "lanes",
                 "published_linkid", "link_source"]].rename(
        columns={"lanes": "lanes_covered"}).copy()
    match = match.merge(edge_map[["detid", "edge_id", "snap_dist"]], on="detid", how="left")
    if dir_ann is not None:
        dir_cols = ["detid", "opp_dist_m", "dir_contradicted", "dir_ambiguous"]
        if "bearing_diff" in dir_ann.columns:
            dir_cols.append("bearing_diff")
        match = match.merge(dir_ann[dir_cols], on="detid", how="left")
    match = match.merge(det_edge[["detid", "coherence_r"]], on="detid", how="left")
    match["osm_lanes"] = match["edge_id"].map(osm_lanes)
    match["status"] = match["detid"].map(status)
    if "dir_ambiguous" in match.columns:
        amb = (match["status"] == "ok") & match["dir_ambiguous"].fillna(False)
        match.loc[amb, "status"] = "ambiguous_kept"
    if len(match) != det["detid"].nunique():
        raise ValueError(f"match table lost detectors: {len(match)} rows vs "
                         f"{det['detid'].nunique()} detectors")
    qc["match_status_counts"] = match["status"].value_counts().to_dict()
    if write:
        match.to_parquet(cdir / "match_table.parquet", index=False)

    attrs = nodes.rename(columns={"osm_edge_id": "edge_id", "speed": "speed_limit"})[
        ["edge_id", "road_type", "num_lanes", "speed_limit", "length"]]
    attrs["edge_id"] = attrs["edge_id"].astype(str)
    md["edge_id"] = md["edge_id"].astype(str)
    md = md.merge(attrs, on="edge_id", how="left")
    md = md.sort_values(["edge_id", "time"]).reset_index(drop=True)

    qc["monitored_fraction"] = round(md["edge_id"].nunique() / len(nodes), 4)
    qc["span_days"] = int((md["time"].max() - md["time"].min()).days) + 1
    qc["time_min"], qc["time_max"] = str(md["time"].min()), str(md["time"].max())
    qc["n_segments"] = int(len(nodes))

    if write:
        md.to_parquet(cdir / "model_dataset.parquet", index=False)
        (cdir / "qc.json").write_text(json.dumps(qc, indent=2))
        logger.info("wrote %s/{model_dataset.parquet,qc.json}", cdir)
    logger.info("city %s qc: %s", citycode, qc)
    return qc


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("citycode")
    ap.add_argument("--cached", action="store_true",
                    help="reuse graph_nodes.csv + edge_map.csv (no OSM download, no bearing QC)")
    ap.add_argument("--osm-date", default=None,
                    help="Overpass attic snapshot YYYY-MM-DD (network as of that date)")
    ap.add_argument("--out-name", default=None,
                    help="output dir name under data/cities/ (default: citycode)")
    ap.add_argument("--buffer", type=float, default=BBOX_BUFFER_DEG,
                    help="bbox padding in degrees (default 0.01 ≈ 1.1 km)")
    ap.add_argument("--buffer-km", type=float, default=None,
                    help="bbox padding in km on each side of the detector extent "
                         "(0.5 builds the graph with a 500 m connectivity ring) "
                         "— overrides --buffer")
    ap.add_argument("--bbox", type=float, nargs=4, default=None, metavar=("W", "S", "E", "N"),
                    help="explicit study-area bbox (west south east north), replacing the "
                         "detector-extent+buffer box — must contain the detectors")
    ap.add_argument("--per-city-defaults", action="store_true",
                    help="estimate untagged speeds/lanes from this city's own tagged ways instead "
                         "of the global Eurocentric class table (the bank setting)")
    ap.add_argument("--extent-km", type=float, default=None,
                    help="square domain of this side length, centred on the detector extent's "
                         "centroid, with --buffer-km (default 0.5) as the ring outside it "
                         "(the synthetic-flow bank uses 20). Detectors must fit inside.")
    ap.add_argument("--link-repair", action="store_true",
                    help="repair UTD19's drift-corrupted detector→link join before the QC "
                         "gates (syntofi.utd19.link_recovery); a published link that already passes "
                         "the fingerprint is kept untouched")
    ap.add_argument("--rematch", action="store_true",
                    help="re-derive the detector->edge snap from the PERSISTED graph via "
                         "detector_edge_match (no OSM download, graph files untouched), then re-run "
                         "every gate. Implies --link-repair. Changes surviving assignments too.")
    args = ap.parse_args()
    build_city(args.citycode, cached=args.cached, osm_date=args.osm_date,
               out_name=args.out_name, bbox_buffer_deg=args.buffer,
               bbox_override=tuple(args.bbox) if args.bbox else None,
               buffer_km=args.buffer_km, extent_km=args.extent_km,
               per_city_defaults=args.per_city_defaults, link_repair=args.link_repair,
               rematch=args.rematch)
