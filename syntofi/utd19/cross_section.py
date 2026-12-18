"""Group the detectors on an OSM road segment into cross-sections (the label rules of the appendix).

Called by `syntofi.utd19.build_city` while it builds a city's labels; run standalone, it reads a built
city from `data/cities/` and writes per-city counts to `data/reports/cross_section/summary.json`.

**Geometry, not UTD19 links.** A grouping by UTD19 `linkid` and `pos` would cluster on a distance
along the **link**, not along the segment being grouped; it would never merge two per-lane links
on one carriageway; and it would inherit `linkid`'s drift in the cities where that column is
corrupted or absent. So the link is used only where it is needed, to pick the direction when a
detector is matched to a segment (`detector_edge_match`). Here every detector is projected onto
its segment, clustered by arc-length position, and its lanes are counted.

**The one thing geometry cannot settle: is a co-located pair two lanes, or one lane recorded
twice?** Two signals are needed and neither is sufficient alone:

  * **equal busy-hour mean rates** — a stretch between junctions carries no turns in or out, so two
    detectors in the same lane must see the same vehicles. Flow *correlation* cannot do this job
    (everything on a street correlates through the shared diurnal cycle), and neither can
    co-location on its own.
  * **an offset ALONG the lane** — because two adjacent lanes in balanced use also have equal flow,
    and clustering a pair into one cross-section is precisely the claim that they sit side by side.
    Adjacent lanes project to nearly the same arc length; double loops in one lane are metres apart.

The rate statistic alone has no natural cut (it runs smoothly through `dup_bias_max`), and many
equal-flow pairs sit side by side, hence both conditions (`_lane_groups`).

This matters because it decides `cov_lanes`, which is both the coverage denominator and a column of
the label. The label is a TOTAL in veh/h across the covered lanes; there is no per-lane rate and no
`× num_lanes` conversion anywhere in this path.

Coverage verdicts are exhaustive and must never be pooled:
  ``exact``  detected lanes == OSM lanes: **the only verdict that yields a label**; the detectors
             and OSM's tagging are two independent sources agreeing on the road's width;
  ``under``  fewer detected than OSM: partial coverage; reaching a total would mean assuming the
             uninstrumented lanes carry the instrumented rate;
  ``over``   more detected than OSM: a wider real cross-section (turn pockets at the stop line,
             an untagged lane) or an unresolved duplicate.

``under`` and ``over`` are both DISCARDED (`CrossSectionConfig.admit_over`).

Run:  python -m syntofi.utd19.cross_section --city madrid_2017_core
      python -m syntofi.utd19.cross_section --all
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

R_EARTH_M = 6371000.0


@dataclass(frozen=True)
class CrossSectionConfig:
    """Thresholds for the grouping."""

    #: Arc-length separation along the edge below which two lanes are one cross-section. Nearly
    #: inert: detectors on an edge are either near-co-located or far apart, so single-linkage
    #: rarely chains.
    cluster_max_sep_m: float = 10.0
    #: Relative difference of busy-hour mean flow below which two detectors MAY be one lane
    #: recorded twice. Necessary but NOT sufficient — see `dup_min_sep_m`.
    dup_bias_max: float = 0.05
    #: Arc-length separation along the edge required before similar flow supports a duplicate-lane merge.
    #: Adjacent lanes project to nearly the same arc length. Requiring at least this offset prevents
    #: balanced adjacent lanes from collapsing into one; dup_bias_max is also required.
    dup_min_sep_m: float = 1.0
    #: Shared busy timesteps required before a pair is judged at all. Below this the pair is left
    #: UNMERGED and counted in `n_undecided_pairs` — never silently merged. Low enough for the
    #: short-span cities (some cover a single day), where a higher bar would leave EVERY pair
    #: undecided and push their cross-sections to `over` by the failed collapse rather than by a
    #: wider road.
    dup_min_busy: int = 30
    #: "Busy" = pair mean above this quantile of its own shared distribution. Night-time zeros make
    #: any timestep-wise statistic degenerate (both series sit at 0, so the gap is 0 by
    #: quantisation rather than by physics).
    busy_quantile: float = 0.60
    #: Admit `over` cross-sections (detected lanes > OSM lanes) as measured totals. **False: labels
    #: come from `exact` cross-sections ONLY.**
    #:
    #: Most `over` cases have an explanation (turn pockets, untagged lanes), but `exact` is the only
    #: verdict where a second, independent source corroborates the width, and labels favour
    #: trustworthiness over coverage. The cost is reported per city (`n_edges_over_only`).
    #:
    #: Setting it True also admits `over`, with two guards that exist only for `over` (no undecided
    #: pair, no direction-unverified detector).
    admit_over: bool = False
    #: Drop a cross-section when a sufficiently observed pair has Pearson r below 0.40.
    #: This includes low positive correlations as well as negative ones. Shared daily variation
    #: can correlate unrelated detectors, so this tail rule does not identify misassignments by itself.
    #: The threshold sits just above the low tail of correlations between detectors kilometres apart.
    coh_r_tail: float = 0.40
    #: Shared timesteps required before a pair's correlation is judged at all. Below this r is not
    #: determined well enough to drop a cross-section on. 250 rather than more so that short-span
    #: cities can be checked at all (same value as `build_city.COH_MIN_OVERLAP`).
    coh_min_overlap: int = 250
    #: Drop the minority of a disagreeing cohort on the r >= 0.85 agreement graph
    #: (`build_city.coherence_gate`). **False**: see `coh_r_tail` for why r cannot carry that
    #: decision.
    coh_drop_minority: bool = False
    #: Median relative disagreement between an edge's measured cross-section TOTALS above which the
    #: edge has no defensible total. An OSM edge runs junction to junction with no turns in or out,
    #: so two cross-sections on it must carry equal totals; the label is their MEAN, which a large
    #: gap makes wrong for BOTH. This is a better instrument than correlation: it needs no null
    #: calibration because the physical constraint is exact, and it acts on the quantity the label
    #: uses. It is defined only on edges carrying two measured cross-sections, so it filters those
    #: edges and never screens a whole city.
    #:
    #: 0.50 is deliberately far out: part of the 10–50% band is honest — two loops disagree a few %
    #: by counting error, and driveways and parking entrances that osmnx's `drive` filter drops
    #: genuinely add flow mid-edge. A factor of 1.5 is not explainable that way.
    xsec_conservation_max: float = 0.50
    #: Minimum 15-min window completeness for a cell to be kept; **0.0 = report, never drop**.
    #: UTD19 cities mostly carry a 3- or 5-minute cadence, so a 15-min bin is normally 5 or 3
    #: readings, and `extract_utd19_city` averages whatever survives. Across LANES the pipeline
    #: demands every lane report before admitting a total; inside one lane's window it accepts a
    #: partial window, so the completeness is recorded on every cell (`win_complete`).
    #:
    #: Partial windows read systematically LOW in many cities, even within the same detector and
    #: the same 15-min slot of day (`syntofi.utd19.window_completeness --bias`).
    #:
    #: Kept at 0.0: a rate estimated from part of a window can still be a valid rate, so the cell is
    #: LABELLED with `win_complete` and the consumer decides. Raising this drops cells;
    #: `syntofi.utd19.window_completeness` measures the bias for choosing a value.
    min_window_completeness: float = 0.0

    def __post_init__(self) -> None:
        for name in ("cluster_max_sep_m", "dup_bias_max", "dup_min_busy", "coh_min_overlap",
                     "xsec_conservation_max"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if not -1.0 <= self.coh_r_tail <= 1.0:
            raise ValueError(f"coh_r_tail is a correlation and must lie in [-1, 1], got "
                             f"{self.coh_r_tail}")
        if self.dup_min_sep_m < 0:
            raise ValueError(f"dup_min_sep_m must be >= 0, got {self.dup_min_sep_m}")
        if self.dup_min_sep_m >= self.cluster_max_sep_m:
            raise ValueError(
                f"dup_min_sep_m ({self.dup_min_sep_m}) must be below cluster_max_sep_m "
                f"({self.cluster_max_sep_m}) — a pair separated by more than the clustering "
                f"threshold is never in one cross-section, so no merge could ever happen")
        if not 0.0 < self.busy_quantile < 1.0:
            raise ValueError(f"busy_quantile must lie in (0, 1), got {self.busy_quantile}")


def _local_xy(lat, lon, lat0_rad: float):
    """Local equirectangular metres at a SINGLE reference latitude.

    One reference latitude (not each point's own) keeps the projection conformal, so distances and
    angles are both usable (per-point latitudes shear bearings; see `build_city._link_geoms`).
    """
    return (np.radians(lon) * np.cos(lat0_rad) * R_EARTH_M, np.radians(lat) * R_EARTH_M)


def project_arclen(px: float, py: float, ex: np.ndarray, ey: np.ndarray) -> tuple[float, float]:
    """Arc length of the perpendicular projection of a point onto a polyline, and its distance.

    Perpendicular onto the SEGMENTS, never nearest-vertex: a vertex measure reports how finely the
    line was drawn, not how far away the point is.
    """
    if len(ex) < 2:
        raise ValueError("edge geometry needs at least two vertices to define an arc length")
    seg = np.hypot(np.diff(ex), np.diff(ey))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    best_d, best_s = np.inf, 0.0
    for k in range(len(ex) - 1):
        vx, vy = ex[k + 1] - ex[k], ey[k + 1] - ey[k]
        L2 = vx * vx + vy * vy
        t = 0.0 if L2 == 0.0 else float(np.clip(((px - ex[k]) * vx + (py - ey[k]) * vy) / L2,
                                                0.0, 1.0))
        qx, qy = ex[k] + t * vx, ey[k] + t * vy
        d = float(np.hypot(px - qx, py - qy))
        if d < best_d:
            best_d, best_s = d, float(cum[k] + t * np.sqrt(L2))
    return best_s, best_d


def cluster_1d(s_sorted: np.ndarray, max_sep_m: float) -> np.ndarray:
    """Single-linkage clustering of sorted 1-D positions: a new cluster wherever the gap exceeds."""
    if len(s_sorted) == 0:
        return np.empty(0, dtype=int)
    return np.concatenate([[0], np.cumsum(np.diff(s_sorted) > max_sep_m)]).astype(int)


def pair_flow_bias(sa: pd.Series, sb: pd.Series, cfg: CrossSectionConfig) -> float | None:
    """Relative difference of busy-hour MEAN flow, or None when the pair cannot be judged.

    The mean, not the timestep scatter: two detectors in one lane see the same vehicles, so what
    must agree is the level. Returning None (rather than a number) is deliberate — an unjudgeable
    pair must stay unmerged and be counted, not be given a plausible-looking value.
    """
    w = pd.concat({"a": sa, "b": sb}, axis=1, join="inner").dropna()
    if len(w) < cfg.dup_min_busy:
        return None
    mid = (w["a"] + w["b"]) / 2.0
    busy = w[mid >= mid.quantile(cfg.busy_quantile)]
    ma, mb = float(busy["a"].mean()), float(busy["b"].mean())
    if len(busy) < cfg.dup_min_busy or ma + mb <= 0.0:
        return None
    return abs(ma - mb) / ((ma + mb) / 2.0)


def contradicted_pair(detids: list[str], series: dict[str, pd.Series],
                      cfg: CrossSectionConfig) -> tuple[bool, float | None]:
    """Does any pair in this cross-section correlate WORSE than unrelated detectors ever do?

    Returns (contradicted, worst r). Two detectors on one cross-section measure the same lanes of
    the same road at the same place, so they share the demand and must correlate; a pair below
    ``coh_r_tail`` is outside the null of even 2-km-apart detectors, which means one of them is
    measuring something else.

    Deliberately a TAIL test rather than an r >= 0.85 agreement threshold, and deliberately scoped
    to a cross-section rather than to an edge: grouping by `edge_id` would conflate pairs that must
    agree with pairs at different positions along the edge, where a real flow difference is
    possible. Calibration: `CrossSectionConfig.coh_r_tail`.

    Which of the two is wrong is NOT identifiable, so the caller drops the cross-section rather than
    picking a detector — "we cannot tell which is wrong" is not "this one is wrong".
    """
    worst = None
    for i in range(len(detids)):
        for j in range(i + 1, len(detids)):
            a, b = detids[i], detids[j]
            if a not in series or b not in series:
                continue
            w = pd.concat({"a": series[a], "b": series[b]}, axis=1, join="inner").dropna()
            if len(w) < cfg.coh_min_overlap or w["a"].std() == 0 or w["b"].std() == 0:
                continue      # r not determined well enough to delete a measurement on
            r = float(w["a"].corr(w["b"]))
            if np.isnan(r):
                continue
            worst = r if worst is None else min(worst, r)
    return (worst is not None and worst < cfg.coh_r_tail), worst


def _lane_groups(detids: list[str], series: dict[str, pd.Series], s_m: dict[str, float],
                 cfg: CrossSectionConfig) -> tuple[list[list[str]], int, int]:
    """Partition co-located detectors into LANES. Union-find over the pairs.

    A pair is ONE lane only when **both** signals agree:

      * their busy-hour mean rates match (``dup_bias_max``) — the same stream seen twice;
      * they are offset ALONG the lane by at least ``dup_min_sep_m`` — the double-loop geometry.

    Equal flow alone is not enough, because two adjacent lanes in balanced use also have equal
    flow, and clustering a pair into one cross-section is precisely the statement that they sit
    side by side. Measured evidence for the split is on ``dup_min_sep_m``.

    An undecidable pair is left unmerged: that inflates `cov_lanes` toward ``over``, which (with
    only ``exact`` admitted) drops the cross-section: a visible, counted loss rather than a false
    ``exact`` carrying a double-counted lane.

    Returns (lane groups, undecidable pairs, pairs blocked from merging by the separation rule).
    """
    parent = {d: d for d in detids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    undecided = 0
    blocked = 0
    for i in range(len(detids)):
        for j in range(i + 1, len(detids)):
            a, b = detids[i], detids[j]
            if a not in series or b not in series:
                undecided += 1
                continue
            bias = pair_flow_bias(series[a], series[b], cfg)
            if bias is None:
                undecided += 1
            elif bias < cfg.dup_bias_max:
                if abs(s_m[a] - s_m[b]) < cfg.dup_min_sep_m:
                    # equal flow, but side by side: a cross-section of balanced lanes, not one
                    # lane recorded twice. Counted, because equal flow alone would have merged it.
                    blocked += 1
                    continue
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    groups: dict[str, list[str]] = {}
    for d in detids:
        groups.setdefault(find(d), []).append(d)
    return list(groups.values()), undecided, blocked


def assign_cross_sections(det_edge: pd.DataFrame, geom: dict, osm_lanes: dict,
                          series: dict, dir_unverified: set,
                          cfg: CrossSectionConfig, city: str = "") -> pd.DataFrame:
    """The grouping itself — PURE, taking data rather than paths.

    Separated from `build_cross_sections` so `build_city` can call it while it is still CREATING
    the very files the disk-loading wrapper would read. One implementation, two callers: the
    standalone tool and the label build cannot drift apart.

    Args:
      det_edge       — (detid, edge_id, lat, long, lanes) after the edge match.
      geom           — edge_id → (N,2) lon/lat vertices of that edge.
      osm_lanes      — edge_id → OSM per-direction lane count.
      series         — detid → flow series indexed by time (the conservation evidence).
      dir_unverified — detids whose carriageway was not verified by the edge match.
    """
    de = det_edge.copy()
    de["lanes"] = pd.to_numeric(de["lanes"], errors="raise").astype(float)
    bad = ~(de["lanes"] > 0)
    if bad.any():
        logger.warning("%s: dropping %d detectors with non-positive `lanes`", city, int(bad.sum()))
        de = de[~bad].copy()
    # A detector that reports nothing covers no MEASURED lane, so it cannot contribute to
    # `cov_lanes` — counting it would inflate coverage with a lane no instrument observed.
    silent = ~de["detid"].isin(series)
    if silent.any():
        logger.warning("%s: %d of %d matched detectors have no flow series — excluded from "
                       "cross-sections (they cover no measured lane)",
                       city, int(silent.sum()), len(de))
        de = de[~silent].copy()
    if de.empty:
        raise ValueError(f"{city}: no detector survived the lanes/series checks — nothing to group")

    lat0 = float(np.radians(de["lat"].mean()))
    rows, n_undecided, n_merge_blocked, n_contradicted = [], 0, 0, 0
    for edge, g in de.groupby("edge_id"):
        if edge not in geom or edge not in osm_lanes:
            logger.warning("%s: edge %s has no geometry or no OSM lane count — its %d detectors "
                           "are excluded from cross-sections", city, edge, len(g))
            continue
        P = np.asarray(geom[edge], dtype=float)
        ex, ey = _local_xy(P[:, 1], P[:, 0], lat0)
        px, py = _local_xy(g["lat"].to_numpy(float), g["long"].to_numpy(float), lat0)
        proj = [project_arclen(px[i], py[i], ex, ey) for i in range(len(g))]
        gg = g.assign(s_m=[q[0] for q in proj], perp_m=[q[1] for q in proj])
        gg = gg.sort_values("s_m", kind="mergesort").reset_index(drop=True)
        labels = cluster_1d(gg["s_m"].to_numpy(float), cfg.cluster_max_sep_m)

        nl = float(osm_lanes[edge])
        for c in np.unique(labels):
            sub = gg[labels == c]
            groups, und, blocked = _lane_groups(sub["detid"].tolist(), series,
                                                sub.set_index("detid")["s_m"].to_dict(), cfg)
            n_undecided += und
            n_merge_blocked += blocked
            lanes_of = sub.set_index("detid")["lanes"].to_dict()
            # a lane group covers the lanes ITS members cover, counted once, not once per detector
            cov = float(sum(max(lanes_of[d] for d in grp) for grp in groups))
            verdict = "exact" if cov == nl else ("under" if cov < nl else "over")
            xsec_id = f"{edge}#{int(c)}"
            unverified = int(sum(1 for d in sub["detid"] if d in dir_unverified))
            # EXACT ONLY (`cfg.admit_over` False): labels come from the cross-sections whose width a
            # second, independent source corroborates. `exact` means the detectors and OSM's
            # tagging agree on how many lanes the road has, and that agreement is the only
            # per-cross-section verification available on every edge.
            #
            # Under `admit_over=True`, `over` also counts as a complete measurement, guarded two
            # ways, because an `over` sum can fail where an
            # `exact` one cannot — an UNDECIDED pair may be an unresolved duplicate (admitting it
            # would double the total), and a DIRECTION-UNVERIFIED detector may have been matched
            # from the opposite carriageway. Both guards are `over`-only, so both disappear here.
            measured = verdict == "exact" or (cfg.admit_over and verdict == "over"
                                              and und == 0 and unverified == 0)
            # A cross-section whose own detectors correlate worse than unrelated ones ever do is
            # not measuring what it claims, whatever its coverage verdict says. Applied AFTER the
            # verdict so the coverage counts stay comparable across builds, and counted separately.
            contra, worst_r = contradicted_pair(sub["detid"].tolist(), series, cfg)
            if contra:
                n_contradicted += 1
                measured = False
            for gi, grp in enumerate(groups):
                for d in grp:
                    r = sub[sub["detid"] == d].iloc[0]
                    rows.append({
                        "city": city, "detid": d, "edge_id": edge, "xsec_id": xsec_id,
                        "lane_id": f"{xsec_id}/L{gi}", "s_m": round(float(r["s_m"]), 2),
                        "perp_m": round(float(r["perp_m"]), 2), "lanes": float(r["lanes"]),
                        "cov_lanes": cov, "osm_lanes": nl, "coverage": verdict,
                        "total_measured": measured, "n_undecided_pairs": und,
                        "n_dir_unverified": unverified,
                        "coh_contradicted": contra, "coh_worst_r": worst_r,
                        "n_lanes": len(groups), "n_det": len(sub),
                        "xsec_span_m": round(float(sub["s_m"].max() - sub["s_m"].min()), 2)})

    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError(f"{city}: no cross-section could be formed")
    out.attrs["n_undecided_pairs"] = n_undecided
    out.attrs["n_merge_blocked_by_separation"] = n_merge_blocked
    out.attrs["n_xsec_contradicted"] = n_contradicted
    xs = out.drop_duplicates("xsec_id")
    logger.info("%s: %d detectors → %d lanes in %d cross-sections on %d edges | coverage "
                "exact %d / under %d / over %d | %d admissible (%s) | %d undecidable pairs "
                "unmerged, %d merges blocked by the %.0f m separation rule",
                city, out["detid"].nunique(), out["lane_id"].nunique(), len(xs),
                out["edge_id"].nunique(), int((xs["coverage"] == "exact").sum()),
                int((xs["coverage"] == "under").sum()), int((xs["coverage"] == "over").sum()),
                int(xs["total_measured"].sum()),
                "exact + over" if cfg.admit_over else "exact only",
                n_undecided, n_merge_blocked, cfg.dup_min_sep_m)
    return out


def build_cross_sections(city: str, cfg: CrossSectionConfig | None = None) -> pd.DataFrame:
    """Disk-loading wrapper around `assign_cross_sections` for a built city."""
    from syntofi.utils.city_paths import city_dir

    if cfg is None:
        cfg = CrossSectionConfig()
    cdir = city_dir(city)
    for required in ("edge_map.csv", "detectors.parquet", "graph_nodes.csv",
                     "edge_geometry.parquet", "timeseries.parquet", "match_table.parquet"):
        if not (cdir / required).is_file():
            raise FileNotFoundError(f"{city}: {cdir / required} missing — cannot build "
                                    "cross-sections without it")

    det = pd.read_parquet(cdir / "detectors.parquet")
    det["detid"] = det["detid"].astype(str)
    em = pd.read_csv(cdir / "edge_map.csv", dtype={"detid": str, "edge_id": str})
    nodes = pd.read_csv(cdir / "graph_nodes.csv", dtype={"osm_edge_id": str})
    eg = pd.read_parquet(cdir / "edge_geometry.parquet")

    n2e = nodes.set_index("node_idx")["osm_edge_id"].astype(str).to_dict()
    osm_lanes = (nodes.assign(_e=nodes["osm_edge_id"].astype(str))
                      .set_index("_e")["num_lanes"].to_dict())
    geom = {n2e[int(r.node_idx)]: np.asarray([[p[0], p[1]] for p in r.geometry_lonlat], dtype=float)
            for r in eg.itertuples() if int(r.node_idx) in n2e}

    ts = pd.read_parquet(cdir / "timeseries.parquet", columns=["detid", "time", "flow"])
    ts["detid"] = ts["detid"].astype(str)
    series = {d: g.set_index("time")["flow"] for d, g in ts.groupby("detid")}

    mt = pd.read_parquet(cdir / "match_table.parquet", columns=["detid", "dir_ambiguous"])
    mt["detid"] = mt["detid"].astype(str)
    dir_unverified = set(mt.loc[mt["dir_ambiguous"].astype("boolean").fillna(True), "detid"])

    de = em.merge(det[["detid", "lat", "long", "lanes"]], on="detid", how="inner")
    return assign_cross_sections(de, geom, osm_lanes, series, dir_unverified, cfg, city=city)


def summarize(df: pd.DataFrame) -> dict:
    """Per-city counts, keyed so they can sit straight into `qc.json`."""
    xs = df.drop_duplicates("xsec_id")
    n_xs = len(xs)
    collapsed = int((df.groupby("lane_id")["detid"].nunique() > 1).sum())
    return {
        "n_detectors": int(df["detid"].nunique()),
        "n_lanes": int(df["lane_id"].nunique()),
        "n_cross_sections": n_xs,
        "n_edges": int(df["edge_id"].nunique()),
        "n_lanes_collapsed": collapsed,          # lanes carrying >1 detector: averaged, counted once
        "n_xsec_exact": int((xs["coverage"] == "exact").sum()),
        "n_xsec_under": int((xs["coverage"] == "under").sum()),
        "n_xsec_over": int((xs["coverage"] == "over").sum()),
        "pct_xsec_exact": round(100.0 * (xs["coverage"] == "exact").mean(), 1),
        # ADMISSIBLE = the total is measured. By default that is `exact` alone; `over` and
        # `under` are both discarded. `total_measured` carries whichever rule was configured, so
        # this stays correct when `admit_over` is on.
        "n_xsec_measured": int(xs["total_measured"].sum()),
        # what admitting `over` would add back, and how much of it the two `over`-only guards
        # would have refused — the cost of the exact-only decision, reported rather than implied
        "n_xsec_over_excluded": int((xs["coverage"] == "over").sum()),
        "n_over_would_fail_undecided": int(((xs["coverage"] == "over")
                                            & (xs["n_undecided_pairs"] > 0)).sum()),
        "n_over_would_fail_direction": int(((xs["coverage"] == "over")
                                            & (xs["n_undecided_pairs"] == 0)
                                            & (xs["n_dir_unverified"] > 0)).sum()),
        "n_edges_measured": int(xs.loc[xs["total_measured"], "edge_id"].nunique()),
        "n_edges_exact": int(xs.loc[xs["coverage"] == "exact", "edge_id"].nunique()),
        # edges that ONLY `over` cross-sections reach — exactly what the exact-only rule gives up
        "n_edges_over_only": int(
            set(xs.loc[xs["coverage"] == "over", "edge_id"])
            .difference(xs.loc[xs["coverage"] == "exact", "edge_id"]).__len__()),
        "pct_edges_measured": round(100.0 * xs.loc[xs["total_measured"], "edge_id"].nunique()
                                    / df["edge_id"].nunique(), 1),
        "n_undecided_pairs": int(df.attrs["n_undecided_pairs"]),
        "n_merge_blocked_by_separation": int(df.attrs["n_merge_blocked_by_separation"]),
        # cross-sections dropped because their own detectors correlate worse than unrelated ones
        "n_xsec_contradicted": int(df.attrs["n_xsec_contradicted"]),
        # None where no pair had enough overlap to be judged
        "coh_worst_r_p05": (round(float(xs["coh_worst_r"].quantile(0.05)), 3)
                            if xs["coh_worst_r"].notna().any() else None),
        "xsec_span_p50_m": round(float(xs["xsec_span_m"].median()), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", nargs="*", default=None, help="UTD19 city dir(s), e.g. madrid_2017_core")
    ap.add_argument("--all", action="store_true", help="every UTD19 city with a timeseries on disk")
    ap.add_argument("--sep", type=float, default=CrossSectionConfig.cluster_max_sep_m)
    ap.add_argument("--dup-bias", type=float, default=CrossSectionConfig.dup_bias_max)
    ap.add_argument("--dup-min-sep", type=float, default=CrossSectionConfig.dup_min_sep_m,
                    help="arc-length offset required before equal flow reads as ONE lane "
                         "(default 1 m; 0 merges on equal flow alone)")
    ap.add_argument("--r-tail", type=float, default=CrossSectionConfig.coh_r_tail,
                    help="drop a cross-section whose own detectors correlate below this "
                         "(default 0.40)")
    ap.add_argument("--admit-over", action="store_true",
                    help="also admit `over` cross-sections (detected lanes > OSM lanes); "
                         "a sensitivity setting, not the label rule")
    ap.add_argument("--out", default="data/reports/cross_section/summary.json")
    args = ap.parse_args()

    from syntofi.utils.rosters import built_census
    from syntofi.utils.city_paths import city_dir

    if not args.city and not args.all:
        ap.error("pass --city <dir> ... or --all")
    cities = args.city or [c for c in built_census()
                           if (city_dir(c) / "timeseries.parquet").is_file()]
    cfg = CrossSectionConfig(cluster_max_sep_m=args.sep, dup_bias_max=args.dup_bias,
                             dup_min_sep_m=args.dup_min_sep, admit_over=args.admit_over,
                             coh_r_tail=args.r_tail)

    rows, skipped = [], {}
    for city in cities:
        try:
            df = build_cross_sections(city, cfg)
        except (FileNotFoundError, ValueError) as exc:
            # Skipping one city to process the rest is legitimate; leaving no trace of it in the
            # artifact is not — a short run would then be indistinguishable from a complete one.
            logger.warning("skipping %s: %s", city, exc, exc_info=True)
            skipped[city] = str(exc)
            continue
        rows.append({"city": city, **summarize(df)})

    if not rows:
        raise SystemExit("no city produced a cross-section")
    if skipped:
        print(f"\n{len(skipped)} of {len(cities)} cities SKIPPED: {sorted(skipped)}")
    rep = pd.DataFrame(rows)
    with pd.option_context("display.width", 220, "display.max_rows", 60):
        print(rep.to_string(index=False))
    tot = rep[["n_detectors", "n_lanes", "n_cross_sections", "n_edges", "n_lanes_collapsed",
               "n_xsec_exact", "n_xsec_under", "n_xsec_over", "n_xsec_measured",
               "n_xsec_over_excluded", "n_over_would_fail_undecided",
               "n_over_would_fail_direction", "n_edges_measured", "n_edges_exact",
               "n_edges_over_only", "n_merge_blocked_by_separation"]].sum()
    print(f"\nPOOLED  {tot.to_dict()}")

    import json
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    from syntofi.provenance import provenance
    out.write_text(json.dumps({"provenance": provenance(),
                               "n_cities_requested": len(cities), "skipped": skipped,
                               "config": {k: getattr(cfg, k) for k in
                                          ("cluster_max_sep_m", "dup_bias_max", "dup_min_sep_m",
                                           "dup_min_busy", "busy_quantile", "admit_over",
                                           "coh_r_tail", "coh_min_overlap", "coh_drop_minority",
                                           "xsec_conservation_max")},
                               "cities": rep.to_dict("records")}, indent=2, default=str))
    print(f"\n→ {out}")


if __name__ == "__main__":
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("cross_section")
    main()
