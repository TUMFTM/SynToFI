"""Match each UTD19 detector to a directed OSM road segment (the detector-matching rules of the appendix).

Used by `syntofi.utd19.build_city --rematch`; run standalone, it prints per-city match quality and
(`--all`) writes `data/reports/utd19_match_summary.json`.

**Why nearest-segment is not enough.** `from_osm.snap_points` takes the OSM segment nearest the
detector point. But the dual graph is **directed**: a two-way street carries two segments lying on
*identical geometry*, so distance cannot separate them, and the nearest segment can label the
opposite carriageway.

**The missing signal is the link's direction**, trustworthy once `syntofi.utd19.link_recovery`
has repaired the detector→link join. The angle between a detector's link and a
candidate edge is cleanly bimodal — one mode near 0° (correct carriageway), one near 180° (wrong
one) — with few detectors in between.

**The match, three steps.** Same shape as the link matcher: proximity proposes, a second signal
filters, proximity breaks ties.

  1. candidates — every OSM edge whose body is within ``EDGE_CAND_RADIUS_M`` of the detector;
  2. angle filter — keep those whose chord bearing is within ``EDGE_ANGLE_MAX_DEG`` of the LINK's
     directed bearing. The link is used for direction and nothing else;
  3. tie-break — smallest perpendicular distance among the survivors.

A detector with no usable link skips step 2. With exactly one candidate there is nothing to
disambiguate, so it is matched outright; with more than one the closest is taken and flagged
``direction_unverified``, so a consumer that cares about direction can drop it instead of trusting a
coin flip. The flag is recorded in `qc.json` and the match table, so the carriageway uncertainty
stays visible.

Labels group the matched detectors into cross-sections in `syntofi.utd19.cross_section`.

Run:  python -m syntofi.utd19.detector_edge_match --city madrid
      python -m syntofi.utd19.detector_edge_match --all
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.graph.geometry import angular_diff_deg, local_xy

from syntofi.utd19.link_recovery import (
    _DETECTOR_CITYCODE,
    USABLE_STATUSES,
    LinkRecoveryConfig,
    _densify,
    _point_polyline_dist,
    recover_city,
)

logger = logging.getLogger(__name__)

UTD19 = Path("data/UTD19")
#: `--all` writes the pooled match rate here, so the reported number has an artifact behind it.
SUMMARY_OUT = Path("data/reports/utd19_match_summary.json")


@dataclass(frozen=True)
class EdgeMatchConfig:
    """Thresholds for the detector→edge match."""

    #: Candidate radius: well above the distance from a detector to the road segment it sits on,
    #: while keeping the candidate set small.
    cand_radius_m: float = 20.0
    #: Directed angle gate between the link and a candidate edge. The angle is bimodal at ~0° and
    #: ~180°, so any cut in 45–90° separates the two carriageways.
    angle_max_deg: float = 60.0
    #: Densification step for the candidate index — a long straight OSM edge has few vertices, so a
    #: vertex-only KD-tree would miss edges whose BODY passes next to the detector.
    densify_step_m: float = 5.0

    def __post_init__(self) -> None:
        for name in ("cand_radius_m", "angle_max_deg", "densify_step_m"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.angle_max_deg >= 180.0:
            raise ValueError("angle_max_deg must be < 180 — at 180 the gate admits the opposite "
                             "carriageway, which is the error this match exists to prevent")


_local_xy = local_xy   # shared with the LargeST station matching via syntofi/graph/geometry


@dataclass
class _EdgeIndex:
    """OSM edges in local metres: a densified KD-tree for candidates, plus geometry and bearing."""

    tree: object
    owner: np.ndarray
    geom: dict[int, tuple[np.ndarray, np.ndarray]]
    bearing: dict[int, float]
    edge_id: dict[int, str]

    @classmethod
    def build(cls, city_dir: Path, lat0_rad: float, cfg: EdgeMatchConfig) -> "_EdgeIndex":
        from scipy.spatial import cKDTree

        nodes = pd.read_csv(city_dir / "graph_nodes.csv", dtype={"osm_edge_id": str})
        eg = pd.read_parquet(city_dir / "edge_geometry.parquet")
        if "chord_bearing_deg" not in nodes.columns:
            raise ValueError(f"{city_dir} has no chord_bearing_deg — the angle filter cannot run; "
                             "rebuild the city graph")
        bearing = nodes.set_index("node_idx")["chord_bearing_deg"].to_dict()
        edge_id = nodes.set_index("node_idx")["osm_edge_id"].astype(str).to_dict()

        pts, own, geom = [], [], {}
        for r in eg.itertuples():
            P = np.asarray([[p[0], p[1]] for p in r.geometry_lonlat], dtype=float)
            ex, ey = _local_xy(P[:, 1], P[:, 0], lat0_rad)
            geom[int(r.node_idx)] = (ex, ey)
            d = _densify(ex, ey, cfg.densify_step_m)
            pts.append(d)
            own.append(np.full(len(d), int(r.node_idx), dtype=np.int64))
        return cls(tree=cKDTree(np.vstack(pts)), owner=np.concatenate(own), geom=geom,
                   bearing=bearing, edge_id=edge_id)


def load_detectors(citycode: str) -> pd.DataFrame:
    """`detectors_public.csv` rows for one city, with coordinates; `detid` as a string."""
    det = pd.read_csv(UTD19 / "detectors_public.csv")
    det = det[det["citycode"] == _DETECTOR_CITYCODE.get(citycode, citycode)].copy()
    if det.empty:
        raise ValueError(f"no detectors_public.csv rows for city '{citycode}'")
    det = det.dropna(subset=["lat", "long"]).copy()
    det["detid"] = det["detid"].astype(str)
    return det


def match_detectors(citycode: str, city_dir: Path, cfg: EdgeMatchConfig) -> pd.DataFrame:
    """One row per detector: the chosen edge and the evidence for it.

    `build_city` takes `node_idx`, `dist_m` and `direction_unverified`; the grouping that forms
    labels comes from `syntofi.utd19.cross_section`.
    """
    det = load_detectors(citycode)
    audit = recover_city(citycode, LinkRecoveryConfig()).set_index("detid")
    lat0 = float(np.radians(det["lat"].mean()))
    idx = _EdgeIndex.build(city_dir, lat0, cfg)

    dx, dy = _local_xy(det["lat"].to_numpy(), det["long"].to_numpy(), lat0)
    rows = []
    for i, r in enumerate(det.itertuples()):
        # absent from the audit when `link_recovery` dropped a detid that UTD19 reuses: no link
        a = audit.loc[r.detid] if r.detid in audit.index else None
        has_link = (a is not None and a["status"] in USABLE_STATUSES
                    and pd.notna(a["link_bearing_deg"]))
        link_id = int(a["recovered_linkid"]) if (a is not None
                                                 and pd.notna(a["recovered_linkid"])) else None

        # step 1 — candidates by proximity
        near = set(idx.owner[idx.tree.query_ball_point([dx[i], dy[i]], cfg.cand_radius_m)])
        dists = {c: _point_polyline_dist(dx[i], dy[i], *idx.geom[c]) for c in near}
        rec = {"detid": r.detid, "linkid": link_id, "n_cand": len(dists),
               "edge_id": None, "node_idx": None, "dist_m": np.nan, "angle_deg": np.nan,
               "direction_unverified": True, "reason": None}
        if not dists:
            rec["reason"] = f"no OSM edge within {cfg.cand_radius_m:.0f} m"
            rows.append(rec)
            continue

        if has_link:
            # step 2 — angle filter against the LINK's directed bearing (direction only)
            lb = float(a["link_bearing_deg"])
            keep = {c: d for c, d in dists.items()
                    if angular_diff_deg(idx.bearing[c], lb) <= cfg.angle_max_deg}
            if not keep:
                best = min(dists, key=dists.get)
                rec["reason"] = (
                    f"all {len(dists)} nearby edges disagree with the link direction by more than "
                    f"{cfg.angle_max_deg:.0f}° (closest is "
                    f"{angular_diff_deg(idx.bearing[best], lb):.0f}° off) — likely a one-way street "
                    "digitised against travel, or a wrong link")
                rows.append(rec)
                continue
            chosen = min(keep, key=keep.get)          # step 3 — closest survivor
            rec["angle_deg"] = round(angular_diff_deg(idx.bearing[chosen], lb), 1)
            rec["direction_unverified"] = False
            rec["n_cand_after_angle"] = len(keep)
        else:
            # no link ⇒ no direction evidence. One candidate is unambiguous; more is a coin flip.
            chosen = min(dists, key=dists.get)
            rec["direction_unverified"] = len(dists) > 1
            rec["n_cand_after_angle"] = len(dists)
            if len(dists) > 1:
                rec["reason"] = (f"no link, so direction is unverified; {len(dists)} candidate "
                                 "edges and the closest was taken")

        rec["node_idx"] = int(chosen)
        rec["edge_id"] = idx.edge_id[int(chosen)]
        rec["dist_m"] = round(float(dists[chosen]), 2)
        rows.append(rec)

    out = pd.DataFrame(rows)
    out["citycode"] = citycode
    matched = out["edge_id"].notna()
    logger.info("%s: matched %d/%d detectors (%.1f%%), %d direction-unverified",
                citycode, int(matched.sum()), len(out), 100 * matched.mean(),
                int(out.loc[matched, "direction_unverified"].sum()))
    return out


def summarize(m: pd.DataFrame) -> dict:
    """Match quality for one city. Counts as well as percentages, so cities can be pooled."""
    matched = m["edge_id"].notna()
    out = {
        "n_detectors": int(len(m)),
        "n_matched": int(matched.sum()),
        "pct_matched": round(100 * float(matched.mean()), 1),
        "n_direction_unverified": int(m.loc[matched, "direction_unverified"].sum()),
        "pct_direction_unverified": round(
            100 * float(m.loc[matched, "direction_unverified"].mean()), 1),
        "n_edges": int(m.loc[matched, "edge_id"].nunique()),
        "dist_p50_m": round(float(m.loc[matched, "dist_m"].median()), 2),
        "dist_p95_m": round(float(m.loc[matched, "dist_m"].quantile(0.95)), 2),
        "dist_max_m": round(float(m.loc[matched, "dist_m"].max()), 2),
        "angle_p50_deg": (round(float(m.loc[matched, "angle_deg"].median()), 1)
                          if m.loc[matched, "angle_deg"].notna().any() else np.nan),
        # Why a detector got no edge. The two causes need different fixes: nothing within the
        # radius is a geometry or graph-extent problem, while everything failing the angle gate
        # means the link and the OSM way disagree about which way the traffic goes.
        "n_unmatched_no_edge_in_radius": int((~matched & (m["n_cand"] == 0)).sum()),
        "n_unmatched_all_angles_rejected": int((~matched & (m["n_cand"] > 0)).sum()),
        # How hard the candidate radius is binding. If detectors pile up against the ceiling, the
        # radius is choosing matches rather than merely bounding the search.
        "n_matched_within_1m_of_radius": int(
            (matched & (m["dist_m"] > EdgeMatchConfig.cand_radius_m - 1.0)).sum()),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", nargs="*", default=None, help="UTD19 citycode(s)")
    ap.add_argument("--all", action="store_true",
                    help="every UTD19 city, with a persisted corpus summary")
    ap.add_argument("--city-dir", default=None,
                    help="data/cities/<dir> (default: resolved from the UTD19 census)")
    ap.add_argument("--radius", type=float, default=EdgeMatchConfig.cand_radius_m)
    ap.add_argument("--angle", type=float, default=EdgeMatchConfig.angle_max_deg)
    ap.add_argument("--out", default=str(SUMMARY_OUT))
    args = ap.parse_args()
    if not args.city and not args.all:
        ap.error("pass --city <codes> or --all")

    cfg = EdgeMatchConfig(cand_radius_m=args.radius, angle_max_deg=args.angle)

    if not args.all:
        for c in args.city:
            cdir = Path(args.city_dir) if args.city_dir else _resolve_city_dir(c)
            m = match_detectors(c, cdir, cfg)
            print(f"\n## {c}\n")
            for k, v in summarize(m).items():
                print(f"  {k:<32} {v}")
        return

    from syntofi.provenance import provenance
    from syntofi.utils.rosters import built_census
    from syntofi.utils.city_paths import city_dir

    rows, failed = [], {}
    dists, angles = [], []
    cities = built_census()
    for city in cities:
        code = city.replace("_core", "").rsplit("_", 1)[0]
        try:
            m = match_detectors(code, city_dir(city), cfg)
            rows.append({"city": city, **summarize(m)})
            ok = m["edge_id"].notna()
            dists.append(m.loc[ok, "dist_m"].to_numpy(dtype=float))
            angles.append(m.loc[ok, "angle_deg"].dropna().to_numpy(dtype=float))
        except (FileNotFoundError, ValueError, KeyError) as exc:
            logger.error("%s failed: %s", city, exc, exc_info=True)
            failed[city] = str(exc)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(cities)} cities failed: {failed}")

    df = pd.DataFrame(rows)
    n_det, n_matched = int(df["n_detectors"].sum()), int(df["n_matched"].sum())
    # Over every matched detector in the corpus, not an average of per-city medians — a mean of
    # medians is neither a mean nor a median, and it lets a 16-detector city move the headline.
    all_d, all_a = np.concatenate(dists), np.concatenate(angles)
    pooled = {
        "n_cities": int(len(df)),
        "n_detectors": n_det,
        "n_matched": n_matched,
        "pct_matched": round(100.0 * n_matched / n_det, 2),
        "pct_direction_unverified": round(
            100.0 * float(df["n_direction_unverified"].sum()) / max(n_matched, 1), 2),
        "dist_p50_m": round(float(np.median(all_d)), 2),
        "dist_p95_m": round(float(np.quantile(all_d, 0.95)), 2),
        "dist_max_m": round(float(all_d.max()), 2),
        "angle_p50_deg": round(float(np.median(all_a)), 2),
        "n_angle_checked": int(len(all_a)),
        "n_unmatched_no_edge_in_radius": int(df["n_unmatched_no_edge_in_radius"].sum()),
        "n_unmatched_all_angles_rejected": int(df["n_unmatched_all_angles_rejected"].sum()),
        "n_matched_within_1m_of_radius": int(df["n_matched_within_1m_of_radius"].sum()),
    }
    df = df.sort_values("pct_matched")
    print(f"\n## Detector → OSM edge match — {pooled['n_cities']} cities\n")
    show = ["city", "n_detectors", "pct_matched", "pct_direction_unverified", "dist_p50_m",
            "angle_p50_deg", "n_edges"]
    df["city"] = df["city"].str.replace("_core", "", regex=False)
    with pd.option_context("display.width", 200, "display.max_rows", 60):
        print(df[show].to_string(index=False))
    print(f"\nPOOLED  {pooled['n_matched']:,} of {pooled['n_detectors']:,} detectors matched "
          f"({pooled['pct_matched']}%) · {pooled['pct_direction_unverified']}% "
          f"direction-unverified · snap p50 {pooled['dist_p50_m']} m / p95 "
          f"{pooled['dist_p95_m']} m / max {pooled['dist_max_m']} m · link-vs-edge angle p50 "
          f"{pooled['angle_p50_deg']}° over {pooled['n_angle_checked']:,} checked")
    print(f"        unmatched: {pooled['n_unmatched_no_edge_in_radius']} with no edge inside "
          f"{cfg.cand_radius_m:.0f} m, {pooled['n_unmatched_all_angles_rejected']} where every "
          f"candidate failed the {cfg.angle_max_deg:.0f}° gate · "
          f"{pooled['n_matched_within_1m_of_radius']} matched within 1 m of the radius")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"provenance": provenance(),
                               "config": {k: getattr(cfg, k) for k in
                                          ("cand_radius_m", "angle_max_deg", "densify_step_m")},
                               "pooled": pooled,
                               "cities": df.to_dict("records")}, indent=2, default=str))
    print(f"\n→ {out}")


def _resolve_city_dir(citycode: str) -> Path:
    """data/cities/<city>_<year>_core for a UTD19 citycode, via the UTD19 census."""
    from syntofi.utils.rosters import census

    hits = [c for c in census() if c.startswith(f"{citycode}_")]
    if not hits:
        raise ValueError(f"no UTD19 city directory for citycode '{citycode}' — pass --city-dir")
    from syntofi.utils.city_paths import city_dir
    return city_dir(hits[0])


if __name__ == "__main__":
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("detector_edge_match")
    main()
