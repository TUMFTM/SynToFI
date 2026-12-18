"""What the car-drivable-lane rule changes, measured per city. Writes audit reports and logs; graph files are read-only.

`num_lanes` is derived from OSM's ``lanes`` tag, which counts every marked vehicular lane —
**including bus/PSV lanes a car may not use** (see `syntofi.graph.from_osm.non_car_lanes`). It is the
denominator of the cross-section coverage verdict, and an `under` verdict is DISCARDED, so an
inflated lane count costs labels outright.

The audit compares lane-count rules against `graph_nodes.csv` and measures their effect on
cross-section coverage per city.

**How the OSM vintage is recovered.** A fresh download cannot reproduce a stored graph without
its `osm_date`: re-querying Overpass returns TODAY's network. The osmnx HTTP cache, however, holds
the original responses *with their full tag set*. This module replays them and **verifies** the
replay before trusting it: a
response is used only if it reproduces the city's `osm_edge_id` set completely and agrees with the
stored `num_lanes` on at least `--min-agreement` of edges. A city with no verifying response is
reported as such, never silently approximated.

Run:  python -m syntofi.utd19.lane_audit                 # every built census city → data/reports/lane_audit.json
      python -m syntofi.utd19.lane_audit --city madrid_2017_core
"""
import argparse
import json
import logging
import warnings
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/cache/osmnx")
OUT_PATH = Path("data/reports/lane_audit.json")

#: Extra way tags to keep when replaying: the ones that reveal a non-car lane. osmnx only
#: materialises a column for a tag it was told to keep, so a default download carries none of
#: these.
LANE_TAGS = [
    "lanes:forward", "lanes:backward", "lanes:psv", "lanes:bus",
    "lanes:psv:forward", "lanes:psv:backward", "lanes:bus:forward", "lanes:bus:backward",
    "lanes:both_ways", "bus:lanes", "psv:lanes", "vehicle:lanes", "motor_vehicle:lanes",
    "bicycle:lanes", "cycleway:lanes", "busway", "busway:left", "busway:right", "busway:both",
]


def _cache_bboxes() -> pd.DataFrame:
    """(tag, w, e, s, n, ways) for every cached Overpass response that contains ways."""
    rows = []
    for f in sorted(CACHE_DIR.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            # a truncated cache entry is skipped, not fatal — but it is named in the log so a
            # city that then finds no candidate can be traced back to it.
            logger.warning("unreadable cache entry %s — skipped", f.name, exc_info=True)
            continue
        lat = [e["lat"] for e in d.get("elements", ()) if e.get("type") == "node"]
        lon = [e["lon"] for e in d.get("elements", ()) if e.get("type") == "node"]
        ways = sum(1 for e in d.get("elements", ()) if e.get("type") == "way")
        if lat and ways:
            rows.append({"tag": f.name, "w": min(lon), "e": max(lon),
                         "s": min(lat), "n": max(lat), "ways": ways})
    # the columns are named so an empty cache gives an empty frame every city finds no candidate in
    return pd.DataFrame(rows, columns=["tag", "w", "e", "s", "n", "ways"])


def candidate_attempts(city: str, cache: pd.DataFrame) -> list[list[str]]:
    """Cached responses to try replaying for `city`, best first; [] if none overlaps it.

    Smallest containing response first — the tightest bbox that still covers the city is the one
    the build actually used, and the cheapest to replay. If none of them verifies, the graph may
    have come from a bbox no single cached response covers, so the UNION of everything that
    overlaps comes last.
    """
    from syntofi.utils.city_paths import city_dir

    nodes = pd.read_csv(city_dir(city) / "graph_nodes.csv", usecols=["lon", "lat"])
    w, e, s, n = nodes["lon"].min(), nodes["lon"].max(), nodes["lat"].min(), nodes["lat"].max()
    contains = cache[(cache["w"] <= w) & (cache["e"] >= e) & (cache["s"] <= s) & (cache["n"] >= n)]
    overlaps = cache[(cache["w"] <= e) & (cache["e"] >= w) & (cache["s"] <= n) & (cache["n"] >= s)]
    attempts = [[t] for t in contains.sort_values("ways")["tag"]]
    if len(overlaps) > 1:
        attempts.append(list(overlaps.sort_values("ways")["tag"]))
    return attempts


def replay(cache_files: list[Path]) -> pd.DataFrame:
    """The edge GeoDataFrame osmnx would have produced from these cached response(s).

    Several responses are merged exactly as osmnx merges the parts of one paged download, which
    is how a city whose graph came from a bbox no SINGLE cached response covers can still be
    reconstructed — the union of the overlapping ones does cover it.
    """
    import osmnx as ox
    from osmnx import graph as oxg

    ox.settings.cache_folder = str(CACHE_DIR)
    ox.settings.useful_tags_way = sorted(set(ox.settings.useful_tags_way) | set(LANE_TAGS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        G = oxg._create_graph([json.loads(f.read_text()) for f in cache_files], bidirectional=False)
        G = ox.simplify_graph(G)
        G = ox.distance.add_edge_lengths(G)
        G = ox.project_graph(G)
        ge = ox.graph_to_gdfs(G, nodes=False).reset_index()
    ge["osm_edge_id"] = [f"{u}-{v}-{k}" for u, v, k in zip(ge["u"], ge["v"], ge["key"])]
    return ge


def _tags_of(row, cols: list[str]) -> dict:
    return {c: row[c] for c in cols if c in row.index and not _isna(row[c])}


def _isna(v) -> bool:
    if isinstance(v, list):
        return False
    return bool(pd.isna(v))


def corrected_lanes(ge: pd.DataFrame, class_lanes: dict[str, int] | None = None) -> pd.DataFrame:
    """Per edge: the stored rule's lane count, the corrected one, and why they differ.

    `class_lanes` reproduces a build that used `per_city_class_defaults` for untagged ways. It
    changes only the FALLBACK, never a way that carries a `lanes` tag, so trying both variants
    costs nothing but tells the verify gate which one a city was built with.
    """
    from syntofi.graph.from_osm import _first, _parse_lanes, non_car_lanes

    tag_cols = [c for c in ge.columns if c in LANE_TAGS or c in ("lanes", "highway")]
    cur, fixed, deduct, halfup = [], [], [], []
    for _, r in ge.iterrows():
        tags = _tags_of(r, tag_cols)
        ow = bool(_first(r.get("oneway")))
        rev = bool(_first(r.get("reversed")))
        # NB the replayed frame keeps OSM's colon spelling; the live build renames these to
        # `lanes_forward`/`lanes_backward` before `_dual_from_gdfs` sees them. Reading the wrong
        # name here silently drops the directional tag and the verify gate then rejects the city.
        dir_lanes = r.get("lanes:backward") if rev else r.get("lanes:forward")
        dir_lanes = None if _isna(dir_lanes) else dir_lanes
        n_cur = _parse_lanes(r.get("lanes"), r.get("highway"), oneway=ow, dir_lanes=dir_lanes,
                             class_lanes=class_lanes)
        n_new = _parse_lanes(r.get("lanes"), r.get("highway"), oneway=ow, dir_lanes=dir_lanes,
                             class_lanes=class_lanes, tags=tags, reverse=rev)
        cur.append(n_cur)
        fixed.append(n_new)
        deduct.append(non_car_lanes(tags, oneway=ow, reverse=rev))
        # how much of the change is the two-way half-up rounding rather than a non-car lane
        total = None if dir_lanes is not None else _num(r.get("lanes"))
        halfup.append(1 if (total is not None and not ow and total % 2 == 1) else 0)
    out = ge[["osm_edge_id"]].copy()
    out["lanes_cur"] = cur
    out["lanes_fixed"] = fixed
    out["deduct_noncar"] = deduct
    out["deduct_rounding"] = halfup
    return out


def _num(v):
    """`v` as a float, or None when absent or non-numeric (e.g. "2;3"): such a tag has no parity."""
    from syntofi.graph.from_osm import _first
    v = _first(v)
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def verify(city: str, lanes: pd.DataFrame, min_agreement: float) -> tuple[bool, dict]:
    """Does this replay actually reproduce the city's stored graph? Gate before trusting it.

    Two conditions, both necessary: the replay must cover EVERY stored edge (a partial bbox would
    silently leave part of the city on the uncorrected rule), and its reconstruction of the CURRENT rule
    must agree with the stored `num_lanes` — that is what proves the response is the same vintage
    rather than merely the same place.
    """
    from syntofi.utils.city_paths import city_dir

    stored = pd.read_csv(city_dir(city) / "graph_nodes.csv", usecols=["osm_edge_id", "num_lanes"])
    m = stored.merge(lanes.drop_duplicates("osm_edge_id"), on="osm_edge_id", how="left")
    covered = float(m["lanes_cur"].notna().mean())
    both = m.dropna(subset=["lanes_cur"])
    agree = float((both["num_lanes"] == both["lanes_cur"]).mean()) if len(both) else 0.0
    ok = bool(covered == 1.0 and agree >= min_agreement)
    return ok, {"edge_coverage": round(covered, 4), "lane_agreement": round(agree, 4)}


def audit_city(city: str, cache: pd.DataFrame, min_agreement: float) -> dict:
    """Impact of the corrected rule on one city — replay, verify, re-score coverage verdicts."""
    from syntofi.graph.from_osm import per_city_class_defaults
    from syntofi.utd19.cross_section import build_cross_sections
    from syntofi.utils.city_paths import city_dir

    attempts = candidate_attempts(city, cache)
    if not attempts:
        return {"city": city, "status": "no_cached_response",
                "note": "the OSM vintage of this graph is not recoverable from the osmnx cache"}

    stats: dict = {}
    for tags in attempts:
        ge = replay([CACHE_DIR / t for t in tags])
        # A build may have used per-city class lane defaults for untagged ways; that changes only
        # the fallback, so trying both variants identifies which without risking a wrong match.
        variants = {"global": None, "per_city": per_city_class_defaults(ge)[1]}
        best = None
        for name, cl in variants.items():
            lanes = corrected_lanes(ge, class_lanes=cl).drop_duplicates("osm_edge_id")
            ok, st = verify(city, lanes, min_agreement)
            if best is None or st["lane_agreement"] > best[2]["lane_agreement"]:
                best = (ok, lanes, st, name)
        ok, lanes, stats, variant = best
        label = tags[0][:8] if len(tags) == 1 else f"union[{len(tags)}]"
        logger.info("%s: candidate %s (%s defaults) — coverage %.3f, lane agreement %.4f%s",
                    city, label, variant, stats["edge_coverage"], stats["lane_agreement"],
                    "" if ok else "  (rejected)")
        if ok:
            tag, stats = label, {**stats, "lane_defaults": variant}
            break
    else:
        return {"city": city, "status": "no_verifying_response", **stats}

    fix = dict(zip(lanes["osm_edge_id"], lanes["lanes_fixed"]))

    xs = build_cross_sections(city).drop_duplicates("xsec_id").copy()
    # `verify()` guarantees the replayed response covers every stored edge. Scoring raises
    # on an uncovered edge: filling a hole with the stored `osm_lanes`
    # would silently UNDERSTATE `rescued`/`lost` while looking complete.
    xs["osm_new"] = xs["edge_id"].map(fix)
    uncovered = xs[xs["osm_new"].isna()]
    if len(uncovered):
        raise ValueError(
            f"{city}: {len(uncovered)} cross-section edges are absent from the verified Overpass "
            f"replay (e.g. {sorted(uncovered['edge_id'])[:3]}) — verify() should have made that "
            f"impossible, so the replay and the stored graph disagree about which edges exist")
    verdict = lambda cov, osm: "exact" if cov == osm else ("over" if cov > osm else "under")
    now = [verdict(c, o) for c, o in zip(xs["cov_lanes"], xs["osm_lanes"])]
    new = [verdict(c, o) for c, o in zip(xs["cov_lanes"], xs["osm_new"])]
    now, new = pd.Series(now, index=xs.index), pd.Series(new, index=xs.index)

    det_edges = set(pd.read_parquet(city_dir(city) / "match_table.parquet")["edge_id"])
    on_det = lanes[lanes["osm_edge_id"].isin(det_edges)]
    return {
        "city": city, "status": "ok", "cache_tag": tag, **stats,
        "n_edges": int(len(lanes)),
        "n_edges_changed": int((lanes["lanes_fixed"] < lanes["lanes_cur"]).sum()),
        "n_detector_edges": int(len(on_det)),
        "n_detector_edges_changed": int((on_det["lanes_fixed"] < on_det["lanes_cur"]).sum()),
        "deduct_noncar_edges": int((lanes["deduct_noncar"] > 0).sum()),
        "deduct_rounding_edges": int((lanes["deduct_rounding"] > 0).sum()),
        "n_xsec": int(len(xs)),
        "measured_now": int((now != "under").sum()),
        "measured_new": int((new != "under").sum()),
        "rescued": int(((now == "under") & (new != "under")).sum()),
        "lost": int(((now != "under") & (new == "under")).sum()),
    }


def main() -> None:
    from syntofi.utils.rosters import built_census

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", nargs="*", default=None, help="default: every census city with a directory")
    ap.add_argument("--min-agreement", type=float, default=0.99,
                    help="reject a cached response agreeing with stored num_lanes on less than this")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    cache = _cache_bboxes()
    logger.info("cached Overpass responses with ways: %d", len(cache))

    results, failed = [], {}
    for c in args.city or built_census():
        try:
            r = audit_city(c, cache, args.min_agreement)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            # batch degradation: one city must not sink the run, but the run cannot look clean
            logger.error("%s FAILED: %s", c, exc, exc_info=True)
            failed[c] = str(exc)
            continue
        results.append(r)
        if r["status"] == "ok":
            logger.info("%s: %d/%d detector edges change, cross-sections %d -> %d (+%d, -%d)",
                        c, r["n_detector_edges_changed"], r["n_detector_edges"],
                        r["measured_now"], r["measured_new"], r["rescued"], r["lost"])
        else:
            logger.warning("%s: %s", c, r["status"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"results": results, "failed": failed}, indent=2))
    logger.info("audit -> %s (%d cities)", args.out, len(results))
    ok = [r for r in results if r["status"] == "ok"]
    if ok:
        tot_now = sum(r["measured_now"] for r in ok)
        tot_new = sum(r["measured_new"] for r in ok)
        logger.info("POOLED over %d verifiable cities: measured cross-sections %d -> %d (%+.1f%%)",
                    len(ok), tot_now, tot_new, 100 * (tot_new - tot_now) / max(tot_now, 1))
    if failed:
        raise SystemExit(f"{len(failed)} cities failed: {failed}")


if __name__ == "__main__":
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("lane_audit")
    main()
