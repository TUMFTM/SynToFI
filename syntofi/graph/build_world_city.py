"""Build the OSM dual graph of a city over a square (or given rectangular) study area, without detector data.

- Used for the 100 pretraining cities (20 km × 20 km) and the LargeST districts; UTD19 cities are
  built from their detectors by ``syntofi.utd19.build_city``.
- centre (lat, lon) + extent_km → osmnx dual graph → ``data/cities/.../<city>/``
  ``graph_nodes.csv``, ``graph_edges.csv``, ``edge_geometry.parquet``, ``qc.json``.
- Two nested boxes: ``domain_bbox`` (the ``extent_km`` square) holds the demand zones, the gateway
  cordon and the pretraining tiles (``pretrain_split --scope tile`` reads it). ``bbox`` (the OSM
  download box) adds a ``buffer_km`` ring that reconnects interchange ramps to the routable network;
  it carries routed flow but no trip ends and is never scored.
- No detector or label files are written: these cities carry synthetic flows only.
- Run: ``python -m syntofi.graph.build_world_city porto_20km --lat 41.1579 --lon -8.6291 --extent-km 20``.
"""
import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from syntofi.graph.from_osm import (_LANES, _SPEED_KMH, bbox_area_km2, build_dual_graph, grow_bbox,
                                square_bbox, write_city_graph)

logger = logging.getLogger(__name__)

DEFAULT_BUFFER_KM = 0.5    # connectivity ring outside the domain
# Warn below this share of segments in the largest SCC. A sizeable non-SCC share is normal for an
# OSM drive network (cul-de-sacs, gated streets, one-way systems); 0.60 lies below every UTD19 graph,
# so it flags only a genuinely anomalous study area.
SCC_WARN_FRAC = 0.60


def city_dir(city: str) -> Path:
    """Output dir for a city being BUILT — always the grouped layout (syntofi.utils.city_paths)."""
    from syntofi.utils.city_paths import new_city_dir
    return new_city_dir(city)


def _scc_fraction(n_nodes: int, edges: pd.DataFrame) -> float:
    """Share of segments in the largest strongly connected component.

    A low value means the study area is severed (a bbox over water, a bad centre, or a network
    that only connects through roads outside the box) — the single most useful one-number sanity
    check on a fresh build. Inlined so that `syntofi/graph` does not import `syntofi.synthetic`.
    """
    if n_nodes == 0:
        raise ValueError("empty graph — cannot compute an SCC fraction")
    a = coo_matrix((np.ones(len(edges)),
                    (edges["source_node_idx"].to_numpy(), edges["target_node_idx"].to_numpy())),
                   shape=(n_nodes, n_nodes))
    _, labels = connected_components(a.tocsr(), directed=True, connection="strong")
    return float(np.bincount(labels).max() / n_nodes)


def _tag_coverage(nodes: pd.DataFrame, applied: dict | None = None) -> dict:
    """PROXY tag-coverage stats: share of segments whose speed / lanes differ from the class default.

    `build_dual_graph` has already substituted per-class defaults for untagged ways, so the raw OSM
    tag presence is no longer recoverable here. A segment whose value differs from its class default
    was certainly tagged; one that matches may have been tagged with the default value. So these are
    LOWER BOUNDS on real coverage — good for ranking candidate cities against each other, not a
    measurement of OSM completeness.

    `applied` = the per-city class table actually substituted (`per_city_class_defaults`), when
    imputation was on. It MUST be used: comparing against the global table instead would count every
    imputed segment as "tagged" and report near-100 % coverage for a barely-mapped city.
    """
    speed_tbl = (applied or {}).get("speed_kmh", {})
    lanes_tbl = (applied or {}).get("lanes", {})
    dflt_speed = nodes["road_type"].map(
        lambda rt: speed_tbl.get(rt, _SPEED_KMH.get(rt, 40.0)) / 3.6)
    dflt_lanes = nodes["road_type"].map(lambda rt: lanes_tbl.get(rt, _LANES.get(rt, 1)))
    return {
        "speed_tagged_pct_lowerbound": round(
            100.0 * float((~np.isclose(nodes["speed"], dflt_speed)).mean()), 1),
        "lanes_tagged_pct_lowerbound": round(
            100.0 * float((nodes["num_lanes"] != dflt_lanes).mean()), 1),
        "road_class_mix_pct": {k: round(100.0 * v, 1) for k, v in
                               nodes["road_type"].value_counts(normalize=True).head(8).items()},
    }


def build_world_city(name: str, lat: float, lon: float, extent_km: float,
                     buffer_km: float = DEFAULT_BUFFER_KM, osm_date: str | None = None,
                     per_city_defaults: bool = False, domain_bbox=None) -> dict:
    """Build one detector-free city, write it under ``data/cities/`` and return its qc dict.

    `osm_date=None` (the bank default) fetches CURRENT OSM; pass YYYY-MM-DD for an attic
    snapshot. `extent_km` is the demand domain; `buffer_km` is the connectivity ring outside it.
    `per_city_defaults=True` estimates untagged speeds/lanes from this city's own tagged ways
    instead of the global Eurocentric table (that table fits poorly outside western Europe, and speed
    is the travel-time weight that drives all routing).

    `domain_bbox` (west, south, east, north) builds a RECTANGULAR domain instead of the
    `extent_km` square, for a study area whose shape is set by an external sensor network rather
    than chosen by us — the LargeST Caltrans districts. The square path derives its download box
    directly from the centre, so `_20km` builds do not depend on this option.
    """
    if domain_bbox is not None:
        domain = tuple(float(v) for v in domain_bbox)
        west, south, east, north = grow_bbox(domain, buffer_km)
        area_km2 = bbox_area_km2(domain)
    else:
        domain = square_bbox(lat, lon, extent_km)
        west, south, east, north = square_bbox(lat, lon, extent_km + 2.0 * buffer_km)
        area_km2 = extent_km ** 2
    cdir = city_dir(name)

    qc: dict = {"city": name, "mode": "world", "centre": [round(lat, 6), round(lon, 6)],
                "extent_km": extent_km, "buffer_km": buffer_km,
                "domain_bbox": [round(float(v), 5) for v in domain],
                "bbox": [round(float(v), 5) for v in (west, south, east, north)],
                "domain_area_km2": round(area_km2, 1),
                "osm_date": osm_date or "current",
                "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    logger.info("%s: domain %.0f km2 (%s); osmnx bbox W%.4f S%.4f E%.4f N%.4f "
                "(+%.1f km ring), vintage %s", name, area_km2,
                "rectangular" if domain_bbox is not None else f"{extent_km:.1f} km square",
                west, south, east, north, buffer_km, qc["osm_date"])

    nodes, edges, _G, _ = build_dual_graph((west, south, east, north), osm_date=osm_date,
                                           per_city_defaults=per_city_defaults)
    if "per_city_class_defaults" in nodes.attrs:
        qc["per_city_class_defaults"] = nodes.attrs["per_city_class_defaults"]
    if len(nodes) == 0:
        raise ValueError(f"{name}: OSM returned no drivable segments for bbox "
                         f"{(west, south, east, north)} — check the centre coordinates")

    n_in_domain = int(((nodes["lon"] >= domain[0]) & (nodes["lon"] <= domain[2])
                       & (nodes["lat"] >= domain[1]) & (nodes["lat"] <= domain[3])).sum())
    qc["n_segments"] = int(len(nodes))
    qc["n_segments_in_domain"] = n_in_domain
    qc["n_turns"] = int(len(edges))
    qc["n_junctions"] = int(edges["osm_junction_id"].nunique()) if len(edges) else 0
    if len(edges):
        # Share of distinct JUNCTIONS that are signalised. It varies widely between cities, mostly
        # with OSM tagging effort rather than reality, so a low value flags poor tagging, not a fact
        # about the city. Junction-weighted, not turn-weighted: a big junction has more turns, which
        # would otherwise inflate the share.
        jt = edges.drop_duplicates("osm_junction_id")["osm_junction_type"]
        qc["signalised_junction_pct"] = round(100.0 * float((jt == "traffic_light").mean()), 1)
    else:
        qc["signalised_junction_pct"] = 0.0
    qc["scc_frac"] = round(_scc_fraction(len(nodes), edges), 4)
    qc["segments_per_km2_domain"] = round(n_in_domain / area_km2, 1)
    qc.update(_tag_coverage(nodes, qc.get("per_city_class_defaults")))

    if qc["scc_frac"] < SCC_WARN_FRAC:
        logger.warning("%s: only %.1f%% of segments are in the largest SCC — the study area may be "
                       "severed (water, a bad centre, or connectivity only outside the box). "
                       "Review before generating a bank.", name, 100 * qc["scc_frac"])

    write_city_graph(cdir, nodes, edges)
    (cdir / "qc.json").write_text(json.dumps(qc, indent=2))
    logger.info("wrote %s/{graph_nodes.csv,graph_edges.csv,edge_geometry.parquet,qc.json}", cdir)
    logger.info("world city %s qc: %s", name, {k: v for k, v in qc.items()
                                               if k != "road_class_mix_pct"})
    return qc


if __name__ == "__main__":
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("build_world_city")
    ap = argparse.ArgumentParser(description="dual graph for a city with no detector data")
    ap.add_argument("name", help="output dir name under data/cities/ (e.g. porto_20km)")
    ap.add_argument("--lat", type=float, required=True, help="domain centre latitude")
    ap.add_argument("--lon", type=float, required=True, help="domain centre longitude")
    ap.add_argument("--extent-km", type=float, required=True,
                    help="side length of the demand-domain square in km (the pretraining cities use 20)")
    ap.add_argument("--buffer-km", type=float, default=DEFAULT_BUFFER_KM,
                    help=f"connectivity ring outside the domain (default {DEFAULT_BUFFER_KM}: "
                         "recaptures interchange ramps into the routable SCC)")
    ap.add_argument("--osm-date", default=None,
                    help="Overpass attic snapshot YYYY-MM-DD; omit for CURRENT OSM (the bank default)")
    ap.add_argument("--per-city-defaults", action="store_true",
                    help="estimate untagged speeds/lanes from this city's own tagged ways instead "
                         "of the global Eurocentric class table (the bank setting)")
    args = ap.parse_args()
    build_world_city(args.name, args.lat, args.lon, args.extent_km,
                     buffer_km=args.buffer_km, osm_date=args.osm_date,
                     per_city_defaults=args.per_city_defaults)
