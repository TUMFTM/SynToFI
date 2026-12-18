"""Pretraining split, built once per city and stored in ``data/priors/splits/<roster>/<city>.json``.

- Demand-scenario roles: a model is only judged on demand scenarios that never gave it a gradient, so
  ``episode_roles`` cuts each city's scenarios into train / validation / test (new demand on a seen road network).
- Tiles: the scored segments are a grid of disjoint tiles inside the 20 × 20 km domain (``tile_layout``).
- Evaluation reveal sets: for every validation/test scenario and k in ``eval_ks``, the exact segments revealed as
  input, stored so that every model is scored on the same (scenario, k, hidden segment) units (paired comparisons).
- Only segments with a demand zone carry demand: the largest strongly connected component (SCC) inside the
  domain plus the gateway stubs (`_scc_mask`, called the SCC below). The others are graph context only.

Run:  python -m syntofi.model.pretrain_split --roster syntofi --all-cities \
          --roleless --tile-min-segments 500 --n-val-episodes 5 --n-test-episodes 0
"""
import argparse
import functools
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.config import PretrainConfig
from syntofi.utils.rosters import pretraining

logger = logging.getLogger(__name__)


def _scc_mask(city: str, cfg: PretrainConfig) -> np.ndarray:
    """Per segment in node_idx order: True when the bank's zone_map gives it a demand zone (zone >= 0)."""
    zm = pd.read_parquet(cfg.sim_config().city_sim_dir(city) / "zone_map.parquet")
    return (zm.sort_values("node_idx")["zone"] >= 0).to_numpy()


def _domain_bbox(city: str, cfg: PretrainConfig) -> list[float]:
    """The square domain of synthetic flows from the build's qc.json (not the padded download box).

    Written by `syntofi.graph.build_world_city`; without it a city has no square domain to tile.
    """
    qc_path = cfg.city_dir(city) / "qc.json"
    if not qc_path.exists():
        raise FileNotFoundError(f"{qc_path} missing — tile scope needs the build's recorded domain")
    qc = json.loads(qc_path.read_text())
    if "domain_bbox" not in qc:
        raise ValueError(
            f"{qc_path} has no 'domain_bbox' — scope='tile' requires a square-domain build "
            f"(`build_world_city`, or `build_city --extent-km N`).")
    return [float(v) for v in qc["domain_bbox"]]


def tile_layout(domain: list[float], tile_km: float, margin_km: float) -> tuple[int, dict]:
    """Lay an n × n grid of `tile_km` tiles inside `domain`, inset by `margin_km` on every side.

    Returns (n, geometry) where geometry maps tile_id → its [lon0, lat0, lon1, lat1] box, numbered
    row-major from the SOUTH-WEST corner. The domain is a square in metres (built by
    `from_osm.square_bbox`), so splitting its degree extent into equal intervals yields tiles that
    are equal in metres too.

    The inset must tile exactly: `domain_km - 2·margin_km` has to be a whole multiple of `tile_km`
    (20 = 4×4 + 2×2 is the bank geometry). A remainder would leave an unscored strip on two sides,
    so it raises instead.
    """
    lon0, lat0, lon1, lat1 = domain
    span_lat_km = (lat1 - lat0) * 111.0
    inner_km = span_lat_km - 2.0 * margin_km
    if inner_km <= 0:
        raise ValueError(f"margin {margin_km} km leaves nothing of a {span_lat_km:.2f} km domain")
    n = int(round(inner_km / tile_km))
    if n < 1 or abs(inner_km - n * tile_km) > 0.05 * tile_km:
        raise ValueError(
            f"domain {span_lat_km:.2f} km with margin {margin_km} km leaves {inner_km:.2f} km, "
            f"which is not a whole multiple of tile_km={tile_km} (nearest is {n} tiles = "
            f"{n * tile_km} km) — pick a geometry that tiles exactly, e.g. 20 = 4×4 + 2×2")
    # margin and tile widths as fractions of the domain, applied per axis
    f_margin = margin_km / span_lat_km
    f_tile = tile_km / span_lat_km
    geometry = {}
    for row in range(n):
        for col in range(n):
            geometry[row * n + col] = [
                lon0 + (lon1 - lon0) * (f_margin + col * f_tile),
                lat0 + (lat1 - lat0) * (f_margin + row * f_tile),
                lon0 + (lon1 - lon0) * (f_margin + (col + 1) * f_tile),
                lat0 + (lat1 - lat0) * (f_margin + (row + 1) * f_tile),
            ]
    return n, geometry


def _tile_ring(tile_id: int, n: int) -> str:
    """Where a tile sits in the grid — 'corner', 'edge' or 'interior'.

    Stored so reports can break pooled share-nMAE down by ring: the tiling covers suburban corners as
    well as the urban core, and per-ring numbers show that composition.
    """
    row, col = divmod(tile_id, n)
    on_lat_edge = row in (0, n - 1)
    on_lon_edge = col in (0, n - 1)
    if on_lat_edge and on_lon_edge:
        return "corner"
    return "edge" if (on_lat_edge or on_lon_edge) else "interior"


def _tile_assignment(nodes: pd.DataFrame, city: str,
                     cfg: PretrainConfig) -> tuple[np.ndarray, np.ndarray, dict]:
    """Assign every node a tile_id (-1 = margin or outside the domain).

    Returns (tile_of, in_domain, meta). `in_domain` limits the reveal pool: the graph extends
    `buffer_km` beyond the domain (a connectivity ring that keeps interchange ramps whole), and that
    ring is never revealed, supervised or scored; it gives static features only.
    """
    domain = _domain_bbox(city, cfg)
    n, geometry = tile_layout(domain, cfg.tile_km, cfg.tile_margin_km)
    lon = nodes["lon"].to_numpy()
    lat = nodes["lat"].to_numpy()
    in_domain = ((lon >= domain[0]) & (lon <= domain[2])
                 & (lat >= domain[1]) & (lat <= domain[3]))
    tile_of = np.full(len(nodes), -1, dtype=np.int64)
    for tid, (x0, y0, x1, y1) in geometry.items():
        # half-open on the upper edge so tiles are disjoint and a segment lands in exactly one
        inside = (lon >= x0) & (lon < x1) & (lat >= y0) & (lat < y1)
        if (tile_of[inside] != -1).any():
            raise RuntimeError(f"{city}: tile {tid} overlaps an already-assigned tile — layout bug")
        tile_of[inside] = tid
    meta = {"domain_bbox": domain, "tile_km": cfg.tile_km, "tile_margin_km": cfg.tile_margin_km,
            "n_tiles_per_side": n, "n_in_domain": int(in_domain.sum()),
            "n_outside_domain_ring": int((~in_domain).sum()),
            "tile_geometry": {str(k): [round(v, 5) for v in b]
                              for k, b in geometry.items()}}
    return tile_of, in_domain, meta


def episode_roles(n_eps: int, cfg: PretrainConfig) -> tuple[list[int], list[int], list[int]]:
    """(train, val, test) demand-scenario indices for one city: test = the last `n_test_episodes`,
    val = the `n_val_episodes` before them, train = the rest."""
    n_heldout = cfg.n_val_episodes + cfg.n_test_episodes
    if n_eps <= n_heldout:
        raise ValueError(f"{n_eps} episodes cannot supply {n_heldout} held-out ones")
    return (list(range(n_eps - n_heldout)),
            list(range(n_eps - n_heldout, n_eps - cfg.n_test_episodes)),
            list(range(n_eps - cfg.n_test_episodes, n_eps)))


def build_impute_split(city: str, cfg: PretrainConfig) -> dict:
    """Build and store the split; deterministic in (bank, graph, seed, tile geometry)."""
    nodes = pd.read_csv(cfg.city_dir(city) / "graph_nodes.csv",
                        usecols=["node_idx", "road_type", "lon", "lat"]).sort_values("node_idx")
    scc = _scc_mask(city, cfg)
    if len(nodes) != len(scc):
        raise ValueError(f"{city}: graph_nodes {len(nodes)} != zone_map {len(scc)}")
    meta = pd.read_parquet(cfg.sim_config().city_sim_dir(city) / "episodes.parquet")
    n_eps = int(meta["episode"].nunique())
    try:
        train_eps, val_eps, test_eps = episode_roles(n_eps, cfg)
    except ValueError as exc:
        raise ValueError(f"{city}: {exc}") from exc

    tile_of, in_domain, tile_meta = _tile_assignment(nodes, city, cfg)
    in_tile = tile_of >= 0
    # per-tile scored counts decide which tiles survive; count over SCC only, since a
    # non-SCC segment carries no demand and is never scoreable anyway
    counts = {tid: int(((tile_of == tid) & scc).sum())
              for tid in range(tile_meta["n_tiles_per_side"] ** 2)}
    kept = sorted(t for t, c in counts.items() if c >= cfg.tile_min_segments)
    dropped = sorted(t for t in counts if t not in set(kept))
    scored = scc & in_tile & np.isin(tile_of, kept)
    tile_meta.update({
        "tile_min_segments": cfg.tile_min_segments,
        "tile_segment_counts": {str(t): counts[t] for t in sorted(counts)},
        "tiles_kept": kept, "tiles_dropped": dropped,
        "tile_ring": {str(t): _tile_ring(t, tile_meta["n_tiles_per_side"]) for t in kept},
        "reveal_from_margin": True,
    })
    cnt = np.array(sorted(counts.values()))
    logger.info("%s: %d×%d tiling of %.1f km tiles (margin %.1f km) — per-tile scored segments "
                "min/median/max %d/%d/%d; kept %d, dropped %d at threshold %d",
                city, tile_meta["n_tiles_per_side"], tile_meta["n_tiles_per_side"],
                cfg.tile_km, cfg.tile_margin_km, cnt.min(), int(np.median(cnt)), cnt.max(),
                len(kept), len(dropped), cfg.tile_min_segments)
    if cfg.tile_min_segments == 0:
        logger.warning("%s: tile_min_segments=0 — every tile kept, including sparse outer "
                       "ones. Read the histogram above and set an explicit threshold before "
                       "training (the paper uses 500).", city)
    if not kept:
        raise ValueError(f"{city}: no tile reaches {cfg.tile_min_segments} scored segments — "
                         f"counts {sorted(counts.values())}")

    scored_ids = nodes["node_idx"].to_numpy()[scored]

    # Reveal pool: the whole domain, margin included, not only the scored tiles, because real
    # detectors also sit outside the area being estimated and a detector a few hops beyond a tile
    # still informs it. Margin segments can be revealed but are never scored. The connectivity ring
    # outside the domain is graph context only.
    revealable = nodes["node_idx"].to_numpy()[scc & in_domain]
    reveal_sets: dict[str, list[int]] = {}
    for ep in val_eps + test_eps:
        for k in cfg.eval_ks:
            r = np.random.default_rng([cfg.seed, 7, ep, int(round(k * 1e4))])
            # k is a fraction of the revealable network (k % detector coverage), so the
            # denominator is the domain, not the scored tiles
            n_rev = max(1, int(round(k * len(revealable))))
            if n_rev > len(revealable):
                raise ValueError(f"{city}: k={k} needs {n_rev} reveals but the pool holds "
                                 f"{len(revealable)}")
            reveal_sets[f"{ep}:{k}"] = sorted(
                int(x) for x in r.choice(revealable, size=n_rev, replace=False))

    split = {
        "protocol": "demand-scenario roles, scored tiles and persisted reveal sets",
        "city": city, "seed": cfg.seed, "scope": cfg.scope, "n_segments": int(len(nodes)),
        "n_scc": int(scc.sum()), "eval_ks": list(cfg.eval_ks),
        "role": None, "reserve_episodes": [],
        "train_episodes": train_eps, "val_episodes": val_eps, "test_episodes": test_eps,
        "reveal_sets": reveal_sets,
    }
    split["scored_segments"] = sorted(int(x) for x in scored_ids)
    split.update(tile_meta)
    # tile_id per scored segment, for patch selection and per-ring reporting
    split["tile_of_scored"] = {int(nid): int(tile_of[nid]) for nid in scored_ids}
    cfg.splits_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.splits_dir / f"{city}.json"
    out.write_text(json.dumps(split, indent=1))
    logger.info("%s: reveal-k split (%s) → %s | episodes train %d / val %d / test %d | "
                "SCC %d, scored %d, %d reveal sets", city, cfg.scope, out, len(train_eps),
                len(val_eps), len(test_eps), split["n_scc"], len(scored_ids), len(reveal_sets))
    return split


@functools.lru_cache(maxsize=64)
def _parse_split(path: Path, mtime: float) -> dict:
    """Parse one split file. Keyed by (path, mtime) so a rebuilt split is never served stale.

    A split file can be several megabytes, so repeated loads in one process parse it once.
    """
    return json.loads(path.read_text())


def load_impute_split(city: str, cfg: PretrainConfig) -> dict:
    """Load the stored split: the only source of demand-scenario roles and reveal sets."""
    path = cfg.splits_dir / f"{city}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run `python -m syntofi.model.pretrain_split --roster "
                                f"{cfg.roster} --city {city}` once (the split is persisted, never re-rolled)")
    split = _parse_split(path, path.stat().st_mtime)
    if split["scope"] != cfg.scope:
        raise ValueError(f"{path}: split scope {split['scope']!r} != cfg.scope {cfg.scope!r}")
    return split


def scored_mask(split: dict, scc: np.ndarray) -> np.ndarray:
    """Which segments may be supervised and scored: the split's tile set (SCC only)."""
    m = np.zeros(len(scc), dtype=bool)
    m[np.array(split["scored_segments"], dtype=np.int64)] = True
    if (m & ~scc).any():
        raise ValueError("split scored_segments contain non-SCC nodes — split/bank mismatch")
    return m


def reveal_set(split: dict, ep: int, k: float) -> np.ndarray:
    return np.array(split["reveal_sets"][f"{ep}:{k}"], dtype=np.int64)


def roster_cities(roster: str, city: str | None, all_cities: bool) -> list[str]:
    """The cities to split: the whole roster, or one city that must belong to it."""
    members = pretraining(roster)
    if all_cities == (city is not None):
        raise ValueError("pass exactly one of --city and --all-cities")
    if all_cities:
        return members
    if city not in members:
        raise ValueError(f"{city} is not in pretraining roster {roster!r} (configs/rosters.json)")
    return [city]


if __name__ == "__main__":
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("pretrain_split")
    ap = argparse.ArgumentParser()
    ap.add_argument("--roster", required=True,
                    help="pretraining roster name (configs/rosters.json); splits go to data/priors/splits/<roster>/")
    ap.add_argument("--city", default=None, help="one city of the roster")
    ap.add_argument("--all-cities", action="store_true", help="every city of the roster")
    ap.add_argument("--scope", default="tile", choices=("tile",),
                    help="the only scope")
    ap.add_argument("--tile-km", type=float, default=4.0, help="scored tile side (km)")
    ap.add_argument("--tile-margin-km", type=float, default=2.0,
                    help="inset from the domain edge, kept unscored (km)")
    ap.add_argument("--tile-min-segments", type=int, default=0,
                    help="drop tiles with fewer scored SCC segments than this "
                         "(0 = keep all and just report the histogram)")
    ap.add_argument("--n-val-episodes", type=int, default=None,
                    help="demand scenarios reserved for validation (default 1). Test scenarios are the "
                         "last n_test_episodes and every reveal set is seeded on (seed, 7, scenario, k), "
                         "so changing this leaves the test split and its reveal sets unchanged.")
    ap.add_argument("--n-test-episodes", type=int, default=None,
                    help="demand scenarios reserved for test (default 2); 0 for a prior whose only "
                         "held-out data are validation scenarios.")
    ap.add_argument("--roleless", action="store_true",
                    help="no effect; names the only layout (every city trains and holds out its own "
                         "validation scenarios), which the paper's job lines state explicitly")
    args = ap.parse_args()

    over = {}
    if args.n_val_episodes is not None:
        over["n_val_episodes"] = args.n_val_episodes
    if args.n_test_episodes is not None:
        over["n_test_episodes"] = args.n_test_episodes
    cities = roster_cities(args.roster, args.city, args.all_cities)

    for city in cities:
        build_impute_split(city, PretrainConfig(
            city=city, scope=args.scope, roster=args.roster,
            tile_km=args.tile_km, tile_margin_km=args.tile_margin_km,
            tile_min_segments=args.tile_min_segments, **over))
