"""Match LargeST freeway detectors (Caltrans stations) onto dual-graph road segments, direction-aware.

* Used by `build_sd`: `match_stations` assigns each station a segment, `collapse` merges stations that
  share a segment into one canonical node. Serves the data description of the LargeST comparison.

**Why not `from_osm.snap_points`.** It is nearest-segment and direction-blind, so it can put a
detector on the wrong carriageway, and a divided freeway, where the two directions sit a few tens of
metres apart, is the worst case for it. PeMS gives a direction signal UTD19 lacks — every station is
labelled with the carriageway it measures — so the direction check reduces to one angle comparison.

**But `Direction ∈ {N,S,E,W}` is Caltrans route SIGNING, not a local heading.** I-80 is signed E/W but
runs NE/SW, and NNW through the East Bay; a 60° gate against `W → 270°` therefore rejects stations whose
road truly heads 340°. `direction_ref="chain"` replaces the letter with a heading measured off the
station chain (see `_chain_bearings`); both paper districts are built with it. `"cardinal"` remains
the default.

**Shared segments, the reason this module has a second half.** Many stations share a segment with
another station, because freeway segments can run for kilometres. A dual-graph segment runs junction
to junction, so two mainline stations on one segment have no ramp between them and measure the same
stream. They are **collapsed into one canonical node and averaged** (each PeMS mainline station
already reports the total across its carriageway, so summing would double-count), gated by a
conservation test: if the stations on a segment disagree by more than `conservation_max`, no single
total exists and the segment is **dropped**. A large gap over a long
segment means the graph is missing a junction — a graph defect, counted and reported, never averaged away.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.graph.geometry import angular_diff_deg, densify, local_xy, point_polyline_dist

logger = logging.getLogger(__name__)

#: A station's cardinal Direction as a bearing. PeMS records travel direction, and
#: `chord_bearing_deg` is the segment's direction of travel, so these are directly comparable.
DIR_BEARING = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}
#: Freeway classes a Caltrans mainline station can sit on. California state routes are frequently
#: tagged `trunk` rather than `motorway`, so both are admitted with their ramps.
FREEWAY_CLASSES = ("motorway", "motorway_link", "trunk", "trunk_link")


@dataclass(frozen=True)
class StationMatchConfig:
    """Parameters for one matching run."""

    #: Candidate radius. It catches the bulk of stations, so the widening below is the logged
    #: exception rather than the norm (`qc_pems.json` records the snap-distance quantiles).
    cand_radius_m: float = 20.0
    #: Second pass for stations with no candidate at `cand_radius_m`. Logged per station: a station
    #: needing 80 m is telling us something about the graph, so it must not vanish into an average.
    cand_radius_wide_m: float = 80.0
    #: Directed angle gate, mirroring `EdgeMatchConfig.angle_max_deg`. Must stay < 180: at 180 the
    #: gate admits the opposite carriageway, which is the error this module exists to prevent.
    angle_max_deg: float = 60.0
    #: A Mainline station prefers a non-link segment over a ramp within this extra distance —
    #: interchange geometry routinely pulls a ramp closer to the station than the mainline it meters.
    mainline_pref_m: float = 15.0
    densify_step_m: float = 5.0
    #: Median relative spread `(max-min)/mean` above which a shared segment is dropped. The same
    #: value as the UTD19 cross-section threshold (`CrossSectionConfig.xsec_conservation_max`).
    conservation_max: float = 0.50
    #: Where the expected heading comes from. `"cardinal"` reads it off the signed letter (see
    #: `DIR_BEARING`); `"chain"` measures it from the station chain (see `_chain_bearings`).
    #: Both paper districts (SD, GBA) pass `--direction-ref chain`, recorded in their `qc_pems.json`.
    direction_ref: str = "cardinal"
    #: Chain neighbours per station: enough to average out one mis-placed station without
    #: reaching around a curve.
    chain_k: int = 4
    #: Minimum separation for a chain neighbour, and the guard the construction turns on. The
    #: nearest same-`Fwy` station is routinely co-located or across the median, and the vector to it
    #: is then noise rather than the road's heading.
    chain_min_sep_m: float = 200.0

    def __post_init__(self) -> None:
        if not 0.0 < self.angle_max_deg < 180.0:
            raise ValueError("angle_max_deg must be in (0, 180) — at 180 the gate admits the "
                             "opposite carriageway, which is the error this match prevents")
        if self.cand_radius_wide_m < self.cand_radius_m:
            raise ValueError("cand_radius_wide_m must be >= cand_radius_m")
        if self.direction_ref not in ("cardinal", "chain"):
            raise ValueError(f"direction_ref must be 'cardinal' or 'chain', got {self.direction_ref!r}")
        if self.chain_k < 2:
            raise ValueError("chain_k must be >= 2 — a single neighbour defines an axis but averages "
                             "nothing, which is the failure the min-separation guard exists to catch")
        if self.chain_min_sep_m <= 0.0:
            raise ValueError("chain_min_sep_m must be > 0 — without it the chain reads co-located "
                             "and cross-median stations as the road's heading")


@dataclass
class _SegmentIndex:
    """Freeway segments in local metres: a densified KD-tree, plus geometry, bearing and class."""

    tree: object
    owner: np.ndarray
    geom: dict[int, tuple[np.ndarray, np.ndarray]]
    bearing: dict[int, float]
    edge_id: dict[int, str]
    road_type: dict[int, str]

    @classmethod
    def build(cls, city_dir: Path, lat0_rad: float, cfg: StationMatchConfig) -> "_SegmentIndex":
        from scipy.spatial import cKDTree

        nodes = pd.read_csv(city_dir / "graph_nodes.csv", dtype={"osm_edge_id": str})
        if "chord_bearing_deg" not in nodes.columns:
            raise ValueError(f"{city_dir} has no chord_bearing_deg — the angle filter cannot run; "
                             "rebuild the city graph")
        fw = nodes[nodes["road_type"].isin(FREEWAY_CLASSES)]
        if fw.empty:
            raise ValueError(f"{city_dir}: no freeway-class segments — wrong city or wrong graph")
        geo = pd.read_parquet(city_dir / "edge_geometry.parquet").set_index("node_idx")

        pts, own, geom = [], [], {}
        for ni in fw["node_idx"].to_numpy(int):
            ll = np.vstack([np.asarray(p, dtype=float) for p in geo.at[ni, "geometry_lonlat"]])
            ex, ey = local_xy(ll[:, 1], ll[:, 0], lat0_rad)
            geom[int(ni)] = (ex, ey)
            d = densify(ex, ey, cfg.densify_step_m)
            pts.append(d)
            own.append(np.full(len(d), int(ni), dtype=np.int64))
        logger.info("segment index: %d freeway segments of %d total", len(fw), len(nodes))
        return cls(tree=cKDTree(np.vstack(pts)), owner=np.concatenate(own), geom=geom,
                   bearing=fw.set_index("node_idx")["chord_bearing_deg"].to_dict(),
                   edge_id=fw.set_index("node_idx")["osm_edge_id"].astype(str).to_dict(),
                   road_type=fw.set_index("node_idx")["road_type"].to_dict())

    def candidates(self, px: float, py: float, radius_m: float) -> dict[int, float]:
        """Segment node_idx → perpendicular distance, for every segment BODY within `radius_m`."""
        hits = self.tree.query_ball_point([px, py], r=radius_m)
        return {int(c): point_polyline_dist(px, py, *self.geom[int(c)])
                for c in np.unique(self.owner[hits])} if hits else {}


def _choose(cands: dict[int, float], target_deg: float, idx: _SegmentIndex,
            cfg: StationMatchConfig) -> tuple[int | None, str]:
    """Apply the direction gate, then mainline preference, then nearest. Returns (node_idx, reason)."""
    ok = {c: d for c, d in cands.items()
          if angular_diff_deg(float(idx.bearing[c]), target_deg) <= cfg.angle_max_deg}
    if not ok:
        return None, (f"all {len(cands)} candidates rejected by the {cfg.angle_max_deg:.0f}deg "
                      "direction gate — likely the opposite carriageway or a mis-tagged one-way")
    nearest = min(ok, key=ok.get)
    if not idx.road_type[nearest].endswith("_link"):
        return nearest, "ok"
    # A Mainline station on a ramp is usually interchange geometry pulling the ramp closer than the
    # mainline it meters. Prefer a non-link segment that is only marginally further away.
    main = {c: d for c, d in ok.items()
            if not idx.road_type[c].endswith("_link") and d <= ok[nearest] + cfg.mainline_pref_m}
    if main:
        return min(main, key=main.get), "ok_mainline_preferred"
    return nearest, "ok_on_ramp"


def _chain_bearings(stations: pd.DataFrame, sx: np.ndarray, sy: np.ndarray,
                    cfg: StationMatchConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Travel bearing per station, measured off the chain of stations on its own carriageway.

    `Fwy` carries route **and** direction (`I5-N`), so one `Fwy` group is one carriageway, and its
    members trace the road. **Geometry gives the axis, the letter gives the
    sign:** the principal axis of the `chain_k` nearest members at least `chain_min_sep_m` away
    (SVD), folded onto whichever half-plane the cardinal letter indicates.

    The min-separation guard is the load-bearing part. The nearest same-`Fwy` station is often
    co-located or across the median, so the vector to it measures noise rather than the road.

    Returns `(bearing_deg, n_neighbours, aniso)`. `bearing_deg` is NaN where the axis is undefined
    (a `Fwy` group too small to supply two neighbours); the caller falls back to the letter and says
    so. `aniso` is the SVD ratio `s1/s0` — 0 is a perfectly straight chain, and it is recorded as a
    diagnostic rather than gated on.
    """
    if "Fwy" not in stations.columns:
        raise ValueError("direction_ref='chain' needs the `Fwy` column (route+direction, e.g. "
                         "'I5-N') to know which stations share a carriageway")
    n = len(stations)
    bearing = np.full(n, np.nan)
    n_used = np.zeros(n, dtype=int)
    aniso = np.full(n, np.nan)
    cardinal = stations["Direction"].map(DIR_BEARING).to_numpy(float)

    for _, pos in pd.Series(np.arange(n)).groupby(stations["Fwy"].to_numpy()):
        g = pos.to_numpy()
        gx, gy = sx[g], sy[g]
        for k, i in enumerate(g):
            d = np.hypot(gx - gx[k], gy - gy[k])
            far = np.flatnonzero(d >= cfg.chain_min_sep_m)
            if len(far) < 2:
                continue
            near = far[np.argsort(d[far])[:cfg.chain_k]]
            pts = np.column_stack([np.append(gx[near], gx[k]), np.append(gy[near], gy[k])])
            s, vt = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)[1:]
            axis = float(np.degrees(np.arctan2(vt[0, 0], vt[0, 1])) % 360.0)
            if angular_diff_deg(axis, cardinal[i]) > 90.0:      # fold onto the signed half-plane
                axis = (axis + 180.0) % 360.0
            bearing[i], n_used[i] = axis, len(near)
            aniso[i] = float(s[1] / s[0]) if s[0] > 0 else np.nan
    return bearing, n_used, aniso


def match_stations(stations: pd.DataFrame, city_dir: Path,
                   cfg: StationMatchConfig | None = None) -> pd.DataFrame:
    """One row per station: which segment it sits on, and every piece of evidence for that choice.

    `stations` needs `ID`, `Lat`, `Lng`, `Direction`, and optionally `Fwy` / `Lanes` / `Type`, i.e.
    exactly LargeST's `ca_meta.csv`. Never returns a partial result: a station that cannot be matched
    is returned with `node_idx = NA` and a prose `reason`, never silently dropped.
    """
    if cfg is None:
        cfg = StationMatchConfig()
    bad = set(stations["Direction"]) - set(DIR_BEARING)
    if bad:
        raise ValueError(f"unknown Direction values {sorted(bad)} — expected {sorted(DIR_BEARING)}")

    lat0 = float(np.radians(stations["Lat"].mean()))
    idx = _SegmentIndex.build(city_dir, lat0, cfg)
    sx, sy = local_xy(stations["Lat"].to_numpy(float), stations["Lng"].to_numpy(float), lat0)
    chain, chain_n, chain_aniso = (_chain_bearings(stations, sx, sy, cfg)
                                   if cfg.direction_ref == "chain"
                                   else (np.full(len(stations), np.nan),
                                         np.zeros(len(stations), dtype=int),
                                         np.full(len(stations), np.nan)))

    rows = []
    for i, st in enumerate(stations.itertuples()):
        if np.isnan(chain[i]):
            # Either the cardinal reference was asked for, or the chain could not be measured for
            # this station. The second case is a fallback and is labelled as one, never silent.
            target = DIR_BEARING[st.Direction]
            dir_ref = "cardinal" if cfg.direction_ref == "cardinal" else "cardinal_fallback"
        else:
            target, dir_ref = float(chain[i]), "chain"
        cands = idx.candidates(sx[i], sy[i], cfg.cand_radius_m)
        widened = False
        # Widen when the tight radius yields no candidate AND when it yields only wrong-direction
        # ones. The second case is the one that matters: a station whose own carriageway lies 25 m
        # away while the opposite carriageway lies 5 m away has a candidate at 20 m, just not a
        # usable one; widening only on an empty set would discard it.
        if not cands or _choose(cands, target, idx, cfg)[0] is None:
            wide = idx.candidates(sx[i], sy[i], cfg.cand_radius_wide_m)
            if wide and _choose(wide, target, idx, cfg)[0] is not None:
                cands, widened = wide, True
        rec = {"station_id": int(st.ID), "lat": float(st.Lat), "lon": float(st.Lng),
               "direction": st.Direction, "fwy": getattr(st, "Fwy", None),
               "pems_lanes": getattr(st, "Lanes", None), "n_cand": len(cands),
               "widened": widened, "node_idx": pd.NA, "edge_id": pd.NA, "road_type": pd.NA,
               "dist_m": float(min(cands.values())) if cands else np.nan,
               "angle_deg": np.nan, "status": "unmatched", "reason": "",
               "target_deg": round(target, 1), "dir_ref": dir_ref,
               "chain_n": int(chain_n[i]), "chain_aniso": chain_aniso[i]}
        if not cands:
            rec["reason"] = (f"no freeway segment body within {cfg.cand_radius_wide_m:.0f} m — "
                             "station is off the modelled network")
            rows.append(rec)
            continue
        chosen, reason = _choose(cands, target, idx, cfg)
        if chosen is None:
            rec["reason"] = reason
            rec["status"] = "dropped_direction"
        else:
            rec.update(node_idx=chosen, edge_id=idx.edge_id[chosen],
                       road_type=idx.road_type[chosen], dist_m=round(cands[chosen], 2),
                       angle_deg=round(angular_diff_deg(float(idx.bearing[chosen]), target), 1),
                       status=reason if reason != "ok" else "ok")
        rows.append(rec)

    out = pd.DataFrame(rows)
    if widened_n := int(out["widened"].sum()):
        logger.warning("%d stations needed the widened %.0f m radius — inspect them on the map",
                       widened_n, cfg.cand_radius_wide_m)
    if fallback_n := int((out["dir_ref"] == "cardinal_fallback").sum()):
        logger.warning("%d/%d stations fell back to the signed cardinal heading — their `Fwy` group "
                       "has fewer than two members at least %.0f m away, so no chain axis exists: %s",
                       fallback_n, len(out), cfg.chain_min_sep_m,
                       sorted(out.loc[out["dir_ref"] == "cardinal_fallback", "fwy"].unique()))
    logger.info("matched %d/%d stations onto %d distinct segments; %d dropped by the direction gate",
                int(out["node_idx"].notna().sum()), len(out), out["node_idx"].nunique(),
                int((out["status"] == "dropped_direction").sum()))
    return out


def conservation_gap(match: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Per shared segment, how far apart its stations' flows are — the test of "one stream".

    `panel` is time × station_id and must hold every matched station (a missing one raises
    KeyError). Returns one row per segment carrying >1 matched station, with the
    **median over time** of `(max - min) / mean` across that segment's stations. Segments above
    `conservation_max` have no honest total and are dropped by `collapse`.
    """
    m = match[match["node_idx"].notna()]
    groups = m.groupby("node_idx")["station_id"].apply(list)
    rows = []
    for ni, ids in groups.items():
        if len(ids) < 2:
            continue
        sub = panel[ids].to_numpy(float)
        # Only slots where EVERY station on the segment reported can say anything about agreement.
        both = ~np.isnan(sub).any(axis=1)
        n_cmp = int(both.sum())
        if n_cmp == 0:
            # The test could not run, so the segment cannot be certified. NaN would compare False
            # against the threshold and let it through silently, which is the failure this avoids.
            rows.append({"node_idx": int(ni), "n_stations": len(ids), "n_compared": 0,
                         "gap_median": np.inf, "stations": ",".join(map(str, ids))})
            continue
        s = sub[both]
        lo, hi, mu = s.min(1), s.max(1), s.mean(1)
        rel = np.where(mu > 0, (hi - lo) / np.where(mu > 0, mu, 1.0), np.nan)
        rows.append({"node_idx": int(ni), "n_stations": len(ids), "n_compared": n_cmp,
                     "gap_median": float(np.nanmedian(rel)), "stations": ",".join(map(str, ids))})
    return pd.DataFrame(rows)


def collapse(match: pd.DataFrame, panel: pd.DataFrame,
             cfg: StationMatchConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stations → canonical segment nodes. Returns (node panel, node table).

    Stations sharing a segment are **averaged, not summed**: each PeMS mainline station already
    reports the total across its whole carriageway, so two of them on one segment measure the same
    stream twice. A segment whose stations disagree by more than `conservation_max` is **dropped
    entirely** — the mean would be wrong for both, and a large gap over a long segment means the
    graph is missing a junction. Same for a segment whose stations never report together, which
    cannot be certified at all.

    The node panel's columns are `node_idx`; every scored cell in the study is keyed by one of them.
    """
    if cfg is None:
        cfg = StationMatchConfig()
    ok = match[match["node_idx"].notna()].copy()
    ok["node_idx"] = ok["node_idx"].astype(int)

    gaps = conservation_gap(match, panel).set_index("node_idx")
    bad = set(gaps.index[gaps["gap_median"] > cfg.conservation_max])
    uncertifiable = set(gaps.index[~np.isfinite(gaps["gap_median"])])
    dropped = bad | uncertifiable
    if dropped:
        logger.warning("dropping %d shared segments carrying %d stations: %d failed the "
                       "conservation gate (>%.2f), %d never reported together",
                       len(dropped), int(ok[ok["node_idx"].isin(dropped)].shape[0]),
                       len(bad - uncertifiable), cfg.conservation_max, len(uncertifiable))

    keep = ok[~ok["node_idx"].isin(dropped)]
    groups = keep.groupby("node_idx")["station_id"].apply(list)
    cols = {int(ni): panel[ids].mean(axis=1, skipna=False)
            for ni, ids in groups.items()}
    node_panel = pd.DataFrame(cols, index=panel.index)

    first = keep.drop_duplicates("node_idx").set_index("node_idx")
    table = pd.DataFrame({
        "node_idx": groups.index.astype(int),
        "edge_id": first.loc[groups.index, "edge_id"].to_numpy(),
        "n_stations": [len(v) for v in groups],
        "stations": [",".join(map(str, v)) for v in groups],
        "gap_median": gaps["gap_median"].reindex(groups.index).to_numpy(),
    }).reset_index(drop=True)
    logger.info("collapsed %d stations → %d canonical segment nodes (%d carry >1 station)",
                len(keep), len(table), int((table["n_stations"] > 1).sum()))
    return node_panel, table
