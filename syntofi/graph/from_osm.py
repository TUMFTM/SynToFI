"""Build a city's dual graph from OpenStreetMap (OSM) with osmnx: road segment = node, turn = edge.

- Each OSM road *segment* (a directed edge of the osmnx drive graph) becomes a dual-graph **node**;
  a dual-graph **edge** (a turn) links segment a=(u,v) to segment b=(v,w) at junction v. Every
  incoming segment links to every outgoing one except the immediate U-turn; OSM turn restrictions
  are not applied.
- Node attributes: road class, per-direction car lanes, free-flow speed, length, centroid, bearing.
  Untagged speeds and lanes take per-class defaults (global, or estimated from the city's own tags).
- Junction types: `highway=traffic_signals` → `traffic_light`; `street_count<=1` (stub / network
  boundary) → `dead_end` (a source/sink, excluded from conservation); otherwise `priority`.
- Writes `graph_nodes.csv`, `graph_edges.csv`, `edge_geometry.parquet`. Id columns are named
  ``osm_*``; shared feature code resolves the prefix via `syntofi.features.topology_cols.resolve_id_col`.
- Library module (needs `osmnx` for the Overpass download), called by ``build_world_city`` and
  ``syntofi.utd19.build_city``; serves the paper's graph construction and the appendix on lane counts.
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default maxspeed (km/h) and lane counts by OSM highway class. speed MUST end up > 0 (it is the
# free-flow travel-time weight of the synthetic-flow generator); these defaults guarantee it for untagged ways.
_SPEED_KMH = {"motorway": 100, "motorway_link": 60, "trunk": 80, "trunk_link": 50,
              "primary": 60, "primary_link": 50, "secondary": 50, "secondary_link": 40,
              "tertiary": 50, "tertiary_link": 30, "residential": 30, "living_street": 10,
              "unclassified": 40, "service": 20, "road": 40}
_LANES = {"motorway": 3, "trunk": 2, "primary": 2, "secondary": 2, "tertiary": 1, "residential": 1}
_DEFAULT_SPEED_KMH = 40.0
_DEFAULT_LANES = 1
NODE_COLS = ["node_idx", "osm_edge_id", "road_type", "num_lanes", "speed", "length"]


def square_bbox(lat: float, lon: float, side_km: float) -> tuple[float, float, float, float]:
    """A ``side_km`` × ``side_km`` WGS84 box centred on (lat, lon) → (west, south, east, north).

    Longitude degrees are scaled by cos(lat) so the box really is square in metres at the centre
    latitude (the N/S distortion across 20 km is well under a percent). Uses the same 111.0 km/deg
    constant as ``build_city``'s ``buffer_km`` padding so the two agree exactly.
    """
    if side_km <= 0:
        raise ValueError(f"side_km must be positive, got {side_km}")
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        raise ValueError(f"centre out of range: lat={lat}, lon={lon}")
    half_lat = side_km / 2.0 / 111.0
    half_lon = side_km / 2.0 / (111.0 * np.cos(np.radians(lat)))
    return (lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat)


def grow_bbox(bbox, pad_km: float) -> tuple[float, float, float, float]:
    """Grow (west, south, east, north) by ``pad_km`` on every side, same 111.0 km/deg as above.

    For a study area whose shape is set from outside — a sensor network's own extent — rather than
    by a centre and a side length. Longitude padding uses the box's mid-latitude.
    """
    west, south, east, north = (float(v) for v in bbox)
    if east <= west or north <= south:
        raise ValueError(f"bbox must be (west, south, east, north) with west<east, south<north: {bbox}")
    pad_lat = pad_km / 111.0
    pad_lon = pad_km / (111.0 * np.cos(np.radians((south + north) / 2.0)))
    return (west - pad_lon, south - pad_lat, east + pad_lon, north + pad_lat)


def bbox_area_km2(bbox) -> float:
    """Approximate area of a WGS84 (west, south, east, north) box, mid-latitude scaling."""
    west, south, east, north = (float(v) for v in bbox)
    return (north - south) * 111.0 * (east - west) * 111.0 * float(np.cos(np.radians((south + north) / 2.0)))


def _first(v):
    """OSM attributes can be lists when several ways merge, or NaN when untagged — normalise both.

    Returns the first element of the SORTED list, or None for a missing/NaN scalar (so callers fall back to the
    per-class default instead of producing NaN speeds/lanes, which would poison travel times).
    osmnx merges differing way tags with `list(set(...))`, whose order follows PYTHONHASHSEED; sorting makes a
    rebuild deterministic. The archived graphs took the unsorted first element, so a rebuild can differ on
    such merged segments.
    """
    if isinstance(v, list):
        return sorted(map(str, v))[0] if v else None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


MPH_TO_KMH = 1.609344
MAXSPEED_PLAUSIBLE_KMH = 150   #: above this a tag is logged as implausible (kept as tagged)


def maxspeed_kmh(v) -> float | None:
    """OSM ``maxspeed`` → km/h, or None when it carries no usable number.

    OSM convention: a bare number is **km/h**, and other units are given explicitly — almost always
    ``"30 mph"`` in the UK, US and Canada. Reading "30 mph" as 30 km/h understates the real limit by
    1.61x, and because untagged ways then inherit that value through the per-city class medians the
    error spreads across the whole city, flattening the hierarchy that `t0 = length/speed` routes on.

    Non-numeric values ("walk", "none", "signals", "DE:urban") return None so the caller falls back
    to a class default.
    """
    s = _first(v)
    if s is None:
        return None
    text = str(s).strip().lower()
    try:
        val = float(text.split()[0])
    except (ValueError, IndexError):
        return None
    val = val * MPH_TO_KMH if "mph" in text else val
    if val > MAXSPEED_PLAUSIBLE_KMH:         # kept as tagged (as in the archived graphs), but never silently
        logger.warning("maxspeed %r = %.0f km/h above %d km/h: kept as tagged", s, val, MAXSPEED_PLAUSIBLE_KMH)
    return val


def _parse_speed_ms(maxspeed, highway, class_kmh: dict[str, float] | None = None) -> float:
    """Free-flow speed [m/s]. `class_kmh` overrides the global per-class default for this city.

    The global `_SPEED_KMH` table is Eurocentric and wrong elsewhere, in BOTH directions (a class
    default can be far above or far below what a city's own tags say). Since speed is the travel-time
    weight `t0 = length/speed` that drives all routing, passing a city's own per-class medians here is
    strictly better than the global constant.
    """
    kmh = maxspeed_kmh(maxspeed)
    if kmh is not None:
        return kmh / 3.6
    hw = _first(highway)
    if class_kmh is not None and hw in class_kmh:
        return class_kmh[hw] / 3.6
    return _SPEED_KMH.get(hw, _DEFAULT_SPEED_KMH) / 3.6


#: Per-lane list tags whose entries say, lane by lane, what may use that lane. `|` separates
#: lanes; `;` separates several values for ONE lane. These are the only tags that place a
#: non-car lane INSIDE the `lanes` count in a machine-readable way.
_LANE_LIST_DENY = {
    "vehicle:lanes": {"no"},            # explicit: this lane is not for vehicles
    "motor_vehicle:lanes": {"no"},      # explicit: not for motor vehicles
    "bicycle:lanes": {"designated"},    # a lane designated for bicycles
    "cycleway:lanes": {"lane", "track", "share_busway"},
    "bus:lanes": {"designated"},        # bus-only lane inside the count
    "psv:lanes": {"designated"},
}


def _lane_list_deny(tags: dict, key: str) -> float:
    """How many entries of the per-lane list `key` mark a lane cars may not drive on."""
    raw = _first(tags.get(key))
    if not isinstance(raw, str) or "|" not in raw:
        return 0.0
    deny = _LANE_LIST_DENY[key]
    return float(sum(1 for cell in raw.split("|")
                     if any(part.strip() in deny for part in cell.split(";"))))


def non_car_lanes(tags: dict, oneway: bool, reverse: bool = False) -> float:
    """Lanes counted inside OSM `lanes` that a CAR may not drive on, for ONE direction.

    OSM's ``lanes`` counts marked lanes for vehicular traffic, which **includes bus/PSV lanes**
    (that is precisely why ``lanes:psv`` exists as a sub-count). A UTD19 loop detector array
    measures general-traffic lanes, so counting a bus lane in the denominator makes a fully
    instrumented cross-section look partially covered — and `under` cross-sections are DISCARDED,
    so the error costs labels rather than biasing them.

    What is subtracted, and what deliberately is NOT:

    * **Bus / PSV lanes** — ``lanes:psv``/``lanes:bus`` (directional forms preferred), or a
      ``bus:lanes``/``psv:lanes`` per-lane list. The estimates are combined with **max, not sum**:
      a way commonly carries both spellings for the SAME lane, and adding them would subtract it
      twice.
    * **Cycle lanes ONLY when the per-lane list puts one inside the count**
      (``cycleway:lanes``/``bicycle:lanes``). A plain ``cycleway=lane`` / ``cycleway:left`` is by
      convention a lane OUTSIDE ``lanes``, and subtracting for it would under-count the road. Such
      ways far outnumber the enumerated ones, so a blanket rule would be wrong on many ways to fix
      a few.
    * **NOT parking lanes** (``parking:lane:*``) and **NOT separate paths** — neither is inside
      ``lanes``. Footways/cycleways/paths never reach the graph at all: osmnx's ``drive`` filter
      drops them as whole ways.

    **Centre turn lanes are NOT handled here** — ``lanes:both_ways`` counts once for the whole
    road, not once per direction, so subtracting it from a per-direction figure would remove it
    twice on a two-way street (`lanes=5, both_ways=1` would give 1 through lane per direction
    instead of 2). `_parse_lanes` takes it off the TOTAL before splitting, which is the only place
    the arithmetic is right.

    `busway=lane` is likewise the caller's problem: it may or may not be inside `lanes`, and that
    is a per-way judgement this function has no way to make.
    """
    suffix = "backward" if reverse else "forward"
    bus = 0.0
    for key in (f"lanes:psv:{suffix}", f"lanes:bus:{suffix}"):
        v = _num_or_none(tags.get(key))
        if v is not None:
            bus = max(bus, v)
    if bus == 0.0:
        for key in ("lanes:psv", "lanes:bus"):
            v = _num_or_none(tags.get(key))
            if v is not None:
                # a two-way total splits the same way `lanes` itself does
                bus = max(bus, v if oneway else v / 2.0)
    for key in ("bus:lanes", "psv:lanes"):
        bus = max(bus, _lane_list_deny(tags, key))

    # `vehicle:lanes`/`motor_vehicle:lanes` is the direct statement of "not for cars" and already
    # covers whatever a bus/cycle list would say about the same lane, so it too combines by max.
    explicit = max(_lane_list_deny(tags, "vehicle:lanes"),
                   _lane_list_deny(tags, "motor_vehicle:lanes"))
    cycle = max(_lane_list_deny(tags, "bicycle:lanes"), _lane_list_deny(tags, "cycleway:lanes"))
    return max(explicit, bus + cycle)


def _num_or_none(v) -> float | None:
    """A numeric OSM tag value, or None when absent or not a number (never a silent 0)."""
    v = _first(v)
    if v is None:
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


#: Way tags `_parse_lanes` needs beyond `lanes` itself. osmnx only materialises a column for a
#: tag it was told to keep, so these must also be in `useful_tags_way` at download time — see
#: `build_dual_graph`. A tag that was never fetched simply reads as absent, and the lane count
#: then silently falls back to the uncorrected value, which is why the two lists must agree.
LANE_TAG_KEYS = (
    "lanes:psv", "lanes:bus", "lanes:psv:forward", "lanes:psv:backward",
    "lanes:bus:forward", "lanes:bus:backward", "lanes:both_ways",
    "bus:lanes", "psv:lanes", "vehicle:lanes", "motor_vehicle:lanes",
    "bicycle:lanes", "cycleway:lanes",
)


def _lane_tags(row) -> dict:
    """The lane-relevant tags of one osmnx edge row, colon names intact.

    `itertuples` cannot expose a name containing a colon, so the caller must hand rows in a form
    that can: `_dual_from_gdfs` renames them to underscores before iterating and this maps back.

    As published (stated in the appendix on lane counts): `lanes` itself is not in LANE_TAG_KEYS, so a
    way without any non-car lane tag yields `{}` and `_parse_lanes` takes the half-up split of a two-way total;
    a way with one floors. `python -m syntofi.utd19.lane_audit` (no apply mode; it only reports)
    includes `lanes` in the tag dict it hands `_parse_lanes`, so it always floors.
    """
    out = {}
    for key in LANE_TAG_KEYS:
        v = getattr(row, key.replace(":", "__"), None)
        if v is not None and not (isinstance(v, float) and v != v):    # not NaN
            out[key] = v
    return out


def _parse_lanes(lanes, highway, oneway: bool = True, dir_lanes=None,
                 class_lanes: dict[str, int] | None = None,
                 tags: dict | None = None, reverse: bool = False) -> int:
    """PER-DIRECTION count of lanes a CAR may drive on, for one directed segment.

    The OSM ``lanes`` tag counts BOTH directions on a two-way way — but a dual-graph node is one
    driving direction, and UTD19 coverage validation compares detector lanes against it. Priority:
    a directional tag (``lanes:forward``/``lanes:backward``, exact) → the ``lanes`` total (split
    when the way is two-way) → the per-direction class default.

    `tags` (the way's full tag dict) enables two corrections; without it the count is the plain
    tag split (half-up for a two-way total), which is what the archived graphs use for ways
    without non-car lane tags:

    1. **Non-car lanes are removed** — `lanes` includes bus/PSV lanes, and a UTD19 detector array
       does not measure them. See `non_car_lanes` for what is subtracted and what deliberately is
       not. A centre turn lane (``lanes:both_ways``) is taken off the TOTAL here rather than in
       `non_car_lanes`, because it belongs to the road as a whole: subtracting it per direction
       would remove it twice on a two-way street.
    2. **The two-way split floors instead of rounding half-up.** Half-up `int(total/2 + 0.5)` gives
       ceil to BOTH directions, so a 3-lane two-way street becomes 2 + 2 = 4 lanes of road that
       does not exist. An odd count is normally `n//2` through lanes each way plus a centre lane,
       so flooring is both the smaller claim and the likelier one.

    Both corrections push the count DOWN, which matters for how they fail: this number is the
    denominator of the cross-section coverage verdict, and `under` cross-sections are DISCARDED.
    Over-counting silently throws away measured data; under-counting at worst admits a
    cross-section whose total is slightly overstated. That asymmetry is why every deduction here
    has to be evidenced by a tag rather than assumed.
    """
    tags = tags or {}
    non_car = non_car_lanes(tags, oneway=oneway, reverse=reverse) if tags else 0.0
    dl = _first(dir_lanes)
    if dl is not None:
        try:
            return max(1, int(round(float(dl) - non_car)))
        except (ValueError, TypeError):
            logger.warning("unparseable directional lanes tag %r — trying the next source", dl)
    ln = _first(lanes)
    if ln is not None:
        try:
            total = float(ln)
            if not tags:
                return max(1, int(total + 0.5) if oneway else int(total / 2 + 0.5))
            through = max(0.0, total - (_num_or_none(tags.get("lanes:both_ways")) or 0.0))
            per_dir = through if oneway else through / 2.0
            return max(1, int(per_dir - non_car))       # int() floors; see (2) above
        except (ValueError, TypeError):
            logger.warning("unparseable lanes tag %r — falling back to the class default", ln)
    hw = _first(highway)
    if class_lanes is not None and hw in class_lanes:
        return class_lanes[hw]
    return _LANES.get(hw, _DEFAULT_LANES)


def _guard_speed_hierarchy(speed_out: dict[str, float], present: set[str],
                           min_spread_ratio: float) -> tuple[dict[str, float], dict]:
    """Keep the city's speed LEVEL but restore the global HIERARCHY when the medians flatten it.

    Two facts pull in opposite directions:

      * **Route choice depends only on the speed HIERARCHY, not its level.** Scaling every speed by
        a constant scales `t0 = length/speed` by that constant and leaves every shortest path
        identical. So relative speeds across road classes are what steer flow.
      * **Trip TIMES depend only on the level** — and realized trip time is the main realism
        check of the synthetic flows, and it drives the deterrence function.

    Per-class medians normally serve both. But a city with a blanket limit (e.g. 20 mph almost
    everywhere) collapses them. That is real, but the generator has no congestion feedback, so speed
    is the only mechanism that can make an arterial attractive. A flat table therefore routes on
    distance alone and produces a flow field with no road hierarchy, unlike real traffic (which
    concentrates on arterials via capacity and signals, mechanisms the generator lacks).

    So when the imputed spread collapses relative to the global table, the global SHAPE is restored
    and rescaled to the city's own level. Logged and recorded in qc.json, never silent.

    **The spread is measured on the EFFECTIVE table, not on the imputed subset.** A class the
    city tagged fewer than ``min_tagged`` times is not in ``speed_out`` but is still in the build —
    it keeps its global default — so judging the hierarchy on ``speed_out`` alone asks the wrong
    question. Example: a city whose motorways are too rarely tagged keeps motorway at the global
    100 km/h, so its effective table has a good hierarchy even when every imputed class sits near
    one limit; judged on the subset, its measured speeds would be overwritten with invented ones.
    ``present`` is every road class the city actually contains, so the effective table can be formed.

    When the guard fires it rescales exactly the imputed classes; a genuinely blanket-limit city
    (every present class at one limit) is rescaled.
    """
    effective = {c: speed_out.get(c, _SPEED_KMH[c])
                 for c in present if c in _SPEED_KMH and _SPEED_KMH[c] > 0}
    shared = [c for c in speed_out if c in _SPEED_KMH and _SPEED_KMH[c] > 0]
    info: dict = {"mode": "per_class", "n_shared_classes": len(shared),
                  "n_effective_classes": len(effective)}
    if len(shared) < 3:
        return speed_out, info
    city_spread = max(effective.values()) / min(effective.values())
    glob_spread = (max(_SPEED_KMH[c] for c in effective) / min(_SPEED_KMH[c] for c in effective))
    info.update({"city_spread": round(city_spread, 2), "global_spread": round(glob_spread, 2)})
    if glob_spread <= 1.0:
        return speed_out, info
    # log-ratio so the comparison is scale-free
    preserved = np.log(city_spread) / np.log(glob_spread)
    info["hierarchy_preserved"] = round(float(preserved), 3)
    if preserved >= min_spread_ratio:
        return speed_out, info
    # median of per-class ratios: robust to the one or two classes a city tags unusually
    scale = float(np.median([speed_out[c] / _SPEED_KMH[c] for c in shared]))
    rescaled = {c: round(_SPEED_KMH[c] * scale, 1) for c in shared}
    info.update({"mode": "level_scaled_global_hierarchy", "level_scale": round(scale, 3),
                 "reason": f"per-class medians preserved only {preserved:.2f} of the global "
                           f"hierarchy (threshold {min_spread_ratio}) — a blanket-speed-limit city; "
                           f"free-flow routing would ignore the road hierarchy entirely"})
    logger.warning("speed hierarchy GUARD fired: city spread %.2fx vs global %.2fx (preserved "
                   "%.2f < %.2f). Restoring the global class shape at the city's own level "
                   "(x%.3f): %s", city_spread, glob_spread, preserved, min_spread_ratio, scale,
                   rescaled)
    return rescaled, info


def per_city_class_defaults(gedges: pd.DataFrame, min_tagged: int = 20,
                            min_spread_ratio: float = 0.4
                            ) -> tuple[dict[str, float], dict[str, int], dict]:
    """Per-road-class speed [km/h] and per-direction lane medians from THIS city's tagged ways.

    Returns ({class: kmh}, {class: lanes}) covering only classes with at least `min_tagged`
    explicitly tagged ways — every other class keeps the global default, so a city with no tagged
    data anywhere gets exactly the global table.

    Why the median: within a city, tagged speeds cluster tightly inside a road class, so the class
    median is a well-determined quantity; it is the class→speed MAPPING that varies between cities.
    Medians rather than means because OSM carries occasional absurd outliers.

    Known bias, recorded: the tagged subset is not a random sample of the class. If a city's mappers
    tagged only its fast arterials, the median is biased high. Nothing in-city can correct that —
    it is still far closer than a global constant.
    """
    cls = gedges["highway"].map(lambda v: _first(v) or "unclassified")
    ow = gedges.get("oneway", pd.Series(index=gedges.index, dtype=object))
    fwd = gedges.get("lanes_forward", pd.Series(index=gedges.index, dtype=object))
    bwd = gedges.get("lanes_backward", pd.Series(index=gedges.index, dtype=object))
    rev = gedges.get("reversed", pd.Series(index=gedges.index, dtype=object))

    def speed_kmh(v):
        k = maxspeed_kmh(v)
        # non-positive is a tagging error, not a limit — excluded from the median rather than
        # dragging it toward zero
        return k if (k is not None and k > 0) else np.nan

    kmh = (gedges["maxspeed"].map(speed_kmh) if "maxspeed" in gedges
           else pd.Series(np.nan, index=gedges.index))
    # per-DIRECTION lanes on the tagged subset only — parsed with the same rules the build uses,
    # so the median is in the units the default will be substituted into
    lane_vals = []
    for i, row_lanes in enumerate(gedges["lanes"] if "lanes" in gedges else [None] * len(gedges)):
        if _first(row_lanes) is None and _first(fwd.iloc[i]) is None and _first(bwd.iloc[i]) is None:
            lane_vals.append(np.nan)
            continue
        is_rev = bool(_first(rev.iloc[i]) or False)
        dir_l = bwd.iloc[i] if is_rev else fwd.iloc[i]
        lane_vals.append(_parse_lanes(row_lanes, gedges["highway"].iloc[i],
                                      oneway=bool(_first(ow.iloc[i]) or False), dir_lanes=dir_l))
    lanes_s = pd.Series(lane_vals, index=gedges.index, dtype=float)

    speed_out, lanes_out = {}, {}
    for c in cls.unique():
        m = cls == c
        sk = kmh[m].dropna()
        if len(sk) >= min_tagged and sk.median() > 0:
            speed_out[c] = float(sk.median())
        lk = lanes_s[m].dropna()
        if len(lk) >= min_tagged and lk.median() >= 1:
            lanes_out[c] = int(round(float(lk.median())))
    speed_out, info = _guard_speed_hierarchy(speed_out, set(cls.unique()), min_spread_ratio)
    return speed_out, lanes_out, info


def _junction_type(row) -> str:
    if _first(row.get("highway")) == "traffic_signals":
        return "traffic_light"
    if int(row.get("street_count", 0) or 0) <= 1:
        return "dead_end"
    return "priority"


def _dual_from_gdfs(gnodes: pd.DataFrame, gedges: pd.DataFrame,
                    class_kmh: dict[str, float] | None = None,
                    class_lanes: dict[str, int] | None = None):
    """Pure transform (osmnx node/edge GeoDataFrames → dual graph), unit-testable without a download.

    `gedges` must carry columns u, v, key, highway, lanes, maxspeed, length (osmnx `graph_to_gdfs`
    after `reset_index`). `gnodes` indexed by osmid with `street_count`/`highway`.

    `class_kmh` / `class_lanes` (from `per_city_class_defaults`) replace the global per-class
    fallbacks for untagged ways. None on both = the global table.
    """
    node_type = {nid: _junction_type(r) for nid, r in gnodes.iterrows()}
    # `itertuples` silently renames any column whose name is not a valid identifier (colons
    # included) to a positional `_7`, so the lane tags are mapped to a safe name FIRST and
    # `_lane_tags` maps them back. Without these columns `_lane_tags` returns {} and
    # `_parse_lanes` takes the plain tag split.
    gedges = gedges.rename(columns={k: k.replace(":", "__") for k in LANE_TAG_KEYS})
    uvk_to_idx, nrows = {}, []
    for i, r in enumerate(gedges.itertuples(index=False)):
        u, v, k = r.u, r.v, r.key
        uvk_to_idx[(u, v, k)] = i
        # per-direction lanes: exact directional tag when present, else halve the two-way total
        ow = bool(_first(getattr(r, "oneway", None)) or False)
        rev = bool(_first(getattr(r, "reversed", None)) or False)
        dir_lanes = getattr(r, "lanes_backward", None) if rev else getattr(r, "lanes_forward", None)
        nrows.append({"node_idx": i, "osm_edge_id": f"{u}-{v}-{k}",
                      "road_type": _first(getattr(r, "highway", None)) or "unclassified",
                      "num_lanes": _parse_lanes(getattr(r, "lanes", None), getattr(r, "highway", None),
                                                oneway=ow, dir_lanes=dir_lanes,
                                                class_lanes=class_lanes,
                                                tags=_lane_tags(r), reverse=rev),
                      "speed": _parse_speed_ms(getattr(r, "maxspeed", None),
                                               getattr(r, "highway", None), class_kmh=class_kmh),
                      "length": float(_first(getattr(r, "length", None)) or 0.0), "u": u, "v": v})
    nodes_df = pd.DataFrame(nrows)

    inc_by_j = gedges.groupby("v").groups        # segments ARRIVING at junction j (target == j)
    out_by_j = gedges.groupby("u").groups        # segments LEAVING junction j (source == j)
    erows = []
    for j in set(inc_by_j) & set(out_by_j):
        jt = node_type.get(j, "priority")
        inc = gedges.loc[inc_by_j[j]]
        out = gedges.loc[out_by_j[j]]
        for a in inc.itertuples(index=False):
            ai = uvk_to_idx[(a.u, a.v, a.key)]
            for b in out.itertuples(index=False):
                if b.v == a.u:
                    continue                      # drop immediate U-turn back onto the same street
                erows.append({"source_node_idx": ai, "target_node_idx": uvk_to_idx[(b.u, b.v, b.key)],
                              "osm_junction_id": j, "osm_junction_type": jt})
    edges_df = pd.DataFrame(erows, columns=["source_node_idx", "target_node_idx",
                                            "osm_junction_id", "osm_junction_type"])
    logger.info("Dual graph: %d segments (nodes), %d turns, %d junctions (%d signalized)",
                len(nodes_df), len(edges_df), edges_df["osm_junction_id"].nunique(),
                sum(t == "traffic_light" for t in node_type.values()))
    return nodes_df, edges_df


def build_dual_graph(bbox, network_type: str = "drive", osm_date: str | None = None,
                     per_city_defaults: bool = False, min_tagged: int = 20):
    """Download OSM, project to UTM, return (nodes_df, edges_df, G_proj, uv_to_idx).

    `per_city_defaults=True` (bank substrate) replaces the global Eurocentric per-class speed and
    lane fallbacks with medians estimated from THIS city's own tagged ways — see
    `per_city_class_defaults`. Default False uses the global table. The chosen
    table is returned on `nodes_df.attrs["per_city_class_defaults"]` so callers can record it.

    `bbox` = (west, south, east, north) in WGS84. nodes_df keeps helper `u`/`v` columns for snapping;
    only NODE_COLS (plus lon, lat, chord bearing) are written to graph_nodes.csv. `uv_to_idx` maps an
    OSM edge's (u, v) junction pair to its node_idx.

    `osm_date` ("YYYY-MM-DD", optional) queries the Overpass ATTIC snapshot of that date — the
    network as it existed then (available back to ~2012). Used to match the OSM vintage to a
    city's measurement period. The setting is restored afterwards so later builds in the same
    process are unaffected; the osmnx HTTP cache keys on the full query string, so dated and
    current downloads never collide.
    """
    import re

    import osmnx as ox
    ox.settings.cache_folder = "data/cache/osmnx"          # keep the HTTP cache under the gitignored data/cache
    # Keep the directional lane tags so per-direction lanes are exact where mappers provided them,
    # and the non-car lane tags so bus/PSV/enumerated-cycle lanes can be taken back out of the
    # `lanes` count (`_parse_lanes`). osmnx drops every tag not listed here, so a tag missing from
    # this set is indistinguishable from a way that never had it.
    ox.settings.useful_tags_way = sorted(
        set(ox.settings.useful_tags_way) | {"lanes:forward", "lanes:backward"} | set(LANE_TAG_KEYS))
    saved_overpass = ox.settings.overpass_settings
    if osm_date is not None:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", osm_date):
            raise ValueError(f"osm_date must be YYYY-MM-DD, got {osm_date!r}")
        ox.settings.overpass_settings = f'{saved_overpass}[date:"{osm_date}T00:00:00Z"]'
        logger.info("Overpass attic snapshot requested: %s", osm_date)
    try:
        G = ox.project_graph(ox.graph_from_bbox(bbox=bbox, network_type=network_type))
    finally:
        ox.settings.overpass_settings = saved_overpass
    gnodes, gedges = ox.graph_to_gdfs(G, nodes=True, edges=True)
    gedges = gedges.reset_index()                # MultiIndex (u,v,key) → columns
    gedges = gedges.rename(columns={"lanes:forward": "lanes_forward", "lanes:backward": "lanes_backward"})
    class_kmh, class_lanes, class_info = (
        per_city_class_defaults(gedges, min_tagged=min_tagged) if per_city_defaults
        else (None, None, {}))
    if per_city_defaults:
        overrides = {c: (round(v, 1), _SPEED_KMH.get(c, _DEFAULT_SPEED_KMH))
                     for c, v in sorted(class_kmh.items())}
        logger.info("per-city speed defaults [km/h] (city median vs global default): %s", overrides)
        logger.info("per-city lane defaults (per direction): %s", dict(sorted(class_lanes.items())))
        untouched = sorted(set(gedges["highway"].map(lambda v: _first(v) or "unclassified").unique())
                           - set(class_kmh))
        if untouched:
            logger.info("classes with <%d tagged ways, keeping the global default: %s",
                        min_tagged, untouched)
    nodes_df, edges_df = _dual_from_gdfs(gnodes, gedges, class_kmh=class_kmh,
                                         class_lanes=class_lanes)
    # edge-centroid lon/lat (WGS84) for geo features — aligned by position (node_idx = gedges order)
    cent = gedges.geometry.centroid.to_crs("EPSG:4326")
    nodes_df["lon"] = cent.x.to_numpy()
    nodes_df["lat"] = cent.y.to_numpy()
    # chord bearing (deg, 0=N) of each segment, from the projected geometry's endpoints — used for
    # the turn costs of the synthetic flows, the detector matching and its bearing QC (UTM grid ≈ true
    # north locally).
    p0 = gedges.geometry.apply(lambda g: g.coords[0])
    p1 = gedges.geometry.apply(lambda g: g.coords[-1])
    dx = np.array([b[0] - a[0] for a, b in zip(p0, p1)])
    dy = np.array([b[1] - a[1] for a, b in zip(p0, p1)])
    nodes_df["chord_bearing_deg"] = np.degrees(np.arctan2(dx, dy)) % 360
    # simplified true geometry (WGS84 polyline per segment) for the door weights and for maps —
    # straight chords make curved ramps/motorways look disconnected
    simp = gedges.geometry.simplify(10.0).to_crs("EPSG:4326")   # 10 m tolerance in UTM
    nodes_df["geometry_lonlat"] = [
        [[round(float(x), 5), round(float(y), 5)] for x, y in g.coords] for g in simp]
    # Drop degenerate segments (non-positive length or speed): a handful of OSM ways whose two
    # junction endpoints coincide, which have NO defined free-flow time — assignment.SegmentNetwork
    # rejects them outright (ValueError). Narrow, logged legitimate degradation: renumber node_idx
    # contiguously and remap edges so the 0..N-1 invariant the rest of the pipeline relies on holds.
    # No-op for well-formed cities, where the mask keeps every segment.
    keep = (nodes_df["length"] > 0) & (nodes_df["speed"] > 0)
    if not keep.all():
        old_to_new = {old: new for new, old in enumerate(nodes_df.loc[keep, "node_idx"].tolist())}
        logger.warning("dropping %d degenerate segment(s) (non-positive length/speed) of %d before "
                       "renumbering", int((~keep).sum()), len(nodes_df))
        nodes_df = nodes_df.loc[keep].reset_index(drop=True)
        nodes_df["node_idx"] = range(len(nodes_df))
        edges_df = edges_df[edges_df["source_node_idx"].isin(old_to_new)
                            & edges_df["target_node_idx"].isin(old_to_new)].copy()
        edges_df["source_node_idx"] = edges_df["source_node_idx"].map(old_to_new)
        edges_df["target_node_idx"] = edges_df["target_node_idx"].map(old_to_new)
        edges_df = edges_df.reset_index(drop=True)
    uv_to_idx = {(r.u, r.v): r.node_idx for r in nodes_df.itertuples(index=False)}  # (u,v) → idx for snap
    if per_city_defaults:
        # surfaced for qc.json — the imputation must be auditable after the fact
        nodes_df.attrs["per_city_class_defaults"] = {
            "speed_kmh": {c: round(v, 1) for c, v in sorted(class_kmh.items())},
            "lanes": dict(sorted(class_lanes.items())),
            "min_tagged": min_tagged,
            **class_info,
        }
    return nodes_df, edges_df, G, uv_to_idx


def snap_points(G_proj, nodes_df: pd.DataFrame, lats, lons):
    """Snap WGS84 points to the nearest dual-graph node (road segment). Returns (node_idx[], dist_m[])."""
    import osmnx as ox
    import geopandas as gpd
    from shapely.geometry import Point
    pts = gpd.GeoSeries([Point(lon, lat) for lat, lon in zip(lats, lons)],
                        crs="EPSG:4326").to_crs(G_proj.graph["crs"])
    uvk, dist = ox.distance.nearest_edges(G_proj, pts.x.to_numpy(), pts.y.to_numpy(), return_dist=True)
    uv_to_idx = {(r.u, r.v): r.node_idx for r in nodes_df.itertuples(index=False)}
    idx = np.array([uv_to_idx.get((u, v), -1) for u, v, _k in uvk], dtype=np.int64)
    return idx, np.asarray(dist, dtype=float)


def write_city_graph(out_dir, nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> None:
    from pathlib import Path
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    # coords for geo features; chord bearing so downstream viz can draw segments without geometry
    cols = NODE_COLS + [c for c in ("lon", "lat", "chord_bearing_deg") if c in nodes_df.columns]
    nodes_df[cols].to_csv(out / "graph_nodes.csv", index=False)
    edges_df.to_csv(out / "graph_edges.csv", index=False)
    if "geometry_lonlat" in nodes_df.columns:   # true shapes for viz (parquet: list column)
        nodes_df[["node_idx", "geometry_lonlat"]].to_parquet(
            out / "edge_geometry.parquet", index=False)
    logger.info("Wrote %s/graph_nodes.csv (%d) + graph_edges.csv (%d)", out, len(nodes_df), len(edges_df))
