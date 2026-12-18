"""Derive a city's driving side from its OSM graph, and check the sign of the turn angle.

Two prerequisites for charging a turn penalty in the synthetic-flow generator, both measured from
the OSM graph itself rather than asserted. Output: ``data/reports/driving_side.json``.

1. **The sign of the turn angle.** `Delta = wrap(bearing(target) - bearing(source))` should be
   POSITIVE for a right turn, because `chord_bearing_deg` is degrees clockwise from north. That
   follows from the convention; a bearing-convention error would silently flip every turn, so it is
   checked here against an independently computed bearing rather than trusted.

2. **The driving side**, because the expensive manoeuvre is the one crossing oncoming traffic — LEFT in
   right-hand-traffic countries, RIGHT in left-hand ones. Valhalla ships two mirror-image turn-cost
   tables for exactly this reason, and getting it wrong does not weaken the penalty, it INVERTS it.
   OSM gives us nothing to read: `from_osm._junction_type` emits only traffic_light / dead_end /
   priority, so there is no roundabout tag to take the circulation direction from.

   So it is derived geometrically: **on a divided road the opposing carriageway lies to your LEFT in
   right-hand traffic and to your RIGHT in left-hand traffic.** Find near-anti-parallel segment pairs
   that sit physically apart (a separated dual carriageway, not the two directions of one centreline),
   take the sign of the lateral offset relative to direction of travel, and majority-vote per city.

Geometry uses a single reference latitude (`x = lambda*cos(lat0)*R, y = phi*R`), which is a correct
local equirectangular projection for both distance and angle — unlike projecting each point at its own
latitude, which shears every bearing.

Run:
    python -m syntofi.graph.driving_side --check          # the four cities with known side
    python -m syntofi.graph.driving_side --city london_2015_core
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.utils.city_paths import city_dir

logger = logging.getLogger(__name__)

R_EARTH = 6_371_000.0
ANTI_TOL_DEG = 20.0      #: a pair counts as anti-parallel within this many degrees of 180
MIN_LATERAL_M = 4.0      #: below this the two are one centreline's two directions, not carriageways
MAX_DIST_M = 40.0        #: beyond this they are simply two different streets
MIN_PAIRS = 50           #: fewer usable pairs than this and the city gets no verdict
MIN_MARGIN = 0.10        #: |frac - 0.5|*2 below this is NO verdict — see the asymmetry note below
#: Cities whose geometry is too ambiguous for the detector, resolved by hand and cited. Kept as small
#: as possible on purpose: every entry is an asserted fact that can be wrong, which is the failure
#: mode the detector exists to avoid.
SIDE_OVERRIDE: dict[str, str] = {
    # Each of these sits inside the coin-flip band (`MIN_MARGIN`), so the detector refuses a
    # verdict. Every one is in a country that drives on one side nationwide, with no regional
    # exception, so the asserted fact is as safe as one gets. Cities the detector resolves on its
    # own are deliberately not listed: overriding them would throw away the independent check.
    "osaka_20km": "left",     # Japan
    "fukuoka_20km": "left",   # Japan
    "delhi_20km": "left",     # India
    "cairo_20km": "right",    # Egypt
    "kinshasa_20km": "right", # DR Congo
    "chennai_20km": "left",   # India
}
#: ground truth for validating the detector — not an input to it
KNOWN_SIDE = {"london_2015_core": "left", "melbourne_2018_core": "left",
              "madrid_2017_core": "right", "zurich_2015_core": "right"}
OUT = Path("data/reports/driving_side.json")


def wrap180(deg: np.ndarray) -> np.ndarray:
    """Wrap degrees to (-180, 180]."""
    return -((-deg + 180.0) % 360.0 - 180.0)


def local_xy(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Metres east/north about the city's own reference latitude."""
    lat0 = float(np.mean(lat))
    x = np.radians(lon) * np.cos(np.radians(lat0)) * R_EARTH
    y = np.radians(lat) * R_EARTH
    return x, y


def turn_angles(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Per dual edge: the turn angle, and an independent bearing for the sign check."""
    b = nodes.set_index("node_idx")["chord_bearing_deg"]
    x, y = local_xy(nodes["lat"].to_numpy(), nodes["lon"].to_numpy())
    px = pd.Series(x, index=nodes["node_idx"]); py = pd.Series(y, index=nodes["node_idx"])
    src, dst = edges["source_node_idx"], edges["target_node_idx"]
    dtheta = wrap180(b.reindex(dst).to_numpy() - b.reindex(src).to_numpy())
    # independent bearing: source centroid -> target centroid, in the same clockwise-from-north sense
    dx = px.reindex(dst).to_numpy() - px.reindex(src).to_numpy()
    dy = py.reindex(dst).to_numpy() - py.reindex(src).to_numpy()
    centroid_bearing = np.degrees(np.arctan2(dx, dy)) % 360.0
    delta_independent = wrap180(centroid_bearing - b.reindex(src).to_numpy())
    return pd.DataFrame({"dtheta": dtheta, "delta_independent": delta_independent})


def sign_check(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict:
    """Do the stored turn angle and an independently computed one agree on rotational direction?

    Only clear turns are counted: near-straight turns have a centroid displacement dominated by
    segment length rather than by the turn, so their independent sign is meaningless.
    """
    t = turn_angles(nodes, edges)
    clear = t[(t["dtheta"].abs() > 30) & (t["delta_independent"].abs() > 10)]
    agree = float(np.mean(np.sign(clear["dtheta"]) == np.sign(clear["delta_independent"])))
    return {"n_clear_turns": len(clear), "sign_agreement": round(agree, 4),
            "positive_is_right": bool(agree > 0.5)}


def carriageway_pairs(nodes: pd.DataFrame) -> np.ndarray:
    """Signed lateral offsets (m, + = to the RIGHT of travel) of near-anti-parallel neighbours."""
    from scipy.spatial import cKDTree

    x, y = local_xy(nodes["lat"].to_numpy(), nodes["lon"].to_numpy())
    theta = np.radians(nodes["chord_bearing_deg"].to_numpy())
    nx, ny = np.cos(theta), -np.sin(theta)                 # right-hand normal
    pairs = cKDTree(np.c_[x, y]).query_pairs(MAX_DIST_M, output_type="ndarray")
    if not len(pairs):
        return np.array([])
    i, j = pairs[:, 0], pairs[:, 1]
    heading_gap = np.abs(wrap180(np.degrees(theta[j] - theta[i])))
    anti = np.abs(heading_gap - 180.0) <= ANTI_TOL_DEG
    i, j = i[anti], j[anti]
    ox, oy = x[j] - x[i], y[j] - y[i]
    lateral = ox * nx[i] + oy * ny[i]
    return lateral[np.abs(lateral) >= MIN_LATERAL_M]


def city_report(city: str) -> dict:
    d = city_dir(city)
    nodes = pd.read_csv(d / "graph_nodes.csv")
    edges = pd.read_csv(d / "graph_edges.csv")
    if "chord_bearing_deg" not in nodes.columns:
        raise ValueError(f"{city}: no chord_bearing_deg — a graph without bearings cannot carry a "
                         f"turn penalty, and emitting a default would invent one")
    lateral = carriageway_pairs(nodes)
    if len(lateral) < MIN_PAIRS:
        raise ValueError(f"{city}: only {len(lateral)} separated anti-parallel pairs "
                         f"(need {MIN_PAIRS}) — too few divided roads to read a driving side")
    right_frac = float(np.mean(lateral > 0))
    margin = abs(right_frac - 0.5) * 2
    side = "left" if right_frac > 0.5 else "right"
    if margin < MIN_MARGIN:
        # The fraction is asymmetric: left-hand cities read closer to 0.5 than right-hand ones, so a
        # thin majority is not a safe verdict either way. Refuse rather than guess.
        if city not in SIDE_OVERRIDE:
            raise ValueError(f"{city}: opposing-on-right fraction {right_frac:.3f} is within "
                             f"{MIN_MARGIN/2:.2f} of a coin flip on {len(lateral)} pairs — no verdict. "
                             f"Add it to SIDE_OVERRIDE with a citation.")
        side = SIDE_OVERRIDE[city]
    return {"city": city, "n_pairs": len(lateral), "overridden": city in SIDE_OVERRIDE,
            "opposing_on_right_frac": round(right_frac, 4),
            # opposing carriageway on the RIGHT => we drive on the LEFT
            "side": side,
            "margin": round(margin, 4),
            "median_abs_lateral_m": round(float(np.median(np.abs(lateral))), 1),
            "sign_check": sign_check(nodes, edges)}


def main() -> None:
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("driving_side")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", nargs="*", default=None)
    ap.add_argument("--check", action="store_true",
                    help="run the four ground-truth cities and PASS/FAIL the detector")
    args = ap.parse_args()

    cities = args.city or list(KNOWN_SIDE)
    rows = [city_report(c) for c in cities]
    for r in rows:
        truth = KNOWN_SIDE.get(r["city"])
        verdict = "" if truth is None else ("  OK" if truth == r["side"] else "  ** WRONG **")
        print(f"{r['city']:<22} side={r['side']:<5} opposing-right {r['opposing_on_right_frac']:.3f} "
              f"(n={r['n_pairs']:>5}, median |lat| {r['median_abs_lateral_m']:>4.1f} m) | "
              f"sign agreement {r['sign_check']['sign_agreement']:.3f} on "
              f"{r['sign_check']['n_clear_turns']:>6} turns{verdict}")

    if args.check:
        wrong = [r["city"] for r in rows if KNOWN_SIDE.get(r["city"]) not in (None, r["side"])]
        bad_sign = [r["city"] for r in rows if not r["sign_check"]["positive_is_right"]]
        print(f"\ndetector: {'PASS' if not wrong else 'FAIL on ' + ', '.join(wrong)}")
        print(f"turn-angle sign: {'positive = RIGHT everywhere' if not bad_sign else 'INCONSISTENT on ' + ', '.join(bad_sign)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows, "known_side": KNOWN_SIDE}, indent=1))
    logger.info("driving side -> %s", OUT)


if __name__ == "__main__":
    main()
