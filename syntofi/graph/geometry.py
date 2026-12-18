"""Planar geometry for snapping a detector onto a road network (numpy over coordinates).

Shared by the UTD19 and LargeST pipelines (`syntofi/utd19`, `syntofi/largest`); it touches no data source.

**Why the distances are perpendicular and the angles are directed** — the two rules these functions
exist to enforce:

* `point_polyline_dist` projects onto the line *segments*. Taking the minimum distance to a
  polyline's vertices measures how finely the line was drawn, not how far the point is.
* `angular_diff_deg` is directed, in [0, 180]. Folding to mod-180 makes the two carriageways of a
  divided road identical, which is exactly the confusion a direction-aware match removes.
"""
import numpy as np

R_EARTH_M = 6_371_000.0


def local_xy(lat, lon, lat0_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular metres about a SINGLE reference latitude `lat0_rad` → (x, y).

    One reference latitude for the whole study area is a correct local projection for distance and
    angle alike. Projecting each point at *its own* latitude is not conformal and shears every
    bearing.
    """
    return (np.radians(lon) * np.cos(lat0_rad) * R_EARTH_M, np.radians(lat) * R_EARTH_M)


def angular_diff_deg(a: float, b: float) -> float:
    """Smallest absolute DIRECTED angle between two bearings, in [0, 180]."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def point_polyline_dist(px: float, py: float, X: np.ndarray, Y: np.ndarray) -> float:
    """Shortest distance from a point to a polyline (segment-aware, not vertex-only)."""
    if len(X) == 1:
        return float(np.hypot(px - X[0], py - Y[0]))
    ax, ay = X[:-1], Y[:-1]
    dx, dy = X[1:] - ax, Y[1:] - ay
    seg_len_sq = dx * dx + dy * dy
    safe = np.where(seg_len_sq > 0, seg_len_sq, 1.0)
    t = np.clip(np.where(seg_len_sq > 0, ((px - ax) * dx + (py - ay) * dy) / safe, 0.0), 0.0, 1.0)
    return float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)).min())


def densify(X: np.ndarray, Y: np.ndarray, step_m: float) -> np.ndarray:
    """Polyline → points at most `step_m` apart, so a vertex KD-tree approximates body distance."""
    if len(X) == 1:
        return np.column_stack([X, Y])
    out = []
    for k in range(len(X) - 1):
        n = max(1, int(np.hypot(X[k + 1] - X[k], Y[k + 1] - Y[k]) // step_m))
        t = np.linspace(0.0, 1.0, n + 1)
        out.append(np.column_stack([X[k] + t * (X[k + 1] - X[k]), Y[k] + t * (Y[k + 1] - Y[k])]))
    return np.vstack(out)
