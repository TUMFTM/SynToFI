"""Is UTD19's `flow` a per-lane RATE, or a cross-section TOTAL? Decided per city, on evidence.

Reads each built city's extract (`data/cities/.../timeseries.parquet`, `detectors.parquet`,
`match_table.parquet`) and writes one verdict per city to `data/reports/flow_convention.json`. It reads the
match tables that `syntofi.utd19.build_city` writes, so it runs after the build; the build itself applies the
verdicts pinned in `configs/flow_convention.json` (the flow-convention rule of the label appendix), which this
report recomputes.

The label is built as `edge_total = Σ(flow × lanes_covered)` (`syntofi.utd19.build_city`, function
`aggregate_edge_totals`). That arithmetic is correct **only** if `flow` is already normalised per
lane, which is what the UTD19 manual claims:

    §7 — "flow: Flow in vehicles per hour for that detector. A reporting detector can span several
    lanes. The flow given in the data set is adjusted for this, i.e. it gives flow per hour and
    lane (veh/h-lane)."

That is a claim about 40 datasets assembled from 40 different agencies, and it need not hold
everywhere. Where it fails, multiplying by `lanes` applies the lane factor a **second** time and
the label is inflated by roughly the detector's lane count. Cities whose detectors are all
single-lane are immune either way (`flow × 1 == flow`), which is why the verdict is per city and
why most cities need no verdict at all.

## The common statistic

Every instrument produces, per detector lane-count `L`, a number `s_L` that the two hypotheses
predict differently:

    per-lane  →  s_L ∝ L⁰     (flat: a per-lane rate does not know how wide the road is)
    lane sum  →  s_L ∝ L¹     (linear: the reported number is L lanes' worth)

so each instrument reduces to one exponent `b` in `s_L = a·L^b`, fitted in logs and weighted by
sample count. `b ≈ 0` is per-lane, `b ≈ 1` is a lane sum, and anything between is **undecided** —
never rounded to the nearer hypothesis.

The direct A/B comparison and the relative occupancy check are *relative* to the city's own
single-lane detectors, so `a` is pinned to 1 and only the slope is fitted. The other four are
*absolute* — they carry their own physical reference — so they also work in a city that has no
single-lane detector to compare against, and their intercept `a` is a second read on the same
question.

| key | instrument | what it measures | needs |
|---|---|---|---|
| `i1_direct_ab` | direct A/B comparison | an OSM edge of width L measured by L single-lane detectors, vs one L-lane detector | both configurations in one city |
| `i2_occ_relative` | relative occupancy check | `flow/occ` is a speed proxy and cannot depend on lane count | usable `occ`, a 1-lane baseline |
| `i3_occ_absolute` | absolute occupancy check | `flow/occ · L_eff` is an implied speed; compare to the edge's OSM speed limit | usable `occ`, matched edges |
| `i4_capacity` | capacity-ceiling check | a lane cannot carry more than saturation flow, however wide the road | nothing (reported, does not vote) |
| `i5_speed` | vehicle-length check | `L_eff = occ · v / q` is an effective vehicle length, ~7 m for a real loop | the `speed` column, measured `occ` |
| `i6_density` | density check | the upper tail of `k = q/v` per lane is bounded by jam density, whatever the road's width | the `speed` column |

## Occupancy can be a derived column

The manual says UTD19 "collected at least two out of the three" variables, so in some cities the
third was computed: `occ = flow × 10 m / speed` holds to every digit on every row. There `q/occ`
collapses to `v/10` and stops depending on `q`, so the two occupancy checks and the vehicle-length
check are **blind rather than wrong** — they return a clean, plausible, meaningless number.
`occ_provenance` detects this per city and switches them off. The density check still works: `q/v`
is still proportional to `q` and uses only the two measured columns.

The direct A/B comparison is the strongest evidence — it compares two ways of measuring *the same
road* — but only cities that instrument some cross-sections one way and some the other have it.
Where it is available it decides, and another channel that contradicts it makes the city undecided
(`combine`).

## Occupancy units are not uniform either

Some cities report `occ` as a percentage, the others as a fraction. `occ_scale` tells the two apart
by the share of values above 1.0, and raises for a city between the two regimes rather than
assigning it to the nearer one.

Run:  python -m syntofi.utd19.flow_convention
      python -m syntofi.utd19.flow_convention --cities madrid_2017_core london_2015_core
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OUT = Path("data/reports/flow_convention.json")
UTD19 = Path("data/UTD19")
SPEED_CACHE = Path("data/reports/utd19_speed_sample.parquet")

PER_LANE = "per_lane"
LANE_SUM = "lane_sum"
UNDECIDED = "undecided"
NOT_APPLICABLE = "not_applicable"
UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class FlowConventionConfig:
    #: Free-flow occupancy window. Low enough that speed is still ~free-flow (so `flow/occ` is a
    #: constant), high enough that the quotient is not dominated by quantisation at occ→0.
    occ_lo: float = 0.02
    occ_hi: float = 0.10
    #: Minimum samples in a lane group before it contributes a point to a fit.
    min_samples: int = 300
    #: Minimum edges per side for the direct A/B comparison.
    ab_min_edges: int = 5
    #: Effective vehicle + detection-zone length (m). A loop sees a car over roughly its own
    #: length plus the vehicle's, so ~7.5 m; only the ORDER matters here, and the intercept is
    #: reported so a reader can re-derive with their own constant.
    l_eff_m: float = 7.5
    #: Saturation flow of one lane (veh/h). Signalised urban lanes top out near 1 800–2 000;
    #: uninterrupted lanes near 2 200. Used only as the capacity-ceiling check's reference level.
    capacity_veh_h_lane: float = 2000.0
    #: Quantile of the flow distribution the capacity-ceiling check reads as "the busiest it gets".
    capacity_quantile: float = 0.999
    #: Quantile of the per-detector flow distribution the direct A/B comparison compares (busy but
    #: not extreme).
    busy_quantile: float = 0.75
    #: `b` at or below this is per-lane; at or above `b_sum_min` is a lane sum; between is undecided.
    b_per_lane_max: float = 0.30
    b_sum_min: float = 0.70
    #: Share of `occ` values above 1.0 at or above which a city reports percent; at or below
    #: `occ_fraction_max_frac` it reports a fraction. In between, `occ_scale` raises.
    occ_percent_min_frac: float = 0.50
    occ_fraction_max_frac: float = 0.01
    #: `occ` is DERIVED rather than measured if `occ·v/q` has essentially no spread across the
    #: whole city — some UTD19 cities compute it as `flow × 10 m / speed`, exactly, every row.
    l_eff_degenerate_max_iqr: float = 0.01
    #: Density check: `k = q/v` blows up as v→0, so intervals below this speed are excluded rather
    #: than allowed to dominate the upper tail.
    speed_floor_kmh: float = 3.0
    #: The density check reads this upper quantile of density, where the physical ceiling lives.
    density_quantile: float = 0.99
    #: Jam density of one lane (veh/km) — vehicle length plus stopped gap, ~7 m, so ~140. Only
    #: the density check's intercept is read against it; the slope does not depend on the constant.
    jam_density_veh_km_lane: float = 140.0
    #: Instruments, in the order they are reported.
    instruments: tuple[str, ...] = ("i1_direct_ab", "i2_occ_relative", "i3_occ_absolute",
                                    "i4_capacity", "i5_speed", "i6_density")
    #: Independent evidence channels. Instruments inside one channel share a measurement, so
    #: their agreement is not corroboration — only agreement ACROSS channels is.
    channels: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("direct", ("i1_direct_ab",)),
        ("occupancy", ("i2_occ_relative", "i3_occ_absolute")),
        ("speed", ("i5_speed", "i6_density")),
    )
    #: Reported, never voting. See `i4_capacity` for why it has no calibrated null.
    corroborating: tuple[str, ...] = ("i4_capacity",)


# ----------------------------------------------------------------------
# Shared primitives
# ----------------------------------------------------------------------

def occ_scale(occ: pd.Series, cfg: FlowConventionConfig) -> float:
    """Divisor that turns this city's `occ` into a fraction in [0, 1]. Raises if ambiguous.

    UTD19 cities report `occ` either as a fraction or as a percentage. A city between the two
    thresholds raises: guessing would rescale every occupancy-based instrument by 100×.
    """
    o = occ.dropna()
    if o.empty:
        raise ValueError("no occupancy values")
    frac_gt1 = float((o > 1.0).mean())
    if frac_gt1 >= cfg.occ_percent_min_frac:
        return 100.0
    if frac_gt1 <= cfg.occ_fraction_max_frac:
        return 1.0
    raise ValueError(f"occupancy scale is ambiguous: {100*frac_gt1:.1f}% of values exceed 1.0, "
                     f"which is neither a fraction ({100*cfg.occ_fraction_max_frac:.0f}%) nor "
                     f"a percentage ({100*cfg.occ_percent_min_frac:.0f}%)")


def occ_provenance(speed: pd.DataFrame | None, occ_divisor: float | None,
                   cfg: FlowConventionConfig) -> dict:
    """Is this city's `occ` a measurement, or arithmetic on `flow` and `speed`?

    Some UTD19 cities report an occupancy that satisfies `occ = flow × 10 m / speed` to every
    digit on every row — one implied vehicle length for the entire city. Their occupancy is a
    derived column, not a sensor reading.

    That matters here because it makes `flow/occ` identically `speed/10` **whatever the flow
    convention is**, so the occupancy instruments stop being physics and become tautology: a
    check whose own reference is wrong fails silently while looking healthy.

    Only decidable where the `speed` column exists and the occupancy scale is resolved. Elsewhere
    the answer is `unknown`, which is reported rather than assumed to be `measured`.
    """
    if speed is None or not len(speed) or occ_divisor is None:
        return {"status": "unknown", "reason": "no speed column to test the identity against"}
    s = speed[(speed["flow"] > 0) & (speed["speed"] > 0) & (speed["occ"] > 0)]
    if len(s) < cfg.min_samples:
        return {"status": "unknown", "reason": "too few rows with flow, occupancy and speed"}
    l_eff = (s["occ"] / occ_divisor) * (s["speed"] * 1000.0) / s["flow"]
    med = float(l_eff.median())
    iqr = float(l_eff.quantile(0.75) - l_eff.quantile(0.25))
    spread = iqr / med if med > 0 else np.inf
    derived = spread <= cfg.l_eff_degenerate_max_iqr
    return {"status": "derived_from_flow_and_speed" if derived else "measured",
            "implied_length_p50_m": round(med, 3),
            "implied_length_iqr_over_p50": round(spread, 5),
            "n_distinct_implied_lengths": int(l_eff.round(4).nunique()),
            "n_rows": int(len(s))}


def fit_lane_exponent(points: dict[int, tuple[float, int]], pin_intercept: bool) -> dict:
    """Fit `s_L = a · L^b` in logs, weighted by sample count. Returns {a, b, n_points, r2}.

    `points` maps lane count → (statistic, n). `pin_intercept` forces `a = 1`, which is right for
    an instrument already expressed relative to the city's own single-lane detectors: its L=1
    point is 1.0 by construction and carries no information about the level.

    Raises if there is not enough spread in `L` to identify a slope — a single lane count cannot
    tell a flat law from a linear one, and returning a number there would invent one.
    """
    usable = {L: (s, n) for L, (s, n) in points.items() if L >= 1 and s > 0 and np.isfinite(s)}
    if pin_intercept:
        usable.pop(1, None)          # pinned: the baseline point is 1.0 by construction
    if len({L for L in usable if L > 1}) == 0:
        raise ValueError("no lane group above 1 with a usable statistic")
    x = np.log(np.array([float(L) for L in usable], dtype=float))
    y = np.log(np.array([s for s, _ in usable.values()], dtype=float))
    w = np.array([float(n) for _, n in usable.values()], dtype=float)

    if pin_intercept:
        b = float((w * x * y).sum() / (w * x * x).sum())
        a = 1.0
        pred = b * x
    else:
        if len(np.unique(x)) < 2:
            raise ValueError("an absolute instrument needs two distinct lane counts for a slope")
        design = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(design * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)
        a, b = float(np.exp(coef[0])), float(coef[1])
        pred = coef[0] + coef[1] * x

    ss_res = float((w * (y - pred) ** 2).sum())
    ss_tot = float((w * (y - np.average(y, weights=w)) ** 2).sum())
    return {"a": round(a, 4), "b": round(b, 4), "n_points": len(usable),
            "r2": round(1.0 - ss_res / ss_tot, 4) if ss_tot > 0 else None,
            "by_lanes": {int(L): {"stat": round(float(s), 4), "n": int(n)}
                         for L, (s, n) in sorted(usable.items())}}


def verdict_from_b(b: float, cfg: FlowConventionConfig) -> str:
    if b <= cfg.b_per_lane_max:
        return PER_LANE
    if b >= cfg.b_sum_min:
        return LANE_SUM
    return UNDECIDED


def _unavailable(reason: str) -> dict:
    return {"verdict": UNAVAILABLE, "reason": reason}


# ----------------------------------------------------------------------
# The instruments
# ----------------------------------------------------------------------

def i1_direct_ab(ts: pd.DataFrame, mt: pd.DataFrame, cfg: FlowConventionConfig) -> dict:
    """An OSM edge of width L, measured by L single-lane detectors vs one L-lane detector.

    The gold standard: both groups measure roads of the same tagged width in the same city, so a
    difference between them is a property of the reporting convention and not of the road. Under
    the manual's claim the two read the same number; under a lane sum the single detector reads L
    times as much.
    """
    busy = ts.groupby("detid")["flow"].quantile(cfg.busy_quantile).rename("busy")
    m = mt.merge(busy, left_on="detid", right_index=True, how="inner")
    if m.empty:
        return _unavailable("no contributing detector has a flow series")
    g = m.groupby("edge_id").agg(n_det=("detid", "size"), max_cov=("lanes_covered", "max"),
                                 osm=("osm_lanes", "first"), busy=("busy", "mean"))
    points, detail = {}, {}
    for L in sorted({int(v) for v in g["osm"].dropna().unique() if v >= 2}):
        a_side = g[(g["osm"] == L) & (g["n_det"] == L) & (g["max_cov"] == 1)]
        b_side = g[(g["osm"] == L) & (g["n_det"] == 1) & (g["max_cov"] == L)]
        if len(a_side) < cfg.ab_min_edges or len(b_side) < cfg.ab_min_edges:
            continue
        ratio = float(b_side["busy"].median() / a_side["busy"].median())
        points[L] = (ratio, min(len(a_side), len(b_side)))
        detail[L] = {"n_edges_single_lane_detectors": int(len(a_side)),
                     "n_edges_one_wide_detector": int(len(b_side)),
                     "per_lane_side": round(float(a_side["busy"].median()), 1),
                     "wide_side": round(float(b_side["busy"].median()), 1),
                     "ratio": round(ratio, 3)}
    if not points:
        return _unavailable(f"no OSM width has both configurations at n>={cfg.ab_min_edges}")
    fit = fit_lane_exponent(points, pin_intercept=True)
    return {"verdict": verdict_from_b(fit["b"], cfg), **fit, "detail": detail}


def i2_occ_relative(ts: pd.DataFrame, lanes: pd.Series, cfg: FlowConventionConfig) -> dict:
    """`flow/occ` is a speed proxy, so it cannot depend on how many lanes a detector spans.

    At free flow `q = occ · v / L_eff`, hence `q/occ = v/L_eff` — a property of the traffic and the
    loop, not of the cross-section. Measured against the city's own single-lane detectors, so the
    city's speeds and loop geometry cancel.
    """
    m = _free_flow_frame(ts, lanes, cfg)
    if m is None:
        return _unavailable("no usable occupancy in the free-flow window")
    m["ratio"] = m["flow"] / m["occ"]
    stat = m.groupby("lanes")["ratio"].median()
    n = m.groupby("lanes").size()
    if 1 not in stat.index or n.get(1, 0) < cfg.min_samples:
        return _unavailable("no single-lane baseline with enough samples")
    base = float(stat.loc[1])
    points = {int(L): (float(stat.loc[L] / base), int(n.loc[L]))
              for L in stat.index if n.loc[L] >= cfg.min_samples}
    try:
        fit = fit_lane_exponent(points, pin_intercept=True)
    except ValueError as exc:
        return _unavailable(str(exc))
    return {"verdict": verdict_from_b(fit["b"], cfg),
            "baseline_flow_per_occ": round(base, 1), **fit}


def i3_occ_absolute(ts: pd.DataFrame, lanes: pd.Series, limits: pd.Series,
                    cfg: FlowConventionConfig) -> dict:
    """`flow/occ · L_eff` is an implied free-flow speed. Compare it to the road's own speed limit.

    Absolute, so it needs no single-lane baseline — which matters, because a city can be entirely
    instrumented with multi-lane detectors, and then the direct A/B comparison and the relative
    occupancy check both have nothing to stand on. A
    per-lane rate implies a speed near the limit; a lane sum implies L times the limit, which for
    L≥2 is a speed no urban street carries.
    """
    m = _free_flow_frame(ts, lanes, cfg)
    if m is None:
        return _unavailable("no usable occupancy in the free-flow window")
    m = m.join(limits.rename("limit_ms"), on="detid")
    m = m[m["limit_ms"] > 0].dropna(subset=["limit_ms"])
    if len(m) < cfg.min_samples:
        return _unavailable("too few detectors matched to an edge with a speed limit")
    # At free flow q = occ·v/L_eff, so v = (q/occ)·L_eff: veh/h per unit occupancy times metres
    # gives m/h, and ÷ 3600 gives m/s.
    m["implied_ms"] = (m["flow"] / m["occ"]) * cfg.l_eff_m / 3600.0
    m["excess"] = m["implied_ms"] / m["limit_ms"]
    stat = m.groupby("lanes")["excess"].median()
    n = m.groupby("lanes").size()
    points = {int(L): (float(stat.loc[L]), int(n.loc[L]))
              for L in stat.index if n.loc[L] >= cfg.min_samples}
    single = {"implied_speed_over_limit": {int(L): round(float(v), 3) for L, v in stat.items()}}
    try:
        fit = fit_lane_exponent(points, pin_intercept=False)
    except ValueError as exc:
        return _unavailable(str(exc))
    return {"verdict": verdict_from_b(fit["b"], cfg), **fit, **single}


def i4_capacity(ts: pd.DataFrame, lanes: pd.Series, cfg: FlowConventionConfig) -> dict:
    """A single lane cannot carry more than saturation flow, however many lanes sit beside it.

    **Reported, but it does not vote.** The other instruments have a calibrated null: physics
    says their `b` is exactly 0 under the per-lane hypothesis. This one does not — wide roads are
    genuinely busier per lane than narrow ones, by an unknown city-specific amount, so its null is
    "0 plus a confound". Across UTD19 that confound is as wide as the per-lane/lane-sum gap the
    check would have to resolve.

    Kept because its intercept is still informative: `a` says how close the busiest single-lane
    readings sit to saturation, which is a sanity check on the whole city.
    """
    m = ts.join(lanes.rename("lanes"), on="detid").dropna(subset=["lanes"])
    m = m[m["flow"] > 0]
    if m.empty:
        return _unavailable("no positive flow readings")
    stat = m.groupby("lanes")["flow"].quantile(cfg.capacity_quantile) / cfg.capacity_veh_h_lane
    n = m.groupby("lanes").size()
    points = {int(L): (float(stat.loc[L]), int(n.loc[L]))
              for L in stat.index if n.loc[L] >= cfg.min_samples}
    try:
        fit = fit_lane_exponent(points, pin_intercept=False)
    except ValueError as exc:
        return _unavailable(str(exc))
    return {"verdict": verdict_from_b(fit["b"], cfg),
            "capacity_ref_veh_h_lane": cfg.capacity_veh_h_lane, **fit}


def i5_speed(sp: pd.DataFrame, lanes: pd.Series, cfg: FlowConventionConfig) -> dict:
    """`L_eff = occ · v / q` is an effective vehicle length — about 7 m for a real loop.

    Reads speed from the dataset's `speed` column instead of assuming one. Under a lane sum the
    implied length comes out at `7/L` metres, which is not a car.
    """
    m = sp.join(lanes.rename("lanes"), on="detid").dropna(subset=["lanes"])
    m = m[(m["flow"] > 0) & (m["speed"] > 0) & (m["occ"] > 0)]
    if len(m) < cfg.min_samples:
        return _unavailable("too few rows with flow, occupancy and speed all present")
    m["l_eff"] = m["occ"] * (m["speed"] * 1000.0) / m["flow"]
    # s_L must RISE with L under a lane sum, so invert the length into the common orientation
    stat = cfg.l_eff_m / m.groupby("lanes")["l_eff"].median()
    n = m.groupby("lanes").size()
    points = {int(L): (float(stat.loc[L]), int(n.loc[L]))
              for L in stat.index if n.loc[L] >= cfg.min_samples}
    lengths = {int(L): round(float(cfg.l_eff_m / v), 2) for L, v in stat.items()}
    try:
        fit = fit_lane_exponent(points, pin_intercept=False)
    except ValueError as exc:
        return _unavailable(str(exc))
    return {"verdict": verdict_from_b(fit["b"], cfg), **fit,
            "implied_vehicle_length_m": lengths}


def i6_density(sp: pd.DataFrame, lanes: pd.Series, cfg: FlowConventionConfig) -> dict:
    """Density `k = q/v`, whose per-lane ceiling is a physical constant: ~140 veh/km at jam.

    Built only from flow and speed, so it still works where occupancy is derived
    (`occ_provenance`): there `q/occ` collapses to `v/10` and carries nothing about `q`, but `q/v`
    stays proportional to `q`.

    Read at the **upper tail**, not the middle. A lane's density ceiling is set by vehicle length
    and stopped gap, so it is the same on a one-lane street and a four-lane arterial — which makes
    the tail lane-independent under per-lane reporting and proportional to `L` under a lane sum.
    The middle of the distribution has no such anchor: it says how empty the road usually is,
    which is a property of the road and not of the reporting convention.

    No UTD19 city has both a `speed` column and a direct A/B pairing, so this check rests on its
    physical anchor alone. Its intercept is reported in veh/km/lane so that anchor can be checked.
    """
    m = sp.join(lanes.rename("lanes"), on="detid").dropna(subset=["lanes"])
    m = m[(m["flow"] > 0) & (m["speed"] >= cfg.speed_floor_kmh)]
    if len(m) < cfg.min_samples:
        return _unavailable("too few rows with flow and a speed above the floor")
    m["k"] = m["flow"] / m["speed"]                       # veh/km across the detector's lanes
    tail = m.groupby("lanes")["k"].quantile(cfg.density_quantile)
    stat = tail / cfg.jam_density_veh_km_lane
    n = m.groupby("lanes").size()
    points = {int(L): (float(stat.loc[L]), int(n.loc[L]))
              for L in stat.index if n.loc[L] >= cfg.min_samples}
    try:
        fit = fit_lane_exponent(points, pin_intercept=False)
    except ValueError as exc:
        return _unavailable(str(exc))
    return {"verdict": verdict_from_b(fit["b"], cfg), **fit,
            "tail_density_veh_km": {int(L): round(float(v), 1) for L, v in tail.items()},
            "tail_density_per_lane": {int(L): round(float(v) / int(L), 1)
                                      for L, v in tail.items()},
            "jam_reference_veh_km_lane": cfg.jam_density_veh_km_lane}


def _free_flow_frame(ts: pd.DataFrame, lanes: pd.Series,
                     cfg: FlowConventionConfig) -> pd.DataFrame | None:
    """Rows in the free-flow occupancy window, with the detector's lane count attached."""
    if ts["occ"].notna().sum() == 0:
        return None
    m = ts.join(lanes.rename("lanes"), on="detid").dropna(subset=["lanes", "occ"])
    m = m[(m["occ"] > cfg.occ_lo) & (m["occ"] < cfg.occ_hi) & (m["flow"] > 0)]
    return None if len(m) < cfg.min_samples else m


# ----------------------------------------------------------------------
# Per city
# ----------------------------------------------------------------------

def city_convention(city: str, cfg: FlowConventionConfig,
                    speed: pd.DataFrame | None = None,
                    inject_lane_sum: bool = False) -> dict:
    """Run every applicable instrument on one city and combine them into one verdict.

    `inject_lane_sum` multiplies every reading by its detector's lane count before the
    instruments see it, turning the city into a synthetic lane-sum city whose truth is known. Every
    instrument that fits a `b` (the non-voting capacity-ceiling check included) must then report it
    exactly 1.0 higher than on the untouched data — that is the self-test in `--selftest`, and an
    instrument that fails it is not measuring what its docstring claims.
    """
    from syntofi.utils.city_paths import city_dir

    cdir = city_dir(city)
    det = pd.read_parquet(cdir / "detectors.parquet", columns=["detid", "lanes"])
    det["detid"] = det["detid"].astype(str)
    lanes = det.dropna(subset=["lanes"]).set_index("detid")["lanes"].astype(float)
    if lanes.empty:
        raise ValueError(f"{city}: no detector has a lane count, so the convention cannot be decided")
    max_lanes = int(lanes.max())

    out: dict = {"city": city, "n_detectors": int(len(det)),
                 "max_detector_lanes": max_lanes,
                 "lane_histogram": {int(k): int(v)
                                    for k, v in lanes.value_counts().sort_index().items()}}

    if max_lanes <= 1:
        # `flow × 1 == flow`: the two hypotheses make identical labels, so there is nothing to
        # decide and nothing a correction could change.
        out["verdict"] = NOT_APPLICABLE
        out["reason"] = "every detector spans exactly one lane"
        out["instruments"] = {}
        return out

    ts = pd.read_parquet(cdir / "timeseries.parquet")
    ts["detid"] = ts["detid"].astype(str)
    ts = ts.set_index("detid")

    if inject_lane_sum:
        ts["flow"] = ts["flow"] * ts.index.map(lanes)
        if speed is not None and len(speed):
            speed = speed.assign(flow=speed["flow"] * speed["detid"].map(lanes))
        out["injected"] = "flow *= detector lanes (synthetic lane-sum control)"

    if ts["occ"].notna().sum():
        try:
            scale = occ_scale(ts["occ"], cfg)
        except ValueError as exc:
            logger.warning("%s: %s — occupancy instruments disabled", city, exc, exc_info=True)
            scale, out["occ_scale_error"] = None, str(exc)
        if scale is not None:
            ts["occ"] = ts["occ"] / scale
            out["occ_scale"] = scale
            out["occ_over_one_pct"] = round(100.0 * float((ts["occ"] > 1.0).mean()), 4)
    else:
        out["occ_scale"] = None

    mt = pd.read_parquet(cdir / "match_table.parquet",
                         columns=["detid", "edge_id", "lanes_covered", "osm_lanes", "status"])
    mt["detid"] = mt["detid"].astype(str)
    mt = mt[mt["status"].isin(("ok", "ambiguous_kept"))]

    nodes = pd.read_csv(cdir / "graph_nodes.csv", dtype={"osm_edge_id": str})
    limit_by_edge = nodes.set_index("osm_edge_id")["speed"]
    limits = mt.set_index("detid")["edge_id"].map(limit_by_edge)

    prov = occ_provenance(speed, out.get("occ_scale"), cfg)
    out["occ_provenance"] = prov
    occ_is_evidence = prov["status"] != "derived_from_flow_and_speed"
    # the reason recorded for the instruments a derived occupancy blinds; read only when it is derived
    occ_blind = None if occ_is_evidence else (
        "occupancy is computed as `flow × {:.0f} m / speed`, so `flow/occ` is `speed/L_eff`"
        " by construction and cannot discriminate the two conventions"
    ).format(prov["implied_length_p50_m"])

    inst = {
        "i1_direct_ab": i1_direct_ab(ts.reset_index()[["detid", "flow"]], mt, cfg),
        "i4_capacity": i4_capacity(ts[["flow"]], lanes, cfg),
    }
    if occ_is_evidence:
        inst["i2_occ_relative"] = i2_occ_relative(ts, lanes, cfg)
        inst["i3_occ_absolute"] = i3_occ_absolute(ts, lanes, limits, cfg)
    else:
        inst["i2_occ_relative"] = _unavailable(occ_blind)
        inst["i3_occ_absolute"] = _unavailable(occ_blind)

    if speed is None or not len(speed):
        inst["i5_speed"] = _unavailable("city reports no speed column")
        inst["i6_density"] = _unavailable("city reports no speed column")
    else:
        sp = speed.set_index("detid")
        # The density check needs only flow and speed, so it survives a derived occupancy.
        inst["i6_density"] = i6_density(sp, lanes, cfg)
        if out.get("occ_scale") is None:
            inst["i5_speed"] = _unavailable("occupancy scale unresolved, so `occ·v/q` has no unit")
        elif not occ_is_evidence:
            # `occ·v/q` is the very identity that generated `occ`; it returns L_eff by definition.
            inst["i5_speed"] = _unavailable(occ_blind)
        else:
            inst["i5_speed"] = i5_speed(sp.assign(occ=sp["occ"] / out["occ_scale"]), lanes, cfg)

    out["instruments"] = {k: inst[k] for k in cfg.instruments if k in inst}
    out.update(combine(out["instruments"], cfg))
    return out


def combine(inst: dict, cfg: FlowConventionConfig) -> dict:
    """One verdict per city. Disagreement is `undecided`, never a majority vote.

    Combined by **channel**, not by instrument. The two occupancy checks both divide by the same
    occupancy column, so their agreeing with each other is not corroboration — it is one
    measurement read twice. Counting them as two votes would make a single-channel call look
    doubly supported. The channels are:

      * `direct` (`i1_direct_ab`) — two ways of measuring the same road. The strongest evidence.
      * `occupancy` (`i2_occ_relative` + `i3_occ_absolute`) — must agree internally, or the
        channel abstains.
      * `speed` (`i5_speed` + `i6_density`) — speed-based evidence; must agree internally.

    The capacity-ceiling check (`i4_capacity`) is reported and never votes (see its docstring).

    Where `direct` is available it decides, and any other channel contradicting it makes the city
    undecided rather than being outvoted. Otherwise every available channel must agree.
    `confidence` records how much was actually behind the call, so a downstream consumer can
    demand more than one channel without re-deriving it.
    """
    verdicts = {k: v["verdict"] for k, v in inst.items()}
    chan: dict[str, str] = {}
    for name, members in cfg.channels:
        ran = [verdicts[m] for m in members if verdicts.get(m) not in (None, UNAVAILABLE)]
        if not ran:
            continue           # the channel could not be run at all — distinct from abstaining
        # A channel speaks only if every instrument in it that ran says the same decided thing.
        chan[name] = ran[0] if len(set(ran)) == 1 and ran[0] in (PER_LANE, LANE_SUM) else UNDECIDED

    base = {"channels": chan,
            "instrument_verdicts": {k: v for k, v in verdicts.items() if v != UNAVAILABLE},
            "corroborating": {k: verdicts.get(k) for k in cfg.corroborating}}
    decided = {k: v for k, v in chan.items() if v in (PER_LANE, LANE_SUM)}

    if not decided:
        return {**base, "verdict": UNDECIDED, "confidence": "none",
                "reason": ("every channel abstained" if chan else
                           "no channel could be run — no usable occupancy, speed or A/B pairing")}

    if "direct" in decided:
        gold = decided["direct"]
        contra = {k: v for k, v in decided.items() if v != gold}
        if contra:
            return {**base, "verdict": UNDECIDED, "confidence": "none",
                    "reason": f"the direct A/B says {gold} but {sorted(contra)} disagree"}
        return {**base, "verdict": gold,
                "confidence": "direct" if len(decided) == 1 else "direct+corroborated",
                "reason": f"direct A/B, {len(decided) - 1} other channel(s) agreeing"}

    if len(set(decided.values())) > 1:
        return {**base, "verdict": UNDECIDED, "confidence": "none",
                "reason": f"channels disagree: {decided}"}
    only = next(iter(decided.values()))
    return {**base, "verdict": only,
            "confidence": "single_channel" if len(decided) == 1 else "multi_channel",
            "reason": f"{'+'.join(sorted(decided))} channel(s), no contradiction"}


# ----------------------------------------------------------------------
# The speed column (not carried in the per-city extract)
# ----------------------------------------------------------------------

def load_speed_sample(refresh: bool = False) -> pd.DataFrame:
    """Every UTD19 row that reports flow, occupancy AND speed, cached as one parquet.

    `build_city` does not keep `speed` at ingest, so the vehicle-length and density checks read it
    from `utd19_u.csv`. One scan for all cities rather than one per city.
    """
    if SPEED_CACHE.is_file() and not refresh:
        return pd.read_parquet(SPEED_CACHE)
    import duckdb

    SPEED_CACHE.parent.mkdir(parents=True, exist_ok=True)
    logger.info("scanning utd19_u.csv for the speed column (one pass)")
    df = duckdb.connect().execute(
        "SELECT city, detid, flow, occ, speed "
        f"FROM read_csv_auto('{UTD19}/utd19_u.csv', header=True) "
        "WHERE speed IS NOT NULL AND flow IS NOT NULL AND occ IS NOT NULL "
        "AND (error IS NULL OR error = 0)").df()
    df["detid"] = df["detid"].astype(str)
    # duckdb types this column VARCHAR from the CSV; a non-numeric speed must stop the run.
    df["speed"] = pd.to_numeric(df["speed"], errors="raise")
    df.to_parquet(SPEED_CACHE, index=False)
    logger.info("cached %d speed-bearing rows for %d cities → %s",
                len(df), df["city"].nunique(), SPEED_CACHE)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", nargs="*", default=None)
    ap.add_argument("--refresh-speed", action="store_true",
                    help="rescan utd19_u.csv for the speed column instead of using the cache")
    ap.add_argument("--selftest", action="store_true",
                    help="also run every city with flow *= lanes injected; each instrument's b "
                         "must rise by exactly 1.0 or it is not measuring what it claims")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from syntofi.provenance import provenance
    from syntofi.utils.rosters import built_census
    from syntofi.utils.city_paths import city_dir

    from syntofi.utd19.build_city import extract_utd19_city

    # every UTD19 city whose road graph is on disk; its detector extract is read from UTD19 if absent
    cities = args.cities or [c for c in built_census() if (city_dir(c) / "graph_nodes.csv").is_file()]
    for c in cities:
        extract_utd19_city(c.replace("_core", "").rsplit("_", 1)[0], city_dir(c))
    cfg = FlowConventionConfig()

    speed_all = load_speed_sample(refresh=args.refresh_speed)
    by_city = {c: g.drop(columns=["city"]) for c, g in speed_all.groupby("city")}

    rows, failed = [], {}
    for c in cities:
        code = c.replace("_core", "").rsplit("_", 1)[0]
        try:
            rows.append(city_convention(c, cfg, speed=by_city.get(code)))
        except (FileNotFoundError, ValueError, KeyError) as exc:
            logger.error("%s failed: %s", c, exc, exc_info=True)
            failed[c] = str(exc)
    if failed:
        # A partial sweep must not write a clean-looking artifact: the JSON would be
        # indistinguishable from a complete run.
        raise SystemExit(f"{len(failed)} of {len(cities)} cities failed: {failed}")

    selftest = None
    if args.selftest:
        selftest = run_selftest(rows, cities, cfg, by_city)

    df = pd.DataFrame([{
        "city": r["city"].replace("_core", ""),
        "max_lanes": r["max_detector_lanes"],
        "verdict": r["verdict"],
        "confidence": r.get("confidence", ""),
        "occ": (r.get("occ_provenance") or {}).get("status", ""),
        **{f"b_{k.split('_')[0]}": r["instruments"].get(k, {}).get("b")
           for k in cfg.instruments},
        "reason": r.get("reason", ""),
    } for r in rows])
    order = {LANE_SUM: 0, UNDECIDED: 1, PER_LANE: 2, NOT_APPLICABLE: 3}
    df = df.sort_values(["verdict", "city"], key=lambda s: s.map(order) if s.name == "verdict" else s)

    print("\n## UTD19 flow convention per city\n")
    print("b = exponent in s = a·L^b over detector lane count L.  b≈0 per-lane, b≈1 lane sum.")
    print(f"decision band: per-lane b<={cfg.b_per_lane_max}, lane-sum b>={cfg.b_sum_min}")
    print("b_i4 is reported but does NOT vote — it has no calibrated null (see i4_capacity).\n")
    with pd.option_context("display.width", 250, "display.max_rows", 60,
                           "display.max_colwidth", 44):
        print(df.to_string(index=False))
    print("\n" + df["verdict"].value_counts().to_string())

    if selftest is not None:
        print("\n## Instrument self-test — inject `flow *= lanes`, every b must rise by exactly 1\n")
        print(pd.DataFrame(selftest["per_instrument"]).to_string(index=False))
        bad = selftest["failures"]
        print(f"\n{len(bad)} of {selftest['n_checks']} (city, instrument) checks off by >0.05"
              + (f": {bad}" if bad else ""))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"provenance": provenance(),
                               "config": {k: v for k, v in vars(cfg).items()
                                          if not k.startswith("_")},
                               "selftest": selftest,
                               "cities": rows}, indent=2, default=str))
    print(f"\n→ {out}")


def run_selftest(rows: list[dict], cities: list[str], cfg: FlowConventionConfig,
                 by_city: dict) -> dict:
    """Re-run every city with a known lane-sum injected; each instrument's `b` must rise by 1.

    A sensitivity test, not a specificity one: it proves an instrument responds to the thing it
    claims to measure, at the right magnitude. An instrument that comes back with Δb of 0.4 is
    diluted by something it does not model and cannot be read against a fixed decision band.
    """
    base = {r["city"]: r for r in rows}
    per_inst: dict[str, list[float]] = {}
    failures = []
    n_checks = 0
    for c in cities:
        if base[c]["verdict"] == NOT_APPLICABLE:
            continue
        code = c.replace("_core", "").rsplit("_", 1)[0]
        inj = city_convention(c, cfg, speed=by_city.get(code), inject_lane_sum=True)
        for name, before in base[c]["instruments"].items():
            after = inj["instruments"].get(name, {})
            if before.get("b") is None or after.get("b") is None:
                continue
            delta = after["b"] - before["b"]
            per_inst.setdefault(name, []).append(delta)
            n_checks += 1
            if abs(delta - 1.0) > 0.05:
                failures.append({"city": c.replace("_core", ""), "instrument": name,
                                 "delta_b": round(delta, 4)})
    return {"n_checks": n_checks, "failures": failures,
            "per_instrument": [{"instrument": k, "n": len(v),
                                "delta_b_p50": round(float(np.median(v)), 4),
                                "delta_b_min": round(float(np.min(v)), 4),
                                "delta_b_max": round(float(np.max(v)), 4)}
                               for k, v in sorted(per_inst.items())]}


if __name__ == "__main__":
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("flow_convention")
    main()
