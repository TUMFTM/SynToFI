"""Per-city class-median speed/lane defaults for untagged OSM ways (`from_osm.per_city_class_defaults`).

The global `_SPEED_KMH` table is Eurocentric and wrong elsewhere, in both directions:
london trunk defaults to 80 km/h but is tagged 20 mph (32); nairobi living_street defaults to 10 but
is tagged 50 (5x); tokyo secondary 50 vs 30. Since speed is the travel-time weight
`t0 = length/speed` driving all routing, untagged ways take THIS city's per-class median instead.

Three properties matter above all: the feature is opt-in (without a class table the build is
unchanged), a class with too few tagged ways falls back rather than trusting a tiny sample, and
a city whose medians FLATTEN the class hierarchy keeps its level but recovers the global shape —
otherwise free-flow routing would ignore the road hierarchy entirely.
"""
import numpy as np
import pandas as pd
import pytest

from syntofi.graph import from_osm as fo


def _gdfs(n_primary_tagged=40, primary_kmh="40", n_res=50, res_lanes=None):
    """osmnx-shaped edges: `n_primary_tagged` tagged primaries plus untagged primaries/residentials."""
    rows = []
    for i in range(n_primary_tagged):
        rows.append({"u": i, "v": i + 1, "key": 0, "highway": "primary", "lanes": "4",
                     "maxspeed": primary_kmh, "length": 100.0, "oneway": False})
    for i in range(10):                      # untagged primaries — these get the imputed default
        rows.append({"u": 1000 + i, "v": 1001 + i, "key": 0, "highway": "primary",
                     "lanes": np.nan, "maxspeed": np.nan, "length": 100.0, "oneway": False})
    for i in range(n_res):                   # residentials, optionally lane-tagged
        rows.append({"u": 2000 + i, "v": 2001 + i, "key": 0, "highway": "residential",
                     "lanes": res_lanes, "maxspeed": np.nan, "length": 50.0, "oneway": True})
    gedges = pd.DataFrame(rows)
    ids = sorted(set(gedges.u) | set(gedges.v))
    gnodes = pd.DataFrame({"street_count": [3] * len(ids), "highway": [np.nan] * len(ids)},
                          index=ids)
    return gnodes, gedges


def test_class_median_replaces_the_global_default():
    _, gedges = _gdfs(n_primary_tagged=40, primary_kmh="40")
    kmh, _, _ = fo.per_city_class_defaults(gedges, min_tagged=20)
    assert kmh["primary"] == 40.0                       # the city's own median, not the global 60
    assert fo._SPEED_KMH["primary"] == 60               # global table untouched


def test_thin_classes_fall_back_to_the_global_default():
    """19 tagged ways is not a class median — trusting it would be worse than the global constant."""
    _, gedges = _gdfs(n_primary_tagged=19, primary_kmh="40")
    kmh, _, _ = fo.per_city_class_defaults(gedges, min_tagged=20)
    assert "primary" not in kmh


def test_a_city_with_no_tags_gets_an_empty_class_table():
    _, gedges = _gdfs(n_primary_tagged=0)
    kmh, lanes, _ = fo.per_city_class_defaults(gedges, min_tagged=20)
    assert kmh == {} and lanes == {}


def test_lane_medians_are_per_direction():
    """lanes=4 on a TWO-WAY way is 2 per direction — the median must be in the units it substitutes."""
    _, gedges = _gdfs(n_primary_tagged=40, primary_kmh="40")
    _, lanes, _ = fo.per_city_class_defaults(gedges, min_tagged=20)
    assert lanes["primary"] == 2


def test_absurd_outliers_do_not_move_the_median():
    _, gedges = _gdfs(n_primary_tagged=40, primary_kmh="40")
    gedges.loc[0, "maxspeed"] = "999"                   # OSM junk
    kmh, _, _ = fo.per_city_class_defaults(gedges, min_tagged=20)
    assert kmh["primary"] == 40.0                       # median, not mean


def test_list_valued_and_mph_tags_are_handled():
    _, gedges = _gdfs(n_primary_tagged=40, primary_kmh="40")
    gedges["maxspeed"] = gedges["maxspeed"].astype(object)
    gedges.at[1, "maxspeed"] = ["50", "60"]             # osmnx emits lists when ways merge
    gedges.at[2, "maxspeed"] = "30 mph"                 # converted: 30 mph = 48.3 km/h
    kmh, _, _ = fo.per_city_class_defaults(gedges, min_tagged=20)
    assert 30.0 <= kmh["primary"] <= 50.0


def test_mph_is_converted_not_read_as_kmh():
    """OSM convention: bare numbers are km/h, 'N mph' is mph. Reading london's 20 mph as 20 km/h
    would understate every speed by 1.61x and flatten its whole class table."""
    assert fo.maxspeed_kmh("30") == pytest.approx(30.0)
    assert fo.maxspeed_kmh("30 mph") == pytest.approx(48.28, abs=0.01)
    assert fo.maxspeed_kmh("20 mph") == pytest.approx(32.19, abs=0.01)
    assert fo.maxspeed_kmh(["30 mph", "40 mph"]) == pytest.approx(48.28, abs=0.01)
    assert fo.maxspeed_kmh("50 km/h") == pytest.approx(50.0)
    for junk in ("walk", "none", "signals", "DE:urban", "", None):
        assert fo.maxspeed_kmh(junk) is None            # → caller falls back to a class default
    assert fo._parse_speed_ms("30 mph", "primary") == pytest.approx(48.28 / 3.6, abs=1e-3)


# ------------------------------------------------------------------ opt-in guarantee

def test_untagged_ways_take_the_imputed_default_only_when_supplied():
    gnodes, gedges = _gdfs(n_primary_tagged=40, primary_kmh="40")
    kmh, lanes, _ = fo.per_city_class_defaults(gedges, min_tagged=20)

    off, _ = fo._dual_from_gdfs(gnodes, gedges)
    on, _ = fo._dual_from_gdfs(gnodes, gedges, class_kmh=kmh, class_lanes=lanes)

    def untagged_primary_speed(nodes):
        m = (nodes["road_type"] == "primary") & nodes["osm_edge_id"].str.startswith("100")
        return nodes.loc[m, "speed"].unique()

    assert untagged_primary_speed(off) == pytest.approx([60 / 3.6])      # global default
    assert untagged_primary_speed(on) == pytest.approx([40 / 3.6])      # city median
    # TAGGED ways are identical either way — imputation only ever fills gaps
    tagged = (off["road_type"] == "primary") & ~off["osm_edge_id"].str.startswith("100")
    assert off.loc[tagged, "speed"].equals(on.loc[tagged, "speed"])


# ------------------------------------------------------------------ hierarchy guard

def _flat_city(kmh="20 mph", classes=("trunk", "primary", "secondary", "tertiary", "residential")):
    """A blanket-speed-limit city: every class tagged at the same limit (london's real situation)."""
    rows = []
    for ci, cls in enumerate(classes):
        for i in range(30):
            n = ci * 1000 + i
            rows.append({"u": n, "v": n + 1, "key": 0, "highway": cls, "lanes": "2",
                         "maxspeed": kmh, "length": 100.0, "oneway": False})
    return pd.DataFrame(rows)


def test_guard_restores_the_global_hierarchy_at_the_citys_own_level():
    kmh, _, info = fo.per_city_class_defaults(_flat_city(), min_tagged=20)
    assert info["mode"] == "level_scaled_global_hierarchy"
    assert info["city_spread"] == pytest.approx(1.0)
    # hierarchy recovered: the global ORDERING is back
    assert kmh["trunk"] > kmh["primary"] > kmh["secondary"] > kmh["residential"]
    # and the ratios are exactly the global ones, uniformly rescaled
    scale = kmh["trunk"] / fo._SPEED_KMH["trunk"]
    for c in ("primary", "secondary", "tertiary", "residential"):
        assert kmh[c] == pytest.approx(fo._SPEED_KMH[c] * scale, abs=0.15)
    # the level is the city's, not Europe's: 20 mph is well below the global table
    assert scale < 1.0


def test_guard_leaves_a_well_graded_city_alone():
    """madrid-shaped: motorway 90 down to residential 30 — real per-class detail must survive."""
    rows = []
    for cls, kmh in [("motorway", "90"), ("primary", "50"), ("secondary", "50"),
                     ("tertiary", "50"), ("residential", "30")]:
        for i in range(30):
            n = hash(cls) % 1000 * 100 + i
            rows.append({"u": n, "v": n + 1, "key": 0, "highway": cls, "lanes": "2",
                         "maxspeed": kmh, "length": 100.0, "oneway": False})
    kmh_out, _, info = fo.per_city_class_defaults(pd.DataFrame(rows), min_tagged=20)
    assert info["mode"] == "per_class"
    assert kmh_out["motorway"] == 90.0 and kmh_out["residential"] == 30.0


def test_guard_judges_the_EFFECTIVE_table_not_the_imputed_subset():
    """london_20km's shape: flat tagged classes, but a fast class present with too few tags.

    London has no motorway sample reaching `min_tagged`, so motorway is absent from `speed_out` yet
    still in the build at the global 100 km/h. The effective hierarchy is therefore fine, and the
    guard must NOT overwrite the city's measured 20 mph classes with an invented, faster level.
    """
    flat = _flat_city()                                   # trunk..residential, all at 20 mph
    sparse_motorway = pd.DataFrame([{"u": 90_000 + i, "v": 90_001 + i, "key": 0,
                                     "highway": "motorway", "lanes": "3", "maxspeed": "70 mph",
                                     "length": 100.0, "oneway": True} for i in range(5)])
    kmh, _, info = fo.per_city_class_defaults(pd.concat([flat, sparse_motorway], ignore_index=True),
                                              min_tagged=20)
    assert info["mode"] == "per_class", "an intact effective hierarchy must not be overwritten"
    assert "motorway" not in kmh, "5 tagged ways is below min_tagged — it keeps the global default"
    # the measured 20 mph level survives instead of being rescaled up to the global shape
    assert kmh["trunk"] == pytest.approx(20 * fo.MPH_TO_KMH, abs=0.1)


def test_guard_still_fires_when_EVERY_present_class_is_flat():
    """tashkent_20km's shape: a city whose every class is flat is what the guard exists for."""
    kmh, _, info = fo.per_city_class_defaults(_flat_city(), min_tagged=20)
    assert info["mode"] == "level_scaled_global_hierarchy"
    assert kmh["trunk"] > kmh["residential"]


def test_guard_needs_at_least_three_shared_classes_to_judge():
    """Two classes cannot establish that a hierarchy was flattened."""
    kmh, _, info = fo.per_city_class_defaults(_flat_city(classes=("primary", "residential")),
                                              min_tagged=20)
    assert info["mode"] == "per_class" and info["n_shared_classes"] == 2


def test_default_call_equals_an_explicit_empty_class_table():
    """The feature is opt-in: no class table means the global defaults, unchanged."""
    gnodes, gedges = _gdfs(n_primary_tagged=40, primary_kmh="40", n_res=30, res_lanes="2")
    a, ea = fo._dual_from_gdfs(gnodes, gedges)
    b, eb = fo._dual_from_gdfs(gnodes, gedges, class_kmh=None, class_lanes=None)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ea, eb)


def test_parse_helpers_ignore_the_table_for_tagged_values():
    # an explicit tag always wins over any default, global or per-city
    assert fo._parse_speed_ms("50", "primary", class_kmh={"primary": 20.0}) == pytest.approx(50 / 3.6)
    assert fo._parse_lanes("4", "primary", oneway=True, class_lanes={"primary": 9}) == 4
    # and the table is consulted only for untagged ones
    assert fo._parse_speed_ms(np.nan, "primary", class_kmh={"primary": 20.0}) == pytest.approx(20 / 3.6)
    assert fo._parse_lanes(np.nan, "primary", class_lanes={"primary": 9}) == 9
    # unknown class → global fallback, never a KeyError
    assert fo._parse_speed_ms(np.nan, "weird", class_kmh={"primary": 20.0}) == pytest.approx(
        fo._DEFAULT_SPEED_KMH / 3.6)
