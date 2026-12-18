"""Tests for the per-city UTD19 flow-convention decision (`syntofi.utd19.flow_convention`).

What is under test is a *decision procedure*, so most of these check the ways it is allowed to
refuse. Whether UTD19's "flow is veh/h per lane" holds in a given city is decided on the real
data, not here; the tests check that the procedure does not turn a guess into a verdict.

Three properties matter most and each has a test:
  * an ambiguous occupancy scale RAISES rather than picking the nearer regime;
  * the two occupancy checks are one channel, so their agreeing is not corroboration;
  * a synthetic city built to a known convention is classified correctly, and the same city with
    `flow *= lanes` injected flips to the other verdict.
"""
import numpy as np
import pandas as pd
import pytest

from syntofi.utd19.flow_convention import (LANE_SUM, PER_LANE, UNAVAILABLE, UNDECIDED,
                                       FlowConventionConfig, combine, fit_lane_exponent,
                                       i2_occ_relative, i6_density, occ_provenance, occ_scale,
                                       verdict_from_b)

CFG = FlowConventionConfig()


# ----------------------------------------------------------------------
# occupancy scale
# ----------------------------------------------------------------------

def test_occ_scale_recognises_a_fraction():
    assert occ_scale(pd.Series([0.01, 0.05, 0.4, 0.99]), CFG) == 1.0


def test_occ_scale_recognises_a_percentage():
    assert occ_scale(pd.Series([1.5, 8.0, 40.0, 90.0]), CFG) == 100.0


def test_occ_scale_tolerates_a_few_impossible_outliers():
    """madrid and zurich carry a handful of occ>1 values; that is noise, not a unit."""
    s = pd.Series([0.04] * 1000 + [7.1, 6.0])
    assert occ_scale(s, CFG) == 1.0


def test_occ_scale_raises_when_the_regime_is_ambiguous():
    """Half above 1.0 is neither convention. Guessing would rescale every instrument by 100x."""
    with pytest.raises(ValueError, match="ambiguous"):
        occ_scale(pd.Series([0.2] * 70 + [30.0] * 30), CFG)


def test_occ_scale_raises_on_no_data():
    with pytest.raises(ValueError, match="no occupancy"):
        occ_scale(pd.Series([np.nan, np.nan]), CFG)


# ----------------------------------------------------------------------
# occupancy provenance — the fill-in identity
# ----------------------------------------------------------------------

def _speed_frame(l_eff_m, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    flow = rng.integers(12, 1200, n).astype(float)
    speed = rng.uniform(10.0, 60.0, n)
    occ = flow * l_eff_m / (speed * 1000.0)
    return pd.DataFrame({"flow": flow, "speed": speed, "occ": occ})


def test_occ_provenance_detects_the_fill_in_identity():
    """`occ = flow x 10m / speed` exactly => one implied length for the whole city."""
    out = occ_provenance(_speed_frame(10.0), occ_divisor=1.0, cfg=CFG)
    assert out["status"] == "derived_from_flow_and_speed"
    assert out["implied_length_p50_m"] == pytest.approx(10.0, abs=1e-6)


def test_occ_provenance_accepts_a_measured_occupancy():
    sp = _speed_frame(10.0)
    rng = np.random.default_rng(1)
    sp["occ"] = sp["occ"] * rng.uniform(0.5, 2.0, len(sp))       # real sensor scatter
    assert occ_provenance(sp, occ_divisor=1.0, cfg=CFG)["status"] == "measured"


def test_occ_provenance_is_unknown_without_a_speed_column():
    assert occ_provenance(None, 1.0, CFG)["status"] == "unknown"
    assert occ_provenance(_speed_frame(10.0), None, CFG)["status"] == "unknown"


# ----------------------------------------------------------------------
# the fit
# ----------------------------------------------------------------------

@pytest.mark.parametrize("b_true", [0.0, 0.5, 1.0, 1.4])
def test_fit_recovers_a_known_exponent_pinned(b_true):
    pts = {L: (float(L) ** b_true, 1000) for L in (1, 2, 3, 4)}
    assert fit_lane_exponent(pts, pin_intercept=True)["b"] == pytest.approx(b_true, abs=1e-6)


@pytest.mark.parametrize("a_true,b_true", [(0.4, 0.0), (1.3, 1.0)])
def test_fit_recovers_a_known_intercept_and_exponent_free(a_true, b_true):
    pts = {L: (a_true * float(L) ** b_true, 1000) for L in (1, 2, 3, 4)}
    fit = fit_lane_exponent(pts, pin_intercept=False)
    assert fit["a"] == pytest.approx(a_true, abs=1e-3)
    assert fit["b"] == pytest.approx(b_true, abs=1e-3)


def test_fit_refuses_a_single_lane_count():
    """One lane count cannot separate a flat law from a linear one."""
    with pytest.raises(ValueError):
        fit_lane_exponent({1: (1.0, 1000)}, pin_intercept=True)
    with pytest.raises(ValueError, match="two distinct lane counts"):
        fit_lane_exponent({3: (1.0, 1000)}, pin_intercept=False)


def test_verdict_band_leaves_a_middle():
    assert verdict_from_b(0.05, CFG) == PER_LANE
    assert verdict_from_b(0.95, CFG) == LANE_SUM
    assert verdict_from_b(0.5, CFG) == UNDECIDED


# ----------------------------------------------------------------------
# combining channels
# ----------------------------------------------------------------------

def _inst(**kw):
    base = {k: {"verdict": UNAVAILABLE} for k in CFG.instruments}
    base.update({k: {"verdict": v} for k, v in kw.items()})
    return base


def test_direct_ab_decides_and_records_corroboration():
    out = combine(_inst(i1_direct_ab=LANE_SUM, i2_occ_relative=LANE_SUM,
                        i3_occ_absolute=LANE_SUM), CFG)
    assert out["verdict"] == LANE_SUM
    assert out["confidence"] == "direct+corroborated"


def test_a_channel_contradicting_the_direct_ab_makes_it_undecided_not_outvoted():
    out = combine(_inst(i1_direct_ab=PER_LANE, i2_occ_relative=LANE_SUM,
                        i3_occ_absolute=LANE_SUM, i6_density=LANE_SUM), CFG)
    assert out["verdict"] == UNDECIDED


def test_the_two_occupancy_checks_are_one_channel_not_two_votes():
    """They divide by the same occupancy column, so their agreement is one measurement twice."""
    out = combine(_inst(i2_occ_relative=LANE_SUM, i3_occ_absolute=LANE_SUM), CFG)
    assert out["verdict"] == LANE_SUM
    assert out["confidence"] == "single_channel"
    assert set(out["channels"]) == {"occupancy"}


def test_two_real_channels_are_multi_channel():
    out = combine(_inst(i2_occ_relative=LANE_SUM, i3_occ_absolute=LANE_SUM,
                        i6_density=LANE_SUM), CFG)
    assert out["confidence"] == "multi_channel"


def test_channels_that_disagree_are_undecided():
    out = combine(_inst(i2_occ_relative=PER_LANE, i3_occ_absolute=PER_LANE,
                        i6_density=LANE_SUM), CFG)
    assert out["verdict"] == UNDECIDED


def test_a_split_inside_one_channel_makes_that_channel_abstain():
    out = combine(_inst(i2_occ_relative=PER_LANE, i3_occ_absolute=LANE_SUM), CFG)
    assert out["channels"]["occupancy"] == UNDECIDED
    assert out["verdict"] == UNDECIDED


def test_the_capacity_instrument_never_votes():
    """i4 has no calibrated null, so on its own it must not decide a city."""
    out = combine(_inst(i4_capacity=LANE_SUM), CFG)
    assert out["verdict"] == UNDECIDED
    assert out["corroborating"]["i4_capacity"] == LANE_SUM


def test_no_instrument_at_all_is_reported_as_such():
    out = combine(_inst(), CFG)
    assert out["verdict"] == UNDECIDED
    assert "no channel could be run" in out["reason"]


def test_an_abstaining_channel_is_distinguished_from_an_absent_one():
    out = combine(_inst(i6_density=UNDECIDED), CFG)
    assert out["reason"] == "every channel abstained"


# ----------------------------------------------------------------------
# end to end on a synthetic city with a known convention
# ----------------------------------------------------------------------

def _synthetic(convention, n_per_det=800, seed=7):
    """A city where every lane really carries the same rate, so the truth is known.

    Six detectors, lane counts 1..3. `flow` is written either per lane or summed over lanes; the
    per-lane rate and the free-flow speed are identical in both, so the ONLY difference between
    the two frames is the convention.
    """
    rng = np.random.default_rng(seed)
    lanes = pd.Series({f"d{i}": float(1 + i % 3) for i in range(6)}, name="lanes")
    rows = []
    for det, L in lanes.items():
        rate = rng.uniform(200, 900, n_per_det)          # veh/h per lane
        speed = rng.uniform(25, 55, n_per_det)           # km/h
        k_lane = rate / speed                            # veh/km per lane
        flow = rate * (L if convention == LANE_SUM else 1.0)
        occ = k_lane * 7.5 / 1000.0                      # per-lane occupancy, honestly measured
        rows.append(pd.DataFrame({"detid": det, "flow": flow, "occ": occ, "speed": speed}))
    return pd.concat(rows).set_index("detid"), lanes


@pytest.mark.parametrize("truth", [PER_LANE, LANE_SUM])
def test_occupancy_instrument_classifies_a_synthetic_city(truth):
    ts, lanes = _synthetic(truth)
    out = i2_occ_relative(ts[["flow", "occ"]], lanes, CFG)
    assert out["verdict"] == truth, out


@pytest.mark.parametrize("truth", [PER_LANE, LANE_SUM])
def test_density_instrument_classifies_a_synthetic_city(truth):
    ts, lanes = _synthetic(truth)
    sp = ts[["flow", "speed"]]
    out = i6_density(sp, lanes, CFG)
    assert out["verdict"] == truth, out


def test_injecting_a_lane_sum_shifts_the_exponent_by_exactly_one():
    """The self-test property: an instrument must respond to the thing it claims to measure."""
    ts, lanes = _synthetic(PER_LANE)
    before = i2_occ_relative(ts[["flow", "occ"]], lanes, CFG)
    injected = ts.assign(flow=ts["flow"] * ts.index.map(lanes))
    after = i2_occ_relative(injected[["flow", "occ"]], lanes, CFG)
    assert after["b"] - before["b"] == pytest.approx(1.0, abs=1e-6)


def test_a_single_lane_city_needs_no_verdict():
    """`flow x 1 == flow`, so the two hypotheses produce identical labels."""
    ts, lanes = _synthetic(PER_LANE)
    lanes = pd.Series(1.0, index=lanes.index, name="lanes")
    out = i2_occ_relative(ts[["flow", "occ"]], lanes, CFG)
    assert out["verdict"] == UNAVAILABLE
