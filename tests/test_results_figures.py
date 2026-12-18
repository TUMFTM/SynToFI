"""Results-figure data: gains are reference minus variant, read off the error sums."""

import numpy as np
import pandas as pd
import pytest

from syntofi.eval import results_figures as rf


def test_model_comparison_requires_every_variant_in_every_city():
    sums = pd.DataFrame([{"city": city, "arm": arm}
                         for city in ("a", "b") for arm in rf.MODEL_COMPARISON])
    counts = sums.groupby("arm")["city"].nunique()
    assert rf.model_comparison_status(sums, counts) == ""
    counts.loc["mlp"] = 1
    with pytest.raises(ValueError, match="incomplete.*mlp"):
        rf.model_comparison_status(sums, counts)


def test_fold_delta_is_per_fold_gain_over_the_fixed_reference(monkeypatch):
    monkeypatch.setattr(rf, "coverage", lambda: pd.Series({"paris_2016_core": 1.0, "lyon_2016_core": 2.0}))
    rows = [{"city": c, "arm": a, "fold": f, "init_seed": 0, "k": 1, "hour": 8, "err": e, "y_true": 100.0}
            for c in ("paris_2016_core", "lyon_2016_core", *rf.SEALED) for f, (mlp, claim) in enumerate(((40.0, 30.0), (40.0, 50.0)))
            for a, e in (("mlp", mlp), (rf.CLAIM, claim), ("xgboost", 20.0))]    # xgb better, but MLP is the reference
    sums = pd.DataFrame(rows)
    with pytest.raises(ValueError, match="not reported"):                                # Bern/Taipei never reach the figure
        rf.fold_delta(sums)
    d = rf.fold_delta(sums[~sums["city"].isin(rf.SEALED)]).set_index("label")
    assert np.allclose(d.loc["Paris", ["d0", "d1"]].tolist(), [25.0, -25.0])
    assert d.loc["Paris", "wins"] == "1/2" and np.isclose(d.loc["Paris", "pooled"], 0.0)
    assert list(d.index) == ["Paris", "Lyon"]


@pytest.mark.parametrize("mlp, ref_ok", [(30.0, True), (50.0, False)])
def test_reference_is_the_non_prior_arm_with_lowest_median(mlp, ref_ok):
    rows = [{"city": c, "arm": a, "fold": 0, "init_seed": 0, "k": 1, "hour": 8, "err": e, "y_true": 100.0}
            for c in ("paris_2016_core", "torino_2016_core", "lyon_2016_core")
            for a, e in (("mlp", mlp), ("xgboost", 40.0), (rf.CLAIM, 20.0))]
    sums = pd.DataFrame(rows)
    if ref_ok:
        assert rf.reference_arm(sums) == "mlp"
    else:
        with pytest.raises(ValueError, match="not mlp"):
            rf.reference_arm(sums)


def test_substudy_gain_is_paired_per_city_and_all_sits_at_its_x():
    rows = [{"axis": "days", "city": city, "level": level, "arm": arm, "err": err, "y_true": 100.0}
            for city in ("paris_2016_core", "lyon_2016_core") for level in (1.0, np.inf)
            for arm, err in (("turngnn", 40.0), ("xgboost", 50.0), (rf.CLAIM, 30.0))]
    g = rf.substudy_gain(pd.DataFrame(rows), "days")
    assert list(g["x"]) == [1.0, rf.ALL_X["days"]]
    assert np.allclose(g["turngnn_med"], 25.0) and np.allclose(g["xgb_med"], 40.0)
    assert list(g["turngnn_n"]) == [2, 2]


def test_block_pairs_gain_is_against_better_of_the_two_shared_non_prior_arms():
    def part(hist, scratch, claim):
        rows = [{"city": c, "arm": a, "fold": 0, "init_seed": 0, "k": 1, "hour": 8, "err": e, "y_true": 100.0}
                for c in ("paris_2016_core", "lyon_2016_core") for a, e in
                (("historical_profile", hist), ("turngnn", scratch), (rf.CLAIM, claim))]
        return pd.DataFrame(rows)
    pairs = rf.block_pairs(part(40.0, 50.0, 20.0), part(40.0, 30.0, 24.0)).set_index("city")
    assert set(pairs.index) == {"paris_2016_core", "lyon_2016_core"}
    assert np.allclose(pairs.loc["paris_2016_core"], [50.0, 20.0])         # (40-20)/40 random, (30-24)/30 block


def test_prior_bank_is_absolute_error_per_prior_with_reference_levels():
    arms = dict(zip(rf.PRIOR_ORDER, (40.0, 36.0, 31.0, 30.0, 30.0, 30.0, 29.0))) | {rf.REFERENCE: 34.0, "historical_profile": 42.0}
    rows = [{"city": city, "arm": arm, "err": err, "y_true": 100.0}
            for city in ("paris_2016_core", "lyon_2016_core") for arm, err in arms.items()]
    out = rf.prior_bank(pd.DataFrame(rows))
    assert len(out["prior_points"]) == 2 * len(rf.PRIOR_ORDER)
    assert np.allclose(out["prior_bars"]["y"], [.40, .36, .31, .30, .30, .30, .29])
    assert np.allclose(out["prior_bars"]["ref"], .34) and np.allclose(out["prior_bars"]["hist"], .42)


def test_city_dots_bar_is_utd19_median():
    t = pd.DataFrame({"a_core": [.2, .4], "b_core": [.3, .5]}, index=["secondary", "primary"])
    out = rf.city_dots(t, ["primary", "secondary"], "rc")
    assert np.allclose(out["rc_bars"]["y"], [.45, .25])
    assert len(out["rc_points"]) == 4 and np.allclose(out["rc_points"]["x"].round(0).sort_values(), [0, 0, 1, 1])


def test_models_panel_counts_cities_where_synToFI_errs_less():
    errs = dict(zip([arm for _, arm, _ in rf.MODELS], (50, 45, 40, 35, 36, 42, 31, 41, 30)))
    rows = [{"city": c, "arm": arm, "err": e + (12 if c == "graz_2016_core" and arm == rf.CLAIM else 0), "y_true": 100.0}
            for c in ("paris_2016_core", "graz_2016_core", *rf.SEALED) for arm, e in errs.items()]
    out = rf.models_panel(pd.DataFrame(rows))
    bars = out["models_bars"].set_index("key")
    assert bars.loc["sageprior", "wins"] == "1/2" and bars.loc["hist", "wins"] == "2/2" and bars.loc["claim", "wins"] == ""


def test_days_panel_keeps_one_city_set_at_every_level():
    def rows(city, levels, err):
        return [{"axis": "days", "city": city, "level": lv, "arm": rf.CLAIM, "err": err, "y_true": 100.0} for lv in levels]
    sub = pd.DataFrame(rows("paris_2016_core", (1.0, 3.0, 7.0, 14.0, 30.0, np.inf), 30.0) + rows("graz_2016_core", (1.0, 3.0, 7.0, np.inf), 40.0)
                       + rows("lyon_2016_core", (1.0, 3.0, 7.0, 14.0, 30.0, np.inf), 35.0))
    out = rf.days_panel(sub)
    pts, bars = out["days_points"], out["days_bars"]
    assert len(pts) == 10 and set(pts["y"]) == {.3, .35}                      # Graz lacks 14 days; Paris's 30-day cell not drawn
    assert list(bars["x"]) == [0, 1, 2, 3, 4] and np.allclose(bars["y"], .325)
