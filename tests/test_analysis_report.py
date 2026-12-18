"""Secondary metrics and breakdowns: class groups, periods, GEH, MAPE floor, cross-fold interval coverage."""
import numpy as np
import pandas as pd

from syntofi.eval import analysis_report as ar


def test_class_groups_and_periods():
    assert ar.class_group("trunk_link") == "motorway_trunk"
    assert ar.class_group("primary_link") == "primary"
    assert ar.class_group("residential") == "tertiary_below"
    hours = np.array([6, 7, 9, 10, 15, 16, 18, 19, 21, 22, 23])
    assert list(ar.period(hours)) == ["night", "am_peak", "am_peak", "off_peak", "off_peak", "pm_peak",
                                      "pm_peak", "off_peak", "off_peak", "night", "night"]


def test_geh_and_metrics():
    assert np.allclose(ar.geh(np.array([110.0, 0.0]), np.array([90.0, 0.0])), [np.sqrt(2 * 400 / 200), 0.0])
    df = pd.DataFrame({"y_true": [10.0, 100.0, 200.0], "y_pred": [20.0, 110.0, 180.0]})
    m = ar.metrics(df)
    assert np.isclose(m["flow_nmae"], 40 / 310)
    assert np.isclose(m["mape_ge50"], np.mean([0.1, 0.1]))          # the 10 veh/h row is below the floor
    assert m["pct_geh_lt5"] == 1.0


def test_residual_intervals_reach_nominal_coverage_on_exchangeable_errors():
    rng = np.random.default_rng(0)
    n = 20_000
    y = rng.uniform(50, 500, n)
    rows = pd.DataFrame({"seed": rng.integers(0, 5, n), "k_index": rng.choice([1, 2], n),
                         "road_class": rng.choice(["primary", "secondary"], n),
                         "y_true": y, "y_pred": y + rng.normal(0, 30, n)})
    c = ar.residual_intervals(rows)
    assert abs(c["alpha_0.1"]["coverage"] - 0.9) < 0.01
    assert abs(c["alpha_0.2"]["coverage"] - 0.8) < 0.01
    assert c["alpha_0.1"]["rel_width"] > c["alpha_0.2"]["rel_width"]


def test_residual_intervals_count_rows_of_a_class_seen_in_one_fold_only():
    rows = pd.DataFrame({"seed": [0, 1, 0], "k_index": 1, "road_class": ["primary", "primary", "motorway_trunk"],
                         "y_true": 100.0, "y_pred": [110.0, 90.0, 100.0]})
    c = ar.residual_intervals(rows)
    assert c["uncalibrated_rows"] == 1 and c["alpha_0.1"]["coverage"] == 1.0


def test_sensor_nmae_per_sensor_and_zero_truth_excluded():
    rows = pd.DataFrame({"k_index": 1, "sensor": [0, 0, 1, 1], "road_class": "primary",
                         "y_true": [100.0, 100.0, 0.0, 0.0], "y_pred": [110.0, 70.0, 5.0, 0.0]})
    s, n_zero = ar.sensor_nmae(rows)
    assert n_zero == 1 and s["sensor"].tolist() == [0] and np.isclose(s["nmae"].iloc[0], 0.2)


def test_k_index_follows_the_city_grid_and_breakdown_uses_full_k():
    """Full-reveal rows sit on the last index (grid below k_full + 1); class/period bins read only full-reveal rows."""
    ks = np.array([5, 12])
    rows = pd.DataFrame({"seed": 0, "time": "2017-05-02 08:00:00", "sensor": [0, 1, 0, 1],
                         "k": [5, 5, 30, 30], "y_true": 10.0, "y_pred": [20.0, 20.0, 11.0, 11.0]})
    cov = ar.covariates(np.array(["primary", "primary"]), rows, ks)
    assert cov["k_index"].tolist() == [1, 1, 3, 3] and cov["full"].tolist() == [False, False, True, True]
    only_full = ar.covariates(np.array(["primary", "primary"]), rows[rows["k"] == 30], ks)
    assert set(only_full["k_index"]) == {3}
    b = ar.breakdown(cov, np.array([5.0, 8.0, 12.0, 15.0])).set_index(["axis", "bin"])
    assert b.loc[("road_class", "primary"), "flow_nmae"] == np.float64(0.1)
    assert b.loc[("k_index", "1"), "flow_nmae"] == np.float64(1.0)
