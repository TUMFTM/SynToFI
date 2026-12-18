"""Synthetic-coverage report: scale-free unit score, paired summary over cities, crossover."""
import numpy as np
import pandas as pd
import pytest

from syntofi.eval import synthetic_coverage_report as r


def _preds(scale=1.0, noise=0.0, k=5, n=20, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.gamma(2.0, 50.0, n)
    rows = []
    for t in ("scenario_001", "scenario_002"):
        rows.append(pd.DataFrame({"seed": 0, "init_seed": 0, "time": t, "k": k, "draw": 0, "sensor": np.arange(n),
                                  "y_true": y, "y_pred": scale * y * (1 + noise * rng.normal(size=n))}))
    return pd.concat(rows, ignore_index=True)


def test_unit_score_is_scale_free_and_zero_for_a_perfect_prediction():
    assert r.unit_scores(_preds(scale=1.0))["share_nmae"].max() == pytest.approx(0.0, abs=1e-12)
    assert r.unit_scores(_preds(scale=7.0))["share_nmae"].max() == pytest.approx(0.0, abs=1e-12)
    assert r.unit_scores(_preds(noise=0.3))["share_nmae"].mean() > 0.05


def test_only_the_largest_k_counts_except_for_level_zero():
    p = pd.concat([_preds(noise=0.5, k=0), _preds(noise=0.0, k=9)], ignore_index=True)
    assert r.unit_scores(p)["share_nmae"].max() == pytest.approx(0.0, abs=1e-12)          # k = 9
    assert r.unit_scores(p, level0=True)["share_nmae"].mean() > 0.05                       # k = 0


def test_crossover_interpolates_in_log_coverage_and_reports_none_when_prior_always_wins():
    assert r.crossover([1, 10, 100], [2.0, 1.0, -1.0]) == pytest.approx(np.exp(np.log(10) + np.log(10) * 1.0 / 2.0))
    assert r.crossover([1, 10], [-1.0, -2.0]) == 1.0
    assert r.crossover([1, 10], [1.0, 0.5]) is None


def test_bootstrap_is_seeded_and_brackets_the_median():
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    a = r.bootstrap_median(x, np.random.default_rng(1))
    assert a == r.bootstrap_median(x, np.random.default_rng(1))
    assert a[1] <= a[0] <= a[2]


def test_paired_counts_cities_where_the_prior_wins():
    rows = []
    for city, gap in (("a", 0.1), ("b", 0.2), ("c", -0.1)):
        for lv in r.LEVELS:
            vals = {r.PRIOR: 0.5, "turngnn": 0.5 + gap, "mlp": 0.5 + 2 * gap, "graph_diffusion": 0.9,
                    "xgboost": 0.8, "dirsage": 0.7, "dirsage_prior": 0.6}
            rows += [{"city": city, "level": float(lv), "arm": a, "share_nmae": v} for a, v in vals.items()]
        rows.append({"city": city, "level": 0.0, "arm": r.ZEROSHOT, "share_nmae": 0.9})   # level 0 is not paired
    pr, cross = r.paired(pd.DataFrame(rows))
    one = pr[(pr["arm"] == "mlp") & (pr["level"] == 1)].iloc[0]
    assert one["prior_better"] == 2 and one["n_cities"] == 3 and one["median_delta"] == pytest.approx(0.2)
    assert set(cross["city"]) == {"a", "b", "c", "MEDIAN"}
    sage = pr[(pr["arm"] == "sage_gain") & (pr["level"] == 1)].iloc[0]                  # 0.7 - 0.6 everywhere
    assert sage["prior_better"] == 3 and sage["median_delta"] == pytest.approx(0.1)
    diff = pr[(pr["arm"] == "turn_minus_sage_gain") & (pr["level"] == 1)].iloc[0]        # gap - 0.1: b only
    assert diff["prior_better"] == 1 and diff["median_delta"] == pytest.approx(0.0)
