"""The paper contrasts read descriptively (no pass/fail), on the right cities, and refuse a partial roster."""
import numpy as np
import pandas as pd
import pytest

from syntofi.eval import paper_report as pr

CITIES = [f"c{i}_core" for i in range(20)] + list(pr.TOPOLOGY_UNSEEN_EVERYWHERE)


def frame(**arms):
    return pd.DataFrame({a: v for a, v in arms.items()}, index=CITIES)


def test_claim_counts_utd19_wins_and_sign_test():
    base = {a: np.full(22, 0.40) for a in pr.NON_PRIOR}
    claim = np.full(22, 0.35)
    claim[:6] = 0.45                                         # 14 wins over the 20 reported cities (hold-out pair dropped)
    r = pr.readout(frame(**base, syntofi=claim))["claim"]
    assert r["n"] == 20 and r["wins"] == 14 and "holds" not in r
    assert abs(r["sign_test_p"] - 0.0577) < 1e-3
    assert abs(r["median_delta"] - 0.05) < 1e-9


def test_pending_contrasts():
    r = pr.readout(frame(syntofi=np.full(22, 0.3)))
    assert r["claim"] == "pending" and r["shuffled_flow"] == "pending"


def test_transfer_excludes_cities_no_prior_has_seen():
    t = frame(syntofi=np.full(22, 0.30), syntofi_transfer=np.full(22, 0.302))
    r = pr.readout(t)["transfer"]
    assert r["n"] == 20 and r["wins"] == 20


def test_retune_twins_sit_beside_the_main_contrasts():
    """Tuned TurnGNN: prior gain against `lrsel`, claim contrast with `best` as a comparator, each against XGBoost and MLP (UTD19 only)."""
    base = {a: np.full(22, 0.40) for a in pr.NON_PRIOR}
    best = np.full(22, 0.38)
    best[:4] = 0.30                                          # the tuned twin beats the claim in 4 UTD19 cities
    r = pr.readout(frame(**base, syntofi=np.full(22, 0.35), turngnn_lrsel=np.full(22, 0.39),
                         turngnn_best=best))
    assert r["claim"]["wins"] == 20 and r["retune_claim_with_best"]["wins"] == 16
    assert r["retune_gnn_gain_lrsel"]["n"] == 20 and abs(r["retune_gnn_gain_lrsel"]["median_delta"] - 0.04) < 1e-9
    assert r["retune_best_vs_xgboost"]["wins"] == 20 and r["retune_lrsel_vs_mlp"]["wins"] == 20
    assert pr.readout(frame(**base, syntofi=np.full(22, 0.35)))["retune_gnn_gain_lrsel"] == "pending"


def test_headline_is_full_reveal_and_sums_keep_the_grid(tmp_path):
    """Full reveal (largest k per fold; k_full via `fullk.with_kfull`) is the headline; every k > 0 stays in the sums."""
    df = pd.DataFrame({"seed": [0, 0, 0, 1, 1], "init_seed": 0, "time": "2017-05-02 08:00:00",
                       "k": [0, 5, 20, 5, 19], "y_true": 10.0, "y_pred": [0.0, 15.0, 11.0, 14.0, 12.0]})
    df.to_parquet(tmp_path / "preds_syntofi.parquet")
    sums = pr.city_sums(tmp_path, full_reveal=False)
    assert sorted(sums["k"]) == [5, 5, 19, 20]
    head = pr.headline(sums)
    assert sorted(head["k"]) == [19, 20]
    assert pr.nmae(head, ["arm"]).iloc[0] == np.float64(3.0 / 20.0)


def test_scores_refuse_a_variant_missing_from_one_city():
    sums = pd.DataFrame([
        {"city": city, "arm": arm, "err": 1., "y_true": 10.}
        for city, arm in (("a", "mlp"), ("b", "mlp"), ("a", "syntofi"))
    ])
    with pytest.raises(ValueError, match="present for only some cities"):
        pr.scores(sums)


@pytest.mark.parametrize("missing_fold", [False, True])
def test_complete_report_requires_paired_truth_and_all_folds(missing_fold):
    sums = pd.DataFrame([
        {"city": "a", "arm": arm, "fold": fold, "init_seed": 0, "err": 1., "y_true": 10.}
        for arm in ("mlp", "syntofi") for fold in range(5)
    ])
    pr.check_paired(sums)
    if missing_fold:
        sums = sums.iloc[:-1]
    else:
        sums.loc[0, "y_true"] = 11.
    with pytest.raises(ValueError, match="without all 5 folds|different truth sums"):
        pr.check_paired(sums)
