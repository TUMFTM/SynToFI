"""Full-reveal predictions: common re-scores and archived short-fold refits."""
import json

import pandas as pd
import pytest

import syntofi.eval.fullk as fk


def _preds(seeds, k, pred):
    return pd.DataFrame([{"seed": s, "init_seed": 0, "time": "t0", "k": k, "draw": 0, "sensor": 1,
                          "y_true": 10.0, "y_pred": pred} for s in seeds])


@pytest.fixture
def layout(tmp_path, monkeypatch):
    monkeypatch.setattr(fk, "EVAL", tmp_path)
    run, re = tmp_path / "p1/x", tmp_path / "fullk/p1/x"
    run.mkdir(parents=True), re.mkdir(parents=True)
    (re / "full_reveal.json").write_text(json.dumps({"full_reveal_k": {"0": 7, "1": 4}}))
    _preds([0, 1], 5, 1.0).to_parquet(run / "preds_a.parquet")
    return run


def test_weightless_cell_joins_stored_full_folds_with_refit_short_folds(layout, tmp_path):
    refit = tmp_path / "fullk/refit/p1/x"
    refit.mkdir(parents=True)
    _preds([0], 7, 2.0).to_parquet(refit / "preds_a.parquet")
    out = fk.kfull_preds(layout, "a").set_index("seed")
    assert out.loc[0, "y_pred"] == 2.0 and out.loc[1, "y_pred"] == 1.0      # fold 0 short (7 > 5), fold 1 capped
    assert out.loc[0, "k"] == 7 and out.loc[1, "k"] == 4


def test_short_fold_without_rescore_raises(layout):
    with pytest.raises(FileNotFoundError, match="short folds"):
        fk.kfull_preds(layout, "a")


def test_weighted_rescore_wins(layout, tmp_path):
    _preds([0, 1], 7, 3.0).to_parquet(tmp_path / "fullk/p1/x/preds_a.parquet")
    assert set(fk.kfull_preds(layout, "a").y_pred) == {3.0}


def test_with_kfull_keeps_grid_below_kfull_and_ends_at_kfull(layout, tmp_path):
    run = layout
    pd.concat([_preds([0, 1], 2, 0.5), _preds([0, 1], 5, 1.0)]).to_parquet(run / "preds_a.parquet")
    pd.concat([_preds([0], 7, 3.0), _preds([1], 4, 3.0)]).to_parquet(tmp_path / "fullk/p1/x/preds_a.parquet")
    out = fk.with_kfull(run, "a")
    assert sorted(out[out.seed == 0].k) == [2, 5, 7]       # fold 0: k_full 7 above the grid
    assert sorted(out[out.seed == 1].k) == [2, 4]          # fold 1: grid k 5 is capped at k_full 4, replaced
