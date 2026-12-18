"""Hand-checkable pieces of syntofi/eval/paper_context.py: midpoint, twin lookup, bootstrap, hourly completeness,
chained-job clock, kept prior step."""
import numpy as np
import pandas as pd
import pytest

from syntofi.eval import paper_context as pc


def test_midpoint_is_half_the_length():
    # L-shaped polyline: 10 m east then 30 m north; half of 40 m lies 10 m up the second leg
    assert pc.midpoint(np.array([0.0, 10.0, 10.0]), np.array([0.0, 0.0, 30.0])) == pytest.approx((10.0, 10.0))


def test_twin_of_accepts_versioned_names_and_rejects_two():
    assert pc.twin_of("london_2015_core", {"london_v1_20km", "paris_20km"}) == "london_v1_20km"
    assert pc.twin_of("bern_2016_core", {"paris_20km"}) is None
    with pytest.raises(ValueError):
        pc.twin_of("london_2015_core", {"london_20km", "london_v1_20km"})


def test_boot_median_of_a_constant_is_that_constant():
    assert pc.boot_median(pd.Series([0.02] * 12)) == pytest.approx([0.02, 0.02])


def test_hourly_keeps_only_complete_hours(tmp_path, monkeypatch):
    times = ["2016-01-01 08:00", "2016-01-01 08:15", "2016-01-01 08:30", "2016-01-01 08:45", "2016-01-01 09:00"]
    df = pd.DataFrame({"seed": 0, "init_seed": 0, "time": times, "k": 5, "sensor": 1,
                       "y_true": [100.0, 200.0, 300.0, 400.0, 50.0], "y_pred": [110.0, 190.0, 310.0, 390.0, 60.0]})
    monkeypatch.setattr(pc, "kfull_preds", lambda d, a: df)
    h = pc.hourly("c", "mlp")
    assert len(h) == 1                                   # 09:00 has one quarter-hour only
    assert h.loc[0, "y_true"] == pytest.approx(250.0) and h.loc[0, "y_pred"] == pytest.approx(250.0)


def test_curve_seconds_sums_the_clock_over_chained_jobs():
    # three jobs: clock restarts after 300 s and after 200 s
    curve = [{"seconds": s} for s in (100, 300, 50, 200, 80)]
    assert pc.curve_seconds(curve) == 580


def test_kept_step_is_the_round_that_set_the_recorded_best():
    rec = {"select_on": "val", "best_heldout_val_share_nmae": 1.3156,
           "curve": [{"step": 50, "val_nmae": 1.3156}, {"step": 100, "val_nmae": 1.3155}]}
    assert pc.kept_step(rec) == 50
    with pytest.raises(ValueError):
        pc.kept_step(rec | {"select_on": "final"})


def test_finetune_minutes_on_another_gpu_must_be_named(monkeypatch):
    runs = pd.DataFrame({"gpu": ["NVIDIA RTX A6000"] * 3, "minutes": [10.0, 12.0, 20.0]})
    monkeypatch.setattr(pc, "trainings", lambda city, arm: runs)
    with pytest.raises(ValueError, match="A6000"):
        pc.finetune_minutes(["speyer_2016_core"])
    assert pc.finetune_minutes(["speyer_2016_core"], "NVIDIA RTX A6000") == 12.0
