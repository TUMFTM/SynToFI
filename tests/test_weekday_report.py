"""Weekday report: seen/unseen day labels and the paired city summary on hand-checkable inputs."""
import numpy as np
import pandas as pd
import pytest

from syntofi.eval.paper_report import nmae
from syntofi.eval.weekday_report import ARMS, CLAIM, SCRATCH, label_days, summarise
from syntofi.model.finetune_data import FinetuneData


def test_seen_means_weekday_membership_not_date_or_distance():
    labels = label_days(["2015-11-16 23:45", "2015-11-17", "2015-11-21", "2015-11-22"],
                        ["2015-11-09 00:00", "2015-11-09 23:45", "2015-11-15"])
    assert labels.weekday_seen.tolist() == ["seen", "unseen", "unseen", "seen"]
    assert labels.weekpart_seen.tolist() == ["seen"] * 4
    assert labels.weekpart.tolist() == ["weekday", "weekday", "weekend", "weekend"]


def test_seven_usable_days_need_not_cover_seven_weekdays():
    train = pd.bdate_range("2015-11-02", periods=7)
    labels = label_days(pd.date_range("2015-11-16", periods=7), train)
    assert labels.weekday_seen.tolist() == ["seen"] * 5 + ["unseen"] * 2
    assert labels.weekpart_seen.tolist() == labels.weekday_seen.tolist()


def test_recent_usable_training_day_depends_on_fold():
    data = FinetuneData.__new__(FinetuneData)
    data.times = np.array(["2015-11-08", "2015-11-09", "2015-11-16"])
    data.time_role = np.array(["train", "train", "test"])
    data.F = np.array([[1, 1, 1, 1], [1, 1, np.nan, np.nan], [1, 1, 1, 1]])
    data.sensor_ids = np.arange(4)
    data.min_dense = 2
    data.roles = {0: {"train": np.array([0, 1])}, 1: {"train": np.array([2, 3])}}
    labels = [label_days([data.times[-1]], data.times[data.train_slots(1, fold)])
              for fold in data.roles]
    assert [r.weekday_seen.iloc[0] for r in labels] == ["seen", "unseen"]


@pytest.mark.parametrize("train", [[], ["NaT"]])
def test_missing_training_dates_raise(train):
    with pytest.raises(ValueError, match="timestamps"):
        label_days(["2015-11-16"], train)


def test_pooled_scores_and_paired_gaps_exclude_absent_groups():
    sums = pd.DataFrame({"arm": [CLAIM, CLAIM], "err": [1, 9], "y_true": [1, 99]})
    assert nmae(sums, ["arm"])[CLAIM] == pytest.approx(0.1)
    cities = {}
    for city, seen, unseen in [("a", 0.1, 0.5), ("b", 0.9, 1.0), ("c", 0.2, 0.1)]:
        gaps = {a: unseen - seen for a in ARMS}
        record = {"gap": gaps, "missing_groups": {a: [] for a in ARMS},
                  "nmae": {a: {"seen": seen, "unseen": unseen} for a in ARMS},
                  "gain": {"seen": 0., "unseen": 0.}, "gain_difference": 0.,
                  "gap_difference": {SCRATCH: 0., "historical_profile": 0.}}
        cities[city] = {"groups": {"weekday_seen": record}}
    cities["excluded"] = {"groups": {"weekday_seen": {"gap": {}, "gap_difference": {},
                                                    "missing_groups": {a: ["seen"] for a in ARMS}}}}
    result = summarise(cities, "weekday_seen")
    arm = result["arms"][CLAIM]
    assert arm["n"] == 3 and arm["n_excluded"] == 1
    assert arm["gap_median"] == pytest.approx(0.1)
    assert arm["nmae_median"]["unseen"] - arm["nmae_median"]["seen"] == pytest.approx(0.3)
    empty = summarise({"excluded": cities["excluded"]}, "weekday_seen")
    assert empty["arms"][CLAIM]["n"] == 0 and "gap_median" not in empty["arms"][CLAIM]
    # A profile with no seen day cannot remove an otherwise valid prior/scratch pair.
    record = cities["a"]["groups"]["weekday_seen"]
    del record["gap"]["historical_profile"]
    del record["gap_difference"]["historical_profile"]
    record["missing_groups"]["historical_profile"] = ["seen"]
    result = summarise(cities, "weekday_seen")
    assert result["prior_gain"]["n"] == 3
    assert result["gap_comparisons"]["historical_profile"]["n"] == 2
