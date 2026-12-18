"""Tests for the shared z-score statistics (`NormStats` / `_fit_cols`)."""
import numpy as np
import pandas as pd

from syntofi.features.normalization import _fit_cols


def test_fit_cols_mean_and_population_std():
    df = pd.DataFrame({"num_lanes": [1, 2, 3], "speed_limit": [10.0, 20.0, 30.0]})
    st = _fit_cols(df, ["num_lanes", "speed_limit"])
    assert list(st.mean) == ["num_lanes", "speed_limit"]
    assert st.mean["num_lanes"] == 2.0 and st.mean["speed_limit"] == 20.0
    assert abs(st.std["num_lanes"] - np.std([1, 2, 3])) < 1e-12


def test_constant_feature_gets_unit_std_not_zero():
    df = pd.DataFrame({"num_lanes": [2, 2, 2]})
    st = _fit_cols(df, ["num_lanes"])
    assert st.std["num_lanes"] == 1.0 and st.mean["num_lanes"] == 2.0
