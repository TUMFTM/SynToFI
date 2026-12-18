"""`route_noise` and the generator modes `SimConfig` rejects.

"edge" (i.i.d. per node) is the paper's synthetic-flow recipe; every unsupported mode (correlated
noise, Frank–Wolfe/all-or-nothing routing, activity demand, junction waits) raises at config time.
"""
import numpy as np
import pytest

from syntofi.config import SimConfig
from syntofi.synthetic.assignment import route_noise


def test_edge_mode_is_byte_identical_to_the_recorded_recipe():
    cfg = SimConfig()
    assert cfg.tt_noise_mode == "edge", "the default must stay the recorded recipe"
    got = route_noise(50, np.random.default_rng(7))
    want = np.random.default_rng(7).standard_normal(50)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("field,bad", [("tt_noise_mode", "zone"), ("tt_noise_mode", "mixed"),
                                       ("assignment", "fw"), ("assignment", "aon"),
                                       ("demand_source", "activity"),
                                       ("junction_cost_model", "hcm_lite"),
                                       ("turn_cost_model", None), ("turn_cost_scale", 3.0),
                                       ("zone_scope", "scc"),
                                       ("trip_dist_metric", "length_m_no_turn_cost"),
                                       ("pa_lane_weighting", False)])
def test_unsupported_modes_raise_rather_than_falling_back(field, bad):
    """Unsupported modes must fail loudly, never run the recipe under another label."""
    with pytest.raises(ValueError, match=field):
        SimConfig(**{field: bad})


@pytest.mark.parametrize("field,bad", [("gateway_share_range", None), ("min_trip_dist_m", 0.0)])
def test_gateways_and_min_trip_filter_are_always_on(field, bad):
    with pytest.raises(ValueError, match=field):
        SimConfig(**{field: bad})
