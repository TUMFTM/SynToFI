"""Which OSM lanes a car may actually drive on (`from_osm.non_car_lanes`, `from_osm._parse_lanes`).

The lane count excludes explicitly tagged non-car lanes without double-counting overlapping tags,
respects direction-specific counts, and retains at least one car-drivable lane.
"""
import pytest

from syntofi.graph.from_osm import _parse_lanes, non_car_lanes

ONEWAY, TWOWAY = True, False


class TestBusAndPsvLanes:
    def test_lanes_psv_is_subtracted(self):
        assert non_car_lanes({"lanes": "4", "lanes:psv": "1"}, ONEWAY) == 1.0

    def test_lanes_bus_is_subtracted(self):
        assert non_car_lanes({"lanes": "3", "lanes:bus": "1"}, ONEWAY) == 1.0

    def test_two_way_total_is_halved_like_lanes_itself(self):
        assert non_car_lanes({"lanes": "6", "lanes:psv": "2"}, TWOWAY) == 1.0

    def test_directional_tag_wins_over_the_total(self):
        tags = {"lanes:psv": "4", "lanes:psv:forward": "1"}
        assert non_car_lanes(tags, TWOWAY, reverse=False) == 1.0

    def test_backward_direction_reads_the_backward_tag(self):
        tags = {"lanes:psv:forward": "1", "lanes:psv:backward": "2"}
        assert non_car_lanes(tags, TWOWAY, reverse=True) == 2.0

    def test_bus_lanes_list_counts_designated_entries(self):
        assert non_car_lanes({"lanes": "3", "bus:lanes": "yes|yes|designated"}, ONEWAY) == 1.0

    def test_two_spellings_of_the_same_lane_are_not_subtracted_twice(self):
        """`lanes:psv=1` and `bus:lanes=...|designated` routinely describe ONE lane."""
        tags = {"lanes": "3", "lanes:psv": "1", "bus:lanes": "yes|yes|designated"}
        assert non_car_lanes(tags, ONEWAY) == 1.0


class TestCycleLanes:
    def test_enumerated_cycle_lane_is_subtracted(self):
        """`bicycle:lanes=no|no|designated` puts the cycle lane INSIDE the count of 3."""
        assert non_car_lanes({"lanes": "3", "bicycle:lanes": "no|no|designated"}, ONEWAY) == 1.0

    def test_cycleway_lanes_list_is_subtracted(self):
        assert non_car_lanes({"lanes": "2", "cycleway:lanes": "lane|no"}, ONEWAY) == 1.0

    def test_plain_cycleway_lane_is_NOT_subtracted(self):
        """A plain `cycleway=lane` sits OUTSIDE `lanes` by convention — subtracting under-counts."""
        assert non_car_lanes({"lanes": "2", "cycleway": "lane"}, ONEWAY) == 0.0

    def test_sided_cycleway_tags_are_NOT_subtracted(self):
        for key in ("cycleway:left", "cycleway:right", "cycleway:both"):
            assert non_car_lanes({"lanes": "2", key: "lane"}, ONEWAY) == 0.0, key

    def test_a_bus_lane_and_a_cycle_lane_are_different_lanes_so_they_add(self):
        tags = {"lanes": "4", "lanes:psv": "1", "bicycle:lanes": "no|no|no|designated"}
        assert non_car_lanes(tags, ONEWAY) == 2.0


class TestExplicitVehicleList:
    def test_vehicle_lanes_no_is_counted(self):
        assert non_car_lanes({"lanes": "3", "vehicle:lanes": "yes|yes|no"}, ONEWAY) == 1.0

    def test_explicit_list_does_not_double_count_a_bus_lane_it_already_covers(self):
        """madrid has exactly this shape — `vehicle:lanes` and `bus:lanes` describe one lane."""
        tags = {"lanes": "3", "vehicle:lanes": "yes|yes|no", "bus:lanes": "yes|yes|designated"}
        assert non_car_lanes(tags, ONEWAY) == 1.0

    def test_semicolon_separates_values_within_one_lane(self):
        assert non_car_lanes({"lanes": "2", "bus:lanes": "yes|designated;yes"}, ONEWAY) == 1.0


class TestCentreTurnLane:
    def test_centre_lane_is_NOT_handled_here(self):
        """It comes off the TOTAL in `_parse_lanes` — see TestParseLanes below for why."""
        assert non_car_lanes({"lanes": "3", "lanes:both_ways": "1"}, ONEWAY) == 0.0


class TestNothingToSubtract:
    def test_plain_road_subtracts_nothing(self):
        assert non_car_lanes({"lanes": "2"}, ONEWAY) == 0.0

    def test_parking_lanes_are_not_inside_the_count(self):
        assert non_car_lanes({"lanes": "2", "parking:lane:both": "parallel"}, ONEWAY) == 0.0

    def test_turn_lanes_are_car_drivable_and_kept(self):
        assert non_car_lanes({"lanes": "3", "turn:lanes": "left|through|right"}, ONEWAY) == 0.0

    def test_a_malformed_list_subtracts_nothing_rather_than_guessing(self):
        assert non_car_lanes({"lanes": "3", "bus:lanes": "designated"}, ONEWAY) == 0.0

    def test_a_non_numeric_count_subtracts_nothing(self):
        assert non_car_lanes({"lanes": "3", "lanes:psv": "some"}, ONEWAY) == 0.0

    def test_osmnx_list_valued_tags_are_accepted(self):
        """osmnx hands back a list when a simplified edge merged several ways."""
        assert non_car_lanes({"lanes": ["3", "3"], "lanes:psv": ["1", "1"]}, ONEWAY) == 1.0


@pytest.mark.parametrize("tags", [
    {"lanes": "2", "cycleway": "lane", "parking:lane:right": "parallel"},
    {"lanes": "4", "turn:lanes": "left|through|through|right"},
    {"lanes": "1"},
])
def test_never_subtracts_from_a_road_with_no_non_car_lane(tags):
    assert non_car_lanes(tags, ONEWAY) == 0.0


class TestParseLanes:
    """`_parse_lanes` composes the deduction with the two-way split. The order matters."""

    @staticmethod
    def _n(lanes, oneway, tags=None, dir_lanes=None, reverse=False):
        return _parse_lanes(lanes, "primary", oneway=oneway, dir_lanes=dir_lanes,
                            tags=tags, reverse=reverse)

    def test_no_tags_gives_the_plain_lane_split(self):
        """Without `tags`, the count is the plain split with half-up rounding; the non-car-lane
        correction applies only when `tags` are given."""
        for lanes, ow in [("3", TWOWAY), ("4", TWOWAY), ("3", ONEWAY), ("1", TWOWAY)]:
            legacy = int(float(lanes) + 0.5) if ow else int(float(lanes) / 2 + 0.5)
            assert self._n(lanes, ow) == max(1, legacy), (lanes, ow)

    def test_odd_two_way_does_not_give_ceil_to_both_directions(self):
        """With tags, 3 two-way lanes must not become 2 + 2 = 4 lanes of road that does not exist."""
        assert self._n("3", TWOWAY) == 2                      # tags absent: plain half-up split
        assert self._n("3", TWOWAY, tags={"lanes": "3"}) == 1  # tags given: rounded down

    def test_even_two_way_splits_evenly(self):
        assert self._n("4", TWOWAY, tags={"lanes": "4"}) == 2

    def test_bus_lane_is_removed_from_a_oneway(self):
        assert self._n("4", ONEWAY, tags={"lanes": "4", "lanes:psv": "1"}) == 3

    def test_centre_lane_comes_off_the_total_not_each_direction(self):
        """`lanes=5, both_ways=1` is 2 through lanes each way — not 1."""
        assert self._n("5", TWOWAY, tags={"lanes": "5", "lanes:both_ways": "1"}) == 2

    def test_centre_lane_on_a_three_lane_two_way_street(self):
        assert self._n("3", TWOWAY, tags={"lanes": "3", "lanes:both_ways": "1"}) == 1

    def test_directional_tag_still_wins_and_is_corrected(self):
        n = self._n("6", TWOWAY, tags={"lanes": "6", "lanes:psv:forward": "1"}, dir_lanes="3")
        assert n == 2

    def test_never_returns_less_than_one_lane(self):
        assert self._n("1", ONEWAY, tags={"lanes": "1", "lanes:psv": "1"}) == 1

    def test_untagged_way_falls_back_to_the_class_default(self):
        assert _parse_lanes(None, "motorway", oneway=ONEWAY, tags={"lanes:psv": "1"}) >= 1
