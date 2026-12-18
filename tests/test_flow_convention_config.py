"""The pinned UTD19 flow-convention verdicts (`configs/flow_convention.json`) that `build_city` applies."""
import json
from pathlib import Path

from syntofi.utd19.build_city import FLOW_CONVENTION_PATH, flow_convention_for

VERDICTS = {"lane_sum", "per_lane", "undecided", "not_applicable"}


def test_every_census_city_has_one_valid_verdict():
    rows = json.loads(FLOW_CONVENTION_PATH.read_text())["cities"]
    census = {r["city"] for r in json.loads(Path("configs/paper_roster.json").read_text())["census"]}
    assert sorted(r["city"] for r in rows) == sorted(census)
    assert {r["verdict"] for r in rows} <= VERDICTS


def test_only_lane_sum_skips_the_lane_factor():
    rows = {r["city"]: r["verdict"] for r in json.loads(FLOW_CONVENTION_PATH.read_text())["cities"]}
    for city, verdict in rows.items():
        assert flow_convention_for(city) == ("lane_sum" if verdict == "lane_sum" else "per_lane", verdict)
