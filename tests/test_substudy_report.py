"""Sub-study report: run-directory names parse to coverage (% of segments) and training days."""
from syntofi.eval.substudy_report import level_of


def test_level_of_parses_coverage_and_days():
    assert level_of("c0p1", "c") == 0.1 and level_of("c2", "c") == 2.0 and level_of("d14", "d") == 14.0
