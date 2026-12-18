"""Paper city names are English, whatever the id form."""
from syntofi.utils.city_paths import display_name


def test_english_display_names():
    assert [display_name(c) for c in ("taipeh_2017_core", "luzern_20km", "torino", "losangeles_2017_core",
                                      "new_york_20km", "hamburg")] == ["Taipei", "Lucerne", "Turin", "Los Angeles",
                                                                       "New York", "Hamburg"]
