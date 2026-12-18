"""City lists from `configs/rosters.json`: the UTD19 census, the pretraining rosters and the synthetic-coverage cities."""
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

ROSTERS = Path("configs/rosters.json")


def _load() -> dict:
    return json.loads(ROSTERS.read_text())


def census() -> list[str]:
    """All 37 UTD19 cities held as `_core` builds, sorted."""
    return list(_load()["utd19_census"])


def built_census() -> list[str]:
    """The census cities that have a city directory under `data/cities`, the default of the label checks.

    The graph archive holds the paper's 20 cities; a census city without a directory is named in a warning (a check over
    it needs its graph built first). Raises when no census city has one."""
    from syntofi.utils.city_paths import has_city_dir

    built = [c for c in census() if has_city_dir(c)]
    if not built:
        raise FileNotFoundError("no UTD19 census city has a directory under data/cities: unpack the graph archive first")
    if missing := [c for c in census() if c not in built]:
        logger.warning("%d of %d census cities have no city directory and are left out: %s",
                       len(missing), len(census()), ", ".join(missing))
    return built


def pretraining_names() -> list[str]:
    return list(_load()["pretraining"])


def pretraining(name: str) -> list[str]:
    """The cities of one pretraining roster (e.g. "syntofi", the 100 cities of the SynToFI prior)."""
    rosters = _load()["pretraining"]
    if name not in rosters:
        raise KeyError(f"unknown pretraining roster {name!r}; known: {sorted(rosters)}")
    return list(rosters[name])


def synthetic_coverage() -> list[str]:
    """The cities of the detector-coverage study on synthetic flows, in run order."""
    return list(_load()["synthetic_coverage"])
