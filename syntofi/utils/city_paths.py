"""Where a city's graph artifacts live under ``data/cities``; the group directory follows the name suffix.

    data/cities/core/<city>_core    UTD19 cities: graph around the detectors' bounding box + 500 m
    data/cities/bank/<city>_20km    20 x 20 km OSM graphs that carry the synthetic flows (no detectors)
    data/cities/pems/<name>_pems    LargeST freeway graphs
    data/cities/other/<name>        any other name (e.g. graphs built by the tests); created on demand

- Read through `city_dir`, write through `new_city_dir`; never join ``cities_dir / city`` by hand.
- `city_dir` also finds a city directly under ``data/cities`` (a flat layout); a city in neither place raises.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

CITIES_ROOT = Path("data/cities")
#: group directory -> the suffix its cities carry. `core` holds the 37 UTD19 cities.
GROUP_SUFFIX: dict[str, str] = {"bank": "_20km", "core": "_core", "pems": "_pems"}
#: Group for a name without a known suffix, such as the small graphs the tests construct.
OTHER_GROUP = "other"


def group_for(city: str) -> str:
    """Which group subdirectory `city` belongs to.

    Matches on the suffix, then anywhere in the name, so ``innsbruck_2017_core_v0`` stays in ``core``.
    A name matching nothing lands in ``other``.
    """
    for group, suffix in GROUP_SUFFIX.items():
        if city.endswith(suffix):
            return group
    for group, suffix in GROUP_SUFFIX.items():
        if suffix in city:
            return group
    return OTHER_GROUP


def city_dir(city: str, root: Path | str = CITIES_ROOT) -> Path:
    """Existing directory for `city`: grouped layout first, flat layout second, else raise."""
    root = Path(root)
    grouped = root / group_for(city) / city
    if grouped.is_dir():
        return grouped
    flat = root / city
    if flat.is_dir():
        logger.debug("%s: flat layout at %s", city, flat)
        return flat
    raise FileNotFoundError(
        f"{city}: no graph directory — looked in {grouped} and {flat}. Build it first "
        f"(syntofi.utd19.build_city or syntofi.graph.build_world_city).")


def has_city_dir(city: str, root: Path | str = CITIES_ROOT) -> bool:
    """Whether `city_dir` finds a directory for `city`."""
    root = Path(root)
    return (root / group_for(city) / city).is_dir() or (root / city).is_dir()


def new_city_dir(city: str, root: Path | str = CITIES_ROOT, mkdir: bool = True) -> Path:
    """Target directory for a city being written; always the grouped layout."""
    out = Path(root) / group_for(city) / city
    if mkdir:
        out.mkdir(parents=True, exist_ok=True)
    return out


#: City ids whose stem is not the English name; the paper uses English city names.
ENGLISH_NAMES = {"losangeles": "Los Angeles", "luzern": "Lucerne", "taipeh": "Taipei", "torino": "Turin"}


def display_name(city: str) -> str:
    """English display name of a city id: `taipeh_2017_core`, `taipeh_20km` or `taipeh` → `Taipei`."""
    stem = re.sub(r"_\d{4}_[a-z]+$", "", city.removesuffix("_20km"))
    return ENGLISH_NAMES.get(stem, stem.replace("_", " ").title())


@dataclass(frozen=True)
class Dataset:
    """Where one real-data city's graph lives and where its splits and fine-tuning outputs go."""
    city: str
    id_col: str = "osm_edge_id"

    @property
    def graph_root(self) -> Path:
        return city_dir(self.city)

    @property
    def out_dir(self) -> Path:
        return Path("data/splits") / self.city


def dataset(city: str) -> Dataset:
    return Dataset(city)
