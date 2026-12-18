"""Road-class node features from the OSM ``highway`` tag, identical for every city.

- ``road_class_rank``: ordinal rank 0..4 (motorway/trunk > primary > secondary > tertiary > local);
  a ``*_link`` inherits its parent road's rank.
- ``is_link``: 1 for ramps and connectors, at any rank.
- An unlisted class gets rank 0 (local) with a warning: OSM ``highway`` is free text, and graphs carry
  rare values such as ``disused`` or ``crossing`` on drivable ways.
- The synthetic-flow generator's per-lane capacity uses the separate 6-group map in ``syntofi/config.py``.
"""
import logging

import pandas as pd

logger = logging.getLogger(__name__)

# The two node-feature columns this module produces, in order.
CLASS_FEATS = ["road_class_rank", "is_link"]

#: Rank of an unlisted class: the local rank.
FALLBACK_RANK = 0

# Rank per base class. A ``<base>_link`` inherits ``_RANK[<base>]`` and sets is_link=1.
_RANK: dict[str, int] = {
    "motorway": 4, "trunk": 4,
    "primary": 3,
    "secondary": 2,
    "tertiary": 1,
    "unclassified": 0, "residential": 0, "living_street": 0,
    "service": 0, "road": 0, "busway": 0, "emergency_bay": 0,
}

_LINK_SUFFIX = "_link"
_warned: set[str] = set()


def encode(road_type) -> tuple[int, int]:
    """``road_type`` → (road_class_rank 0..4, is_link 0/1). An unlisted base class → (0, is_link),
    logged once per class."""
    rt = str(road_type)
    is_link = 1 if rt.endswith(_LINK_SUFFIX) else 0
    base = rt[: -len(_LINK_SUFFIX)] if is_link else rt
    rank = _RANK.get(base)
    if rank is None:
        if base not in _warned:
            _warned.add(base)
            logger.warning("road_class: unknown highway class %r → rank %d", base, FALLBACK_RANK)
        rank = FALLBACK_RANK
    return rank, is_link


def encode_frame(road_type: pd.Series) -> pd.DataFrame:
    """Vectorized ``encode`` over a Series → DataFrame[``road_class_rank``, ``is_link``] (same index)."""
    recs = [encode(v) for v in road_type.to_numpy()]
    return pd.DataFrame(recs, index=road_type.index, columns=CLASS_FEATS).astype("int64")
