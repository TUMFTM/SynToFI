"""Map OSM road types to the fixed six road groups (used for capacities and door eligibility).

Kept free of torch on purpose, so that synthetic-flow generation (``sim_bank`` → ``assignment``)
runs without a torch install.
"""
import logging

import numpy as np
import pandas as pd

from syntofi.config import FALLBACK_GROUP, ModelConfig

logger = logging.getLogger(__name__)


def encode_road_type(series: pd.Series, cfg: ModelConfig) -> np.ndarray:
    """Map raw OSM ``road_type`` → group index (0..len(group_order)-1).

    Classes absent from the fixed vocabulary fall back to ``FALLBACK_GROUP`` and are logged once as a
    WARNING (never a silent drop / KeyError).
    """
    idx_of = {name: i for i, name in enumerate(cfg.group_order)}
    groups = cfg.road_type_groups
    unseen: set[str] = set()
    out = np.empty(len(series), dtype=np.int64)
    for i, rt in enumerate(series.to_numpy()):
        g = groups.get(rt)
        if g is None:
            unseen.add(rt)
            g = FALLBACK_GROUP
        out[i] = idx_of[g]
    if unseen:
        logger.warning("road_type classes not in the fixed vocabulary → %s: %s", FALLBACK_GROUP, sorted(unseen))
    return out
