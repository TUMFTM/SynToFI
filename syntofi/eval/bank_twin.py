"""Synthetic flows of a UTD19 city's twin in the pretraining bank, mapped onto the city's evaluation graph.

* The bank holds synthetic flows on a 20 km square around each city, built from OSM with the same builder as the
  evaluation graph, so a segment and its twin share `osm_edge_id` when OSM has not split the way differently.
* Unmapped segments get NaN: no twin flow exists there, and callers decide how to exclude them.
* `twin_name` is used by `paper_context` and `syntofi.jobs`; `twin_flows` by the junction-conservation report.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def twin_name(city: str) -> str:
    """Bank twin of a UTD19 city: `london_v1` for London, otherwise the city's base name."""
    return "london_v1" if city.startswith("london") else city.split("_")[0]


def flows_path(city: str) -> Path:
    return Path(f"data/sim/bank/{twin_name(city)}_20km_spt/flows.parquet")


def twin_flows(city: str, nodes: pd.DataFrame, id_col: str) -> tuple[np.ndarray, np.ndarray, str]:
    """(mapped mask per segment, segment × demand-scenario flows with NaN rows where unmapped, sha256 of the flows).

    Flows are the bank's per-scenario segment flow (mean over routing draws), in bank units.
    """
    bank = twin_name(city)
    bnodes = pd.read_csv(f"data/cities/bank/{bank}_20km/graph_nodes.csv", dtype={"osm_edge_id": str})
    path = flows_path(city)
    flows = pd.read_parquet(path)
    F = flows.pivot(index="node_idx", columns="episode", values="flow")
    bank_idx = nodes[id_col].map(pd.Series(bnodes.node_idx.to_numpy(), index=bnodes.osm_edge_id))
    hit = bank_idx.notna().to_numpy()
    if not hit.any():
        raise ValueError(f"{city}: no evaluation-graph segment maps onto bank twin {bank}")
    Y = np.full((len(nodes), F.shape[1]), np.nan)
    Y[hit] = F.reindex(bank_idx[hit].astype(int)).to_numpy()
    if np.isnan(Y[hit]).any():
        raise ValueError(f"{city}: a mapped bank segment has no synthetic flow")
    return hit, Y, hashlib.sha256(path.read_bytes()).hexdigest()
