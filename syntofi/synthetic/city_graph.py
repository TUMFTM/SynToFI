"""Load a city's OSM dual graph into a PyTorch Geometric ``Data`` object with the five node features.

- Inputs: ``data/cities/<city>/graph_nodes.csv`` and ``graph_edges.csv`` (from ``syntofi.graph.from_osm``).
  ``osm_edge_id`` (``f"{u}-{v}-{k}"``) is carried as an opaque id only.
- Node features (``Data.x``, float32, N×5):
  ``[ road_class_rank | is_link | num_lanes | speed_limit(km/h) | log1p(length) ]``.
  The three trailing scalars are raw here; ``FeatureNormalizer`` applies the fixed global z-score
  (the two class features are left as they are). Turn features go to ``Data.edge_attr``.
- ``lon``/``lat`` are kept as attributes for geometry but never enter ``x``: absolute position
  cannot transfer across cities.
"""
import logging

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from syntofi.config import ModelConfig
from syntofi.features.road_class import encode_frame
from syntofi.features.turn_features import TURN_FEATURES, build_turn_features

logger = logging.getLogger(__name__)


def load_city(city: str, cfg: ModelConfig) -> Data:
    """Read a city's CSVs → PyG ``Data`` with the raw five-feature ``x`` (normalizer applied separately)."""
    cdir = cfg.city_dir(city)
    nodes_df = pd.read_csv(cdir / "graph_nodes.csv", dtype={"osm_edge_id": str})
    edges_df = pd.read_csv(cdir / "graph_edges.csv")
    nodes_df = nodes_df.sort_values("node_idx").reset_index(drop=True)
    n = len(nodes_df)
    if not np.array_equal(nodes_df["node_idx"].to_numpy(), np.arange(n)):
        raise ValueError(f"{city}: node_idx is not contiguous 0..N-1")

    cls = encode_frame(nodes_df["road_type"]).to_numpy(dtype=np.float32)   # (N, 2): road_class_rank, is_link
    num_lanes = nodes_df["num_lanes"].to_numpy(dtype=np.float32)
    speed_kmh = nodes_df["speed"].to_numpy(dtype=np.float32) * cfg.speed_to_kmh
    log_length = np.log1p(nodes_df["length"].to_numpy(dtype=np.float32))
    # binaries first, scalars LAST — FeatureNormalizer z-scores the trailing cfg.n_scalar columns
    blocks = [cls, num_lanes[:, None], speed_kmh[:, None], log_length[:, None]]
    x = np.concatenate(blocks, axis=1)
    if x.shape[1] != cfg.input_dim:
        raise ValueError(f"{city}: built x with {x.shape[1]} columns but cfg.input_dim="
                         f"{cfg.input_dim} — feature layout and config disagree")

    edge_index = torch.tensor(edges_df[["source_node_idx", "target_node_idx"]].to_numpy().T,
                              dtype=torch.long)
    data = Data(x=torch.from_numpy(x), edge_index=edge_index, num_nodes=n)
    data.city = city
    data.osm_edge_id = nodes_df["osm_edge_id"].to_numpy()
    data.edge_attr = torch.from_numpy(build_turn_features(nodes_df, edges_df))
    data.turn_feature_names = list(TURN_FEATURES)
    data.lon = torch.tensor(nodes_df["lon"].to_numpy(), dtype=torch.float32)
    data.lat = torch.tensor(nodes_df["lat"].to_numpy(), dtype=torch.float32)
    return data
