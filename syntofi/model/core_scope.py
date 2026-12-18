"""Map segment ids between a city's full graph and the subgraph the model runs on.

- ``induce`` accepts any boolean node mask and remaps the induced edges and retained nodes.
- Tile patches use masks selecting a scored tile and its halo. An all-True mask is the identity
  case pretraining uses for full-graph indexing before patch extraction.
- ``map_to_subgraph`` maps reveal and held-out ids and rejects ids outside the selected subgraph.

Usage (one city):
    node_mask = np.ones(n_full, dtype=bool)           # the full graph (domain + connectivity ring)
    core_idx, old2new, edge_core = induce(edge_index_np, node_mask)   # identity remap
    revealed_new = old2new[revealed_orig_ids]         # map split node_idx into model space
"""
import numpy as np


def induce(edge_index_np: np.ndarray, core_mask: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Induced subgraph on the core nodes.

    Returns ``(core_idx, old2new, edge_index_core)``:
      * ``core_idx``  — original node_idx kept, ascending (len n_core); maps subgraph→original.
      * ``old2new``   — len n_full, subgraph index for a core node else -1; maps original→subgraph.
      * ``edge_index_core`` — (2, m_core) edges with BOTH endpoints in the mask, remapped to
        0..n_core-1. Edges with an endpoint outside the mask are dropped. An all-True mask gives an identity remap.
    """
    if edge_index_np.shape[0] != 2:
        raise ValueError(f"edge_index must be (2, E), got {edge_index_np.shape}")
    core_idx = np.nonzero(core_mask)[0]
    old2new = np.full(core_mask.shape[0], -1, dtype=np.int64)
    old2new[core_idx] = np.arange(core_idx.shape[0])
    keep = core_mask[edge_index_np[0]] & core_mask[edge_index_np[1]]
    return core_idx, old2new, old2new[edge_index_np[:, keep]]


def map_to_subgraph(orig_ids: np.ndarray, old2new: np.ndarray) -> np.ndarray:
    """Map original node_idx (reveals / holdout, all inside the core) to subgraph indices,
    hard-failing if any fall outside the core — a silent drop would corrupt the reveal set."""
    new = old2new[orig_ids]
    if (new < 0).any():
        raise ValueError(f"{int((new < 0).sum())} node_idx fall outside the core subgraph — "
                         "split/core mismatch")
    return new
