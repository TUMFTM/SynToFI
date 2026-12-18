"""Per-turn features (edges of the dual graph, where a road segment is a node) from OSM geometry.

A turn feature is kept only if it passes both tests:

1. Not derivable from the two segments' node features (lanes, class, speed, length, is_link), which
   already reach the model; differences of those add nothing.
2. Varies among a segment's out-turns. The TurnGNN split weights are a softmax over each source
   segment's out-turns, so a feature shared by all of them cannot tell those turns apart. Hence
   signalisation, dead ends, out-degree and junction leg count are not inputs. Signalisation also has
   no supervision: the synthetic-flow generator has no signal model. OSM `turn:lanes` and turn
   restrictions are too sparsely tagged to use; the graph links every turn except the immediate U-turn.

The three features, all rotation-invariant:
  ``sin_dtheta``, ``cos_dtheta``  turn angle = bearing(target) − bearing(source), as sin/cos so it is
                                  continuous at ±180°. Absolute bearings differ by city grid; the
                                  difference does not.
  ``straightness_rank``           rank of |Δθ| among the source's out-turns, scaled to [0, 1]:
                                  0 = the straightest continuation, 1 = the sharpest turn.

A graph without bearings raises: all three features are geometric, and zeros would silently switch them off.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TURN_FEATURES: tuple[str, ...] = ("sin_dtheta", "cos_dtheta", "straightness_rank")


def build_turn_features(nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> np.ndarray:
    """``(E, 3)`` float32 array, row-aligned with ``edges_df`` (and with the ``edge_index`` built from it)."""
    if "chord_bearing_deg" not in nodes_df.columns:
        raise ValueError(
            "turn features need `chord_bearing_deg`, which this graph does not carry. "
            "All three features are geometric; add bearings to the graph (e.g. from per-segment "
            "coordinates) instead of filling zeros.")
    n = len(nodes_df)
    src = edges_df["source_node_idx"].to_numpy(np.int64)
    dst = edges_df["target_node_idx"].to_numpy(np.int64)
    if src.size and max(int(src.max()), int(dst.max())) >= n:
        raise ValueError("turn features: edge endpoint index exceeds the node count — "
                         "graph_nodes/graph_edges are out of sync")

    bearing = np.deg2rad(nodes_df["chord_bearing_deg"].to_numpy(np.float64))
    if not np.isfinite(bearing).all():
        raise ValueError("turn features: chord_bearing_deg contains non-finite values")

    dtheta = bearing[dst] - bearing[src]
    sin_d, cos_d = np.sin(dtheta), np.cos(dtheta)
    # wrapped |angle| in [0, π]: 0 = dead straight, π = a full reversal
    absd = np.abs(np.arctan2(sin_d, cos_d))

    # straightness rank among the SOURCE's out-turns (the softmax group). "average" ties so two
    # equally-straight options share a rank; a lone out-turn is by definition the straightest → 0.0.
    g = pd.DataFrame({"src": src, "absd": absd}).groupby("src")["absd"]
    rank0 = g.rank(method="average").to_numpy() - 1.0
    size = g.transform("size").to_numpy()
    straightness = np.where(size > 1, rank0 / np.maximum(size - 1.0, 1.0), 0.0)

    feats = np.column_stack([sin_d, cos_d, straightness]).astype(np.float32)
    if feats.shape[1] != len(TURN_FEATURES):
        raise ValueError(f"turn features: built {feats.shape[1]} columns but TURN_FEATURES declares "
                         f"{len(TURN_FEATURES)} — the two must stay in lockstep")
    if not np.isfinite(feats).all():
        raise ValueError("turn features: non-finite value produced — refusing to emit")
    return feats
