"""Patches (subgraphs) for pretraining on 20 × 20 km city domains.

- A whole domain is too large for one forward pass, so pretraining and its evaluation run on patches:
  a scored ``tile_km`` square plus a halo of context on every side (``tile_margin_km`` unless overridden).

    patch  =  scored tile (4 km)  +  halo on all four sides   →  induced subgraph
              (the prior of the paper uses a 1 km halo → 6 × 6 km)
    scored =  the inner 4 × 4 km only

- Scored tiles are disjoint, so each scored segment is graded once; patch halos overlap;
  training and validation use the same tiles but different demand scenarios.
- Supervision covers only the split's ``scored_segments``; the halo carries synthetic flow but is never scored.
- Patches are built once at setup. Their tensors stay on CPU and move per step, or are cached
  on the training device when --cache-patches is enabled.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from syntofi.model.core_scope import induce

logger = logging.getLogger(__name__)

# Measured peak GPU memory per turn for one optimizer step of TurnGNN at 15 layers, width 256, without
# gradient checkpointing. Memory grows about linearly with the turn count, not the segment count. Used
# only to decide per patch whether to checkpoint; scaled linearly in layers and width away from that point.
_KB_PER_TURN_NOCKPT_L15_H256 = 147.0


def predict_no_ckpt_gib(n_turns: int, layers: int, hidden: int) -> float:
    """Closed-form estimate of a patch's peak VRAM (GiB) with checkpointing OFF.

    Scales `_KB_PER_TURN_NOCKPT_L15_H256` linearly by (layers/15) and (hidden/256): each layer
    stores its own (turns, hidden) message tensors.
    """
    kb_per_turn = _KB_PER_TURN_NOCKPT_L15_H256 * (layers / 15.0) * (hidden / 256.0)
    return n_turns * kb_per_turn / 1024.0 / 1024.0


@dataclass(frozen=True)
class Patch:
    """One induced subgraph, in *patch-local* indices except where noted.

    node_idx      (n_p,)   original graph node_idx of every patch node, ascending — the gather
                           index into the city's full-graph tensors, and how predictions are
                           mapped back to original ids when preds are dumped.
    edge_index    (2, m_p) edges with BOTH endpoints in the patch, remapped to 0..n_p-1, in the
                           original row order of the city's edge list.
    edge_keep     (m_p,)   which rows of the city's edge list survived, so per-turn `edge_attr`
                           can be sliced the same way; TurnGNN (`flowsplit_turn`) needs it so the
                           turn features stay aligned with the patch's edges.
    scored_local  (n_p,)   bool: patch nodes inside the scored tile that are also in the split's
                           scored set, i.e. supervised and scored. At each step the segments
                           revealed in that demand scenario are removed from it.
    tile_id       int      the fixed tile this patch scores.
    needs_checkpoint bool  the predicted peak memory without checkpointing (`predict_no_ckpt_gib`)
                           exceeds the caller's budget. Decided once, from the patch's turn count.
                           False for every patch when `ckpt_budget_gib` is unbounded.
    """
    node_idx: np.ndarray
    edge_index: np.ndarray
    edge_keep: np.ndarray
    scored_local: np.ndarray
    tile_id: int
    n_trainable: int = 0        # scored segments — what the drop threshold is measured on
    needs_checkpoint: bool = False

    @property
    def n(self) -> int:
        return int(self.node_idx.shape[0])

    @property
    def n_scored(self) -> int:
        return int(self.scored_local.sum())


def load_node_lonlat(city: str, cities_dir) -> tuple[np.ndarray, np.ndarray]:
    """(lon, lat) in node_idx order — the geometry every patch box is tested against.

    `cities_dir` is the data/cities root; the city's own directory is resolved through
    `syntofi.utils.city_paths`.
    """
    from syntofi.utils.city_paths import city_dir

    nodes = pd.read_csv(city_dir(city, cities_dir) / "graph_nodes.csv",
                        usecols=["node_idx", "lon", "lat"]).sort_values("node_idx")
    return nodes["lon"].to_numpy(), nodes["lat"].to_numpy()


def fixed_tile_boxes(split: dict) -> list[tuple[int, list[float]]]:
    """The split's KEPT tiles as (tile_id, [lon0, lat0, lon1, lat1]).

    The split already dropped tiles below ``tile_min_segments`` (`pretrain_split`): a small or
    terrain-constrained city contributes fewer patches rather than patches of rural filler.
    """
    geom = split["tile_geometry"]
    return [(int(t), [float(v) for v in geom[str(t)]]) for t in split["tiles_kept"]]


def build_patch(box: list[float], tile_id: int, lon: np.ndarray, lat: np.ndarray,
                margin_km: float, domain: list[float], edge_index_np: np.ndarray,
                scored_np: np.ndarray,
                layers: int | None = None, hidden: int | None = None,
                ckpt_budget_gib: float = float("inf")) -> Patch:
    """Induce the subgraph for one patch box.

    The halo is grown in degrees from ``margin_km``: the domain is a square of ``span_lat_km`` per side,
    so ``margin_km / span_lat_km`` of its extent on each axis. The halo is not clipped; the domain margin
    around the scored tiles keeps every halo inside the graph.
    """
    lon0, lat0, lon1, lat1 = domain
    span_lat_km = (lat1 - lat0) * 111.0
    if span_lat_km <= 0:
        raise ValueError(f"degenerate domain bbox {domain}")
    d_lat = margin_km / span_lat_km * (lat1 - lat0)
    d_lon = margin_km / span_lat_km * (lon1 - lon0)
    x0, y0, x1, y1 = box
    in_patch = ((lon >= x0 - d_lon) & (lon <= x1 + d_lon)
                & (lat >= y0 - d_lat) & (lat <= y1 + d_lat))
    if not in_patch.any():
        # A tile can never be empty (tiles are kept by segment count), so this is a geometry bug.
        raise ValueError(f"patch box {box} contains no nodes — bad geometry, not an empty region")
    in_tile = (lon >= x0) & (lon < x1) & (lat >= y0) & (lat < y1)

    node_idx, _old2new, edge_patch = induce(edge_index_np, in_patch)
    # Same predicate `induce` uses internally, recomputed so per-turn edge_attr can be sliced to
    # match. `induce` filters with a boolean mask, which preserves row order, so edge_keep and
    # edge_patch are aligned column-for-column.
    edge_keep = np.nonzero(in_patch[edge_index_np[0]] & in_patch[edge_index_np[1]])[0]
    if edge_keep.shape[0] != edge_patch.shape[1]:
        raise ValueError(f"patch edge bookkeeping disagrees: {edge_keep.shape[0]} kept rows vs "
                         f"{edge_patch.shape[1]} induced edges")
    # Scored population, in patch-local order. `scored_np` is the split's scored set (kept tiles ∩
    # demand-zone segments), so the halo contributes context but no supervision.
    scored_local = (in_tile & scored_np)[node_idx]
    n_trainable = int(scored_local.sum())
    needs_checkpoint = (layers is not None and hidden is not None
                        and predict_no_ckpt_gib(edge_patch.shape[1], layers, hidden) > ckpt_budget_gib)
    return Patch(node_idx=node_idx, edge_index=edge_patch, edge_keep=edge_keep,
                 scored_local=scored_local, tile_id=tile_id, n_trainable=n_trainable,
                 needs_checkpoint=needs_checkpoint)


def build_patch_pool(city: str, split: dict, lon: np.ndarray, lat: np.ndarray,
                     edge_index_np: np.ndarray, scored_np: np.ndarray,
                     tile_km: float | None = None, margin_km: float | None = None,
                     min_scored: int = 1, layers: int | None = None, hidden: int | None = None,
                     ckpt_budget_gib: float = float("inf")) -> list[Patch]:
    """Build the patch pool: one patch per kept tile of the split.

    `tile_km` / `margin_km` override the split's geometry (patch size and halo) while the scored set
    stays the split's. A resized tile is re-centred on the split's tile centre.

    Patches with fewer than `min_scored` supervisable segments are dropped (logged): a loss over a
    handful of segments is mostly noise.

    `layers`/`hidden`/`ckpt_budget_gib` decide each patch's `needs_checkpoint` once, from its turn
    count (`predict_no_ckpt_gib`). With `layers`/`hidden` None every patch gets False.
    """
    split_tile_km = float(split["tile_km"])
    tile_km = split_tile_km if tile_km is None else float(tile_km)
    margin_km = float(split["tile_margin_km"]) if margin_km is None else float(margin_km)
    domain = [float(v) for v in split["domain_bbox"]]

    boxes = fixed_tile_boxes(split)
    if abs(tile_km - split_tile_km) > 1e-9:
        boxes = [(t, _resize_box(b, tile_km / split_tile_km)) for t, b in boxes]
    pool = [p for p in (build_patch(b, t, lon, lat, margin_km, domain, edge_index_np, scored_np,
                                    layers=layers, hidden=hidden, ckpt_budget_gib=ckpt_budget_gib)
                        for t, b in boxes)
            if p.n_trainable >= min_scored]
    n_dropped = len(boxes) - len(pool)
    if n_dropped:
        logger.info("%s: %d of %d fixed placements rejected (< %d supervisable segments)",
                    city, n_dropped, len(boxes), min_scored)
    if not pool:
        raise ValueError(f"{city}: no fixed patch has >= {min_scored} supervisable segments — "
                         "check the split's scored set and the tile geometry")
    logger.info("%s: %d fixed patches, %d–%d nodes (median %d), %d–%d scored",
                city, len(pool), min(p.n for p in pool), max(p.n for p in pool),
                int(np.median([p.n for p in pool])),
                min(p.n_scored for p in pool), max(p.n_scored for p in pool))
    if layers is not None and hidden is not None:
        n_ckpt = sum(p.needs_checkpoint for p in pool)
        logger.info("%s: %d/%d fixed patches checkpointed (budget %.1f GiB, layers=%d hidden=%d)",
                    city, n_ckpt, len(pool), ckpt_budget_gib, layers, hidden)
    return pool


def _resize_box(box: list[float], factor: float) -> list[float]:
    """Scale a box about its centre (when `tile_km` differs from the split's)."""
    x0, y0, x1, y1 = box
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * factor, (y1 - y0) / 2 * factor
    return [cx - hw, cy - hh, cx + hw, cy + hh]
