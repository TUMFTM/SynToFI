"""Invariants of tile-scope patch training (`syntofi/model/tile_patch.py`).

The key one: **the fixed tiles partition the scored set exactly once.** Overlapping tiles would
grade a segment twice and quietly reweight the pooled share-nMAE; tiles that under-cover would make
the score incomparable to a whole-city evaluation.

Runs on one city's built graph and pretraining split and skips where they are absent.
"""
from pathlib import Path

import json
import numpy as np
import pandas as pd
import pytest

from syntofi.config import PretrainConfig
from syntofi.model.pretrain_split import load_impute_split
from syntofi.model.tile_patch import build_patch_pool, load_node_lonlat, predict_no_ckpt_gib

CITY = "groningen_20km"          # small, and it exercises the drop rule (6 of 16 tiles kept)


def _fixture():
    cfg = PretrainConfig(city=CITY, bank_dirname="bank", scope="tile")
    try:
        cdir = cfg.city_dir(CITY)
    except FileNotFoundError:
        pytest.skip(f"{CITY} graph not present")
    if not (cdir / "graph_nodes.csv").exists():
        pytest.skip(f"{CITY} graph not present")
    try:
        split = load_impute_split(CITY, cfg)
    except FileNotFoundError:
        pytest.skip(f"{CITY} tile split not built")
    edges = pd.read_csv(cdir / "graph_edges.csv")
    ei = np.stack([edges["source_node_idx"].to_numpy(), edges["target_node_idx"].to_numpy()])
    n = len(pd.read_csv(cdir / "graph_nodes.csv", usecols=["node_idx"]))
    scored = np.zeros(n, dtype=bool)
    scored[np.array(split["scored_segments"], dtype=np.int64)] = True
    lon, lat = load_node_lonlat(CITY, cfg.cities_dir)
    return cfg, split, ei, scored, lon, lat


def test_fixed_tiles_partition_the_scored_set_exactly_once():
    cfg, split, ei, scored, lon, lat = _fixture()
    pool = build_patch_pool(city=CITY, split=split, lon=lon, lat=lat, edge_index_np=ei,
                            scored_np=scored, tile_km=cfg.tile_km,
                            margin_km=cfg.tile_margin_km, min_scored=cfg.patch_min_scored)
    seen = np.concatenate([p.node_idx[p.scored_local] for p in pool])
    assert len(seen) == len(set(seen.tolist())), "a segment is scored by two tiles"
    # Every graded segment is in the split's scored set, and together they cover all of it.
    assert set(seen.tolist()) == set(split["scored_segments"]), \
        "fixed tiles do not cover the split's scored set exactly"
    # Every scored segment is supervised as well as graded: no segments are held out inside it.
    assert scored[seen].all(), "a graded segment is outside the split's scored set"


def test_predict_no_ckpt_gib_matches_the_measured_fit_point():
    """Anchored to one measured point (15 layers, width 256, 112,497 turns -> 16.06 GiB without
    gradient checkpointing), so an edit to the constant is caught, not silent."""
    got = predict_no_ckpt_gib(n_turns=112_497, layers=15, hidden=256)
    assert abs(got - 16.06) < 0.5, f"predicted {got:.2f} GiB, measured 16.06 GiB"


def test_predict_no_ckpt_gib_scales_with_layers_and_hidden():
    base = predict_no_ckpt_gib(n_turns=100_000, layers=15, hidden=256)
    assert predict_no_ckpt_gib(100_000, layers=8, hidden=256) == pytest.approx(base * 8 / 15)
    assert predict_no_ckpt_gib(100_000, layers=15, hidden=128) == pytest.approx(base * 128 / 256)


def test_needs_checkpoint_is_decided_once_per_patch_from_its_own_size():
    """Each patch decides once, from its own size, whether to use gradient checkpointing
    (recomputing activations in the backward pass to save memory): a large enough budget checkpoints
    nothing, a budget of zero checkpoints everything, and leaving layers/hidden unset (the caller's
    grad_checkpoint globally off) must produce False regardless of the budget — there is no live
    per-step probe to fall back on."""
    cfg, split, ei, scored, lon, lat = _fixture()
    common = dict(city=CITY, split=split, lon=lon, lat=lat, edge_index_np=ei, scored_np=scored,
                  tile_km=cfg.tile_km,
                  margin_km=cfg.tile_margin_km, min_scored=cfg.patch_min_scored)

    unbounded = build_patch_pool(layers=15, hidden=256,
                                 ckpt_budget_gib=float("inf"), **common)
    assert not any(p.needs_checkpoint for p in unbounded)

    starved = build_patch_pool(layers=15, hidden=256,
                               ckpt_budget_gib=0.0, **common)
    assert all(p.needs_checkpoint for p in starved)

    no_layers = build_patch_pool(ckpt_budget_gib=0.0, **common)
    assert not any(p.needs_checkpoint for p in no_layers), \
        "layers/hidden unset must mean needs_checkpoint=False, not an accidental default budget"


def test_patch_edges_stay_aligned_with_turn_features():
    """`edge_keep` must index the city's edge rows so per-turn `edge_attr` can be sliced to match;
    a misalignment would feed the turn-conditioned encoders another turn's features."""
    _cfg, split, ei, scored, lon, lat = _fixture()
    pool = build_patch_pool(city=CITY, split=split, lon=lon, lat=lat, edge_index_np=ei,
                            scored_np=scored)
    for p in pool:
        assert p.edge_keep.shape[0] == p.edge_index.shape[1]
        # the kept rows' endpoints, remapped through the patch's node list, must equal edge_index
        remap = {int(o): i for i, o in enumerate(p.node_idx)}
        got = np.array([[remap[int(x)] for x in ei[0, p.edge_keep]],
                        [remap[int(x)] for x in ei[1, p.edge_keep]]])
        assert (got == p.edge_index).all()
