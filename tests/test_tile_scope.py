"""Tile scope: the scored tiling of a 20 km synthetic-flow domain used for pretraining.

Geometry must be exact (16 disjoint 4 km tiles inset 2 km inside a 20 km domain), tiles that don't
divide the inset must raise rather than silently leave an unscored strip, and the split must keep
margin segments revealable but never scored.
"""
import json

import numpy as np
import pandas as pd
import pytest

from syntofi.config import PretrainConfig
from syntofi.graph.from_osm import square_bbox
from syntofi.model.pretrain_split import (_tile_ring, build_impute_split, load_impute_split,
                                    scored_mask, tile_layout)

CLAT, CLON = 53.2194, 6.5665


def test_bank_geometry_is_16_exact_tiles():
    domain = square_bbox(CLAT, CLON, 20.0)
    n, geo = tile_layout(domain, 4.0, 2.0)
    assert n == 4 and len(geo) == 16
    for tid, (x0, y0, x1, y1) in geo.items():
        w = (x1 - x0) * 111.0 * np.cos(np.radians((y0 + y1) / 2))
        h = (y1 - y0) * 111.0
        assert abs(w - 4.0) < 0.02 and abs(h - 4.0) < 0.02, f"tile {tid}: {w}x{h} km"


def test_margin_is_exactly_the_requested_inset_on_all_four_sides():
    domain = square_bbox(CLAT, CLON, 20.0)
    _, geo = tile_layout(domain, 4.0, 2.0)
    xs = sorted({b[i] for b in geo.values() for i in (0, 2)})
    ys = sorted({b[i] for b in geo.values() for i in (1, 3)})
    cos = np.cos(np.radians(CLAT))
    for got in [(xs[0] - domain[0]) * 111.0 * cos, (domain[2] - xs[-1]) * 111.0 * cos,
                (ys[0] - domain[1]) * 111.0, (domain[3] - ys[-1]) * 111.0]:
        assert abs(got - 2.0) < 0.02


def test_tiles_are_disjoint_and_cover_the_inset():
    """Half-open upper edges: a point lands in exactly one tile, and the inset has no gaps."""
    domain = square_bbox(CLAT, CLON, 20.0)
    n, geo = tile_layout(domain, 4.0, 2.0)
    rng = np.random.default_rng(0)
    lon = rng.uniform(domain[0], domain[2], 4000)
    lat = rng.uniform(domain[1], domain[3], 4000)
    hits = np.zeros(4000, dtype=int)
    for x0, y0, x1, y1 in geo.values():
        hits += ((lon >= x0) & (lon < x1) & (lat >= y0) & (lat < y1)).astype(int)
    assert set(np.unique(hits)) <= {0, 1}                     # never double-counted
    assert (hits == 1).sum() > 2000                           # the inset is ~64 % of the domain


@pytest.mark.parametrize("extent,tile,margin", [(20.0, 5.0, 2.0), (20.0, 3.0, 2.0), (18.0, 4.0, 2.0)])
def test_inexact_tilings_raise(extent, tile, margin):
    """The 5 km/2 km geometry leaves 16 km / 5 = 3.2 tiles — must raise, not leave a strip."""
    with pytest.raises(ValueError, match="whole multiple"):
        tile_layout(square_bbox(CLAT, CLON, extent), tile, margin)


def test_margin_larger_than_domain_raises():
    with pytest.raises(ValueError, match="leaves nothing"):
        tile_layout(square_bbox(CLAT, CLON, 20.0), 4.0, 11.0)


def test_ring_classification():
    assert [_tile_ring(t, 4) for t in (0, 3, 12, 15)] == ["corner"] * 4
    assert [_tile_ring(t, 4) for t in (1, 2, 4, 7, 8, 11, 13, 14)] == ["edge"] * 8
    assert [_tile_ring(t, 4) for t in (5, 6, 9, 10)] == ["interior"] * 4


# ----------------------------------------------------------------- end-to-end split

def _fake_city(tmp_path, extent_km=20.0, n_per_tile=40, n_margin=300, n_episodes=8,
               sparse_tiles=(), n_ring=120):
    """A synthetic square-domain city + bank: nodes placed at known tile centres and in the margin.

    `sparse_tiles` = tile ids to give only 3 segments, so drop-threshold behaviour is testable.
    """
    city = "faketown_20km"
    cdir = tmp_path / "data" / "cities" / city
    cdir.mkdir(parents=True)
    domain = square_bbox(CLAT, CLON, extent_km)
    n, geo = tile_layout(domain, 4.0, 2.0)
    rng = np.random.default_rng(7)
    lons, lats = [], []
    for tid, (x0, y0, x1, y1) in geo.items():                  # inside each tile
        cnt = 3 if tid in set(sparse_tiles) else n_per_tile
        lons += rng.uniform(x0, x1, cnt).tolist()
        lats += rng.uniform(y0, y1, cnt).tolist()
    # margin points: inside the domain but within 1 km of its western edge
    lons += rng.uniform(domain[0], domain[0] + (domain[2] - domain[0]) * 0.05, n_margin).tolist()
    lats += rng.uniform(domain[1], domain[3], n_margin).tolist()
    # connectivity-ring points: OUTSIDE the domain entirely (the graph extends past it). These are
    # frozen as graph context — never revealed, never scored.
    ring = square_bbox(CLAT, CLON, extent_km + 2.0)
    lons += rng.uniform(ring[0], domain[0], n_ring).tolist()
    lats += rng.uniform(ring[1], ring[3], n_ring).tolist()
    nn = len(lons)
    pd.DataFrame({"node_idx": range(nn), "osm_edge_id": [f"e{i}" for i in range(nn)],
                  "road_type": [("primary", "residential")[i % 2] for i in range(nn)],
                  "num_lanes": 1, "speed": 13.9, "length": 100.0,
                  "lon": lons, "lat": lats}).to_csv(cdir / "graph_nodes.csv", index=False)
    (cdir / "qc.json").write_text(json.dumps(
        {"city": city, "extent_km": extent_km, "domain_bbox": list(domain)}))
    bank = tmp_path / "data" / "sim" / "bank" / f"{city}_spt"
    bank.mkdir(parents=True)
    pd.DataFrame({"node_idx": range(nn), "zone": 0}).to_parquet(bank / "zone_map.parquet")
    pd.DataFrame({"episode": range(n_episodes)}).to_parquet(bank / "episodes.parquet")
    return city, n, nn


def _cfg(tmp_path, city, **kw):
    return PretrainConfig(workspace=tmp_path, city=city, scope="tile", bank_dirname="bank", **kw)


def test_split_scores_tiles_only_but_reveals_from_the_margin(tmp_path):
    city, n, nn = _fake_city(tmp_path)
    split = build_impute_split(city, _cfg(tmp_path, city))
    assert split["scope"] == "tile" and split["n_tiles_per_side"] == n
    assert len(split["tiles_kept"]) == 16 and split["tiles_dropped"] == []
    assert len(split["scored_segments"]) == 16 * 40           # margin excluded from scoring

    # every scored segment carries a tile id, and tile ids partition them evenly
    tiles = pd.Series(split["tile_of_scored"]).value_counts()
    assert set(tiles.index.astype(int)) == set(range(16)) and set(tiles.values) == {40}

    # reveals may land in the margin (never scored), as detectors in a real city sit anywhere
    revealed = {x for s in split["reveal_sets"].values() for x in s}
    assert revealed - set(split["scored_segments"]), "no margin sensor was ever revealed"
    # k is a fraction of the IN-DOMAIN network: the scored tiles plus the margin, but NOT the
    # connectivity ring outside the domain (graph context only)
    k = split["eval_ks"][0]
    any_set = split["reveal_sets"][f"{split['val_episodes'][0]}:{k}"]
    assert len(any_set) == max(1, round(k * split["n_in_domain"]))
    assert split["n_in_domain"] < nn                      # the ring exists and is excluded


def test_the_connectivity_ring_outside_the_domain_is_never_revealed(tmp_path):
    """The ring outside the domain is graph context only: static features, no detectors.

    The graph extends buffer_km past the domain that carries synthetic flows to recapture interchange ramps into the
    routable core. Those segments must not enter the reveal pool even though they ARE in the SCC:
    a deploy city has that surrounding network too, but no detectors on it.
    """
    city, _, nn = _fake_city(tmp_path, n_ring=120)
    split = build_impute_split(city, _cfg(tmp_path, city))
    assert split["n_outside_domain_ring"] == 120 and split["n_in_domain"] == nn - 120

    nodes = pd.read_csv(tmp_path / "data" / "cities" / city / "graph_nodes.csv")
    dom = split["domain_bbox"]
    outside = set(nodes.loc[~((nodes.lon >= dom[0]) & (nodes.lon <= dom[2])
                             & (nodes.lat >= dom[1]) & (nodes.lat <= dom[3])), "node_idx"])
    assert len(outside) == 120
    revealed = {x for s in split["reveal_sets"].values() for x in s}
    assert not (revealed & outside), "a connectivity-ring segment was revealed"
    assert not (set(split["scored_segments"]) & outside)
    # k counts against the in-domain network, not the padded graph
    k = split["eval_ks"][0]
    got = len(split["reveal_sets"][f"{split['val_episodes'][0]}:{k}"])
    assert got == max(1, round(k * (nn - 120)))


def test_split_episode_roles_are_positional_and_rebuild_identically(tmp_path):
    city, _, _ = _fake_city(tmp_path, n_episodes=8)
    cfg = _cfg(tmp_path, city)
    split = build_impute_split(city, cfg)
    assert (split["train_episodes"], split["val_episodes"], split["test_episodes"]) == (
        [0, 1, 2, 3, 4], [5], [6, 7])
    assert split["role"] is None and split["reserve_episodes"] == []
    again = build_impute_split(city, cfg)
    assert json.dumps(split, sort_keys=True) == json.dumps(again, sort_keys=True)


def test_sparse_tiles_are_dropped_not_padded(tmp_path):
    """Under-occupied tiles leave the scored set entirely — a small city contributes fewer tiles."""
    sparse = (0, 3, 12)                                        # three corners are near-empty
    city, _, _ = _fake_city(tmp_path, n_per_tile=40, sparse_tiles=sparse)

    keep_all = build_impute_split(city, _cfg(tmp_path, city, tile_min_segments=0))
    assert keep_all["tiles_dropped"] == [] and len(keep_all["scored_segments"]) == 13 * 40 + 3 * 3

    dropped = build_impute_split(city, _cfg(tmp_path, city, tile_min_segments=10))
    assert dropped["tiles_dropped"] == sorted(sparse)
    assert len(dropped["tiles_kept"]) == 13
    # the sparse tiles' segments are gone, not padded or reassigned
    assert len(dropped["scored_segments"]) == 13 * 40
    assert set(dropped["tile_of_scored"].values()).isdisjoint(sparse)
    assert dropped["tile_segment_counts"]["0"] == 3            # the histogram still records them


def test_dropping_every_tile_raises_rather_than_writing_an_empty_split(tmp_path):
    city, _, _ = _fake_city(tmp_path, n_per_tile=40)
    with pytest.raises(ValueError, match="no tile reaches"):
        build_impute_split(city, _cfg(tmp_path, city, tile_min_segments=100))


def test_scored_mask_and_reload_round_trip(tmp_path):
    city, _, nn = _fake_city(tmp_path)
    cfg = _cfg(tmp_path, city)
    build_impute_split(city, cfg)
    split = load_impute_split(city, cfg)
    m = scored_mask(split, np.ones(nn, dtype=bool))
    assert m.sum() == 16 * 40
    assert split["reveal_from_margin"] is True


def test_tile_scope_needs_a_square_domain_build(tmp_path):
    """A detector-anchored city has no domain_bbox — tile scope must say so, not guess a box."""
    city, _, _ = _fake_city(tmp_path)
    qc = tmp_path / "data" / "cities" / city / "qc.json"
    qc.write_text(json.dumps({"city": city, "bbox": [0, 0, 1, 1]}))     # no domain_bbox
    with pytest.raises(ValueError, match="domain_bbox"):
        build_impute_split(city, _cfg(tmp_path, city))
