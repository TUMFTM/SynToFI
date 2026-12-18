"""Resuming an interrupted synthetic-flow bank, one demand scenario at a time.

A demand scenario is fully determined by (config, zone grid, scenario index) and the routing draw index,
so a finished scenario can be saved as a shard and reused verbatim. Two properties are tested:
  * a resumed bank is byte-identical to an uninterrupted one (except timing fields);
  * a shard generated under a different configuration is refused, never spliced in.
"""
import json

import numpy as np
import pandas as pd
import pytest

from syntofi.config import SimConfig
from syntofi.synthetic import sim_bank


def _cfg(tmp_path, **kw):
    base = dict(workspace=tmp_path, bank_tag="spt", n_episodes=12, n_route_draws=2,
                n_workers=2, h3_res=8, seed=42, driving_side="right")
    base.update(kw)                      # callers override any knob, including seed / h3_res
    return SimConfig(**base)


# ------------------------------------------------------------------ fingerprint

def test_fingerprint_changes_with_every_result_determining_knob(tmp_path):
    net = type("N", (), {"n": 100})()
    grid = type("G", (), {"n_zones": 20, "n_cells": 18})()
    base = sim_bank._bank_fingerprint("c", _cfg(tmp_path), net, grid)
    for kw in ({"seed": 43}, {"n_route_draws": 3}, {"h3_res": 7},
               {"gateway_share_range": (0.05, 0.35)}, {"pa_sigma_range": (0.3, 1.0)},
               {"trip_time_min_range": (5.0, 60.0)}, {"endpoints_per_cell": 8},
               {"min_trip_dist_m": 250.0}, {"pa_flip_prob": 0.25}):
        assert sim_bank._bank_fingerprint("c", _cfg(tmp_path, **kw), net, grid) != base, kw
    # ...and with the graph / zone shapes, so a rebuilt city invalidates its shards
    assert sim_bank._bank_fingerprint(
        "c", _cfg(tmp_path), type("N", (), {"n": 101})(), grid) != base
    assert sim_bank._bank_fingerprint(
        "c", _cfg(tmp_path), net, type("G", (), {"n_zones": 21, "n_cells": 18})()) != base
    # same inputs → same fingerprint (it is a cache key, so it must be stable)
    assert sim_bank._bank_fingerprint("c", _cfg(tmp_path), net, grid) == base


# ------------------------------------------------------------------ shard round-trip

def _write_one(tmp_path, ep=0, fp="abc123", n_nodes=8, n_zones=3, meta=None):
    d = tmp_path / "shards"
    sim_bank._write_shard(d, ep, fp, meta or {"episode": ep, "wall_s": 1.5},
                          np.arange(n_nodes, dtype=np.float32),
                          np.full(n_zones, 2.0, np.float32),
                          np.full(n_zones, 3.0, np.float32))
    return d


def test_shard_round_trip(tmp_path):
    d = _write_one(tmp_path)
    got = sim_bank._load_shards(d, "abc123", 4, 8, 3)
    assert set(got) == {0}
    meta, flow, P, A = got[0]
    assert meta["wall_s"] == 1.5
    np.testing.assert_array_equal(flow, np.arange(8, dtype=np.float32))
    np.testing.assert_array_equal(P, np.full(3, 2.0, np.float32))


def test_missing_shard_dir_is_simply_no_progress(tmp_path):
    assert sim_bank._load_shards(tmp_path / "nope", "abc123", 4, 8, 3) == {}


def test_a_shard_from_different_physics_is_refused(tmp_path):
    """The worst failure a resume can have is splicing two configs into one bank."""
    d = _write_one(tmp_path, fp="OLDFINGERPRINT")
    with pytest.raises(RuntimeError, match="different physics"):
        sim_bank._load_shards(d, "NEWFINGERPRINT", 4, 8, 3)


def test_wrong_shapes_are_refused(tmp_path):
    d = _write_one(tmp_path, n_nodes=8, n_zones=3)
    with pytest.raises(RuntimeError, match="expected 99"):
        sim_bank._load_shards(d, "abc123", 4, 99, 3)


def test_episode_outside_the_range_is_refused(tmp_path):
    d = _write_one(tmp_path, ep=7)
    with pytest.raises(RuntimeError, match="outside 0"):
        sim_bank._load_shards(d, "abc123", 4, 8, 3)


def test_non_finite_values_are_refused(tmp_path):
    d = tmp_path / "shards"
    sim_bank._write_shard(d, 0, "abc123", {"episode": 0},
                          np.array([1.0, np.nan], np.float32),
                          np.ones(2, np.float32), np.ones(2, np.float32))
    with pytest.raises(RuntimeError, match="non-finite"):
        sim_bank._load_shards(d, "abc123", 4, 2, 2)


def test_meta_is_written_last_so_a_torn_write_is_not_trusted(tmp_path):
    """The meta marker is what makes a demand scenario 'complete'; without it the shard is ignored."""
    d = _write_one(tmp_path, ep=0)
    (d / "ep_0000_meta.json").unlink()                 # interrupted between parquet and meta
    assert sim_bank._load_shards(d, "abc123", 4, 8, 3) == {}
    assert (d / "ep_0000_flow.parquet").is_file()       # the parquets survive, simply unused


def test_no_temporaries_survive_a_successful_write(tmp_path):
    d = _write_one(tmp_path)
    assert not list(d.glob(".*tmp")), "atomic-rename temporaries left behind"


def test_clear_shards_removes_the_directory(tmp_path):
    d = _write_one(tmp_path)
    sim_bank._clear_shards(d)
    assert not d.exists()
    sim_bank._clear_shards(d)                          # idempotent


# ------------------------------------------------------------------ the property that matters

CITY = "ring_20km"


def _stage_city(tmp_path, monkeypatch, n: int = 60) -> str:
    """A synthetic ring city on disk in an isolated workspace (graph CSVs, segment shapes, domain_bbox).

    The diversity gate is stubbed: it judges a real city's bank, not a 60-segment ring, and is not what these tests are
    about. `workspace=tmp_path` keeps every artifact (bank, c_ij cache) inside the temp dir.
    """
    from syntofi.utils.city_paths import new_city_dir

    monkeypatch.setattr(sim_bank, "_write_gate_report", lambda *_a, **_k: None)
    rng = np.random.default_rng(0)
    d = new_city_dir(CITY, tmp_path / "data" / "cities")
    lon, lat = -3.70 + rng.uniform(0, 0.03, n), 40.41 + rng.uniform(0, 0.03, n)
    pd.DataFrame({"node_idx": range(n), "length": 100.0, "speed": 10.0, "num_lanes": 1,
                  "road_type": "residential", "lon": lon, "lat": lat,
                  "chord_bearing_deg": np.arange(n) * 6.0 % 360.0,
                  "osm_edge_id": [f"{i}-{(i + 1) % n}-0" for i in range(n)]}).to_csv(d / "graph_nodes.csv", index=False)
    pd.DataFrame({"source_node_idx": range(n), "target_node_idx": [(i + 1) % n for i in range(n)]}).to_csv(
        d / "graph_edges.csv", index=False)
    pd.DataFrame({"node_idx": range(n), "geometry_lonlat": [[[lo, la], [lo + 0.001, la]] for lo, la in zip(lon, lat)]}
                 ).to_parquet(d / "edge_geometry.parquet", index=False)
    (d / "qc.json").write_text(json.dumps({"domain_bbox": [-3.71, 40.40, -3.66, 40.45]}))
    return CITY


def test_resume_reproduces_an_uninterrupted_bank_exactly(tmp_path, monkeypatch):
    """Half the demand scenarios recovered from shards, half regenerated → the same bank.

    Run 1 keeps its shards (cleanup suppressed). Run 2 starts from only half of them, so scenarios
    0-5 come off disk and 6-11 are recomputed, as after an interruption. Every frame must match
    the uninterrupted run. `wall_s` is excluded: it measures the machine, not the model, and
    differs between any two runs.
    """
    city = _stage_city(tmp_path, monkeypatch)
    cfg = _cfg(tmp_path)
    bank = cfg.city_sim_dir(city)

    monkeypatch.setattr(sim_bank, "_clear_shards", lambda *_a, **_k: None)
    sim_bank.build_bank(city, cfg)
    ref = {n: pd.read_parquet(bank / f"{n}.parquet") for n in sim_bank.BANK_FILES}
    shards = bank / sim_bank.SHARD_DIR
    assert len(list(shards.glob("ep_*_meta.json"))) == 12

    # drop the finals and half the shards → a genuine mid-flight interruption
    for n in sim_bank.BANK_FILES:
        (bank / f"{n}.parquet").unlink()
    for ep in range(6, 12):                       # half recovered, half regenerated
        for p in shards.glob(f"ep_{ep:04d}_*"):
            p.unlink()
    assert len(list(shards.glob("ep_*_meta.json"))) == 6

    sim_bank.build_bank(city, cfg)

    for n in ("flows", "pa", "zone_map"):
        pd.testing.assert_frame_equal(ref[n], pd.read_parquet(bank / f"{n}.parquet"),
                                      check_exact=True)
    cols = [c for c in ref["episodes"].columns if c != "wall_s"]
    pd.testing.assert_frame_equal(ref["episodes"][cols],
                                  pd.read_parquet(bank / "episodes.parquet")[cols],
                                  check_exact=True)


def test_shards_are_cleared_once_the_bank_completes(tmp_path, monkeypatch):
    city = _stage_city(tmp_path, monkeypatch)
    cfg = _cfg(tmp_path)
    sim_bank.build_bank(city, cfg)
    assert not (cfg.city_sim_dir(city) / sim_bank.SHARD_DIR).exists()


def test_a_completed_bank_still_short_circuits(tmp_path, monkeypatch):
    city = _stage_city(tmp_path, monkeypatch)
    cfg = _cfg(tmp_path)
    sim_bank.build_bank(city, cfg)
    mtimes = {n: (cfg.city_sim_dir(city) / f"{n}.parquet").stat().st_mtime
              for n in sim_bank.BANK_FILES}
    sim_bank.build_bank(city, cfg)                     # second call must not regenerate
    for n, t in mtimes.items():
        assert (cfg.city_sim_dir(city) / f"{n}.parquet").stat().st_mtime == t
