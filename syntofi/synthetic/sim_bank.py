"""Bank generator: precomputed demand scenarios (θ and their synthetic flows) for one city.

- Assignment takes seconds to minutes per demand scenario, too slow inside a training step, so
  banks are generated offline, in parallel over (scenario, routing draw), into
  ``data/sim/<bank_dirname>/<city>_<bank_tag>/``. Entry point: ``python -m syntofi.synthetic.build_bank``.
- ``assignment`` must be ``"spt"`` and ``demand_source`` ``"lognormal"``; both are still recorded
  and part of the resume fingerprint.
- Outputs (``episode`` = demand scenario in file and column names):
  ``episodes.parquet`` (one row per scenario: θ scalars + draw diagnostics),
  ``flows.parquet`` (episode, node_idx, flow: mean flow over routing draws in veh/h, every segment),
  ``pa.parquet`` (episode, zone, P, A: raw zone masses for generator diagnostics, not model inputs),
  ``zone_map.parquet`` (node_idx → internal cell or gateway zone, −1 for unassigned nodes), ``bank_config.json``, ``gate_report.json``.
- Deterministic: scenario k draws from ``default_rng([cfg.seed, k])``, so a regenerated bank is
  bit-identical. A failing scenario fails the whole bank, because a partial bank would be biased
  toward easy θ.
"""
import json
import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from syntofi.config import SimConfig
from syntofi.synthetic.assignment import SegmentNetwork, _trip_stats, audit_conservation, spt_draw
from syntofi.synthetic.demand import (apply_lane_weighting, extend_theta_gateways,
                             gravity_demand, mask_doorless, sample_theta)
from syntofi.utils.io_utils import save_dataframe_parquet

logger = logging.getLogger(__name__)

BANK_FILES = ("episodes", "flows", "pa", "zone_map")
SHARD_DIR = "shards"          # per-scenario intermediates; removed once the bank completes


def _bank_fingerprint(city: str, cfg: SimConfig, net, grid) -> str:
    """SHA256 over every setting that determines a demand scenario's result, plus the grid/graph shapes.

    Stamped into each shard and re-checked on resume. Without it, changing e.g.
    ``gateway_share_range`` and resuming would silently splice scenarios generated under two
    different settings into one bank.
    """
    import hashlib

    # Settings fixed or without effect in this generator (zone_size_m, max_connectors_per_zone,
    # turn_cost_scale, tt_noise_mode/rho, junction costs, activity_*, bpr_*) stay in the hash at
    # their constant values, so the fingerprints of existing banks do not change.
    spec = {
        "city": city, "seed": cfg.seed, "assignment": cfg.assignment,
        "demand_source": cfg.demand_source, "n_route_draws": cfg.n_route_draws,
        "endpoints_per_cell": cfg.endpoints_per_cell, "h3_res": cfg.h3_res,
        "zone_size_m": cfg.zone_size_m, "max_connectors_per_zone": cfg.max_connectors_per_zone,
        "rate_per_zone_range": list(cfg.rate_per_zone_range),
        "trip_time_min_range": list(cfg.trip_time_min_range),
        "pa_sigma_range": list(cfg.pa_sigma_range), "pa_flip_prob": cfg.pa_flip_prob,
        "tt_sigma_range": list(cfg.tt_sigma_range),
        "turn_cost": [cfg.turn_cost_model, cfg.driving_side, cfg.turn_cost_scale],
        "tt_noise": [cfg.tt_noise_mode, cfg.tt_noise_rho],
        "junction_cost": [cfg.junction_cost_model, cfg.signal_penalty_s, cfg.yield_penalty_s],
        "zone_scope": cfg.zone_scope,
        "pa_lane_weighting": cfg.pa_lane_weighting, "min_trip_dist_m": cfg.min_trip_dist_m,
        # the minimum-trip distance metric changes which OD pairs carry demand
        "trip_dist_metric": cfg.trip_dist_metric,
        "gateway_share_range": list(cfg.gateway_share_range),
        "gateway_jitter_sigma": cfg.gateway_jitter_sigma,
        "gateway_class_weight": dict(sorted(cfg.gateway_class_weight.items())),
        "activity_dirichlet_conc": cfg.activity_dirichlet_conc,
        "bpr_alpha": cfg.bpr_alpha, "bpr_beta": cfg.bpr_beta,
        # shapes: a rebuilt graph or a different zone resolution invalidates every shard
        "n_nodes": int(net.n), "n_zones": int(grid.n_zones),
        "n_cells": int(grid.n_cells),
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()[:16]


def _write_shard(shard_dir, ep: int, fingerprint: str, meta: dict,
                 flow: np.ndarray, P: np.ndarray, A: np.ndarray) -> None:
    """Persist one finished demand scenario. Written to temporaries and renamed, so a kill mid-write
    cannot leave a half-file that a later resume would read as complete (rename is atomic)."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ep_{ep:04d}"
    f_tmp, p_tmp = shard_dir / f".{stem}_flow.tmp", shard_dir / f".{stem}_pa.tmp"
    save_dataframe_parquet(
        pd.DataFrame({"node_idx": np.arange(len(flow), dtype=np.int32), "flow": flow}), f_tmp)
    save_dataframe_parquet(
        pd.DataFrame({"zone": np.arange(len(P), dtype=np.int32), "P": P, "A": A}), p_tmp)
    f_tmp.rename(shard_dir / f"{stem}_flow.parquet")
    p_tmp.rename(shard_dir / f"{stem}_pa.parquet")
    # meta LAST: its presence is the "this scenario is complete" marker, so the two parquets are
    # always already on disk by the time a resume trusts them
    m_tmp = shard_dir / f".{stem}_meta.tmp"
    m_tmp.write_text(json.dumps({"fingerprint": fingerprint, "episode": int(ep), "meta": meta}))
    m_tmp.rename(shard_dir / f"{stem}_meta.json")


def _load_shards(shard_dir, fingerprint: str, n_episodes: int, n_nodes: int,
                 n_zones: int) -> dict[int, tuple]:
    """Completed demand scenarios recoverable from `shard_dir` → {episode: (meta, flow, P, A)}.

    A shard is used only if its meta marker exists, its fingerprint matches, and its arrays have
    the expected lengths and are finite. Anything else raises rather than being skipped: a shard
    that is present but unusable means the directory's provenance is unclear, and silently
    regenerating those scenarios could mix two settings into one bank.
    """
    if not shard_dir.is_dir():                     # a fresh run: nothing to resume
        return {}
    done: dict[int, tuple] = {}
    for meta_path in sorted(shard_dir.glob("ep_*_meta.json")):
        rec = json.loads(meta_path.read_text())
        ep = int(rec["episode"])
        if rec["fingerprint"] != fingerprint:
            raise RuntimeError(
                f"{shard_dir}: shard for scenario {ep} was generated under fingerprint "
                f"{rec['fingerprint']} but this run is {fingerprint} — the generating config or "
                f"the graph changed. Delete {shard_dir} to regenerate from scratch; resuming "
                f"would splice two different physics into one bank.")
        if not 0 <= ep < n_episodes:
            raise RuntimeError(f"{shard_dir}: shard scenario {ep} outside 0..{n_episodes - 1} — "
                               f"n_episodes changed; delete {shard_dir} and regenerate")
        stem = f"ep_{ep:04d}"
        fl = pd.read_parquet(shard_dir / f"{stem}_flow.parquet")
        pa = pd.read_parquet(shard_dir / f"{stem}_pa.parquet")
        if len(fl) != n_nodes or len(pa) != n_zones:
            raise RuntimeError(f"{shard_dir}: shard {ep} has {len(fl)} flow / {len(pa)} zone rows, "
                               f"expected {n_nodes} / {n_zones} — delete {shard_dir}")
        flow = fl["flow"].to_numpy(dtype=np.float32)
        P = pa["P"].to_numpy(dtype=np.float32)
        A = pa["A"].to_numpy(dtype=np.float32)
        if not (np.isfinite(flow).all() and np.isfinite(P).all() and np.isfinite(A).all()):
            raise RuntimeError(f"{shard_dir}: shard {ep} holds non-finite values — delete it")
        done[ep] = (rec["meta"], flow, P, A)
    return done

# Worker state, populated in the parent before forking the pool (Linux fork context: children
# inherit these by copy-on-write; the c_ij Parquet cache is already built by then).
_WORKER: dict = {}


def _prep_episode(cfg: SimConfig, grid, ep: int):
    """Deterministic preparation of one demand scenario — the single place its randomness is derived
    (rng = default_rng([seed, ep]), consumed in fixed order: cell θ, gateway masses, σ, per-draw spawn).
    Shared by the bank's (scenario, draw) tasks and the parent's assembly, so they cannot drift.
    Returns (meta, theta, T, sigma, draw_rngs)."""
    rng = np.random.default_rng([cfg.seed, ep])
    theta = apply_lane_weighting(sample_theta(cfg, grid.n_cells, rng), grid)
    if grid.n_gateways:
        theta = extend_theta_gateways(theta, grid, cfg, rng)
    T = gravity_demand(theta, grid, min_trip_dist_m=cfg.min_trip_dist_m)
    meta = {"episode": ep, "rate_per_zone": theta.rate_per_zone,
            "total_volume": theta.total_volume, "trip_time_min": theta.trip_time_min,
            "beta": theta.beta, "pa_sigma": theta.pa_sigma, "pa_sigma_a": theta.pa_sigma_a,
            "pa_flip": theta.pa_flip, "gateway_share": theta.gateway_share}
    T = mask_doorless(T, grid)          # doorless zones get zero demand, loudly
    sigma = float(np.exp(rng.uniform(*np.log(cfg.tt_sigma_range))))
    meta["sigma_tt"] = sigma
    draw_rngs = rng.spawn(cfg.n_route_draws)
    return meta, theta, T, sigma, draw_rngs


def _assemble_spt(net, grid, T: np.ndarray, meta: dict,
                  draws: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[dict, np.ndarray]:
    """Mean the per-draw (flow, orig, dest) triples into the scenario result + conservation check + stats."""
    R = len(draws)
    flow = sum(f for f, _, _ in draws) / R
    orig = sum(o for _, o, _ in draws) / R
    dest = sum(d for _, _, d in draws) / R
    audit_conservation(net, flow, orig, dest)
    ts = _trip_stats(T, grid)
    tt = ts["trip_time_min_p25_50_75"]
    meta["trip_time_p50"] = tt[1]
    meta["trip_time_p25"], meta["trip_time_p75"] = tt[0], tt[2]
    meta["trip_len_km_p50"] = ts["trip_len_km_p25_50_75"][1]
    for c, v in ts["demand_share"].items():
        meta[f"demand_{c}"] = v
    # fixed column names of the bank format: n_iter = number of routing draws, rel_gap = sigma_tt
    meta.update(n_iter=R, rel_gap=float(meta["sigma_tt"]))
    return meta, flow


def _draw(task: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """One (scenario, draw) task, the unit of parallel work: E×R of these saturate the cores
    (one task per scenario would cap parallelism at n_episodes). Re-derives the scenario's
    preparation deterministically (cheap: lognormal masses + gravity) and runs only its own draw."""
    ep, r = task
    cfg, net, grid = _WORKER["cfg"], _WORKER["net"], _WORKER["grid"]
    tic = time.perf_counter()
    _meta, _theta, T, sigma, draw_rngs = _prep_episode(cfg, grid, ep)
    flow, orig, dest = spt_draw(net, grid, T, cfg, sigma, draw_rngs[r])
    return flow, orig, dest, time.perf_counter() - tic


def build_bank(city: str, cfg: SimConfig) -> None:
    """Generate (or skip, if complete) the bank of demand scenarios for one city."""
    out_dir = cfg.city_sim_dir(city)
    paths = {name: out_dir / f"{name}.parquet" for name in BANK_FILES}
    n_present = sum(p.exists() for p in paths.values())
    if n_present == len(paths):
        logger.info("%s: bank already complete at %s — skipping (delete to regenerate)",
                    city, out_dir)
        return
    if n_present:
        raise RuntimeError(f"{city}: partial bank at {out_dir} ({n_present}/{len(paths)} files) "
                           f"— inconsistent state, delete the directory and regenerate")
    # 0 final parquets + shards on disk is NOT the broken state above: it is an interrupted run,
    # and the shards are picked up below once the grid is rebuilt (the fingerprint needs it).

    from syntofi.synthetic.h3_zones import H3Grid
    net = SegmentNetwork.load_city(city, cfg)
    grid = H3Grid.build(city, net, cfg)            # also materializes the c_ij cache
    _WORKER.update(cfg=cfg, net=net, grid=grid)
    n_workers = max(1, os.cpu_count() - 2) if cfg.n_workers is None else cfg.n_workers
    conn_desc = (f"{grid.n_cells * cfg.endpoints_per_cell} endpoints/draw + "
                 f"{grid.n_gateways} gateways × {cfg.n_route_draws} draws")
    logger.info("%s: generating %d demand scenarios on %d workers (%d nodes, %d zones, %s)",
                city, cfg.n_episodes, n_workers, net.n, grid.n_zones, conn_desc)

    # --- per-scenario resume --------------------------------------------------------------
    # A demand scenario is fully determined by (cfg, grid, ep) and its draw indices — nothing
    # depends on execution order — so a completed scenario can be persisted and reused verbatim.
    # Each finished scenario is written to shards/ immediately; a killed run resumes from them and
    # loses at most the scenarios that were still running. Shards are removed once the bank
    # completes, so "bank complete" means "no shards".
    shard_dir = out_dir / SHARD_DIR
    fingerprint = _bank_fingerprint(city, cfg, net, grid)
    done = _load_shards(shard_dir, fingerprint, cfg.n_episodes, net.n, grid.n_zones)
    if done:
        logger.info("%s: RESUMING — %d/%d scenarios recovered from %s (fingerprint %s); "
                    "regenerating %d", city, len(done), cfg.n_episodes, shard_dir, fingerprint,
                    cfg.n_episodes - len(done))
    todo = [ep for ep in range(cfg.n_episodes) if ep not in done]

    tic = time.perf_counter()
    if todo:
        # one task per (scenario, draw): E×R tasks saturate the cores where one task per scenario
        # would cap parallelism at n_episodes; chunked routing bounds each worker's memory.
        R = cfg.n_route_draws
        tasks = [(ep, r) for ep in todo for r in range(R)]
        partial: dict[int, dict[int, tuple]] = {ep: {} for ep in todo}
        with ProcessPoolExecutor(max_workers=n_workers,
                                 mp_context=multiprocessing.get_context("fork")) as ex:
            futs = {ex.submit(_draw, t): t for t in tasks}
            for fut in as_completed(futs):
                ep, r = futs[fut]
                partial[ep][r] = fut.result()          # re-raises a worker exception
                if len(partial[ep]) < R:
                    continue
                # every draw of this scenario is in: assemble and persist it, then release the
                # draw arrays, so peak memory holds only the scenarios still in progress.
                draws = partial.pop(ep)
                meta, theta, T, _sigma, _rngs = _prep_episode(cfg, grid, ep)
                # draw order 0..R-1, so the mean over draws sums in the same order a
                # non-resumed run would use
                meta["wall_s"] = sum(draws[i][3] for i in range(R))
                meta, flow = _assemble_spt(
                    net, grid, T, meta, [draws[i][:3] for i in range(R)])
                flow32 = flow.astype(np.float32)
                P32, A32 = theta.P.astype(np.float32), theta.A.astype(np.float32)
                _write_shard(shard_dir, ep, fingerprint, meta, flow32, P32, A32)
                done[ep] = (meta, flow32, P32, A32)
                logger.info("%s: scenario %d/%d done (%d shards on disk)",
                            city, len(done), cfg.n_episodes, len(done))
        if partial:
            raise RuntimeError(f"{city}: scenarios {sorted(partial)} never received all {R} draws "
                               f"— pool finished with work outstanding")
    results = [done[ep] for ep in range(cfg.n_episodes)]     # scenario order, always
    wall = time.perf_counter() - tic

    metas = pd.DataFrame([m for m, _, _, _ in results])
    flows = pd.DataFrame({
        "episode": np.repeat(metas["episode"].to_numpy(dtype=np.int32), net.n),
        "node_idx": np.tile(np.arange(net.n, dtype=np.int32), len(results)),
        "flow": np.concatenate([f for _, f, _, _ in results]),
    })
    pa = pd.DataFrame({
        "episode": np.repeat(metas["episode"].to_numpy(dtype=np.int32), grid.n_zones),
        "zone": np.tile(np.arange(grid.n_zones, dtype=np.int32), len(results)),
        "P": np.concatenate([p for _, _, p, _ in results]),
        "A": np.concatenate([a for _, _, _, a in results]),
    })
    zone_map = pd.DataFrame({"node_idx": np.arange(net.n, dtype=np.int32),
                             "zone": grid.node_zone.astype(np.int32)})
    save_dataframe_parquet(metas, paths["episodes"])
    save_dataframe_parquet(flows, paths["flows"])
    save_dataframe_parquet(pa, paths["pa"])
    save_dataframe_parquet(zone_map, paths["zone_map"])
    # the exact generating settings, so downstream consumers reconstruct the SAME θ ranges instead
    # of trusting their own flags to match. Settings without effect in this generator
    # (zone_size_m, max_connectors_per_zone, activity_*, bpr_*) are recorded at their constant values.
    (out_dir / "bank_config.json").write_text(json.dumps({
        "city": city, "assignment": cfg.assignment, "seed": cfg.seed,
        "n_episodes": cfg.n_episodes, "zone_size_m": cfg.zone_size_m,
        "max_connectors_per_zone": cfg.max_connectors_per_zone,
        "rate_per_zone_range": cfg.rate_per_zone_range,
        "trip_time_min_range": cfg.trip_time_min_range,
        "pa_sigma_range": cfg.pa_sigma_range, "pa_flip_prob": cfg.pa_flip_prob,
        "h3_res": cfg.h3_res, "tt_sigma_range": cfg.tt_sigma_range,
        "n_route_draws": cfg.n_route_draws, "endpoints_per_cell": cfg.endpoints_per_cell,
        "min_trip_dist_m": cfg.min_trip_dist_m, "trip_dist_metric": cfg.trip_dist_metric,
        "pa_lane_weighting": cfg.pa_lane_weighting,
        "gateway_share_range": cfg.gateway_share_range,
        "gateway_jitter_sigma": cfg.gateway_jitter_sigma,
        "gateway_class_weight": cfg.gateway_class_weight,
        "demand_source": cfg.demand_source,
        # routing settings — recorded here in the clear, not only in the shard fingerprint. The
        # fingerprint is a hash: it protects a resume from splicing two settings, but it cannot tell a
        # reader which routing a bank on disk was generated with.
        "turn_cost_model": cfg.turn_cost_model,
        "turn_cost_scale": cfg.turn_cost_scale,
        "driving_side": cfg.driving_side,
        "junction_cost_model": cfg.junction_cost_model,
        "signal_penalty_s": cfg.signal_penalty_s,
        "yield_penalty_s": cfg.yield_penalty_s,
        "tt_noise_mode": cfg.tt_noise_mode,
        "tt_noise_rho": cfg.tt_noise_rho,
        "zone_scope": cfg.zone_scope,
        "activity_dirichlet_conc": cfg.activity_dirichlet_conc,
        "activity_rate_per_zone": cfg.activity_rate_per_zone,
        # always None: lognormal demand has no activity classes
        "activity_coverage": None,
        # door model: eligibility + clipped-length weights; doorless cells get no demand
        "door_model": "clipped_length_no_motorway_ramp_v1",
        "doorless_cells": int(grid.doorless.sum()),
        "border": "gateways",
        "bank_tag": cfg.bank_tag}, indent=2))

    vc_share = [float((f / net.capacity > 1).mean()) for _, f, _, _ in results]
    logger.info("%s: bank done in %.1f min — %d draws per scenario, scenario wall "
                "p50/p95 = %.1f/%.1f s, share v/c>1 p50/p95 = %.3f/%.3f",
                city, wall / 60.0, cfg.n_route_draws,
                metas["wall_s"].median(), metas["wall_s"].quantile(0.95),
                float(np.median(vc_share)), float(np.quantile(vc_share, 0.95)))

    flow_mat = np.stack([f for _, f, _, _ in results])
    _write_gate_report(city, out_dir, metas, flow_mat, cfg)
    # Gate passed and every final file is on disk: clear the shards, so that "a complete bank
    # has no shards" holds. Deliberately AFTER the gate — a gate failure leaves the shards, so a
    # fix-and-rerun does not repeat the whole generation.
    _clear_shards(out_dir / SHARD_DIR)


def _clear_shards(shard_dir) -> None:
    if not shard_dir.is_dir():
        return
    n = 0
    for p in list(shard_dir.glob("ep_*")) + list(shard_dir.glob(".ep_*")):
        p.unlink()
        n += 1
    try:
        shard_dir.rmdir()
    except OSError:                       # something else lives there — leave it, just say so
        logger.warning("%s: not empty after clearing %d shard file(s)", shard_dir, n)
        return
    logger.info("cleared %d shard file(s) from %s", n, shard_dir)


DIVERSITY_MAX_CENTERED_R2 = 0.1                           # diversity gate: max median pairwise centered R²
_MAX_DIVERSITY_EPISODES = 60               # cap the O(k²) pairwise on big banks (first k scenarios)


def _scenario_diversity(flow_mat: np.ndarray) -> dict:
    """Diversity gate: are the demand scenarios different enough? Per-scenario share s_i(e)=flow/max; subtract the bank-mean
    s̄(e); compute the FLOW-WEIGHTED (bank-mean-flow weights) pairwise **centered R²** on the
    residual fields. Median ≤ ``DIVERSITY_MAX_CENTERED_R2`` ⇒ PASS. Raw correlation has a topology-backbone floor
    (every scenario loads the arterials), which subtracting the bank mean removes, so the residual R²
    measures genuinely independent structure: 1/R̄² ≈ number of independent patterns (≤0.1 ⇒ ≳10).

    Also returns nMAE(k=0) of the bank-mean predictor (Σ|s̄−s_i|/Σs_i, share space) — the collapse
    alarm in task units (a low centered-R² with a tiny nMAE(k=0) would be diversity that doesn't
    matter; report both)."""
    carry = (flow_mat > 0).any(axis=0)
    k = min(len(flow_mat), _MAX_DIVERSITY_EPISODES)
    F = flow_mat[:k][:, carry]
    s = F / np.maximum(F.max(axis=1, keepdims=True), 1e-9)     # per-sample share s(e)=flow/max
    s_bar = s.mean(axis=0)
    R = s - s_bar                                              # bank-mean-subtracted residual fields
    w = flow_mat[:, carry].mean(axis=0); w = w / w.sum()       # flow weight = bank-mean flow

    mu = R @ w                                                 # weighted mean per sample
    Rc = R - mu[:, None]
    cov = (Rc * w) @ Rc.T                                      # k×k weighted covariance
    d = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
    r2 = (cov / np.outer(d, d)) ** 2
    pair = r2[np.triu_indices(k, k=1)]
    med = float(np.median(pair))

    nmae_k0 = float(np.abs(s - s_bar).sum() / max(s.sum(), 1e-9))
    return {"n_episodes_used": k, "n_flow_edges": int(carry.sum()),
            "median_centered_r2": med, "centered_r2_p95": float(np.quantile(pair, 0.95)),
            "n_independent_patterns_approx": float(1.0 / med) if med > 0 else float("inf"),
            "nmae_k0_bankmean": nmae_k0}


def _write_gate_report(city: str, out_dir, metas: pd.DataFrame, flow_mat: np.ndarray,
                       cfg: SimConfig) -> None:
    """Write ``gate_report.json``. Conservation is already enforced per scenario
    (``assignment.audit_conservation``); here we record trip realism + the diversity gate. Written
    BEFORE any raise so a failing bank stays inspectable."""
    # The "conservation" text and the "diversity_g1d" key are fixed values of the bank format, kept
    # verbatim so a regenerated gate_report.json is byte-identical; the check they name is
    # assignment.audit_conservation, run in _assemble_spt.
    tt = metas["trip_time_p50"]
    report = {"city": city, "n_episodes": len(metas),
              "conservation": "enforced per-episode (spt_assign.audit_conservation)",
              "trip_time_min_p50": {"median": float(tt.median()), "min": float(tt.min()),
                                    "max": float(tt.max())},
              "demand_share_median": {c: float(metas[f"demand_{c}"].median())
                                      for c in ("internal", "in_out", "through")}}
    if len(flow_mat) >= 2:
        d = _scenario_diversity(flow_mat)
        report["diversity_g1d"] = d
        report["diversity_gate"] = "PASS" if d["median_centered_r2"] <= DIVERSITY_MAX_CENTERED_R2 else "FAIL"
    else:
        report["diversity_g1d"] = "skipped (<2 episodes)"
        report["diversity_gate"] = "SKIP"
    (out_dir / "gate_report.json").write_text(json.dumps(report, indent=2))
    if isinstance(report["diversity_g1d"], dict):
        d = report["diversity_g1d"]
        logger.info("%s: gate report → %s | diversity gate %s (median centered R² %.3f ≤ %.2f? | ≈%.0f "
                    "independent patterns | nMAE(k=0) %.3f)", city,
                    (out_dir / "gate_report.json").name, report["diversity_gate"],
                    d["median_centered_r2"], DIVERSITY_MAX_CENTERED_R2, d["n_independent_patterns_approx"],
                    d["nmae_k0_bankmean"])
    if report["diversity_gate"] == "FAIL":
        d = report["diversity_g1d"]
        raise RuntimeError(
            f"{city}: diversity gate FAILED — median pairwise centered R² "
            f"{d['median_centered_r2']:.3f} > {DIVERSITY_MAX_CENTERED_R2} (≈{d['n_independent_patterns_approx']:.0f} "
            f"independent patterns, want ≳10). Demand scenarios share too much structure beyond "
            f"the topology backbone. Bank written at {out_dir} for inspection; widen the θ ranges "
            f"(pa_sigma, trip time, tt_sigma) or coarsen h3_res and regenerate.")
