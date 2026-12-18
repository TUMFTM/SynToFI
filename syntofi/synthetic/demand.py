"""Random zone-level gravity demand: the demand side of the synthetic-flow generator.

- Draws the demand parameters θ of one demand scenario (domain randomization: each scenario
  samples volume, trip length and zone masses from wide ranges).
- Unconstrained gravity model ``T_ij = V · P_i A_j exp(−β c_ij) / Σ`` with free-flow travel-time
  deterrence between the H3 zones of ``h3_zones.H3Grid``.
- Zones lie in the dual graph's largest strongly connected component, so every OD pair is
  routable and ``assignment`` raises on unreachable demand instead of skipping it.
- Library module, called by ``syntofi.synthetic.sim_bank``; serves the paper's demand model.
"""
import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from syntofi.config import SimConfig
from syntofi.synthetic.assignment import SegmentNetwork
from syntofi.utils.io_utils import parquet_cache_path, read_parquet_cache

logger = logging.getLogger(__name__)


@dataclass
class Theta:
    """The demand parameters of one demand scenario (one domain-randomization draw)."""
    rate_per_zone: float          # veh/h per zone (the sampled volume knob)
    total_volume: float           # V = rate_per_zone × n_zones, veh/h
    trip_time_min: float          # characteristic trip time 1/β, minutes
    beta: float                   # deterrence, 1/s (c_ij is in seconds)
    pa_sigma: float               # lognormal spread of the PRODUCTION vector
    pa_sigma_a: float             # lognormal spread of the ATTRACTION vector (drawn independently)
    pa_flip: bool                 # orientation flip: P and A swapped
    P: np.ndarray                 # per-zone production weight
    A: np.ndarray                 # per-zone attraction weight
    gateway_share: float | None = None   # γ: total gateway mass / internal mass; None until
                                         # extend_theta_gateways (a city without gateways keeps None)


def sample_theta(cfg: SimConfig, n_zones: int, rng: np.random.Generator) -> Theta:
    """Draw one demand scenario's θ from the SimConfig ranges (volume/deterrence log-uniform)."""
    def log_uniform(lo: float, hi: float) -> float:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    rate = log_uniform(*cfg.rate_per_zone_range)
    trip_time_min = log_uniform(*cfg.trip_time_min_range)
    # independent spreads for production and attraction — the concentration of where trips
    # ORIGINATE need not match where they are ATTRACTED (e.g. diffuse residential production vs
    # concentrated employment attraction). Drawn separately so each sample can mismatch.
    sigma_p = float(rng.uniform(*cfg.pa_sigma_range))
    sigma_a = float(rng.uniform(*cfg.pa_sigma_range))
    P = rng.lognormal(0.0, sigma_p, n_zones)
    A = rng.lognormal(0.0, sigma_a, n_zones)
    flip = bool(rng.random() < cfg.pa_flip_prob)
    # Statistically a no-op: P and A are i.i.d. draws, and lane weighting later scales both alike.
    # It stays because its random draw is part of every bank's random stream.
    if flip:
        P, A = A, P
        sigma_p, sigma_a = sigma_a, sigma_p   # keep pa_sigma the spread of the (post-flip) P vector
    return Theta(rate_per_zone=rate, total_volume=rate * n_zones, trip_time_min=trip_time_min,
                 beta=1.0 / (60.0 * trip_time_min), pa_sigma=sigma_p, pa_sigma_a=sigma_a,
                 pa_flip=flip, P=P, A=A)


def apply_lane_weighting(theta: Theta, grid) -> Theta:
    """Scale the i.i.d. cell P/A masses by the cell's lane density (Σ num_lanes over member
    edges, mean-normalized): dense cells produce/attract more than nearly empty cells while
    the lognormal jitter keeps the demand scenarios diverse. Must be applied BEFORE gateway
    extension (γ pins gateway totals to the weighted internal totals)."""
    w = grid.cell_lane_weight
    if len(theta.P) != len(w):
        raise ValueError(f"lane weighting expects cell-level θ ({len(w)} cells), got "
                         f"{len(theta.P)} masses — apply before extend_theta_gateways")
    return replace(theta, P=theta.P * w, A=theta.A * w)


def extend_theta_gateways(theta: Theta, grid, cfg: SimConfig,
                          rng: np.random.Generator) -> Theta:
    """Append gateway ("external station") P/A masses to an internal-cells θ.

    Per-gateway mass ∝ capacity proxy (lanes × class weight) × lognormal jitter; the totals are
    pinned to γ × the internal totals with γ log-uniform over ``cfg.gateway_share_range`` — so
    external demand is always a sane, sampled fraction of internal demand. Gateways are
    directional and deliberately applied AFTER ``pa_flip``: an entry stub produces in both the
    AM and PM regimes (flipping would send trips into a road that physically leaves the map)."""
    n_gw = grid.n_gateways
    lo, hi = cfg.gateway_share_range
    gamma = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    w = grid.gateway_weight * rng.lognormal(0.0, cfg.gateway_jitter_sigma, n_gw)
    P_gw = np.where(grid.gateway_is_origin, w, 0.0)
    A_gw = np.where(~grid.gateway_is_origin, w, 0.0)
    if P_gw.sum() <= 0 or A_gw.sum() <= 0:
        raise ValueError(f"{grid.city}: gateway set lacks an entry or an exit stub — cannot "
                         f"scale gateway masses (n_gw={n_gw})")
    P_gw *= gamma * theta.P.sum() / P_gw.sum()
    A_gw *= gamma * theta.A.sum() / A_gw.sum()
    return replace(theta, P=np.concatenate([theta.P, P_gw]),
                   A=np.concatenate([theta.A, A_gw]), gateway_share=gamma)


def _free_flow_cij(city: str, net: SegmentNetwork, reps: np.ndarray, cfg: SimConfig,
                   params: dict, weights: np.ndarray | None = None) -> np.ndarray:
    """Free-flow cost between zone representatives, Parquet-cached per city.

    θ-independent, so computed once: ``c_ij = w[rep_i] + dist(rep_i → rep_j)`` (origin segment
    cost added once, destination included via the last dual-edge weight); diagonal 0. Pairs with
    no path stay ``inf``; ``H3Grid.build`` checks finiteness where demand can flow.
    ``params`` is the cache key (set by ``H3Grid.build``).
    ``weights`` is the per-segment edge cost (default ``net.t0`` → seconds); the turn seconds are
    added to either, so LENGTH weights give the stored banks' min-trip metric (``length_m_plus_turn_s``).
    """
    cache = parquet_cache_path(cfg.city_sim_dir(city), "cij", params)
    hit = read_parquet_cache(cache)
    n = len(reps)
    if hit is not None:
        if not np.array_equal(hit["rep"].to_numpy(), reps):
            raise ValueError(f"stale c_ij cache {cache.name}: representatives changed without a "
                             f"cache-version bump — bump it or delete the cache")
        return hit.drop(columns="rep").to_numpy(dtype=np.float64)

    w = net.t0 if weights is None else weights
    dist, _ = net.shortest(w, reps)
    c = dist[:, reps] + w[reps][:, None]
    np.fill_diagonal(c, 0.0)
    df = pd.DataFrame(c, columns=[str(j) for j in range(n)])
    df.insert(0, "rep", reps)
    df.to_parquet(cache, index=False)
    logger.info("Built free-flow c_ij for %s (%d zones) → %s", city, n, cache.name)
    return c


def gravity_demand(theta: Theta, grid, min_trip_dist_m: float) -> np.ndarray:
    """Unconstrained gravity ``T_ij = V · P_i A_j exp(−β c_ij) / Σ`` (veh/h); zero diagonal.

    Zeroes every OD pair whose network distance (``grid.d_ij``) is below ``min_trip_dist_m`` —
    one-junction hops are not real trips."""
    W = np.outer(theta.P, theta.A) * np.exp(-theta.beta * grid.c_ij)
    np.fill_diagonal(W, 0.0)
    W[grid.d_ij < min_trip_dist_m] = 0.0
    total = W.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"degenerate gravity weights (sum={total}) — check θ ranges / c_ij")
    return theta.total_volume * W / total


def mask_doorless(T: np.ndarray, grid) -> np.ndarray:
    """Zero the demand of zones that have no eligible doors (motorway/ramp-only cells).

    A doorless zone can neither emit nor receive trips — leaving its gravity mass in T would be
    silently dropped at the connector split. Zeroing here keeps the loss explicit and checkable
    (``spt_draw`` guards that no other mass ever disappears)."""
    doorless = grid.doorless
    if not doorless.any():
        return T
    if doorless.shape[0] < T.shape[0]:
        # T spans cells + gateways (gateways appended after the n_cells cells); gateways are
        # external stations with their own endpoints, never doorless → pad the cell mask with
        # False. (When there are no gateways the lengths already match and this is a no-op.)
        full = np.zeros(T.shape[0], dtype=bool)
        full[:doorless.shape[0]] = doorless
        doorless = full
    T = T.copy()
    T[doorless, :] = 0.0
    T[:, doorless] = 0.0
    return T


def od_over_connectors(T: np.ndarray, conn_zone: np.ndarray) -> np.ndarray:
    """Zone OD → connector-level OD for an ARBITRARY connector layout: T_ij split uniformly
    over the (o-conn, d-conn) pairs of each zone pair (the per-draw endpoints of ``spt_draw``)."""
    share = 1.0 / np.bincount(conn_zone).astype(np.float64)
    u = share[conn_zone]
    return np.outer(u, u) * T[np.ix_(conn_zone, conn_zone)]
