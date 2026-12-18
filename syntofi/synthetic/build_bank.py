"""Generate the synthetic flows of one city: a bank of demand scenarios and their segment flows.

- Input: the city graph under ``data/cities/`` (from ``syntofi.graph.build_world_city``).
  Output: ``data/sim/<bank-dir>/<city>_<tag>/`` (files listed in ``syntofi.synthetic.sim_bank``).
- Run: ``python -m syntofi.synthetic.build_bank --city <city>_20km [--episodes N] [--workers W]``.
  The defaults are the recipe of every bank used in the paper (the synthetic-flow section and its appendix).
- Recipe: random lognormal zone masses scaled by lane density (no points of interest); gravity
  demand between H3 zones; through-traffic from gateways on the boundary roads; shortest-path
  assignment with Valhalla turn costs for the city's driving side and random travel-time noise.
- The parameter ranges are wide on purpose, so demand scenarios differ as much as possible in
  structure (concentration, trip length, route dispersion, gateway share).
- The minimum-trip filter measures distance as metres plus turn seconds
  (``SimConfig.trip_dist_metric = "length_m_plus_turn_s"``); the published banks use this metric.
"""
import argparse
import logging

from syntofi.config import SimConfig
from syntofi.synthetic.sim_bank import build_bank
from syntofi.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def lean_diverse_config(tag: str, episodes: int, workers: int | None, seed: int,
                        bank_dirname: str = "bank",
                        source_chunk: int = 2048,
                        h3_res: int = 8,
                        gateway_share_range: tuple[float, float] = (0.05, 0.35),
                        driving_side: str | None = None) -> SimConfig:
    """The generator settings of every bank used in the paper."""
    return SimConfig(
        seed=seed,
        assignment="spt",
        demand_source="lognormal",     # no activity fields → no Overpass/POI
        pa_lane_weighting=True,        # demand placed by network lane structure
        bank_tag=tag,
        bank_dirname=bank_dirname,     # "bank" for the 20 × 20 km pretraining cities
        source_chunk=source_chunk,     # memory dial only — identical flow at any value
        h3_res=h3_res,                 # demand-zone resolution; 8 ≈ 0.74 km², 7 ≈ 5.16 km²
        n_episodes=episodes,
        n_workers=workers,
        # --- cordon through-traffic ---
        # γ is total gateway P (and A) mass divided by the corresponding internal total,
        # drawn log-uniformly per scenario. Without deterrence or pair filtering, the
        # boundary-touching OD mass fraction is 1 - 1/(1+γ)^2. Gravity costs and feasible
        # OD pairs determine the actual fraction recorded by the generator.
        gateway_share_range=gateway_share_range,
        # every through-road class crossing the boundary is an external station, with
        # hierarchical weights so motorways carry the most relative traffic (the keys also decide
        # which classes h3_zones._detect_gateways considers).
        gateway_class_weight={"motorway": 3.0, "trunk": 2.5, "primary": 1.5,
                              "secondary": 0.8, "tertiary": 0.4,
                              "motorway_link": 1.0, "trunk_link": 1.0},
        # --- wide parameter ranges, for structural spread between demand scenarios ---
        pa_sigma_range=(0.5, 2.0),        # wider than the SimConfig default: more concentration variation
        trip_time_min_range=(5.0, 90.0),  # wider than the SimConfig default: more trip-length variation
        tt_sigma_range=(0.2, 0.8),        # wider than the SimConfig default: more route dispersion
        pa_flip_prob=0.5,                 # AM/PM regime swap (default)
        turn_cost_model="valhalla",       # Valhalla auto-costing table, scale-free
        driving_side=driving_side,
        zone_scope="domain",
    )


if __name__ == "__main__":
    setup_logging("build_bank")
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, help="a bank city, e.g. constance_20km")
    ap.add_argument("--tag", default="spt", help="bank_tag → data/sim/<bank-dir>/<city>_<tag>/")
    ap.add_argument("--episodes", type=int, default=25,
                    help="number of demand scenarios; pretraining split generation controls "
                         "their allocation to training, validation and test")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bank-dir", default="bank",
                    help="bank ROOT under data/sim/ → data/sim/<bank-dir>/<city>_<tag>/. Pretraining "
                         "reads data/sim/bank/<city>_spt/, so keep the defaults for the paper's banks.")
    ap.add_argument("--source-chunk", type=int, default=2048,
                    help="origin-source batch size for chunked path loading. Pure memory dial "
                         "(peak RAM/worker ~ chunk x n_nodes x 12 B); identical flow at any "
                         "value. Use 512 on the ~120k-segment megacity graphs.")
    ap.add_argument("--h3-res", type=int, default=8,
                    help="H3 resolution for demand zones (8 ~ 0.74 km2, 7 ~ 5.16 km2). On a large "
                         "domain, many small cells average many iid lognormal masses, so demand "
                         "scenarios look alike and the bank's diversity gate can fail; a coarser "
                         "resolution keeps the zone count, and with it the diversity, in range.")
    ap.add_argument("--gateway-share", type=float, nargs=2, default=(0.05, 0.35),
                    metavar=("LO", "HI"),
                    help="log-uniform range of total gateway P/A mass relative to internal P/A mass. "
                         "Without deterrence or pair filtering, boundary-touching demand is "
                         "1 - 1/(1+gamma)^2; gravity costs and feasible pairs set the actual share.")
    args = ap.parse_args()
    # The driving side comes from the graph's geometry, or from driving_side.SIDE_OVERRIDE where
    # the geometry gives no verdict; city_report raises if neither does.
    from syntofi.graph.driving_side import city_report
    side = city_report(args.city)["side"]
    logger.info("driving side for %s resolved as %s-hand traffic", args.city, side)
    cfg = lean_diverse_config(args.tag, args.episodes, args.workers, args.seed,
                              bank_dirname=args.bank_dir, source_chunk=args.source_chunk,
                              h3_res=args.h3_res,
                              gateway_share_range=tuple(args.gateway_share),
                              driving_side=side)
    logger.info("synthetic-flow bank: city=%s bank_dir=%s tag=%s episodes=%d source_chunk=%d h3_res=%d "
                "demand=%s assignment=%s rate=%s draws=%d gateways=%s pa_sigma=%s trip_time=%s "
                "tt_sigma=%s tt_noise=%s/%.2f junction=%s(%s/%s) zone_scope=%s",
                args.city, args.bank_dir, args.tag, args.episodes, cfg.source_chunk, cfg.h3_res,
                cfg.demand_source, cfg.assignment, cfg.rate_per_zone_range, cfg.n_route_draws,
                cfg.gateway_share_range, cfg.pa_sigma_range,
                cfg.trip_time_min_range, cfg.tt_sigma_range, cfg.tt_noise_mode, cfg.tt_noise_rho,
                cfg.junction_cost_model, cfg.signal_penalty_s, cfg.yield_penalty_s,
                cfg.zone_scope)
    logger.info("bank output → %s", cfg.city_sim_dir(args.city))
    build_bank(args.city, cfg)
