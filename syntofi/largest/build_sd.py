"""Build one LargeST district's inputs: flow panel -> station match -> collapse -> detector labels.

* Run for the paper's two districts: `bash scripts/largest/build_districts.sh` (arguments recorded in each
  `qc_pems.json`); one district: `python -m syntofi.largest.build_sd --city <city> --district <n>`.
* Reads `data/pems/` (LargeST) and the district's road graph; writes into `data/cities/pems/<city>/`:
  * `model_dataset.parquet` - `edge_id`, `time`, `edge_total`. **The unit is veh/5 min**, the raw
    PeMS count, not the veh/h of UTD19's `edge_total`. KITS's scaler and metrics work on these
    numbers, so keeping them raw rules out a factor-of-twelve slip between the two pipelines.
  * `station_match.parquet` - one row per station with all match evidence, for the map and the checks.
  * `nodes.parquet` - the canonical segment nodes, their stations and their conservation gap.
  * `panel_nodes.parquet` - time x node_idx flows, the one source both pipelines are built from.
  * `qc_pems.json` - every count of this build, for the data description in the paper.
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from syntofi.largest import panel as P
from syntofi.largest.station_match import StationMatchConfig, collapse, match_stations
from syntofi.utils.city_paths import city_dir
from syntofi.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)

CITY = "san_diego_2019_pems"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", default=CITY)
    ap.add_argument("--district", type=int, default=P.DISTRICT)
    ap.add_argument("--start", default=P.WINDOW_START)
    ap.add_argument("--end", default=P.WINDOW_END)
    ap.add_argument("--conservation-max", type=float, default=StationMatchConfig().conservation_max)
    ap.add_argument("--direction-ref", default=StationMatchConfig().direction_ref,
                    choices=["cardinal", "chain"],
                    help="where the expected heading comes from: the signed letter, or the station "
                         "chain (both paper districts)")
    ap.add_argument("--subset", default=None,
                    help="W,S,E,N restricting which of the district's sensors this city covers")
    args = ap.parse_args()

    cdir = city_dir(args.city)
    cfg = StationMatchConfig(conservation_max=args.conservation_max,
                             direction_ref=args.direction_ref)

    subset = tuple(float(v) for v in args.subset.split(",")) if args.subset else None
    flows = P.panel(args.district, start=args.start, end=args.end, bbox=subset)
    meta = P.stations(args.district, bbox=subset)
    match = match_stations(meta, cdir, cfg)
    node_panel, nodes = collapse(match, flows, cfg)

    long = (node_panel.rename_axis("time").reset_index()
            .melt(id_vars="time", var_name="node_idx", value_name="edge_total")
            .dropna(subset=["edge_total"]))
    long["edge_id"] = long["node_idx"].map(nodes.set_index("node_idx")["edge_id"])
    md = long[["edge_id", "time", "edge_total"]].sort_values(["time", "edge_id"])

    graph_ids = set(pd.read_csv(cdir / "graph_nodes.csv", dtype={"osm_edge_id": str})["osm_edge_id"])
    missing = set(md["edge_id"]) - graph_ids
    if missing:
        raise ValueError(f"{len(missing)} edge_ids are not in {cdir}/graph_nodes.csv — the match "
                         f"and the graph disagree, e.g. {sorted(missing)[:3]}")

    md.to_parquet(cdir / "model_dataset.parquet", index=False)
    match.to_parquet(cdir / "station_match.parquet", index=False)
    nodes.to_parquet(cdir / "nodes.parquet", index=False)
    node_panel.to_parquet(cdir / "panel_nodes.parquet")

    a = node_panel.to_numpy(np.float32)
    qc = {
        "city": args.city, "district": args.district, "subset": args.subset,
        "window": [str(node_panel.index[0]), str(node_panel.index[-1])],
        "n_slots": int(len(node_panel)), "cadence_min": 5,
        "unit": "veh/5min",
        "n_stations_total": int(len(meta)),
        "n_stations_matched": int(match["node_idx"].notna().sum()),
        "n_stations_dropped_direction": int((match["status"] == "dropped_direction").sum()),
        "n_stations_unmatched": int((match["status"] == "unmatched").sum()),
        "n_stations_widened": int(match["widened"].sum()),
        "n_stations_on_ramp": int((match["status"] == "ok_on_ramp").sum()),
        "direction_ref": cfg.direction_ref,
        "n_stations_dir_ref_fallback": int((match["dir_ref"] == "cardinal_fallback").sum()),
        "snap_dist_p50_m": round(float(match["dist_m"].median()), 2),
        "snap_dist_p90_m": round(float(match["dist_m"].quantile(0.90)), 2),
        "snap_dist_max_m": round(float(match["dist_m"].max()), 2),
        "angle_p90_deg": round(float(match["angle_deg"].quantile(0.90)), 1),
        "n_nodes": int(len(nodes)),
        "n_nodes_multi_station": int((nodes["n_stations"] > 1).sum()),
        "conservation_max": cfg.conservation_max,
        "n_stations_kept": int(nodes["n_stations"].sum()),
        "pct_nan": round(100 * float(np.isnan(a).mean()), 3),
        "pct_zero": round(100 * float(np.nansum(a == 0) / a.size), 3),
        "max_flow": float(np.nanmax(a)),
    }
    (cdir / "qc_pems.json").write_text(json.dumps(qc, indent=2))
    logger.info("qc: %s", qc)
    logger.info("wrote %s/{model_dataset,station_match,nodes,panel_nodes}.parquet + qc_pems.json",
                cdir)


if __name__ == "__main__":
    setup_logging("build_sd")
    main()
