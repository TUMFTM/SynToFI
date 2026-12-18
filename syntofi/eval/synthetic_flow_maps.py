"""Maps of synthetic flows from the stored bank (the pretraining data of SynToFI).

* Synthetic-flow generation figure: road network + demand -> flow for two contrasting demand scenarios of one city;
  synthetic-flow examples figure: flows in three cities; framework overview figure: the stack `overview_{0,1,2}`.
* Reads the bank (`flows`, `pa`, `zone_map`, `episodes`, `bank_config.json`) and the city graphs; writes text-free
  map PDFs, `params.tex` (bank counts, generator settings, city names) and `provenance.json` to
  `paper/figures/data/synthetic_flow_maps/`. Labels, keys, scale bars and north arrows are set in TikZ.
* Nothing is regenerated: no demand is drawn and no routing is rerun.
* Run: `python -m syntofi.eval.synthetic_flow_maps`
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from itertools import combinations

from matplotlib.colors import LogNorm
from pyproj import CRS, Transformer

from syntofi.config import SimConfig
from syntofi.eval.plot_style import PALETTE, cmap, save_pdf
from syntofi.provenance import provenance
from syntofi.utils.city_paths import display_name
from syntofi.utils.rosters import ROSTERS, pretraining

ROOT = Path(".")
OUT = ROOT / "paper/figures/data/synthetic_flow_maps"
DEMAND, FLOW = cmap("demand"), cmap("flow")
FLOW_NORM = LogNorm(.001, 1, clip=True)
ROAD_WIDTH = {"motorway": .9, "trunk": .9, "primary": .65, "secondary": .45, "tertiary": .35}
#: bank_config.json keys that rebuild the bank's demand grid (cells and gateways)
GRID_KEYS = ("h3_res", "zone_scope", "gateway_class_weight", "driving_side")


def _cfg_from_bank(city: str, tag: str, bank_dir: str) -> SimConfig:
    """The generating grid config, from the bank's own `bank_config.json`.

    A plain `SimConfig()` carries other gateway class weights, so it would rebuild a different cell and gateway list."""
    cfg = SimConfig(bank_tag=tag, bank_dirname=bank_dir)
    path = cfg.city_sim_dir(city) / "bank_config.json"
    rec = json.loads(path.read_text())
    missing = [k for k in GRID_KEYS if rec.get(k) is None]
    if missing:
        raise ValueError(f"{path}: no {missing} — cannot rebuild the generating grid")
    return replace(cfg, **{k: rec[k] for k in GRID_KEYS})


def _cells_and_pa(city: str, cfg: SimConfig, meta: pd.DataFrame, n_samples: int) -> dict:
    """H3 cell polygons and each demand scenario's production/attraction (P/A) per cell; raises unless the rebuilt
    cells and gateways match the stored zone_map."""
    import h3

    from syntofi.synthetic.assignment import SegmentNetwork
    from syntofi.synthetic.h3_zones import _demand_nodes, _detect_gateways

    net = SegmentNetwork.load_city(city, cfg)
    nodes = net.nodes_df
    scc = net.largest_scc_nodes()
    demand = _demand_nodes(city, scc, nodes.lon.to_numpy(), nodes.lat.to_numpy(), cfg)
    node_cells = [h3.latlng_to_cell(nodes.lat.iloc[i], nodes.lon.iloc[i], cfg.h3_res) for i in demand]
    cells = sorted(set(node_cells))
    cell_index = {cell: z for z, cell in enumerate(cells)}
    expected = np.full(net.n, -1, dtype=np.int64)
    expected[demand] = [cell_index[cell] for cell in node_cells]
    gw, _, _ = _detect_gateways(net, scc, cfg)
    expected[gw] = np.arange(len(cells), len(cells) + len(gw))
    recorded = pd.read_parquet(cfg.city_sim_dir(city) / "zone_map.parquet").sort_values("node_idx")
    if not np.array_equal(recorded.node_idx, np.arange(net.n)) or not np.array_equal(recorded.zone, expected):
        raise ValueError(f"{city}: reconstructed cells/gateways differ from stored zone_map")
    pa = pd.read_parquet(cfg.city_sim_dir(city) / "pa.parquet")
    P, A = [], []
    for ep in meta["episode"].tolist()[:n_samples]:
        sub = pa[pa.episode == ep].sort_values("zone")
        if not np.array_equal(sub.zone, np.arange(len(cells) + len(gw))):
            raise ValueError(f"{city} episode {ep}: incomplete or duplicated P/A zones")
        values = sub[["P", "A"]].to_numpy()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{city} episode {ep}: invalid demand masses")
        P.append(values[:len(cells), 0].tolist())
        A.append(values[:len(cells), 1].tolist())
    polys = [[[lng, lat] for lat, lng in h3.cell_to_boundary(c)] for c in cells]
    return dict(cellPolys=polys, P=P, A=A)


def load_city(city: str, episodes: list[int], crop_km: float) -> dict:
    """Road paths in a central crop (km, azimuthal projection), P/A cells and crop-normalized flows."""
    cfg = _cfg_from_bank(city, "spt", "bank")
    bank, graph = cfg.city_sim_dir(city), cfg.city_dir(city)
    nodes = pd.read_csv(graph / "graph_nodes.csv").sort_values("node_idx")
    geometry = pd.read_parquet(graph / "edge_geometry.parquet").sort_values("node_idx")
    if (not np.array_equal(nodes.node_idx, np.arange(len(nodes)))
            or not np.array_equal(geometry.node_idx, nodes.node_idx)):
        raise ValueError(f"{city}: geometry and node IDs disagree")
    latitude, longitude = json.loads((graph / "qc.json").read_text())["centre"]
    projection = CRS.from_proj4(f"+proj=aeqd +lat_0={latitude} +lon_0={longitude} +datum=WGS84 +units=m")
    transform = Transformer.from_crs("EPSG:4326", projection, always_xy=True)

    def project(coords):
        xy = np.asarray([list(p) for p in coords], dtype=float)
        return np.column_stack(transform.transform(xy[:, 0], xy[:, 1])) / 1000

    half = crop_km / 2
    paths = [project(p) for p in geometry.geometry_lonlat]
    # Bounding-box overlap with the crop square keeps segments that only pass through it.
    visible = np.array([(p.max(axis=0) >= -half).all() and (p.min(axis=0) <= half).all() for p in paths])
    if not visible.any():
        raise ValueError(f"{city}: no road geometry intersects the crop")
    flows = pd.read_parquet(bank / "flows.parquet")
    normalized = []
    for ep in episodes:
        sub = flows[flows.episode == ep].sort_values("node_idx")
        if not np.array_equal(sub.node_idx, nodes.node_idx):
            raise ValueError(f"{city} episode {ep}: incomplete or duplicated flows")
        crop = sub.flow.to_numpy(dtype=np.float64)[visible]
        if not np.isfinite(crop).all() or (crop < 0).any() or crop.max() <= 0:
            raise ValueError(f"{city} episode {ep}: flows must be finite, non-negative and not all zero")
        normalized.append(crop / crop.max())
    meta = pd.read_parquet(bank / "episodes.parquet").set_index("episode").loc[episodes].reset_index()
    pa = _cells_and_pa(city, cfg, meta, len(episodes))
    files = [bank / n for n in ("bank_config.json", "episodes.parquet", "flows.parquet", "pa.parquet", "zone_map.parquet")]
    files += [graph / n for n in ("graph_nodes.csv", "graph_edges.csv", "edge_geometry.parquet", "qc.json")]
    return dict(paths=[p for p, keep in zip(paths, visible) if keep], index=np.flatnonzero(visible),
                road_type=nodes.road_type.to_numpy()[visible],
                polygons=[project(p) for p in pa["cellPolys"]], P=pa["P"], A=pa["A"], flows=normalized,
                half=half, centre=[latitude, longitude], files=files,
                seed=json.loads((bank / "bank_config.json").read_text())["seed"])


def panel(city: dict):
    """An empty, axis-free square map panel covering the crop."""
    fig = plt.figure(figsize=(2, 2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(-city["half"], city["half"]), ylim=(-city["half"], city["half"]), aspect="equal")
    ax.set_axis_off()
    return fig, ax


def save(fig, name: str):
    save_pdf(fig, OUT / f"{name}.pdf", transparent=True)
    plt.close(fig)


def roads(city: dict, name: str):
    """Road hierarchy: width and tone by OSM class; links drawn as their parent class."""
    fig, ax = panel(city)
    width = np.array([ROAD_WIDTH.get(t.removesuffix("_link"), .2) for t in city["road_type"]])
    order = np.argsort(width, kind="stable")
    ax.add_collection(LineCollection([city["paths"][i] for i in order], linewidths=width[order],
                                     colors=np.where(width[order] > .3, PALETTE.ink, PALETTE.muted)))
    save(fig, name)


def demand_share(city: dict, mode: str, index: int) -> np.ndarray:
    """Each zone's share (%) of the city's total production or attraction in one scenario (P, A are unitless)."""
    values = np.asarray(city[mode][index], dtype=float)
    return 100 * values / values.sum()


def demand(city: dict, mode: str, index: int, name: str, decades: tuple[int, int]):
    """Cell share of the city total on a log scale (whole decades, shared across panels); faint roads keep the network legible."""
    fig, ax = panel(city)
    values = demand_share(city, mode, index)
    ax.add_collection(PolyCollection(city["polygons"], array=values, cmap=DEMAND, norm=LogNorm(10.0 ** decades[0], 10.0 ** decades[1], clip=True),
                                     edgecolors="white", linewidths=.25))
    ax.add_collection(LineCollection(city["paths"], colors=PALETTE.ink, linewidths=.15, alpha=.22))
    save(fig, name)


def flow(city: dict, index: int, name: str):
    """Normalized flow: colour and width rise with log flow; busiest roads drawn last."""
    fig, ax = panel(city)
    values = city["flows"][index]
    level = FLOW_NORM(values).filled(0)
    order = np.argsort(values, kind="stable")
    ax.add_collection(LineCollection([city["paths"][i] for i in order], colors=FLOW(level[order]),
                                     linewidths=.15 + 1.1 * level[order] ** 2))
    save(fig, name)


# Generator settings quoted in the method section: bank_config key -> macro stem; ranges give Lo/Hi macros.
RECIPE = {"h3_res": "Hres", "rate_per_zone_range": "Rate", "trip_time_min_range": "Tau", "pa_sigma_range": "PaSigma",
          "pa_flip_prob": "Flip", "gateway_share_range": "Gateway", "gateway_jitter_sigma": "GatewayJitter",
          "tt_sigma_range": "TtSigma", "endpoints_per_cell": "Doors", "min_trip_dist_m": "MinTrip"}


def bank_shape() -> dict:
    """Cities, demand scenarios, routing draws and the RECIPE settings from the bank_config of every pretraining city.

    Raises if the counts or settings differ across cities."""
    roster = pretraining("syntofi")
    configs = [json.loads((_cfg_from_bank(n, "spt", "bank").city_sim_dir(n) / "bank_config.json").read_text())
               for n in roster]
    keys = ["n_episodes", "n_route_draws", *RECIPE]
    values = {json.dumps([c[k] for k in keys]) for c in configs}
    if len(values) != 1:
        raise ValueError(f"Bank shape or recipe differs across cities: {sorted(values)}")
    first = configs[0]
    shape = dict(cities=len(roster), episodes=first["n_episodes"], draws=first["n_route_draws"])
    for key, stem in RECIPE.items():
        value = first[key]
        if isinstance(value, list):
            shape[f"{stem}Lo"], shape[f"{stem}Hi"] = (f"{v:g}" for v in value)
        else:
            shape[stem] = f"{value:g}"
    return shape


def title(city: str) -> str:
    return display_name(city)


def log_corr(a, b, floor: float = 1e-4) -> float:
    """Pearson correlation of log10 values, floored so zero flows stay finite."""
    return float(np.corrcoef(np.log10(np.maximum(a, floor)), np.log10(np.maximum(b, floor)))[0, 1])


def training_pairs(city: str, crop_km: float) -> list[tuple[float, int, int]]:
    """(log10 crop-flow correlation, scenario, scenario) for every pair of training demand scenarios, lowest first.

    Training scenarios = the bank's demand scenarios not used for validation by the prior (`turngnn_figures.REPORT`)."""
    from syntofi.eval.turngnn_figures import REPORT
    n = json.loads((_cfg_from_bank(city, "spt", "bank").city_sim_dir(city) / "bank_config.json").read_text())["n_episodes"]
    val = {u["episode"] for u in json.loads(REPORT.read_text())["val_units"]}
    train = [e for e in range(n) if e not in val]
    flows = load_city(city, train, crop_km)["flows"]
    return sorted((log_corr(flows[i], flows[j]), train[i], train[j]) for i, j in combinations(range(len(train)), 2))


def crop_cells(city: dict) -> np.ndarray:
    """Mask of the H3 cells that reach into the crop."""
    return np.array([(np.abs(poly) <= city["half"]).all(axis=1).any() for poly in city["polygons"]])


def pair_corr(city: dict) -> dict[str, float]:
    """Log10 correlation between the two loaded demand scenarios: crop flow, and P and A over crop cells."""
    seen = crop_cells(city)
    out = {m: log_corr(np.asarray(city[m][0])[:len(seen)][seen], np.asarray(city[m][1])[:len(seen)][seen]) for m in "PA"}
    return {"flow": log_corr(*city["flows"]), **out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--process-city", default="paris_20km")
    parser.add_argument("--gallery-cities", nargs=3, default=["paris_20km", "new_york_20km", "tokyo_20km"])
    parser.add_argument("--episodes", nargs=2, type=int, default=[0, 1], help="gallery rows")
    parser.add_argument("--process-km", type=float, default=5)
    parser.add_argument("--gallery-km", type=float, default=10)
    parser.add_argument("--overview-city", default="strasbourg_20km", help="bank stack of the framework overview figure (the fine-tuning city)")
    args = parser.parse_args()
    if len(set(args.gallery_cities)) != 3 or len(set(args.episodes)) != 2:
        raise ValueError("Choose three distinct gallery cities and two distinct episodes")
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = training_pairs(args.process_city, args.process_km)
    pair, median_flow_r = list(pairs[0][1:]), float(np.median([p[0] for p in pairs]))
    process = load_city(args.process_city, pair, args.process_km)
    roads(process, "process_roads")
    seen = crop_cells(process)
    # Same pair, crop cells: how different the demand behind these flows is.
    demand_r = pair_corr(process)
    pair_flow_r = demand_r["flow"]
    # Log colour range in whole decades over the cells that reach into the crop: 5th percentile to maximum.
    shown = np.concatenate([demand_share(process, m, r)[:len(seen)][seen] for m in "PA" for r in range(2)])
    decades = (int(np.floor(np.log10(np.percentile(shown, 5)))), int(np.ceil(np.log10(shown.max()))))
    for row in range(2):
        demand(process, "P", row, f"process_P_{row}", decades)
        demand(process, "A", row, f"process_A_{row}", decades)
        flow(process, row, f"process_flow_{row}")
    gallery = [load_city(c, args.episodes, args.gallery_km) for c in args.gallery_cities]
    for col, city in enumerate(gallery):
        roads(city, f"gallery_roads_{col}")
        for row in range(2):
            flow(city, row, f"gallery_{row}_{col}")
    overview = load_city(args.overview_city, [0, 1, 2], args.gallery_km)
    for row in range(3):
        flow(overview, row, f"overview_{row}")
    # Correlations quoted for the synthetic-flow examples figure: the shown pair per city, and the median over all
    # training pairs (gallery crop).
    gallery_r = [pair_corr(c) for c in gallery]
    gallery_median = [float(np.median([p[0] for p in training_pairs(c, args.gallery_km)])) for c in args.gallery_cities]
    demand_rs = [r[m] for r in gallery_r for m in "PA"]
    shape = bank_shape()
    macros = {**{f"bank{k[0].upper()}{k[1:]}": v for k, v in shape.items()},
              "bankCity": title(args.process_city), "bankProcessKm": f"{args.process_km:g}",
              "bankGalleryKm": f"{args.gallery_km:g}", "bankEpisodeA": args.episodes[0] + 1,
              "bankEpisodeB": args.episodes[1] + 1, "bankProcessEpA": pair[0] + 1, "bankProcessEpB": pair[1] + 1,
              "bankDemandLo": decades[0], "bankDemandHi": decades[1],
              "bankPairFlowCorr": f"{pair_flow_r:.2f}", "bankMedianFlowCorr": f"{median_flow_r:.2f}",
              "bankPairPCorr": f"{demand_r['P']:.2f}", "bankPairACorr": f"{demand_r['A']:.2f}",
              "bankGalleryFlowCorrLo": f"{min(r['flow'] for r in gallery_r):.2f}",
              "bankGalleryFlowCorrHi": f"{max(r['flow'] for r in gallery_r):.2f}",
              "bankGalleryDemandCorrLo": f"{min(demand_rs):.2f}", "bankGalleryDemandCorrHi": f"{max(demand_rs):.2f}",
              "bankGalleryMedianFlowCorrLo": f"{min(gallery_median):.2f}", "bankGalleryMedianFlowCorrHi": f"{max(gallery_median):.2f}",
              **{f"bankGallery{'ABC'[i]}": title(c) for i, c in enumerate(args.gallery_cities)}}
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (OUT / "params.tex").write_text("% Written by syntofi.eval.synthetic_flow_maps; do not edit.\n" + "\n".join(lines) + "\n")
    cities = [process, *gallery, overview]
    files = sorted({p for c in cities for p in c["files"]}) + [ROSTERS]
    record = dict(**provenance(),
                      generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      bank_shape=shape,
                      seeds={c: d["seed"] for c, d in zip([args.process_city, *args.gallery_cities, args.overview_city], cities)},
                      episodes=dict(gallery=args.episodes, process=pair, overview=[0, 1, 2]),
                      log10_correlation=dict(pair_flow=pair_flow_r, median_pair_flow=median_flow_r, pair_P=demand_r["P"], pair_A=demand_r["A"],
                                             scope="process crop; flows floored at 1e-4 of crop max, P/A over cells reaching into the crop",
                                             gallery={c: dict(**r, median_pair_flow=m) for c, r, m in zip(args.gallery_cities, gallery_r, gallery_median)},
                                             gallery_scope="gallery crop, shown episodes; median over all training-scenario pairs"), crop_km=dict(process=args.process_km, gallery=args.gallery_km),
                      crop_centres={c: d["centre"] for c, d in zip([args.process_city, *args.gallery_cities, args.overview_city], cities)},
                      demand_scale=dict(log10_decades=list(decades), unit="% of city total per zone"), flow_scale=[.001, 1],
                      normalization="segment flow / maximum segment flow in the displayed crop, per episode",
                      selection="process: the two training scenarios with the lowest correlation of log10 crop flow; gallery: first two episodes; overview: first three episodes of the fine-tuning example city; cities chosen for contrasting road layouts, not performance",
                      input_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Maps + params + provenance: {OUT}")


if __name__ == "__main__":
    main()
