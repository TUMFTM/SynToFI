"""Evaluation-protocol figure: one city's detector-fold map and the protocol constants.

* Reads the city's pinned paper split (5-fold detector cross-validation, `checksums/splits_p1.json`) and graphs.
* Writes text-free `map.pdf` (square; detectors marked by test fold), `params.tex` (fold sizes, seeds, k grid, time
  split fractions) and `provenance.json` into `paper/figures/data/evaluation_protocol/`. The schematic panels
  and all labels are drawn in TikZ in the manuscript.

    python -m syntofi.eval.evaluation_protocol_figure
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from pyproj import CRS, Transformer

from syntofi.eval.plot_style import PALETTE, save_pdf
from syntofi.eval.synthetic_flow_maps import ROAD_WIDTH, title
from syntofi.model.finetune_data import (INIT_SEEDS, K_FRACS, MIN_DENSE_FRAC, N_DRAWS, N_FOLDS, TEST_FRAC,
                                        VAL_FRAC, _load_graph)
from syntofi.provenance import provenance
from syntofi.utils.city_paths import city_dir

ROOT = Path(".")
OUT = ROOT / "paper/figures/data/evaluation_protocol"
SPLITS = ROOT / "checksums/splits_p1.json"
#: Folds by marker shape, in ink: hues stay reserved for the palette roles (synthetic / real / estimate) and the
#: train / val. / test greys. Same order as the fold marks of the figure's TikZ legend.
FOLD_MARKERS = ["o", "^", "s", "D", "v"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(city: str) -> tuple[dict, Path]:
    """The pinned 5-fold paper split; refuses a file whose hash differs from checksums/splits_p1.json."""
    path = ROOT / f"data/splits/{city}/{city}_cv5_split_p1.json"
    pinned = json.loads(SPLITS.read_text())["files"].get(str(path.relative_to(ROOT)))
    if pinned is None or pinned != sha256(path):
        raise ValueError(f"{path} is missing from or differs from {SPLITS.name}")
    return json.loads(path.read_text()), path


def backdrop(city: str, transform, centre: np.ndarray, half: float) -> tuple[list[np.ndarray], np.ndarray]:
    """Road paths (km) and widths of the same city's 20 km bank graph inside the square; refuses a square it misses."""
    bank = city.removesuffix("_core").rsplit("_", 1)[0] + "_20km"
    folder = city_dir(bank, ROOT / "data/cities")
    nodes = pd.read_csv(folder / "graph_nodes.csv").sort_values("node_idx")
    geometry = pd.read_parquet(folder / "edge_geometry.parquet").sort_values("node_idx")
    if not np.array_equal(geometry.node_idx.to_numpy(), nodes.node_idx.to_numpy()):
        raise ValueError(f"{bank}: geometry and node IDs disagree")
    paths, width = [], []
    for coords, road in zip(geometry.geometry_lonlat, nodes.road_type):
        xy = np.asarray([list(p) for p in coords], dtype=float)
        xy = np.column_stack(transform.transform(xy[:, 0], xy[:, 1])) / 1000
        if (np.abs(xy - centre) <= half).all(axis=1).any():
            paths.append(xy)
            width.append(ROAD_WIDTH.get(str(road).removesuffix("_link"), .2) * .6)
    lo = np.min([p.min(0) for p in paths], 0)
    hi = np.max([p.max(0) for p in paths], 0)
    if (lo > centre - half).any() or (hi < centre + half).any():
        raise ValueError(f"{bank}: roads do not cover the {2 * half:.1f} km square")
    return paths, np.array(width)


def sensor_map(city: str, fold_of: dict[str, int], name: str) -> float:
    """Roads by class in grey (bank-graph backdrop), detectors marked by test fold; returns the square panel width in km."""
    nodes, _, id_col = _load_graph(city)
    geometry = pd.read_parquet(city_dir(city, ROOT / "data/cities") / "edge_geometry.parquet").sort_values("node_idx")
    if not np.array_equal(geometry.node_idx.to_numpy(), nodes.node_idx.to_numpy()):
        raise ValueError(f"{city}: geometry and node IDs disagree")
    lon0, lat0 = nodes.lon.mean(), nodes.lat.mean()
    transform = Transformer.from_crs("EPSG:4326", CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m"), always_xy=True)
    paths = []
    for coords in geometry.geometry_lonlat:
        xy = np.asarray([list(p) for p in coords], dtype=float)
        paths.append(np.column_stack(transform.transform(xy[:, 0], xy[:, 1])) / 1000)
    position = pd.Series(range(len(nodes)), index=nodes[id_col].astype(str))
    missing = sorted(set(fold_of) - set(position.index))
    if missing:
        raise ValueError(f"{city}: {len(missing)} split detectors have no graph segment, e.g. {missing[:3]}")
    sensors = [(paths[position[s]][len(paths[position[s]]) // 2], f) for s, f in fold_of.items()]
    xy = np.array([p for p, _ in sensors])
    centre = (xy.min(0) + xy.max(0)) / 2
    half = (xy.max(0) - xy.min(0)).max() / 2 * 1.08
    fig = plt.figure(figsize=(2, 2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] - half, centre[1] + half), aspect="equal")
    ax.set_axis_off()
    # The evaluation graph is cut at the detector domain (not square); roads come from the city's 20 km bank graph.
    roads, width = backdrop(city, transform, centre, half)
    ax.add_collection(LineCollection(roads, colors=PALETTE.road, linewidths=width))
    folds = np.array([f for _, f in sensors])
    for fold, marker in enumerate(FOLD_MARKERS):
        at = xy[folds == fold]
        ax.scatter(at[:, 0], at[:, 1], s=22, marker=marker, c=PALETTE.ink, edgecolors="white", linewidths=.4, zorder=3)
    save_pdf(fig, OUT / f"{name}.pdf", transparent=True)
    plt.close(fig)
    return 2 * half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Rotterdam: detectors spread evenly over a square extent, few enough marks to stay readable in a small panel.
    parser.add_argument("--city", default="rotterdam_2017_core")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    split, split_file = load_split(args.city)
    fold_of = dict(split["folds"]["test_fold_of_sensor"])
    sizes = np.bincount(list(fold_of.values()), minlength=N_FOLDS)
    if len(sizes) != N_FOLDS or (sizes == 0).any():
        raise ValueError(f"{args.city}: folds {sizes.tolist()} do not partition the detectors into {N_FOLDS}")
    if N_FOLDS != len(FOLD_MARKERS):
        raise ValueError(f"{N_FOLDS} folds but {len(FOLD_MARKERS)} fold markers")
    width_km = sensor_map(args.city, fold_of, "map")
    pct = lambda f: f"{100 * f:g}"
    macros = {"evalCity": title(args.city.removesuffix("_core").rsplit("_", 1)[0]), "evalSensors": len(fold_of),
              "evalFoldMin": int(sizes.min()), "evalFoldMax": int(sizes.max()), "evalMapKm": f"{width_km:.3f}",
              "evalTrainPct": pct(1 - VAL_FRAC - TEST_FRAC), "evalValPct": pct(VAL_FRAC), "evalTestPct": pct(TEST_FRAC),
              "evalDensePct": pct(MIN_DENSE_FRAC), "evalSeeds": len(INIT_SEEDS),
              "evalFolds": N_FOLDS, "evalTrainings": N_FOLDS * len(INIT_SEEDS), "evalDraws": N_DRAWS,
              "evalKGrid": ", ".join(pct(f) for f in K_FRACS)}
    (OUT / "params.tex").write_text("% Written by syntofi.eval.evaluation_protocol_figure; do not edit.\n"
                                    + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
    graph = city_dir(args.city, ROOT / "data/cities")
    bank = city_dir(args.city.removesuffix("_core").rsplit("_", 1)[0] + "_20km", ROOT / "data/cities")
    files = [split_file, SPLITS] + [d / n for d in (graph, bank) for n in ("graph_nodes.csv", "edge_geometry.parquet")]
    record = dict(**provenance(), generator_sha256=sha256(Path(__file__)),
                      city=args.city, fold_sizes=sizes.tolist(), map_width_km=width_km,
                      sensor_position="midpoint vertex of the matched segment geometry",
                      input_sha256={str(p.relative_to(ROOT)): sha256(p) for p in files})
    (OUT / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Map + params + provenance: {OUT} | folds {sizes.tolist()}")


if __name__ == "__main__":
    main()
