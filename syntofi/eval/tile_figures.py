"""Domain panel of the training-steps figure (row 1, column a): where a pretraining window comes from.

Pretraining draws training windows ("tiles") from a grid over each city's domain; tiles with too few segments are dropped.
* Reads the prior's tile splits (`data/priors/splits/syntofi/<city>.json`) and the city and demand scenario
  that `turngnn_figures` draws.
* Writes `paper/figures/data/tiles/`: `domain.pdf` (text-free: synthetic flow over the whole domain, kept tiles
  outlined, dropped tiles hatched), `params.tex` (tile geometry, counts, the drawn tile's position) and
  `provenance.json`. Margin dimming, tile + halo and zoom lines are set in TikZ in the manuscript.

    python -m syntofi.eval.tile_figures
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
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from pyproj import CRS, Transformer

from syntofi.eval.plot_style import PALETTE, save_pdf
from syntofi.provenance import provenance
from syntofi.utils.rosters import ROSTERS, pretraining

ROOT = Path(".")
OUT = ROOT / "paper/figures/data/tiles"
SPLITS = ROOT / "data/priors/splits/syntofi"


def domain(city: str, episode: int, split: dict, tile_box: list[float]) -> tuple[list[Path], tuple[float, float]]:
    """Whole domain: flow as in the synthetic-flow generation figure, kept tiles outlined, dropped tiles hatched.

    Returns the input files and the drawn tile's south-west corner as fractions of the panel side."""
    from syntofi.eval.synthetic_flow_maps import FLOW, FLOW_NORM, load_city
    lon0, lat0, lon1, lat1 = split["domain_bbox"]
    data = load_city(city, [episode], 2 * split["tile_margin_km"] + 4 * split["tile_km"] + 2)
    latitude, longitude = data["centre"]
    to_km = Transformer.from_crs("EPSG:4326", CRS.from_proj4(
        f"+proj=aeqd +lat_0={latitude} +lon_0={longitude} +datum=WGS84 +units=m"), always_xy=True)

    def box(b):
        (x0, x1), (y0, y1) = to_km.transform([b[0], b[2]], [b[1], b[3]])
        return np.array([x0, y0, x1, y1]) / 1000

    dom = box([lon0, lat0, lon1, lat1])
    half = (dom[2] - dom[0]) / 2
    centre = (dom[:2] + dom[2:]) / 2
    fig = plt.figure(figsize=(2, 2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] - half, centre[1] + half), aspect="equal")
    ax.set_axis_off()
    values = data["flows"][0]
    level = FLOW_NORM(values).filled(0)
    order = np.argsort(values, kind="stable")
    ax.add_collection(LineCollection([data["paths"][i] for i in order], colors=FLOW(level[order]),
                                     linewidths=.1 + .8 * level[order] ** 2))
    for tile, geom in split["tile_geometry"].items():
        x0, y0, x1, y1 = box(geom)
        kept = int(tile) in split["tiles_kept"]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=not kept, facecolor="white", alpha=None,
                               hatch=None if kept else "/////", edgecolor=PALETTE.muted if kept else PALETTE.rule,
                               linewidth=.3, zorder=3))
    save_pdf(fig, OUT / "domain.pdf", transparent=True)
    plt.close(fig)
    sel = box(tile_box)
    corner = tuple(float((sel[i] - (centre[i] - half)) / (2 * half)) for i in (0, 1))
    return data["files"], corner


def main():
    from syntofi.eval.synthetic_flow_maps import title
    from syntofi.eval.turngnn_figures import CITY, EPISODE, _paths
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    roster = pretraining("syntofi")
    files = [ROSTERS]
    splits = {c: json.loads((SPLITS / f"{c}.json").read_text()) for c in roster}
    files += [SPLITS / f"{c}.json" for c in roster]
    geometry = {(s["tile_km"], s["tile_margin_km"], s["n_tiles_per_side"], s["tile_min_segments"]) for s in splits.values()}
    if len(geometry) != 1:
        raise ValueError(f"tile geometry differs across cities: {sorted(geometry)}")
    (tile_km, margin_km, per_side, min_segments), = geometry
    meta_path = _paths(CITY)[1]
    meta = json.loads(meta_path.read_text())
    if (meta["city"], meta["episode"]) != (CITY, EPISODE):
        raise ValueError(f"{meta_path}: city or demand scenario differs from turngnn_figures")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, (sel_x, sel_y) = domain(CITY, EPISODE, splits[CITY], meta["tile_box"])
    files += inputs + [meta_path]
    macros = dict(tileKm=f"{tile_km:g}", tileMarginKm=f"{margin_km:g}",
                  tileDomainKm=f"{2 * margin_km + per_side * tile_km:g}", tilePerSide=per_side,
                  tileMinSegments=min_segments, tileCity=title(CITY),
                  tileDropped=sum(len(s["tile_geometry"]) - len(s["tiles_kept"]) for s in splits.values()),
                  tileTotal=sum(len(s["tile_geometry"]) for s in splits.values()),
                  tileSelX=f"{sel_x:.4f}", tileSelY=f"{sel_y:.4f}")
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (OUT / "params.tex").write_text("% Written by syntofi.eval.tile_figures; do not edit.\n" + "\n".join(lines) + "\n")
    record = dict(**provenance(),
                      generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      macros=macros,
                      input_sha256={str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):
                                    hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))})
    (OUT / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Maps + params + provenance: {OUT}")


if __name__ == "__main__":
    main()
