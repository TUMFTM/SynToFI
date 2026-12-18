"""Study-area maps: where the prior is pretrained on synthetic flows and where it is evaluated.

Writes text-free map PDFs, `params.tex` and `provenance.json` into `paper/figures/data/study_area/`:
* `world.pdf`: Equal Earth land (Natural Earth 50 m, `data/basemap/`) with the pretraining cities, the paper's UTD19
  cities and the two LargeST districts. The Europe panel's extent is outlined.
* `europe.pdf`: the same sites on a Lambert azimuthal equal-area map of the European evaluation sites.
A site is the OSM domain centre (pretraining cities, LargeST) or the median detector position (UTD19).

    python -m syntofi.eval.study_area_figure
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from pyproj import Transformer

from syntofi.eval.paper_report import TOPOLOGY_UNSEEN_EVERYWHERE as SEALED
from syntofi.eval.plot_style import PALETTE, save_pdf
from syntofi.provenance import provenance
from syntofi.utils.city_paths import city_dir
from syntofi.utils.rosters import ROSTERS, pretraining

ROOT = Path(".")
OUT = ROOT / "paper/figures/data/study_area"
ROSTER = ROOT / "configs/paper_roster.json"
PEMS = ("san_diego_2019_pems", "bay_area_2019_pems")
EQUAL_EARTH = "+proj=eqearth +datum=WGS84 +units=km"
LAEA_EUROPE = "+proj=laea +lat_0=52 +lon_0=10 +x_0=4321000 +y_0=3210000 +ellps=GRS80 +units=km"  # EPSG:3035 in km
EUROPE_LON, EUROPE_PAD_KM, COLOCATED_KM = (-25, 45), 150, 30
LAND = ROOT / "data/basemap/ne_50m_land/ne_50m_land.shp"
# kind: (colour, marker, size, z-order). Pretraining dots on top, so an evaluation site with a pretraining twin
# reads as a dot inside its marker.
STYLE = {"bank": (PALETTE.sim, "o", 12, 7), "largest": (PALETTE.real, "s", 50, 4), "utd19": (PALETTE.real, "^", 62, 5)}


def land() -> "gpd.GeoDataFrame":
    """Natural Earth 50 m land (public domain) without Antarctica, WGS84. Fetch once:
    curl -L https://naciscdn.org/naturalearth/50m/physical/ne_50m_land.zip | bsdtar -xC data/basemap/ne_50m_land"""
    import geopandas as gpd
    if not LAND.exists():
        raise FileNotFoundError(f"{LAND}: fetch Natural Earth 50 m land (see land.__doc__)")
    return gpd.read_file(LAND).clip_by_rect(-180, -60, 180, 90).to_frame("geometry")


def sites() -> tuple[dict[str, dict[str, tuple[float, float]]], list[Path]]:
    """(lat, lon) per site, grouped by kind, and the files they were read from."""
    roster = json.loads(ROSTER.read_text())
    out, files = {"bank": {}, "utd19": {}, "largest": {}}, [ROSTERS, ROSTER]
    for c in pretraining("syntofi"):
        qc = city_dir(c) / "qc.json"
        out["bank"][c] = tuple(json.loads(qc.read_text())["centre"])
        files.append(qc)
    for c in (c for c in roster["utd19"] if c not in SEALED):
        path = city_dir(c) / "detectors.parquet"
        det = pd.read_parquet(path, columns=["lat", "long"])
        out["utd19"][c] = (det["lat"].median(), det["long"].median())
        files.append(path)
    for c in PEMS:
        qc = city_dir(c) / "qc.json"
        out["largest"][c] = tuple(json.loads(qc.read_text())["centre"])
        files.append(qc)
    return out, files


def projected(groups, crs: str) -> dict[str, np.ndarray]:
    to = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return {k: np.array([to.transform(lon, lat) for lat, lon in v.values()]).reshape(-1, 2) for k, v in groups.items()}


def in_bank(groups, km: float = COLOCATED_KM) -> int:
    """Evaluation sites with a bank city within `km`: the bank holds their OSM roads and synthetic flows, never counts."""
    from pyproj import Geod
    geod = Geod(ellps="WGS84")
    bank = list(groups["bank"].values())
    return sum(any(geod.inv(lon, lat, blon, blat)[2] / 1000 < km for blat, blon in bank)
               for k, v in groups.items() if k != "bank" for lat, lon in v.values())


def europe_extent(groups) -> np.ndarray:
    """[x0, y0, x1, y1] in km (LAEA Europe): the European evaluation sites plus a pad."""
    ev = {k: {c: p for c, p in v.items() if EUROPE_LON[0] <= p[1] <= EUROPE_LON[1] and p[0] > 30}
          for k, v in groups.items() if k != "bank"}
    xy = np.vstack(list(projected(ev, LAEA_EUROPE).values()))
    return np.r_[xy.min(0) - EUROPE_PAD_KM, xy.max(0) + EUROPE_PAD_KM]


def draw(ax, land, xy) -> None:
    """Evaluation markers white-edged; bank dots white-edged on top; LargeST squares hollow so a UTD19 city under them shows."""
    ax.set_axis_off()
    land.plot(ax=ax, color=PALETTE.land, linewidth=0)
    for kind, pts in xy.items():
        colour, marker, size, z = STYLE[kind]
        if kind == "largest":
            ax.scatter(pts[:, 0], pts[:, 1], s=size, marker=marker, facecolors="none", edgecolors=colour, linewidths=1, zorder=z)
        else:
            ax.scatter(pts[:, 0], pts[:, 1], s=size, color=colour, marker=marker,
                       linewidths=.3, edgecolors="white", zorder=z)


def world(groups, box: np.ndarray) -> None:
    base = land().to_crs(EQUAL_EARTH)
    x0, y0, x1, y1 = base.total_bounds
    fig = plt.figure(figsize=(4, 4 * (y1 - y0) / (x1 - x0)))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    draw(ax, base, projected(groups, EQUAL_EARTH))
    # Europe panel outline: the EPSG:3035 box's edges, densified, in Equal Earth
    t = np.linspace(0, 1, 50)
    bx, by = np.r_[box[0] + (box[2] - box[0]) * t, np.full(50, box[2]), box[2] - (box[2] - box[0]) * t, np.full(50, box[0])], \
        np.r_[np.full(50, box[1]), box[1] + (box[3] - box[1]) * t, np.full(50, box[3]), box[3] - (box[3] - box[1]) * t]
    ex, ey = Transformer.from_crs(LAEA_EUROPE, EQUAL_EARTH, always_xy=True).transform(bx, by)
    ax.plot(ex, ey, color=PALETTE.ink, linewidth=.5, zorder=6)
    save_pdf(fig, OUT / "world.pdf", transparent=True)
    plt.close(fig)


def europe(groups, box: np.ndarray) -> None:
    base = land().to_crs(LAEA_EUROPE)
    x0, y0, x1, y1 = box
    fig = plt.figure(figsize=(2.4, 2.4 * (y1 - y0) / (x1 - x0)))  # same marker scale as world at .36 vs .6 width
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    draw(ax, base, projected(groups, LAEA_EUROPE))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=PALETTE.ink, linewidth=1, zorder=6))
    save_pdf(fig, OUT / "europe.pdf", transparent=True)
    plt.close(fig)


def main():
    groups, files = sites()
    OUT.mkdir(parents=True, exist_ok=True)
    box = europe_extent(groups)
    world(groups, box)
    europe(groups, box)
    files.append(LAND)
    macros = dict(studyBankCities=len(groups["bank"]), studyUtdCities=len(groups["utd19"]),
                  studyUtdRuleCities=len(json.loads(ROSTER.read_text())["utd19"]),
                  studyEvalSites=sum(len(v) for k, v in groups.items() if k != "bank"),
                  studyEvalInBank=in_bank(groups), studyInBankKm=COLOCATED_KM)
    (OUT / "params.tex").write_text("% Written by syntofi.eval.study_area_figure; do not edit.\n"
                                    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    (OUT / "provenance.json").write_text(json.dumps(dict(
        provenance(), macros=macros,
        input_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}),
        indent=2) + "\n")
    print(f"Maps + params + provenance: {OUT}")


if __name__ == "__main__":
    main()
