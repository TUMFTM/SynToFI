"""How UTD19 detectors become segment labels: matching counts, one worked example, example maps.

* Reads the stored match (`match_table.parquet`), the link recovery (`link_bearing_deg`), the cross-section
  grouping (`syntofi.utd19.cross_section.build_cross_sections`, recomputed from disk) and every paper city's `qc.json`.
* Writes text-free map PDFs (match, cross-sections), `params.tex` (`dm*` macros of the detector-matching text in
  the data section) and `provenance.json` into `paper/figures/data/detector_mapping/`. The maps are the panels of
  the detector-matching figure.
* Directed segments are drawn offset to the right of their OSM centreline, because OSM often maps both
  directions of a road on one line; the offset is display only.

    python -m syntofi.eval.detector_mapping_figure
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
from matplotlib.patches import Circle, FancyArrowPatch

from syntofi.eval.plot_style import PALETTE, save_pdf
from syntofi.provenance import command, git_commit
from syntofi.utils.city_paths import city_dir, display_name
# Bern and Taipei (reserved hold-out pair, not reported): not counted
from syntofi.eval.paper_report import TOPOLOGY_UNSEEN_EVERYWHERE as SEALED

ROOT = Path(".")
OUT = ROOT / "paper/figures/data/detector_mapping"
ROSTER = ROOT / "configs/paper_roster.json"
OFFSET_M, MATCH_HALF_M, XSEC_HALF_M = 2.5, 30.0, 45.0
# Real detector data in `real`; accepted geometry in `ink`, rejected or discarded in `muted`.
GREY, INK, MUTED, REAL = PALETTE.road, PALETTE.ink, PALETTE.muted, PALETTE.real


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(city: str) -> dict:
    """Local metric geometry (m, centred later), directed edges, detectors with their cross-section."""
    from syntofi.utd19.cross_section import build_cross_sections
    root = city_dir(city, ROOT / "data/cities")
    nodes = pd.read_csv(root / "graph_nodes.csv").sort_values("node_idx")
    geometry = pd.read_parquet(root / "edge_geometry.parquet").sort_values("node_idx")
    if not np.array_equal(geometry.node_idx.to_numpy(), nodes.node_idx.to_numpy()):
        raise ValueError(f"{city}: geometry and node IDs disagree")
    match = pd.read_parquet(root / "match_table.parquet").astype({"detid": str})
    code = json.loads((root / "qc.json").read_text())["city"]
    links = pd.read_parquet(ROOT / f"data/reports/link_recovery/link_recovery_{code}.parquet").astype({"detid": str})
    xsec = build_cross_sections(city).astype({"detid": str})
    det = xsec.merge(match[["detid", "lat", "long", "status"]], on="detid", how="left", validate="1:1")
    det = det.merge(links[["detid", "link_bearing_deg", "direction_safe"]], on="detid", how="left", validate="1:1")
    if det[["lat", "long"]].isna().any().any():
        raise ValueError(f"{city}: cross-section detectors missing from match_table")
    files = [root / n for n in ("graph_nodes.csv", "edge_geometry.parquet", "match_table.parquet", "timeseries.parquet",
                                "model_dataset.parquet", "qc.json")]
    files.append(ROOT / f"data/reports/link_recovery/link_recovery_{code}.parquet")
    return dict(nodes=nodes, paths_ll=list(geometry.geometry_lonlat), det=det, match=match, root=root, files=files)


def to_m(lonlat: np.ndarray, centre: tuple[float, float]) -> np.ndarray:
    lat0, lon0 = centre
    k = np.cos(np.radians(lat0)) * 111_320.0
    return np.column_stack([(lonlat[:, 0] - lon0) * k, (lonlat[:, 1] - lat0) * 110_540.0])


def offset_right(xy: np.ndarray, d: float) -> np.ndarray:
    """Shift a polyline to the right of its chord (right-hand traffic), display only."""
    v = xy[-1] - xy[0]
    n = np.hypot(*v)
    return xy if n == 0 else xy + d * np.array([v[1], -v[0]]) / n


def perp(p: np.ndarray, xy: np.ndarray) -> float:
    """Perpendicular point-to-polyline distance (m)."""
    best = np.inf
    for a, b in zip(xy[:-1], xy[1:]):
        ab = b - a
        t = 0.0 if not ab.any() else np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
        best = min(best, np.hypot(*(p - a - t * ab)))
    return best


def panel(half: float):
    fig = plt.figure(figsize=(2, 2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal")
    ax.set_axis_off()
    return fig, ax


def draw_edges(ax, paths: list[np.ndarray], half: float, centre=(0.0, 0.0), colour=GREY, width=.9, styles=None):
    """Directed segments, offset right; one arrowhead at the visible point nearest the panel centre."""
    c0 = np.asarray(centre)
    for i, xy in enumerate(paths):
        if not ((np.abs(xy - c0) < half * 1.4).all(axis=1)).any():
            continue
        c, w, ls = (styles or {}).get(i, (colour, width, "-"))
        o = offset_right(xy, OFFSET_M)
        ax.plot(o[:, 0], o[:, 1], color=c, lw=w, ls=ls, solid_capstyle="round")
        dense = np.concatenate([np.linspace(a, b, 20, endpoint=False) for a, b in zip(o[:-1], o[1:])])
        j = int(np.argmin(np.hypot(*(dense - c0).T)))
        seg = next(k for k in range(len(o) - 1) if j < 20 * (k + 1))
        u = (o[seg + 1] - o[seg]) / max(np.hypot(*(o[seg + 1] - o[seg])), 1e-9)
        ax.add_patch(FancyArrowPatch(dense[j] - u * half * .06, dense[j] + u * half * .06, arrowstyle="-|>",
                                     mutation_scale=7 + 2 * w, color=c, lw=w, zorder=3))


def main():
    from syntofi.utd19.cross_section import CrossSectionConfig
    from syntofi.utd19.detector_edge_match import EdgeMatchConfig
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--city", default="zurich_2015_core")
    parser.add_argument("--xsec", default="48932939-48932971-0#0", help="an exact, measured cross-section")
    args = parser.parse_args()
    data = load(args.city)
    det, nodes = data["det"], data["nodes"]
    xs = det[det.xsec_id == args.xsec]
    if xs.empty or not (xs.coverage == "exact").all() or not xs.total_measured.all() or len(xs) < 2:
        raise ValueError(f"{args.xsec}: not an exact, measured cross-section with two or more detectors")
    focus = xs.sort_values("detid").iloc[0]
    centre = (float(focus.lat), float(focus.long))
    paths = [to_m(np.asarray([list(p) for p in c], dtype=float), centre) for c in data["paths_ll"]]
    edge_idx = {e: i for i, e in enumerate(nodes.osm_edge_id.astype(str))}
    match_cfg = EdgeMatchConfig()
    p = np.zeros(2)

    # (a) candidates within r, chosen by direction
    chosen = edge_idx[str(focus.edge_id)]
    cands = [i for i, xy in enumerate(paths) if perp(p, xy) <= match_cfg.cand_radius_m]
    bearing = nodes.chord_bearing_deg.to_numpy()
    diff = lambda i: abs((bearing[i] - focus.link_bearing_deg + 180) % 360 - 180)
    rejected = [i for i in cands if i != chosen and diff(i) > match_cfg.angle_max_deg]
    if chosen not in cands or not rejected:
        raise ValueError(f"{focus.detid}: example needs the chosen edge and a direction-rejected candidate within r")
    styles = {chosen: (INK, 2.0, "-"), **{i: (MUTED, 1.4, (0, (2.5, 1.5))) for i in rejected}}
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = panel(MATCH_HALF_M)
    draw_edges(ax, paths, MATCH_HALF_M, styles=styles)
    ax.add_patch(Circle((0, 0), match_cfg.cand_radius_m, fill=False, ec=MUTED, lw=.6, ls=(0, (2, 2))))
    t = np.radians(focus.link_bearing_deg)
    ax.add_patch(FancyArrowPatch((0, 0), (9 * np.sin(t), 9 * np.cos(t)), arrowstyle="-|>", mutation_scale=8,
                                 color=REAL, lw=1.2, zorder=4))
    ax.scatter([0], [0], s=22, c=REAL, edgecolors=INK, linewidths=.5, zorder=5)
    save_pdf(fig, OUT / "match.pdf", transparent=True)
    plt.close(fig)

    # (b) cross-sections around the example: exact kept, under/over discarded
    centre_b = xs[["lat", "long"]].mean().to_numpy()
    shift = to_m(centre_b[::-1][None, :], centre)[0]
    fig, ax = panel(XSEC_HALF_M)
    ax.set(xlim=(shift[0] - XSEC_HALF_M, shift[0] + XSEC_HALF_M), ylim=(shift[1] - XSEC_HALF_M, shift[1] + XSEC_HALF_M))
    draw_edges(ax, paths, XSEC_HALF_M, centre=shift)
    colour = {"exact": REAL, "under": MUTED, "over": MUTED}
    near = det[np.hypot(*to_m(det[["long", "lat"]].to_numpy(float), centre).T - shift[:, None]) < XSEC_HALF_M * 1.2]
    for xid, g in near.groupby("xsec_id"):
        xy = to_m(g[["long", "lat"]].to_numpy(float), centre)
        kept = bool(g.total_measured.iloc[0])
        if len(xy) > 1:
            ax.plot(xy[:, 0], xy[:, 1], color=REAL if kept else MUTED, lw=.8, alpha=.7)
        ax.scatter(xy[:, 0], xy[:, 1], s=30, c=REAL if kept else colour[g.coverage.iloc[0]],
                   marker="o" if kept else "X", edgecolors="white", linewidths=.4, zorder=4)
    save_pdf(fig, OUT / "xsec.pdf", transparent=True)
    plt.close(fig)

    # (c) worked label at one dense weekday 08:00 slot of the example edge
    ts = pd.read_parquet(data["root"] / "timeseries.parquet", columns=["detid", "time", "flow"]).astype({"detid": str})
    ts = ts[ts.detid.isin(xs.detid)]
    md = pd.read_parquet(data["root"] / "model_dataset.parquet", columns=["edge_id", "time", "edge_total"])
    md = md[md.edge_id.astype(str) == str(focus.edge_id)]
    wide = ts.pivot_table(index="time", columns="detid", values="flow").dropna()
    times = pd.to_datetime(wide.index)
    pick = wide[(times.hour == 8) & (times.minute == 0) & (times.dayofweek < 5)]
    pick = pick[pick.index.isin(md.time)]
    if pick.empty:
        raise ValueError(f"{args.xsec}: no weekday 08:00 slot with every lane and a label")
    t0 = pick.index[0]
    q = pick.loc[t0, sorted(xs.detid)]
    lanes = xs.set_index("detid").loc[sorted(xs.detid), "lanes"]
    convention = json.loads((data["root"] / "qc.json").read_text())["flow_convention"]
    vol = q * lanes if convention == "per_lane" else q
    label = float(md.set_index("time").loc[t0, "edge_total"])
    if not np.isclose(vol.sum(), label, rtol=1e-3):
        raise ValueError(f"{args.xsec} at {t0}: lane sum {vol.sum():.1f} differs from edge_total {label:.1f}")

    # (d) counts over the paper cities
    roster = [c for c in json.loads(ROSTER.read_text())["utd19"] if c not in SEALED]
    qc_files = [city_dir(c, ROOT / "data/cities") / "qc.json" for c in roster]
    qc = [json.loads(p.read_text()) for p in qc_files]
    tot = lambda k: sum(int(d[k]) for d in qc)
    xcfg = CrossSectionConfig()
    fmt = lambda n: f"{n:,}".replace(",", "\\,")
    macros = dict(dmCity=display_name(args.city), dmR=f"{match_cfg.cand_radius_m:g}",
                  dmTheta=f"{match_cfg.angle_max_deg:g}", dmCluster=f"{xcfg.cluster_max_sep_m:g}",
                  dmOffset=f"{OFFSET_M:g}", dmMatchKm=f"{2 * MATCH_HALF_M / 1000:g}", dmXsecKm=f"{2 * XSEC_HALF_M / 1000:g}",
                  dmRFrac=f"{match_cfg.cand_radius_m / (2 * MATCH_HALF_M):.4f}",
                  dmQa=f"{vol.iloc[0]:.0f}", dmQb=f"{vol.iloc[1]:.0f}", dmLabel=f"{label:.0f}", dmLanes=len(xs),
                  dmSlot=pd.Timestamp(t0).strftime("%A %H:%M"),
                  dmCities=len(roster), dmDetectors=fmt(tot("n_detectors")), dmMatched=fmt(tot("n_snapped")),
                  dmDirection=fmt(tot("n_detectors_agg_in")), dmMeasured=fmt(tot("n_detectors_measured")),
                  dmXsec=fmt(tot("n_cross_sections")), dmXsecExact=fmt(tot("n_xsec_exact")),
                  dmXsecUnder=fmt(tot("n_xsec_under_discarded")), dmXsecOver=fmt(tot("n_xsec_over")),
                  dmEdges=fmt(tot("n_monitored_edges")),
                  **{f"dmFrac{k}": f"{tot(v) / tot('n_detectors'):.4f}" for k, v in
                     (("Matched", "n_snapped"), ("Direction", "n_detectors_agg_in"), ("Measured", "n_detectors_measured"))})
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (OUT / "params.tex").write_text("% Written by syntofi.eval.detector_mapping_figure; do not edit.\n" + "\n".join(lines) + "\n")
    files = sorted(set(data["files"] + qc_files + [ROSTER]))
    provenance = dict(command=command(), commit=git_commit(),
                      generator_sha256=_sha(Path(__file__)), example=dict(city=args.city, xsec=args.xsec, detector=focus.detid,
                      chosen_edge=str(focus.edge_id), rejected_edges=[str(nodes.osm_edge_id.iloc[i]) for i in rejected],
                      slot=str(t0), lane_volumes=[float(v) for v in vol], edge_total=label, flow_convention=convention),
                      macros=macros, input_sha256={str(p.relative_to(ROOT)): _sha(p) for p in files})
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Maps + params + provenance: {OUT}")


if __name__ == "__main__":
    main()
