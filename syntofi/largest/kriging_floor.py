"""Ordinary kriging, the classical spatial baseline of the LargeST comparison.

* Run (step 8 of `scripts/largest/README.md`, via `scripts/largest/report.sh`):
      python -m syntofi.largest.kriging_floor --district sd
      python -m syntofi.largest.kriging_floor --district gba
* Reads the district's cell sets and `panel_nodes.parquet`; writes `<eval>/preds/preds_okriging_<tag>.{parquet,json}`
  (columns `cell_uid`, `y_pred`, `y_true_seen`), so `syntofi.eval.largest_report` scores it on the same
  cells as every other method. It lives in this package because it needs the LargeST detector coordinates.

For each test time step, every held-out detector's flow is predicted by **ordinary kriging** over the
observed detectors' flows at that time step — the textbook spatial-interpolation baseline that a learned
kriging model should beat. It uses space only, no time.

Two things make it cheap despite thousands of test time steps per cell set:
* **Kriging weights depend only on geometry** — on the detector coordinates and the variogram, not on
  the flow values. The observed/held-out split is fixed within a cell set, so the kriging system is
  solved **once** per cell set and every time step is one matrix multiply.
* the **variogram is fitted once per cell set**, not per time step.

No test information enters the fit: the variogram, the gap-fill means and everything else see only the
cell set's **observed** detectors in the slots **before its test window**; a reading of 0 counts as
missing (KITS's convention). A gap in an observed detector at a test slot is filled with that
detector's pre-test mean. The exponential model is fitted to lags up to half the largest detector
distance, bins weighted by their pair count; the fit raises unless it converges with the range inside
its bounds; a flat variogram is kept as pure nugget (kriging = mean of the observed detectors) and logged.
"""
from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist, pdist, squareform

from syntofi.graph.geometry import local_xy
from syntofi.largest import panel as P
from syntofi.provenance import provenance
from syntofi.utils.city_paths import city_dir
from syntofi.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)

#: district -> (city, Caltrans district, frozen cell sets)
DISTRICTS = {"sd": ("san_diego_2019_pems", 11, Path("data/runs/largest_sd")),
             "gba": ("bay_area_2019_pems", 4, Path("data/runs/largest_gba"))}
N_VARIOGRAM_SLOTS = 200          #: timesteps sampled to build the empirical variogram
N_VARIOGRAM_BINS = 15


def node_coords(city: str, district: int) -> pd.DataFrame:
    """node_idx → local-metre (x, y), the centroid of the stations collapsed into that node."""
    meta = P.stations(district)
    sid = meta.set_index(meta["ID"].astype(int))
    nodes = pd.read_parquet(city_dir(city) / "nodes.parquet")
    lat, lon = [], []
    for row in nodes["stations"]:
        sub = sid.loc[[int(s) for s in str(row).split(",")]]
        lat.append(float(sub["Lat"].mean()))
        lon.append(float(sub["Lng"].mean()))
    lat0 = float(np.radians(np.mean(lat)))
    x, y = local_xy(np.array(lat), np.array(lon), lat0)
    return pd.DataFrame({"node_idx": nodes["node_idx"].to_numpy(), "x": x, "y": y})


def _exp_variogram(h: np.ndarray, nugget: float, psill: float, rng: float) -> np.ndarray:
    """Exponential model γ(h) = nugget + psill·(1 − exp(−h/rng)), partial sill ≥ 0; γ(0)=0 handled by caller."""
    return nugget + psill * (1.0 - np.exp(-h / rng))


def fit_variogram(X: np.ndarray, Z: np.ndarray) -> tuple[float, float, float]:
    """Fit an exponential variogram from the observed field. `Z` is (n_sensors, n_sample_slots)."""
    d = pdist(X)                                       # pairwise distances, condensed
    # semivariance per pair, averaged over the sampled slots (pairs where both are finite)
    iu = np.triu_indices(len(X), k=1)
    semis = []
    for k in range(Z.shape[1]):
        z = Z[:, k]
        semis.append(0.5 * (z[iu[0]] - z[iu[1]]) ** 2)
    gamma = np.nanmean(np.column_stack(semis), axis=1)
    ok = np.isfinite(gamma) & np.isfinite(d)
    d, gamma = d[ok], gamma[ok]
    # textbook lag rules: lags up to half the largest pair distance, bins weighted by their pair count
    near = d <= d.max() / 2
    d, gamma = d[near], gamma[near]
    bins = np.linspace(0, d.max(), N_VARIOGRAM_BINS + 1)
    idx = np.clip(np.digitize(d, bins) - 1, 0, N_VARIOGRAM_BINS - 1)
    used = [b for b in range(N_VARIOGRAM_BINS) if (idx == b).any()]
    bh = np.array([d[idx == b].mean() for b in used])
    bg = np.array([gamma[idx == b].mean() for b in used])
    w = np.sqrt([(idx == b).sum() for b in used])

    var0, rng0 = float(np.nanvar(Z)), float(bh.mean())
    lo, hi = np.array([0.0, 0.0, 1.0]), np.array([var0 * 2 + 1, var0 * 5 + 1, bh.max() * 5])
    res = least_squares(lambda p: w * (_exp_variogram(bh, *p) - bg), x0=[0.0, var0, rng0], bounds=(lo, hi))
    nugget, psill, rng = res.x
    if not res.success:
        raise ValueError(f"variogram fit failed: {res.message}")
    if psill <= 1e-6 * var0:                 # flat empirical variogram: pure nugget, OK = mean of the observed sensors
        logger.warning("variogram: pure nugget (%.1f), no spatial correlation in the observed field", nugget)
        return float(nugget), 0.0, 1.0
    if not lo[2] < rng < hi[2]:
        raise ValueError(f"variogram range {rng:.0f} m at its bound [{lo[2]:.0f}, {hi[2]:.0f}]")
    logger.info("variogram: nugget=%.1f psill=%.1f range=%.0f m (from %d bins)", nugget, psill, rng, len(bh))
    return float(nugget), float(psill), float(rng)


def ok_weights(Xo: np.ndarray, Xh: np.ndarray, vp: tuple[float, float, float]) -> np.ndarray:
    """Ordinary-Kriging weight matrix W (n_obs × n_held), geometry-only. z_h = Wᵀ z_o."""
    n = len(Xo)
    Goo = _exp_variogram(squareform(pdist(Xo)), *vp)
    np.fill_diagonal(Goo, 0.0)
    Goh = _exp_variogram(cdist(Xo, Xh), *vp)
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = Goo
    A[:n, n] = 1.0
    A[n, :n] = 1.0
    B = np.vstack([Goh, np.ones((1, len(Xh)))])
    W = np.linalg.solve(A, B)[:n]                      # drop the Lagrange multiplier row
    return W


def run_tag(tag: str, coords: pd.DataFrame, flows: pd.DataFrame, cells_dir: Path) -> dict:
    out = cells_dir / "preds"
    cells = pd.read_parquet(cells_dir / f"cellset_{tag}.parquet")
    held = np.sort(cells["node_idx"].unique())
    observed = np.setdiff1d(flows.columns.to_numpy(), held)
    flows = flows.where(flows != 0)                          # 0 = missing, as in KITS
    pre = flows.iloc[:int(cells["t_idx"].min())]             # slots before the test window

    # A sensor that never reports carries no information and would poison the whole kriging (its NaN
    # propagates through the matmul to every prediction), so drop the all-NaN observed sensors first.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN sensors are handled next, not swallowed
        obs_mean = np.nanmean(pre[observed].to_numpy(np.float64), axis=0)
    keep = np.isfinite(obs_mean)
    if not keep.all():
        logger.info("%s: dropping %d observed sensors that never report", tag, int((~keep).sum()))
    observed, obs_mean = observed[keep], obs_mean[keep]

    cxy = coords.set_index("node_idx")
    Xo = cxy.loc[observed, ["x", "y"]].to_numpy()
    Xh = cxy.loc[held, ["x", "y"]].to_numpy()
    slots = np.linspace(0, len(pre) - 1, N_VARIOGRAM_SLOTS, dtype=int)
    vp = fit_variogram(Xo, pre.iloc[slots][observed].to_numpy(np.float64).T)
    W = ok_weights(Xo, Xh, vp)                          # solved ONCE for this split

    t_idx = np.sort(cells["t_idx"].unique())
    Zo = flows.iloc[t_idx][observed].to_numpy(np.float64)      # (n_slots, n_obs)
    Zo = np.where(np.isnan(Zo), obs_mean[None, :], Zo)        # fill gaps with each sensor's pre-test mean
    Zh = Zo @ W                                               # (n_slots, n_held)

    pred = pd.DataFrame(Zh, index=t_idx, columns=held).stack().rename("y_pred").reset_index()
    pred.columns = ["t_idx", "node_idx", "y_pred"]
    m = cells.merge(pred, on=["t_idx", "node_idx"], how="left", validate="1:1")
    if m["y_pred"].isna().any():
        raise ValueError(f"{tag}: {int(m['y_pred'].isna().sum())} cells got no OK prediction")
    m["y_true_seen"] = m["y_true"]
    m[["cell_uid", "y_pred", "y_true_seen"]].to_parquet(out / f"preds_okriging_{tag}.parquet", index=False)

    side = {"arm": "okriging", "canonical_arm": "okriging", "model_kind": "classical",
            "pretrained": False, "cellset": f"cellset_{tag}.parquet", "n_cells": int(len(m)),
            "best_val_flow_nmae": None, "seed": int(cells["seed"].iloc[0]),
            **provenance(), "variogram": dict(zip(("nugget", "psill", "range_m"), vp)),
            "fence": "observed sensors x slots before the test window"}
    (out / f"preds_okriging_{tag}.json").write_text(json.dumps(side, indent=2))
    nmae = float(np.abs(m["y_pred"] - m["y_true"]).sum() / m["y_true"].sum())
    logger.info("%s: %d obs → %d held, %d slots | flow-nMAE %.4f", tag, len(observed), len(held),
                len(t_idx), nmae)
    return {"tag": tag, "flow_nmae": round(nmae, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--district", choices=sorted(DISTRICTS), required=True)
    ap.add_argument("--tags", nargs="*", default=None, help="default: every cellset_*.parquet")
    args = ap.parse_args()
    city, district, cells_dir = DISTRICTS[args.district]
    (cells_dir / "preds").mkdir(parents=True, exist_ok=True)

    coords = node_coords(city, district)
    flows = pd.read_parquet(city_dir(city) / "panel_nodes.parquet").reset_index(drop=True)
    tags = args.tags or sorted(p.stem.replace("cellset_", "") for p in cells_dir.glob("cellset_*.parquet"))

    rows = [run_tag(t, coords, flows, cells_dir) for t in tags]
    logger.info("okriging floor done: %d tags | mean flow-nMAE %.4f",
                len(rows), float(np.mean([r["flow_nmae"] for r in rows])))


if __name__ == "__main__":
    setup_logging("kriging_floor")
    main()
