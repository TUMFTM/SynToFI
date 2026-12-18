"""Estimated vs observed flow of SynToFI on held-out detectors (UTD19 panel of the flow scatter figure).

* Rows: predictions of `syntofi` with every training detector revealed (`syntofi.eval.fullk.kfull_preds`), all folds
  and seeds, pooled over the paper's UTD19 cities.
* Image: text-free 2-D histogram (log colour) on square axes from 0 to the 99.9th percentile of observed and estimated
  flow; points beyond the limit are counted in the macros, not drawn.
* Macros: pooled R^2 and MAE (veh/h), median, minimum and maximum per-city R^2, the share of observations above
  HIGH veh/h that are under-estimated, and the share of points beyond the axis limit.
* Writes `paper/figures/data/flow_scatter/{utd19.png,params.tex,provenance.json}`.

    python -m syntofi.eval.flow_scatter
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from syntofi.eval.fullk import kfull_preds
from syntofi.eval.plot_style import save_pdf
from syntofi.eval.paper_report import TOPOLOGY_UNSEEN_EVERYWHERE as SEALED, UTD19_ROOT
from syntofi.provenance import provenance

ROSTER = Path("configs/paper_roster.json")
OUT = Path("paper/figures/data/flow_scatter")
VARIANT = "syntofi"
BINS, CLIP_Q, HIGH = 220, 99.9, 1500.0     # HIGH: observed veh/h above which under-estimation is counted
CMAP = LinearSegmentedColormap.from_list("palSim", ["#E6F1F8", "#0072B2", "#00263D"])


def city_rows(d: Path) -> pd.DataFrame:
    df = kfull_preds(d, VARIANT)
    if df.empty:
        raise ValueError(f"{d}: no full-reveal rows for {VARIANT}")
    return pd.DataFrame({"y": df["y_true"].to_numpy(float), "yhat": df["y_pred"].to_numpy(float)})


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    return 1.0 - float(((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def stats(df: pd.DataFrame) -> dict:
    y, yhat = df["y"].to_numpy(), df["yhat"].to_numpy()
    high = y > HIGH
    return {"r2": r2(y, yhat), "mae": float(np.abs(yhat - y).mean()), "nmae": float(np.abs(yhat - y).sum() / y.sum()),
            "n": int(len(y)), "high_under": float((yhat[high] < y[high]).mean())}


def panel(df: pd.DataFrame, lim: float, path: Path) -> float:
    """Text-free square density image over [0, lim]^2; returns the share of points outside it."""
    inside = (df["y"] <= lim) & (df["yhat"] <= lim)
    h, _, _ = np.histogram2d(df.loc[inside, "y"], df.loc[inside, "yhat"], bins=BINS, range=[[0, lim], [0, lim]])
    fig = plt.figure(figsize=(3, 3), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.ma.masked_equal(h.T, 0), origin="lower", extent=[0, lim, 0, lim], cmap=CMAP,
              norm=LogNorm(vmin=1, vmax=h.max()), interpolation="nearest", aspect="auto")
    ax.set_xlim(0, lim), ax.set_ylim(0, lim), ax.axis("off")
    save_pdf(fig, path, dpi=300, transparent=True)
    plt.close(fig)
    return float(1 - inside.mean())


def main() -> None:
    roster = [c for c in json.loads(ROSTER.read_text())["utd19"] if c not in SEALED]
    per_city = {c: city_rows(UTD19_ROOT / c) for c in roster}
    utd = pd.concat(per_city.values(), ignore_index=True)
    lim = float(np.ceil(np.percentile(np.r_[utd["y"], utd["yhat"]], CLIP_Q) / 500) * 500)
    OUT.mkdir(parents=True, exist_ok=True)
    outside = panel(utd, lim, OUT / "utd19.png")
    su = stats(utd)
    city_r2 = {c: r2(d["y"].to_numpy(), d["yhat"].to_numpy()) for c, d in per_city.items()}
    macros = {"scatLim": f"{lim:.0f}", "scatUtdRsq": f"{su['r2']:.2f}", "scatUtdMae": f"{su['mae']:.0f}",
              "scatUtdCityRsqMed": f"{np.median(list(city_r2.values())):.2f}",
              "scatUtdCityRsqMin": f"{min(city_r2.values()):.2f}", "scatUtdCityRsqMax": f"{max(city_r2.values()):.2f}",
              "scatUtdN": str(len(roster)), "scatOutsidePct": f"{100 * outside:.1f}",
              "scatHigh": f"{HIGH:,.0f}".replace(",", "\\,"), "scatUtdHighUnder": f"{100 * su['high_under']:.0f}"}
    (OUT / "params.tex").write_text("% Written by syntofi.eval.flow_scatter; do not edit.\n"
                                    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    (OUT / "provenance.json").write_text(json.dumps(
        {"variant": VARIANT, "cities": roster, "utd19": su, "city_r2": city_r2, "outside_share": outside,
         "provenance": provenance()}, indent=1) + "\n")
    print(json.dumps({"utd19": su, "macros": macros}, indent=1))


if __name__ == "__main__":
    main()
