"""Fine-tuning and deployment thumbnails of the framework overview figure: one real-data fine-tuning step of SynToFI.

Two stages; only `predict` runs the model:
* `predict` (CPU is enough): rebuilds the fine-tuning trainer (fold 0, init seed 0), loads that run's stored
  SynToFI weights (`data/runs/p1/<city>/models/`), draws one training step (the first weekday 08:00 training
  slot, one draw of revealed detectors) and writes the inputs and output to `CACHE` (+ meta JSON).
* `render`: draws from that cache; it also loads the checkpoint, to refuse a cache drawn from other weights and to
  read the recipe macros. Writes text-free map PDFs, `params.tex` and `provenance.json` into
  `paper/figures/data/finetune/`. Detector counts are drawn as lit segments, as the model sees them. Also draws two
  more training slots of the same day (`slot_1`, `slot_2`, counts only) for the slot stack of the framework overview
  figure. Labels and formulas are set in TikZ.

Run: python -m syntofi.eval.finetune_figures predict
     python -m syntofi.eval.finetune_figures render
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.provenance import command, git_commit

ROOT = Path(".")
OUT = ROOT / "paper/figures/data/finetune"
CACHE = ROOT / "data/figures/finetune"
CITY, FOLD, INIT, SEED, HOUR = "strasbourg_2017_core", 0, 0, 0, 8
#: Extra same-day training slots for the slot stack of the framework overview figure (hours), behind the HOUR slot.
STACK_HOURS = (14, 18)
NAME = "syntofi"            # variant name = stem of the stored weights
PRIOR = ROOT / "data/priors/syntofi_s42.pt"
#: Fine-tuning recipe of the variant syntofi (syntofi/jobs.py); `predict` refuses a checkpoint whose
#: stored hyperparameters differ on any of these.
RECIPE = dict(lr=3e-4, lr_schedule="cosine", steps=12000, val_every=250, patience=8, calendar=True, history=True,
              anchor="ratio", freeze="full")


def ckpt_path() -> Path:
    """Stored fine-tuned weights of fold FOLD, init seed INIT."""
    return ROOT / "data/runs/p1" / CITY / "models" / f"{NAME}_s{FOLD}_i{INIT}.pt"


def step_paths() -> tuple[Path, Path, Path]:
    """Cached per-segment predictions, per-detector inputs and meta JSON of the drawn step."""
    stem = CACHE / f"{CITY}_s{FOLD}_i{INIT}_seed{SEED}"
    return stem.with_suffix(".nodes.parquet"), stem.with_suffix(".sensors.parquet"), stem.with_suffix(".json")


def predict():
    """One fine-tuning step's inputs and the fine-tuned model's output; no gradient, no update."""
    import torch
    import syntofi.model.finetune as finetune
    from syntofi.model.finetune_data import FinetuneData, reveal_range

    ckpt = torch.load(ckpt_path(), map_location="cpu", weights_only=False)
    hp = dict(ckpt["hp"])
    off = {k: hp.get(k) for k, v in RECIPE.items() if hp.get(k) != v}
    if off:
        raise ValueError(f"{ckpt_path()}: hyperparameters differ from the fine-tuning recipe: {off}")
    finetune.OUT, finetune.CITY = ROOT / "data/splits" / CITY, CITY   # as finetune.main: canonical split
    data = FinetuneData(CITY, cv5=True)
    split = finetune.load_split("p1", cv5=True)
    trainer = finetune.Finetuner(data, split, FOLD, "gnn", init_seed=INIT, init_from=str(PRIOR), **hp)
    trainer.model.load_state_dict(ckpt["state_dict"])
    trainer.model.eval()

    times = pd.to_datetime(pd.Series(data.times))
    pool = [int(t) for t in trainer.pool if times[t].hour == HOUR and times[t].minute == 0 and times[t].dayofweek < 5]
    if not pool:
        raise ValueError(f"{CITY}: no weekday {HOUR}:00 training slot")
    ti = pool[0]
    train = np.asarray(trainer.owned)
    rng = np.random.default_rng(SEED)
    k = int(round(np.exp(rng.uniform(*np.log(reveal_range(len(train)))))))
    revealed = rng.choice(train, size=min(k, len(train) - 1), replace=False)
    with torch.no_grad():
        pred, scale = trainer._forward(ti, torch.tensor(revealed))
    hidden = np.setdiff1d(train, revealed)
    F, hist = data.F[ti], trainer.sens_hist[ti].cpu().numpy()
    sensors = pd.DataFrame(dict(sensor=train, node=data.sensor_node[train], flow=F[train], history=hist[train],
                                revealed=np.isin(train, revealed)))
    loss_rows = sensors[~sensors.revealed & np.isfinite(sensors.flow)]
    nodes_pred = pred.cpu().numpy()
    C = float(scale)
    meta = dict(city=CITY, fold=FOLD, init_seed=INIT, seed=SEED, slot=str(data.times[ti]), k=int(len(revealed)),
                k_range=list(reveal_range(len(train))), n_train=int(len(train)), n_hidden_labelled=int(len(loss_rows)),
                scale=C, c_hist=float(trainer.c_hist[ti]),
                loss=float(np.abs(nodes_pred[loss_rows.node] - loss_rows.flow).mean() / C),
                frame_nodes=sorted({int(data.sensor_node[i]) for role in ('train', 'val', 'test')
                                    for i in data.roles[FOLD][role]}),
                best_val_flow_nmae=float(ckpt["best_val_flow_nmae"]), checkpoint=str(ckpt_path().relative_to(ROOT)),
                checkpoint_sha256=_sha(ckpt_path()), commit=git_commit())
    nodes_path, sensors_path, meta_path = step_paths()
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(node=np.arange(len(nodes_pred)), pred=nodes_pred)).to_parquet(nodes_path, index=False)
    sensors.to_parquet(sensors_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{meta_path}: slot {meta['slot']}, k={meta['k']}/{meta['n_train']}, C={C:.1f}, loss={meta['loss']:.3f}")


def render():
    """Draw the detector-count, prediction and stack maps and write the macros and provenance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from pyproj import CRS, Transformer
    from syntofi.eval.plot_style import PALETTE, save_pdf
    from syntofi.eval.synthetic_flow_maps import FLOW, FLOW_NORM, ROAD_WIDTH, title
    from syntofi.model.finetune_data import _load_graph
    from syntofi.utils.city_paths import city_dir

    nodes_path, sensors_path, meta_path = step_paths()
    meta = json.loads(meta_path.read_text())
    if meta["checkpoint_sha256"] != _sha(ckpt_path()):
        raise ValueError(f"{ckpt_path()} changed since the step was drawn; rerun `predict`")
    pred = pd.read_parquet(nodes_path).sort_values("node").pred.to_numpy()
    sensors = pd.read_parquet(sensors_path)
    nodes, _, _ = _load_graph(CITY)
    geometry_file = city_dir(CITY, ROOT / "data/cities") / "edge_geometry.parquet"
    geometry = pd.read_parquet(geometry_file).sort_values("node_idx")
    if not np.array_equal(geometry.node_idx.to_numpy(), nodes.node_idx.to_numpy()) or len(pred) != len(nodes):
        raise ValueError(f"{CITY}: geometry, nodes and predictions disagree")
    lon0, lat0 = nodes.lon.mean(), nodes.lat.mean()
    to_km = Transformer.from_crs("EPSG:4326", CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m"), always_xy=True)
    paths = []
    for coords in geometry.geometry_lonlat:
        xy = np.asarray([list(p) for p in coords], dtype=float)
        paths.append(np.column_stack(to_km.transform(xy[:, 0], xy[:, 1])) / 1000)
    at = np.array([paths[n][len(paths[n]) // 2] for n in sensors.node])
    # Frame as in the evaluation-protocol figure: the square around all detectors of the split, 8 % slack.
    every = [paths[n][len(paths[n]) // 2] for n in meta["frame_nodes"]]
    lo, hi = np.min(every, 0), np.max(every, 0)
    centre, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.08
    # One colour maximum for counts and predictions, so dots and segments compare directly.
    peak = max(np.nanmax(sensors.flow), float(pred.max()))
    if not peak > 0:
        raise ValueError("no positive count at the drawn slot")
    width = np.array([ROAD_WIDTH.get(str(t).removesuffix("_link"), .2) * .6 for t in nodes.road_type])

    def panel():
        fig = plt.figure(figsize=(2, 2))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] - half, centre[1] + half), aspect="equal")
        ax.set_axis_off()
        ax.add_collection(LineCollection(paths, colors=PALETTE.road, linewidths=width))
        return fig, ax

    def lit(ax, nodes_lit, values, top):
        """Counted segments lit in the flow colours (as the model sees them), widened so short ones stay visible."""
        level = FLOW_NORM(values / top).filled(0)
        order = np.argsort(values, kind="stable")
        ax.add_collection(LineCollection([paths[n] for n in np.asarray(nodes_lit)[order]], colors=FLOW(level[order]),
                                         linewidths=2.2, capstyle="round", zorder=3))

    def save(fig, name):
        save_pdf(fig, OUT / f"{name}.pdf", transparent=True)
        plt.close(fig)

    OUT.mkdir(parents=True, exist_ok=True)
    labelled = np.isfinite(sensors.flow.to_numpy())
    flow = sensors.flow.to_numpy()
    node = sensors.node.to_numpy()
    fig, ax = panel(); lit(ax, node[labelled], flow[labelled], peak); save(fig, "sample")
    fig, ax = panel()
    level = FLOW_NORM(pred / peak).filled(0)
    order = np.argsort(pred, kind="stable")
    ax.add_collection(LineCollection([paths[i] for i in order], colors=FLOW(level[order]),
                                     linewidths=.08 + 1.2 * level[order] ** 3))
    save(fig, "pred")
    stack = stack_slots(meta["slot"], sensors.sensor.to_numpy())
    for i, (_, counts) in enumerate(stack, start=1):
        ok = np.isfinite(counts)
        fig, ax = panel(); lit(ax, node[ok], counts[ok], counts[ok].max()); save(fig, f"slot_{i}")

    import torch
    from syntofi.eval.turngnn_figures import _sci, _si
    from syntofi.model.finetune_data import reveal_range
    hp = torch.load(ckpt_path(), map_location="cpu", weights_only=False)["hp"]
    macros = dict(ftCity=title(CITY.removesuffix("_core").rsplit("_", 1)[0]), ftK=meta["k"], ftTrain=meta["n_train"],
                  ftMapKm=f"{2 * half:.3f}", ftSlot=pd.Timestamp(meta["slot"]).strftime("%A %H:%M"),
                  ftSteps=_si(int(hp["steps"])), ftValEvery=hp["val_every"], ftPatience=hp["patience"],
                  ftLR=_sci(float(hp["lr"])), ftSchedule=hp["lr_schedule"],
                  ftKminPct=f"{reveal_range(1000)[0] / 10:g}")
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (OUT / "params.tex").write_text("% Written by syntofi.eval.finetune_figures; do not edit.\n" + "\n".join(lines) + "\n")
    inputs = [ckpt_path(), PRIOR, nodes_path, sensors_path, meta_path, geometry_file,
              ROOT / f"data/splits/{CITY}/{CITY}_cv5_split_p1.json"]
    provenance = dict(command=command(),
                      commit=git_commit(), generator_sha256=_sha(Path(__file__)), step=meta, macros=macros,
                      normalization="count or prediction / max(largest train-sensor count, largest prediction) at the slot (the colour scale of the synthetic-flow generation figure)",
                      selection=f"fixed city {CITY}; fold {FOLD}, init seed {INIT}; first weekday {HOUR:02d}:00 training slot; one reveal draw",
                      stack_slots=[t for t, _ in stack], stack_normalization="count / largest count at that slot",
                      input_sha256={str(p.relative_to(ROOT)): _sha(p) for p in inputs})
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Maps + params + provenance: {OUT}")


def stack_slots(slot: str, train: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Training-detector counts at STACK_HOURS on the drawn slot's day; each must be a dense training slot."""
    from syntofi.model.finetune_data import FinetuneData
    data = FinetuneData(CITY, cv5=True)
    times = pd.to_datetime(pd.Series(data.times))
    day = pd.Timestamp(slot).normalize()
    out = []
    for hour in STACK_HOURS:
        hit = np.nonzero(times == day + pd.Timedelta(hours=hour))[0]
        if len(hit) != 1 or data.time_role[hit[0]] != "train" or not data.dense[hit[0]]:
            raise ValueError(f"{CITY}: {day.date()} {hour}:00 is not one dense training slot")
        out.append((str(times[hit[0]]), data.F[hit[0], train]))
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("predict", "render"))
    args = parser.parse_args()
    predict() if args.stage == "predict" else render()


if __name__ == "__main__":
    main()
