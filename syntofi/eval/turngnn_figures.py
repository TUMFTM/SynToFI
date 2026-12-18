"""TurnGNN figures (TurnGNN architecture figure, training-steps figure row 1) from the SynToFI prior and the bank.

Two stages; only `predict` runs the model:
* `predict` (CPU is enough): one pretraining step without the weight update. Same city and demand scenario as
  the synthetic-flow generation figure, the fixed tile nearest the domain centre, one draw of revealed detectors
  through the trainer's own `_draw_reveals`, one forward pass of the prior. Writes the prediction and a meta
  JSON to `CACHE`.
* `render`: draws from that cache; it also loads the checkpoint, for the architecture and to refuse a cache made
  with other weights. Writes text-free map PDFs, `params.tex` (architecture from the checkpoint, training budget
  and validation interval from the prior's run report) and `provenance.json` into `OUT`.

Run: python -m syntofi.eval.turngnn_figures predict
     python -m syntofi.eval.turngnn_figures render
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from syntofi.provenance import command, git_commit
from syntofi.utils.device import CHOICES as DEVICES, resolve_device

ROOT = Path(".")
OUT = ROOT / "paper/figures/data/turngnn"
CACHE = ROOT / "data/figures/turngnn"
PRIOR_STEM = "syntofi"
PRIOR = f"{PRIOR_STEM}_s42"
CKPT = ROOT / f"data/priors/{PRIOR}.pt"
REPORT = ROOT / f"data/priors/{PRIOR}.json"
CITY, EPISODE, HALO_KM, SEED = "paris_20km", 0, 1.0, 0


def _paths(city: str) -> tuple[Path, Path]:
    """Cached prediction (parquet) and its meta JSON for `city`."""
    return CACHE / f"{city}_ep{EPISODE}_seed{SEED}.parquet", CACHE / f"{city}_ep{EPISODE}_seed{SEED}.json"


def central_tile(split: dict) -> tuple[int, list[float]]:
    """The tile whose centre is nearest the domain centre; ties go to the lowest id."""
    from syntofi.model.tile_patch import fixed_tile_boxes
    lon0, lat0, lon1, lat1 = split["domain_bbox"]
    centre = np.array([(lon0 + lon1) / 2, (lat0 + lat1) / 2])
    dist = [(np.hypot(*((np.add(b[:2], b[2:]) / 2 - centre) * [np.cos(np.radians(centre[1])), 1])), t, b)
            for t, b in fixed_tile_boxes(split)]
    _, tile, box = min(dist)
    return tile, box


def predict(device: str):
    """One draw of revealed detectors and one forward pass of the prior on the central tile; no gradient, no update."""
    import torch
    from syntofi.config import PretrainConfig
    from syntofi.model.pretrain import Pretrainer

    cfg = PretrainConfig(roster="syntofi", scope="tile", tile_km=4.0,
                       tile_margin_km=HALO_KM, device=device, seed=SEED)
    trainer = Pretrainer(cfg, cities=[], val_cities=[CITY])
    trainer.setup_for_eval(torch.load(CKPT, map_location="cpu", weights_only=False))
    ctx = trainer.ctx[CITY]
    if EPISODE not in ctx.train_eps:
        raise ValueError(f"episode {EPISODE} is not a training demand scenario of {CITY}")
    tile, box = central_tile(ctx.split)
    patch, = [p for p in ctx.patches_eval if p["tile_id"] == tile]
    rng = np.random.default_rng(SEED)
    frac = float(np.exp(copy.deepcopy(rng).uniform(*np.log(cfg.reveal_frac_range))))
    revealed = trainer._draw_reveals(ctx, rng)
    with torch.no_grad():
        pred, nodes = trainer._forward_patch(ctx, EPISODE, patch, revealed)
    nodes = nodes.cpu().numpy()
    frame = pd.DataFrame(dict(node_idx=nodes, scored=patch["scored_local"].numpy(),
                              revealed=revealed.cpu().numpy()[nodes],
                              share=ctx.share[EPISODE].cpu().numpy()[nodes], pred=pred.cpu().numpy()))
    loss_mask = frame.scored & ~frame.revealed
    meta = dict(city=CITY, episode=EPISODE, seed=SEED, tile=tile, tile_box=box, halo_km=HALO_KM,
                reveal_frac=frac, reveal_frac_range=list(cfg.reveal_frac_range),
                n_revealed_city=int(revealed.sum()), n_scored_city=ctx.n_scored,
                n_patch=len(frame), n_revealed_patch=int(frame.revealed.sum()), n_loss=int(loss_mask.sum()),
                l1=float((frame.pred - frame.share)[loss_mask].abs().mean()),
                checkpoint=str(CKPT.relative_to(ROOT)), checkpoint_sha256=_sha(CKPT),
                commit=git_commit(), device=device)
    CACHE.mkdir(parents=True, exist_ok=True)
    pred_path, meta_path = _paths(CITY)
    frame.to_parquet(pred_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{pred_path}: {meta['n_patch']} segments, f={frac:.4f}, L1={meta['l1']:.4f}")



def recipe_defaults() -> dict:
    """Weight decay and learning-rate schedule of pretraining: the config defaults (the launch command sets neither)."""
    from syntofi.config import PretrainConfig
    return {"weight_decay": PretrainConfig().impute_weight_decay, "schedule": "cosine"}


def render():
    """Draw the revealed, predicted and target maps and write the macros and provenance."""
    import matplotlib.pyplot as plt
    import torch
    from matplotlib.collections import LineCollection
    from pyproj import CRS, Transformer
    from syntofi.eval.plot_style import PALETTE, save_pdf
    from syntofi.eval.synthetic_flow_maps import FLOW, FLOW_NORM, load_city, title

    pred_path, meta_path = _paths(CITY)
    meta, frame = json.loads(meta_path.read_text()), pd.read_parquet(pred_path)
    if meta["checkpoint_sha256"] != _sha(CKPT):
        raise ValueError(f"{CKPT} changed since the prediction was made; rerun `predict`")
    # Central tile + halo reach ~5 km from the centre; 12 km leaves slack for the degree-based halo.
    city = load_city(CITY, [EPISODE], 12)
    latitude, longitude = city["centre"]
    to_km = Transformer.from_crs("EPSG:4326", CRS.from_proj4(
        f"+proj=aeqd +lat_0={latitude} +lon_0={longitude} +datum=WGS84 +units=m"), always_xy=True)
    x0, y0, x1, y1 = (np.array(to_km.transform(*meta["tile_box"][:2]) + to_km.transform(*meta["tile_box"][2:])) / 1000)
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 + meta["halo_km"]
    index = {n: i for i, n in enumerate(city["index"])}
    missing = set(frame.node_idx) - set(index)
    if missing:
        raise ValueError(f"{len(missing)} patch segments fall outside the loaded crop")
    rows = frame.node_idx.map(index).to_numpy()
    # Same scale as the synthetic-flow generation figure: divide by the largest synthetic value in the shown patch.
    # Share is flow / a per-scenario constant, so share / max share = flow / max flow.
    peak = frame.share.max()
    if not peak > 0:
        raise ValueError("patch has no positive synthetic share")

    def draw(name: str, keep: np.ndarray, values: np.ndarray, base: float = .15):
        """All roads faint; `keep` segments coloured and widened as in the bank figure, largest on top."""
        fig = plt.figure(figsize=(2, 2))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(cx - half, cx + half), ylim=(cy - half, cy + half), aspect="equal")
        ax.set_axis_off()
        ax.add_collection(LineCollection(city["paths"], colors=PALETTE.road, linewidths=.15))
        level = FLOW_NORM(values[keep] / peak).filled(0)
        order = np.argsort(values[keep], kind="stable")
        ax.add_collection(LineCollection([city["paths"][i] for i in rows[keep][order]], colors=FLOW(level[order]),
                                         linewidths=base + 1.1 * level[order] ** 2))
        save_pdf(fig, OUT / f"{name}.pdf", transparent=True)
        plt.close(fig)

    OUT.mkdir(parents=True, exist_ok=True)
    every = np.ones(len(frame), dtype=bool)
    draw("reveal", frame.revealed.to_numpy(), frame.share.to_numpy(), base=1.)
    draw("pred", every, frame.pred.to_numpy())
    draw("target", (frame.scored & ~frame.revealed).to_numpy(), frame.share.to_numpy())

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    arch, state = ckpt["arch"], ckpt["state_dict"]
    n_params = sum(v.numel() for v in state.values())
    report = json.loads(REPORT.read_text())
    launch = launch_flags()
    steps = [0] + [c["step"] for c in report["curve"]]
    val_every = {b - a for a, b in zip(steps, steps[1:])}
    if len(val_every) != 1 or val_every != {int(launch["--val-every"][0])}:
        raise ValueError(f"{REPORT}: validation cadence {sorted(val_every)} disagrees with the launch command")
    if report["steps_requested"] != int(launch["--steps"][0]) or arch["num_layers"] != int(launch["--layers"][0]):
        raise ValueError(f"{REPORT} / {CKPT}: steps or depth disagree with the launch command")
    lo, hi = (float(v) for v in launch["--reveal-range"])
    if [lo, hi] != meta["reveal_frac_range"]:
        raise ValueError("prediction used a different reveal range than the launch command")
    if "--lr-schedule" in launch or "--weight-decay" in launch:
        raise ValueError("launch command overrides schedule or weight decay; read them from the command")
    defaults = recipe_defaults()
    val_eps = sorted({u["episode"] for u in report["val_units"]})
    seeds = sorted(int(m) for m in launch["seeds"])
    macros = dict(turngnnCity=title(CITY), turngnnEpisode=EPISODE + 1,
                  turngnnLayers=arch["num_layers"], turngnnHidden=arch["hidden_dim"],
                  turngnnSteps=_si(report["steps_requested"]), turngnnValEvery=_si(val_every.pop()),
                  turngnnPatience=launch["--patience"][0],
                  turngnnValEpisodes=f"{val_eps[0] + 1}--{val_eps[-1] + 1}", turngnnTrainEpisodes=f"1--{val_eps[0]}",
                  turngnnValKs=", ".join(f"{100 * k:g}" for k in sorted({u["k"] for u in report["val_units"]})),
                  turngnnRevealLo=f"{100 * lo:g}", turngnnRevealHi=f"{100 * hi:g}", turngnnTrainCities=len(report["cities"]),
                  turngnnTileKm=f"{x1 - x0:.0f}", turngnnHaloKm=f"{meta['halo_km']:g}", turngnnPatchKm=f"{2 * half:.0f}",
                  turngnnLR=_sci(float(launch["--lr"][0])), turngnnWD=_sci(defaults["weight_decay"]),
                  turngnnSchedule=defaults["schedule"], turngnnSeeds=", ".join(map(str, seeds)),
                  turngnnDropout=f"{arch['dropout']:g}", turngnnScorerWidth=state["encoder.convs.0.att_fwd.p_src.weight"].shape[0],
                  turngnnParams=f"{n_params / 1e6:.1f}~million")
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (OUT / "params.tex").write_text("% Written by syntofi.eval.turngnn_figures; do not edit.\n" + "\n".join(lines) + "\n")
    inputs = [CKPT, REPORT, pred_path, meta_path, *city["files"]]
    provenance = dict(command=command(),
                      commit=git_commit(), generator_sha256=_sha(Path(__file__)), prediction=meta,
                      flow_scale=[.001, 1], normalization="value / largest synthetic share in the shown patch (= flow / max flow)",
                      selection="city and episode of the synthetic-flow generation figure; fixed tile nearest the domain centre; one reveal draw",
                      recipe_defaults=defaults,
                      input_sha256={str(p.relative_to(ROOT)): _sha(p) for p in inputs})
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Maps + params + provenance: {OUT}")


def launch_flags() -> dict:
    """The prior's pretraining command (`syntofi.jobs`), as {flag: [values]} plus its seeds."""
    import shlex
    from syntofi.jobs import prior_lines
    commands = [line for line in prior_lines() if f"--step-name {PRIOR_STEM}_s" in line]
    if not commands:
        raise ValueError(f"syntofi.jobs: no pretraining command for {PRIOR_STEM}")
    tokens = shlex.split(next(c for c in commands if f"--step-name {PRIOR} " in c + " "))
    flags, key = {}, None
    for t in tokens[tokens.index("-m") + 2:]:
        if t.startswith("--"):
            key = t
            flags[key] = []
        elif key is not None:
            flags[key].append(t)
    flags["seeds"] = [shlex.split(c)[shlex.split(c).index("--seed") + 1] for c in commands]
    return flags


def _sci(x: float) -> str:
    """LaTeX scientific notation with one significant digit, e.g. 3e-4 -> 3\\times10^{-4}."""
    mantissa, exponent = f"{x:.0e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def _si(n: int) -> str:
    """A step count as the prose writes it: 3000000 → '3~million', 50000 → '50\\,000'."""
    if n >= 10**6:
        if n % 10**6:
            raise ValueError(f"{n} is not a whole number of millions")
        return f"{n // 10**6}~million"
    return f"{n:,}".replace(",", "\\,")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("predict", "render"))
    parser.add_argument("--device", default="auto", choices=DEVICES)
    args = parser.parse_args()
    predict(resolve_device(args.device)) if args.stage == "predict" else render()


if __name__ == "__main__":
    main()
