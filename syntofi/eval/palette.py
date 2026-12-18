"""Colour palette of the paper's map and plot panels.

* Edit a value here, then rerun the map generators in `syntofi/eval/*_figure(s).py`.
* One meaning per hue across the paper: `sim` = synthetic flows/pretraining, `real` = detectors/target city,
  `pred` = model estimate (Okabe–Ito hues, colour-blind safe).
* matplotlib: `from syntofi.eval.plot_style import PALETTE, cmap`.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Palette:
    # Semantic roles
    sim: str = "#0072B2"         # synthetic-flow bank, pretraining, prior
    real: str = "#E69F00"        # real detectors, counts, target city
    pred: str = "#009E73"        # model estimate on every segment
    reverse: str = "#CC79A7"     # second direction of message passing (forward uses `sim`)
    # Neutrals
    ink: str = "#262626"         # text, key lines
    muted: str = "#737373"       # secondary text, arrows
    rule: str = "#BFBFBF"        # frames, separators
    road: str = "#D4D4D4"        # background road network on maps
    land: str = "#E6E6E6"        # land, panel fills
    # Data roles in the evaluation protocol (light → dark)
    train: str = "#CCCCCC"
    val: str = "#8A8A8A"
    test: str = "#262626"
    # Sequential colour maps, low → high
    flow: tuple[str, ...] = ("#DCDCDC", "#FDD0A2", "#E6550D", "#7F0000")       # flow share / volume
    demand: tuple[str, ...] = ("#F2F6FA", "#9ECAE1", "#3182BD", "#08306B")     # O-D production/attraction


PALETTE = Palette()
