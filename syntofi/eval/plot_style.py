"""Shared figure style: colours from `syntofi/eval/palette.py` for matplotlib.

* `cmap("flow")` / `cmap("demand")` — sequential colour maps; `PALETTE.<role>` — single colours.
* `save_pdf(fig, path)` — `savefig` without a creation date, so figure files carry no timestamp.
"""
from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap

from syntofi.eval.palette import PALETTE

MAPS = ("flow", "demand")


def cmap(name: str) -> LinearSegmentedColormap:
    if name not in MAPS:
        raise KeyError(f"{name!r}: palette colour maps are {MAPS}")
    return LinearSegmentedColormap.from_list(name, getattr(PALETTE, name))


def save_pdf(fig, path, **kw):
    """Save without a creation date, so the file carries no timestamp."""
    fig.savefig(path, metadata={"CreationDate": None}, **kw)

