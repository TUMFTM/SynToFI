"""Attention heads and GATv2 (the comparison at the end of the TurnGNN architecture section).

* Compares three priors, each with 3 seeds: TurnGNN with 1 head (the method), TurnGNN with 4 heads, and GATv2 with
  4 heads on directed edges.
* Metric: the best validation error on held-out synthetic demand scenarios (`best_heldout_val_share_nmae` in each
  prior's `data/priors/<name>_s<seed>.json`), and the peak GPU memory of the run.
* Writes `paper/figures/data/attention_table/params.tex`.

    python -m syntofi.eval.attention_table
"""
import json
import statistics
from pathlib import Path

PRIORS = Path("data/priors")
OUT = Path("paper/figures/data/attention_table")
SEEDS = (42, 43, 44)
RUNS = {"turn": "syntofi", "turn4": "syntofi_4heads", "gat": "gatv2_4heads"}


def summary(name: str) -> dict:
    """Mean validation error and peak memory over the three seeds of one prior."""
    recs = [json.loads((PRIORS / f"{name}_s{s}.json").read_text()) for s in SEEDS]
    return {"mean": statistics.mean(r["best_heldout_val_share_nmae"] for r in recs),
            "vram": max(r["peak_vram_gib"] for r in recs)}


def macros(r: dict) -> dict:
    return {"attnTurnMean": f"{r['turn']['mean']:.3f}", "attnGatMean": f"{r['gat']['mean']:.3f}",
            "attnTurnFourMean": f"{r['turn4']['mean']:.3f}",
            "attnTurnFourVsGat": f"{r['gat']['mean'] - r['turn4']['mean']:.3f}",
            "attnTurnFourVramRatio": f"{r['turn4']['vram'] / r['turn']['vram']:.1f}",
            "attnVramRatio": f"{r['gat']['vram'] / r['turn']['vram']:.1f}",
            "attnGatVsTurnFourVram": f"{r['gat']['vram'] / r['turn4']['vram']:.1f}"}


def main() -> None:
    m = macros({key: summary(name) for key, name in RUNS.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "params.tex").write_text("% Written by syntofi.eval.attention_table; do not edit.\n"
                                    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    print(m)


if __name__ == "__main__":
    main()
