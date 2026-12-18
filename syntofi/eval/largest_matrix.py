"""The LargeST benchmark as two tables (method x hold-out ratio alpha), one per district.

* Reads the per-district reports of `syntofi.eval.largest_report`; writes `data/reports/largest_matrix.json`,
  which `syntofi.eval.results_figures` turns into the LargeST panel of the results figure.
* Recomputes nothing: it pivots the mean flow-nMAE per (variant, alpha) and lists missing cells.
* SD and GBA stay separate tables: different districts, detectors and graphs, so their errors are not pooled.
* alpha follows KITS: the fraction of detectors held out (unobserved); higher is sparser and harder.
* Run: `python -m syntofi.eval.largest_matrix --markdown`
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from syntofi.provenance import provenance

logger = logging.getLogger(__name__)

#: district -> its `largest_report` output, scored with the SynToFI prior.
REPORTS = {
    "SD (District 11)": Path("data/runs/largest_sd/largest_sd_report.json"),
    "GBA (District 4)": Path("data/runs/largest_gba/largest_gba_report.json"),
}
OUT = Path("data/reports/largest_matrix.json")
ALPHAS = (0.25, 0.50, 0.75, 0.90)
#: the prior behind `ours_full`; `results_figures` accepts the LargeST panel only for this prior.
PRIOR = "syntofi"

#: display row -> arm name in the report. `ours_full` (SynToFI on the full road graph) is the main
#: comparison; `ours_freeway` restricts the graph to freeways. KITS runs on its routing graph.
ROWS = {
    "**ours** (full graph)": "ours_full",
    "SynToFI (freeway subgraph)": "ours_freeway",
    "KITS (routing)": "kits",
    "IGNNK (best of its two)": "ignnk_best",
    "okriging": "okriging",
}


def district_table(path: Path) -> dict[str, dict[float, float | None]]:
    """{display row: {alpha: mean flow-nMAE}} for one district. Missing cells stay None."""
    if not path.is_file():
        raise FileNotFoundError(f"missing benchmark report: {path}")
    by_key = {(r["arm"], round(r["alpha"], 2)): r["flow_nmae_mean"]
              for r in json.loads(path.read_text())["summary"]}
    return {label: {a: by_key.get((arm, a)) for a in ALPHAS} for label, arm in ROWS.items()}


def build() -> dict:
    """Both tables, the gaps, and the stamp."""
    tables = {name: district_table(p) for name, p in REPORTS.items()}
    gaps = [f"{d} · {row} · α={a}" for d, t in tables.items()
            for row, cells in t.items() for a, v in cells.items() if v is None]
    return {
        "prior": PRIOR,
        "metric": "pooled flow-nMAE (≡ KITS masked MRE), mean over 3 seeds; lower is better",
        "alpha": "fraction of sensors held out UNOBSERVED — higher is sparser and harder",
        "alphas": list(ALPHAS),
        "tables": {d: {r: {str(a): v for a, v in c.items()} for r, c in t.items()}
                   for d, t in tables.items()},
        "gaps": gaps,
        "n_cells": len(REPORTS) * len(ROWS) * len(ALPHAS),
        "n_gaps": len(gaps),
        "provenance": provenance(),
    }


def as_markdown(report: dict) -> str:
    """The two tables, best-in-column bolded, blanks for gaps."""
    out = []
    for district, table in report["tables"].items():
        out.append(f"**{district}** — pooled flow-nMAE, mean of 3 seeds, lower is better.\n")
        out.append("| method | " + " | ".join(f"α={a:.2f}" for a in report["alphas"]) + " | mean |")
        out.append("|---" * (len(report["alphas"]) + 2) + "|")
        best = {a: min((c[str(a)] for c in table.values() if c[str(a)] is not None), default=None)
                for a in report["alphas"]}
        for row, cells in table.items():
            rendered = []
            for a in report["alphas"]:
                v = cells[str(a)]
                rendered.append("" if v is None else
                                (f"**{v:.4f}**" if v == best[a] else f"{v:.4f}"))
            vals = [cells[str(a)] for a in report["alphas"] if cells[str(a)] is not None]
            # a mean over a partial row would rank a method on the easy cells it happens to have
            mean = f"{sum(vals)/len(vals):.4f}" if len(vals) == len(report["alphas"]) else "—"
            out.append(f"| {row} | " + " | ".join(rendered) + f" | {mean} |")
        out.append("")
    out.append("mean is over all four α and is shown only for a complete row — averaging a partial "
               "row would rank a method on whichever cells it happens to have.")
    out.append("Compare down a column, never across the two tables.")
    return "\n".join(out)


def main() -> None:
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("largest_matrix")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", action="store_true", help="print the tables, don't just write JSON")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    report = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    logger.info("LargeST matrix -> %s (%d cells, %d gaps)", args.out, report["n_cells"], report["n_gaps"])
    if args.markdown:
        print()
        print(as_markdown(report))
        print(f"\ngaps: {'; '.join(report['gaps']) or 'none'}")


if __name__ == "__main__":
    main()
