"""Check that the real-data fine-tuning runs were not cut short by their step limit (a training-budget check).

* Rule: no trained variant reaches its step limit in more than 2 of the 15 cells (5 folds x 3 seeds) of a city, or
  in more than 1 of the 5 folds of a one-seed sub-study level. A hit = the best-validation checkpoint is the last
  allowed step (`hp.steps`), i.e. the weights were still improving when training stopped.
* Reads every `train_<variant>.json` under the real-data run roots (`ROOTS`); one group = one record (city x variant x
  level). Skipped: the learning-rate selection runs (`stage1/`), Bern and Taipei (reserved hold-out
  pair, not reported), zero-shot variants (0 steps) and records without a validation curve (never trained past step 0).
* Writes `data/reports/step_ceiling.json` and the manuscript macros `paper/figures/data/step_ceiling/params.tex`.
* Run: `python -m syntofi.eval.step_ceiling`
"""
import json
from pathlib import Path
from syntofi.eval.paper_report import TOPOLOGY_UNSEEN_EVERYWHERE as SEALED

RUNS = ("p1", "b1", "p1_days", "p1_cov", "p1_retune")
ROOTS = tuple(f"data/runs/{r}" for r in RUNS)
OUT = Path("data/reports/step_ceiling.json")
PARAMS = Path("paper/figures/data/step_ceiling/params.tex")


def allowed_hits(n_cells: int) -> int:
    """Hits a group may have: 2 of 15 cells (main, spatial-block and re-tuned runs), 1 in a one-seed sub-study level
    (5 folds, fewer where a coverage level leaves a fold without enough training detectors)."""
    return 2 if n_cells >= 15 else 1


def audit(path: Path) -> dict | None:
    """Step-limit hits of one training record; None for a variant that does not train (0 steps or no curve)."""
    rec = json.loads(path.read_text())
    steps = int(rec["hp"]["steps"])                              # stored as a string in the records
    curves = rec["curve_per_cell"]
    if not steps or not any(curves.values()):
        return None
    best = {cell: min(c, key=lambda r: r["val_nmae"])["step"] for cell, c in curves.items() if c}
    hits = sorted(cell for cell, s in best.items() if s >= steps)
    return {"record": str(path), "steps": steps, "cells": len(best), "hits": len(hits), "hit_cells": hits,
            "admissible": len(hits) <= allowed_hits(len(best))}


def main() -> None:
    # Bern and Taipei (reserved hold-out pair, not reported) are skipped.
    rows = [r for root in ROOTS for p in sorted(Path(root).rglob("train_*.json"))
            if "stage1" not in p.parts and not set(p.parts) & set(SEALED) and (r := audit(p))]
    if not rows:
        raise ValueError(f"no training records under {ROOTS}")
    failed = [r for r in rows if not r["admissible"]]
    OUT.write_text(json.dumps({"groups": len(rows), "cells": sum(r["cells"] for r in rows),
                               "hit_cells": sum(r["hits"] for r in rows), "failed": failed, "rows": rows}, indent=1) + "\n")
    PARAMS.parent.mkdir(parents=True, exist_ok=True)
    m = {"ceilGroups": len(rows), "ceilCells": sum(r["cells"] for r in rows), "ceilHits": sum(r["hits"] for r in rows),
         "ceilFailed": len(failed)}
    PARAMS.write_text("% Written by syntofi.eval.step_ceiling; do not edit.\n"
                      + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    print(m)
    for r in failed:
        print("INADMISSIBLE", r["record"], f"{r['hits']}/{r['cells']}")


if __name__ == "__main__":
    main()
