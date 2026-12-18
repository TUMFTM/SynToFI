"""Sub-studies on real data: detector coverage and number of training days (new-city figure, coverage appendix).

* Reads the sub-study runs (`<UTD19 root>_cov`, `<UTD19 root>_days`) and the main
  runs as level "all"; scores each at full reveal (every training detector revealed, `syntofi.eval.fullk`), 5 folds
  x 1 optimisation seed (init seed 0). Descriptive, no pass/fail.
* A fold whose training never ran a validation check (`val` = inf: with 2-3 training detectors no step can hide two
  labels, so the weights stay at their start) is dropped for every variant of that city-level, so comparisons stay
  paired; a level without a trained fold is absent. Both are listed in the report.
* Writes `data/reports/paper_p1_substudy_sums.parquet` (error and truth sums per axis, city, level, variant, fold and
  timestamp; every number here derives from them) and `data/reports/paper_p1_substudy.json` (summary + provenance).
* Run: `python -m syntofi.eval.substudy_report`
"""
import json
import math
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from syntofi.provenance import provenance
from syntofi.eval.fullk import kfull_preds
from syntofi.eval.paper_report import UTD19_ROOT, nmae, summary

OUT = Path("data/reports/paper_p1_substudy.json")
SUMS = OUT.with_name("paper_p1_substudy_sums.parquet")
#: axis -> (directory suffix, level-directory prefix)
AXES = {"coverage": ("cov", "c"), "days": ("days", "d")}
CLAIM, SCRATCH = "syntofi", "turngnn"
ARMS = (CLAIM, SCRATCH, "xgboost", "historical_profile")


def level_of(name: str, prefix: str) -> float:
    """`c0p1` -> 0.1 (% of segments), `d14` -> 14 (days)."""
    return float(name.removeprefix(prefix).replace("p", "."))


def run_dirs(axis: str) -> dict[tuple[str, float], Path]:
    """(city, level) -> run directory."""
    suffix, prefix = AXES[axis]
    out = {(c.name, level_of(d.name, prefix)): d
           for c in sorted(Path(f"{UTD19_ROOT}_{suffix}").iterdir()) for d in sorted(c.iterdir())}
    return out


def cell_sums(d: Path, arm: str) -> pd.DataFrame:
    """Full-reveal error and truth sums per (fold, timestamp) of one variant in one run directory (init seed 0)."""
    df = kfull_preds(d, arm).query("init_seed == 0")
    df = df.assign(err=(df["y_pred"] - df["y_true"]).abs())
    return df.groupby(["seed", "time"])[["err", "y_true"]].sum().reset_index().rename(columns={"seed": "fold"})


def untrained_folds(d: Path) -> set[int]:
    """Folds (init seed 0) in which any trained variant of run directory `d` never ran a validation check."""
    bad = set()
    for path in sorted(d.glob("train_*.json")):
        for cell in json.loads(path.read_text())["val_by_cell"]:
            if cell["init_seed"] == 0 and not math.isfinite(cell["val"]):
                bad.add(int(cell["fold"]))
    return bad


def axis_sums(axis: str) -> tuple[pd.DataFrame, list[str]]:
    """Error and truth sums of every (city, level, variant) on one axis, and the untrained folds."""
    dirs, parts, untrained = run_dirs(axis), [], []
    cities = sorted({c for c, _ in dirs})
    full = {c: UTD19_ROOT / c for c in cities}
    for (city, level), d in [*dirs.items(), *(((c, float("inf")), p) for c, p in full.items())]:
        bad = untrained_folds(d) if level != float("inf") else set()
        if bad:
            untrained.append(f"{city} {d.name} folds {sorted(bad)}")
        if bad >= set(range(5)):
            continue
        for arm in ARMS:
            sums = cell_sums(d, arm)
            parts.append(sums[~sums["fold"].isin(bad)].assign(axis=axis, city=city, level=level, arm=arm))
    return pd.concat(parts, ignore_index=True), untrained


def unit_wilcoxon(sums: pd.DataFrame) -> float:
    """Paired Wilcoxon test of TurnGNN minus SynToFI error over (fold, timestamp) units of one city-level."""
    w = sums.pivot_table(index=["fold", "time"], columns="arm", values="err")
    return float(wilcoxon(w[SCRATCH] - w[CLAIM]).pvalue)


def readout(sums: pd.DataFrame, untrained: list[str]) -> dict:
    """Per level: median flow-nMAE, degradation relative to "all", and the prior gain G over the UTD19 cities."""
    t = nmae(sums, ["city", "level", "arm"]).unstack("arm")
    utd = t
    g = utd[SCRATCH] - utd[CLAIM]                                    # prior gain G, positive = the prior helps
    g_all = g.xs(float("inf"), level="level")
    rel = utd / utd.xs(float("inf"), level="level").reindex(utd.index, level="city").values - 1
    out = {"untrained": untrained}
    for level in sorted(t.index.get_level_values("level").unique()):
        u = utd.xs(level, level="level")
        key = "all" if level == float("inf") else f"{level:g}"
        gl = g.xs(level, level="level")
        out[key] = {"cities": sorted(u.index), "nmae_median": u.median().round(5).to_dict(),
                    "rel_degradation_median": rel.xs(level, level="level").median().round(4).to_dict(),
                    "G": summary(gl), "G_minus_G_all": summary(gl - g_all[gl.index]),
                    "xgb_minus_claim": summary((u["xgboost"] - u[CLAIM]).dropna()),
                    "wilcoxon_p": {c: round(unit_wilcoxon(sums[(sums.city == c) & (sums.level == level)]), 6)
                                   for c in u.index}}
    return out


def main():
    parts, report = [], {"metric": "pooled flow-nMAE at k_full, init seed 0"}
    for axis in AXES:
        sums, untrained = axis_sums(axis)
        parts.append(sums)
        report[axis] = readout(sums, untrained)
        print(axis, {k: (v["G"]["wins"], v["G"]["n"], round(v["G"]["median_delta"], 4))
                     for k, v in report[axis].items() if k != "untrained"})
    pd.concat(parts, ignore_index=True).to_parquet(SUMS)
    report["provenance"] = provenance()
    OUT.write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
