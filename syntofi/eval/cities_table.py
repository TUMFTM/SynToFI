"""City table of the data section: labelled detectors, graph segments, coverage, days and slot length per city.

* Rows: the paper's UTD19 cities (`configs/paper_roster.json`) on the pinned paper splits
  (`checksums/splits_p1.json`, sha256-verified), then the two LargeST districts on the KITS protocol.
* Counts use the fine-tuning loaders (`finetune_data._load_graph`, `_load_labels`, `_time_roles`), so a
  row is what the models train on. UTD19 counts must equal the roster census, or the run fails.
* LargeST is split by time step (KITS 7/1/2), not by day: its train / val / test columns are step counts of
  the persisted KITS state divided by slots per day.
* Writes `paper/figures/data/cities/{cities.tex,params.tex,provenance.json}`.

    python -m syntofi.eval.cities_table
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.provenance import provenance
from syntofi.model.finetune_data import _load_graph, _load_labels, _time_roles, dense_slots, usable_days
from syntofi.utils.city_paths import city_dir, dataset, display_name
# Bern and Taipei (reserved hold-out pair, not reported): not in the table
from syntofi.eval.paper_report import TOPOLOGY_UNSEEN_EVERYWHERE as SEALED

ROOT = Path(".")
OUT = ROOT / "paper/figures/data/cities"
ROSTER = ROOT / "configs/paper_roster.json"
SPLITS = ROOT / "checksums/splits_p1.json"
ROLES = ("train", "val", "test")
#: LargeST district -> (city, KITS state dir). The KITS split is the same for every mask seed.
KITS = {"largest_sd": ("san_diego_2019_pems", ROOT / "data/runs/largest_sd/kits_state"),
        "largest_gba": ("bay_area_2019_pems", ROOT / "data/runs/largest_gba/kits_state")}
NAMES = {"san": "San Diego (D11)", "bay": "Bay Area (D4, part)"}



def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display(city: str) -> str:
    return NAMES.get(city.split("_")[0], display_name(city))


def fmt_pct(pct: float) -> str:
    """One decimal from 1 %, two below (LargeST coverage is below 1 %); decided after rounding, so 0.999 -> 1.0."""
    return f"{pct:.1f}" if round(pct, 2) >= 1 else f"{pct:.2f}"


def coverage_pct(detectors: int, segments: int) -> str:
    """Detectors per segment, in percent."""
    if segments <= 0:
        raise ValueError(f"segments={segments}: coverage undefined")
    return fmt_pct(100 * detectors / segments)


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "\\,")


def slot_minutes(times: np.ndarray) -> int:
    """The modal step between label timestamps, as `FinetuneData` sizes its slot-of-week."""
    step = pd.to_datetime(pd.Series(times)).diff().dt.total_seconds().mode()
    return int(round(float(step.iloc[0]) / 60))


def role_days(times: np.ndarray, F: np.ndarray, city: str) -> dict[str, int]:
    """Calendar days per period: the chronological train/val/test split over usable days."""
    role, _ = _time_roles(times, dense_slots(F), city)
    day = pd.to_datetime(pd.Series(times)).dt.normalize()
    return {r: int(day[role == r].nunique()) for r in ROLES}


def pinned_splits() -> dict[str, Path]:
    """{city: paper split file}, after checking every pinned file against its sha256 in checksums/splits_p1.json."""
    pins = json.loads(SPLITS.read_text())["files"]
    for rel, sha in pins.items():
        if _sha(ROOT / rel) != sha:
            raise ValueError(f"{rel}: sha256 differs from the pin in {SPLITS}; these splits differ from "
                             "the paper's, so the table would not describe the paper's evaluation")
    return {Path(rel).name.removesuffix("_cv5_split_p1.json"): ROOT / rel
            for rel in pins if rel.endswith("_cv5_split_p1.json")}


def check_split(split: dict, sensors: np.ndarray, times: np.ndarray, F: np.ndarray, city: str) -> None:
    """The pinned split must describe the same detectors and periods the loaders give now."""
    if set(split["folds"]["test_fold_of_sensor"]) != set(sensors.astype(str)):
        raise ValueError(f"{city}: pinned split detectors differ from model_dataset")
    role, _ = _time_roles(times, dense_slots(F), city)
    period = dict(zip(times, role))
    for r in ("val", "test"):
        if {period[t] for t in split[f"{r}_times"]} != {r}:
            raise ValueError(f"{city}: pinned {r}_times fall outside the {r} days the loaders derive")


def p1_row(city: str, split_path: Path) -> dict:
    nodes, _, _ = _load_graph(city)
    times, sensors, F = _load_labels(city, dataset(city).id_col)
    check_split(json.loads(split_path.read_text()), sensors, times, F, city)
    days = role_days(times, F, city)
    usable = usable_days(times, F)
    if sum(days.values()) != usable:
        raise ValueError(f"{city}: periods {days} do not add up to {usable} usable days")
    return dict(city=city, detectors=int(len(sensors)), segments=int(len(nodes)), usable_days=usable,
                days={r: str(n) for r, n in days.items()}, slot_min=slot_minutes(times),
                first_date=long_date(times[0]),
                last_date=long_date(times[-1]))


def kits_row(key: str) -> tuple[dict, list[Path]]:
    city, state_dir = KITS[key]
    nodes, _, _ = _load_graph(city)
    times, sensors, F = _load_labels(city, "osm_edge_id")
    states = sorted(state_dir.glob("*.npz"))
    if not states:
        raise FileNotFoundError(f"{state_dir}: no KITS state")
    counts = {tuple(len(np.load(p, allow_pickle=True)[f"{r}_steps"]) for r in ROLES) for p in states}
    if len(counts) != 1:
        raise ValueError(f"{state_dir}: KITS states disagree on the time split: {counts}")
    slot = slot_minutes(times)
    per_day = 24 * 60 / slot
    days = {r: f"{n / per_day:.1f}" for r, n in zip(ROLES, counts.pop())}
    qc_path = city_dir(city, ROOT / "data/cities") / "qc_pems.json"
    qc = json.loads(qc_path.read_text())
    return dict(city=city, detectors=int(len(sensors)), segments=int(len(nodes)),
                stations=int(qc["n_stations_total"]), widened=int(qc["n_stations_widened"]),
                direction_fallback=int(qc["n_stations_dir_ref_fallback"]),
                usable_days=usable_days(times, F), days=days, slot_min=slot), [*states, qc_path]


def check_census(rows: list[dict]) -> None:
    census = {r["city"]: r for r in json.loads(ROSTER.read_text())["census"]}
    for r in rows:
        saved = census[r["city"]]
        if (saved["sensors"], saved["usable_days"]) != (r["detectors"], r["usable_days"]):
            raise ValueError(f"{r['city']}: {r['detectors']} detectors / {r['usable_days']} days, roster census "
                             f"{saved['sensors']} / {saved['usable_days']}; rerun syntofi.eval.paper_roster --check")


def tex_row(name: str, r: dict) -> str:
    cells = [name, thousands(r["detectors"]), thousands(r["segments"]), coverage_pct(r["detectors"], r["segments"]),
             str(r["usable_days"]), *(r["days"][k] for k in ROLES), str(r["slot_min"])]
    return " & ".join(cells) + r" \\"


def summary_rows(utd: list[dict]) -> list[str]:
    det, seg = (sum(r[k] for r in utd) for k in ("detectors", "segments"))
    med = lambda f: float(np.median([f(r) for r in utd]))
    total = ["Total", thousands(det), thousands(seg), coverage_pct(det, seg), "", "", "", "", ""]
    median = ["Median", thousands(round(med(lambda r: r["detectors"]))), thousands(round(med(lambda r: r["segments"]))),
              fmt_pct(med(lambda r: 100 * r["detectors"] / r["segments"])), f"{med(lambda r: r['usable_days']):g}",
              *(f"{med(lambda r, k=k: int(r['days'][k])):g}" for k in ROLES), f"{med(lambda r: r['slot_min']):g}"]
    return [" & ".join(total) + r" \\", " & ".join(median) + r" \\"]


def table_tex(utd: list[dict], largest: list[dict]) -> str:
    group = lambda text: rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{text}}}}} \\"
    lines = [r"% Written by syntofi.eval.cities_table; do not edit.",
             r"\begin{table}[!tbp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Evaluation cities. Detectors: labelled segments. Segments: nodes of the city's dual graph. "
             r"Coverage: detectors per segment. Days: usable days (Section~\ref{sec:utd19}) and their chronological "
             r"train\,/\,validation\,/\,test split.}",
             r"\label{tab:cities}",
             r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r"City & Detectors & Segments & Cov.\ (\%) & Days & Train & Val & Test & Slot (min) \\", r"\midrule",
             group(rf"\utd{{}} ({len(utd)} cities)"),
             *(tex_row(display(r["city"]), r) for r in utd), r"\addlinespace", *summary_rows(utd), r"\midrule",
             group(r"LargeST, KITS protocol\textsuperscript{a}"),
             *(tex_row(display(r["city"]), r) for r in largest), r"\bottomrule", r"\end{tabular}",
             r"\par\smallskip\raggedright\textsuperscript{a}\,Chronological split by time step, not by day; "
             r"train\,/\,val\,/\,test give their lengths in days. Detectors: labelled OSM segments onto which the district's "
             r"LargeST stations aggregate ("
             + ", ".join(f"{thousands(r['stations'])} stations in {district_name(r['city'])}" for r in largest)
             + ").",
             r"\end{table}"]
    return "\n".join(lines) + "\n"


def macros(utd: list[dict], largest: list[dict]) -> dict[str, str]:
    """UTD19 aggregates (data-section prose) and LargeST counts."""
    cov = {display(r["city"]): 100 * r["detectors"] / r["segments"] for r in utd}
    lo, hi = min(cov, key=cov.get), max(cov, key=cov.get)
    days = [r["usable_days"] for r in utd]
    out = dict(citiesDetectorsTotal=thousands(sum(r["detectors"] for r in utd)),
               citiesSegmentsTotal=thousands(sum(r["segments"] for r in utd)),
               citiesCoverageMedian=fmt_pct(float(np.median(list(cov.values())))),
               citiesCoverageMin=fmt_pct(cov[lo]), citiesCoverageMinCity=lo,
               citiesCoverageMax=fmt_pct(cov[hi]), citiesCoverageMaxCity=hi,
               citiesDaysMin=str(min(days)), citiesDaysMax=str(max(days)), citiesDaysMedian=f"{np.median(days):g}",
               citiesDetectorsMedian=f"{np.median([r['detectors'] for r in utd]):g}")
    for key, r in zip(KITS, largest):
        tag = "Sd" if key == "largest_sd" else "Gba"
        out[f"cities{tag}Detectors"] = thousands(r["detectors"])
        out[f"cities{tag}Segments"] = thousands(r["segments"])
        out[f"cities{tag}Widened"] = str(r["widened"])
        out[f"cities{tag}DirectionFallback"] = str(r["direction_fallback"])
    return out


def long_date(t) -> str:
    """A slot time as the prose writes dates: 7 January 2025."""
    ts = pd.Timestamp(t)
    return f"{ts.day} {ts.strftime('%B %Y')}"


def district_name(city: str) -> str:
    """A LargeST district as a sentence names it: 'the Bay Area', 'San Diego'."""
    name = display(city).split(" (")[0]
    return f"the {name}" if name == "Bay Area" else name


def main():
    splits = pinned_splits()
    roster = json.loads(ROSTER.read_text())
    cities = [c for c in roster["utd19"] if c not in SEALED]
    missing = set(cities) - set(splits)
    if missing:
        raise ValueError(f"{SPLITS}: no pinned split for {sorted(missing)}")
    utd = [p1_row(c, splits[c]) for c in cities]
    check_census(utd)
    largest, states = zip(*(kits_row(k) for k in KITS))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cities.tex").write_text(table_tex(utd, list(largest)))
    m = macros(utd, list(largest))
    (OUT / "params.tex").write_text("% Written by syntofi.eval.cities_table; do not edit.\n"
                                    + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")
    roots = [ROOT / f"data/cities/core/{c}" for c in cities] + \
            [ROOT / f"data/cities/pems/{KITS[k][0]}" for k in KITS]
    files = [ROSTER, SPLITS, *splits.values(), *(p for s in states for p in s),
             *(d / n for d in roots for n in ("graph_nodes.csv", "model_dataset.parquet"))]
    record = dict(**provenance(), generator_sha256=_sha(Path(__file__)),
                  rows=[*utd, *largest], macros=m,
                  input_sha256={str(p.relative_to(ROOT)): _sha(p) for p in sorted(set(files))})
    (OUT / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print((OUT / "cities.tex").read_text())


if __name__ == "__main__":
    main()
