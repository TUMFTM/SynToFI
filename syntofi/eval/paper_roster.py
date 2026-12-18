"""The paper's UTD19 cities, derived from the selection rule of the data section.

* Rule: >= MIN_SENSORS labelled detectors and >= MIN_USABLE_DAYS usable days, counted exactly as fine-tuning
  counts them (`finetune_data._load_labels`, `usable_days`).
* Writes `configs/paper_roster.json` (city list + per-city counts), which every report reads. `--check` recomputes
  and raises if the file no longer matches the data.

    python -m syntofi.eval.paper_roster            # write
    python -m syntofi.eval.paper_roster --check    # verify
"""
import argparse
import json
from pathlib import Path

from syntofi.utils.rosters import census as utd19_census
from syntofi.model.finetune_data import _load_labels, usable_days

MIN_SENSORS, MIN_USABLE_DAYS = 50, 6
OUT = Path("configs/paper_roster.json")
OTHER_CORPORA = {"largest_sd": "LargeST District 11, KITS benchmark protocol",
                 "largest_gba": "LargeST District 4, KITS benchmark protocol"}


def census() -> list[dict]:
    rows = []
    for city in utd19_census():
        times, sensors, flow = _load_labels(city, "osm_edge_id")
        rows.append({"city": city, "sensors": int(len(sensors)), "usable_days": usable_days(times, flow)})
    return rows


def roster() -> dict:
    rows = census()
    keep = [r["city"] for r in rows if r["sensors"] >= MIN_SENSORS and r["usable_days"] >= MIN_USABLE_DAYS]
    return {"rule": {"min_sensors": MIN_SENSORS, "min_usable_days": MIN_USABLE_DAYS},
            "utd19": keep, "other_corpora": OTHER_CORPORA, "census": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    fresh = roster()
    if args.check:
        saved = json.loads(OUT.read_text())
        if {k: saved[k] for k in ("rule", "utd19", "census")} != {k: fresh[k] for k in ("rule", "utd19", "census")}:
            raise ValueError(f"{OUT} no longer matches the data; rerun without --check")
        print(f"{OUT} OK: {len(fresh['utd19'])} UTD19 cities")
        return
    OUT.write_text(json.dumps(fresh, indent=1) + "\n")
    print(f"{OUT}: {len(fresh['utd19'])} UTD19 cities: {', '.join(c.split('_')[0] for c in fresh['utd19'])}")


if __name__ == "__main__":
    main()
