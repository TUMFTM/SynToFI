"""How complete is each 15-min window a label is built from? Measured per detector and bin.

`build_city.extract_utd19_city` averages UTD19's sub-interval readings into 15-min bins. Most cities
have a 3- or 5-minute cadence, so a bin is normally 5 or 3 readings, and the mean is taken over
**whatever survives**. Across LANES the pipeline demands every lane report before a cross-section
total is admitted; inside one lane's own window it accepts a partial window. This module measures
that completeness so every label cell can carry it (`win_complete`).

**Partial windows can read systematically LOW.** Raw, much of the gap is the night confound — a
detector reporting intermittently at 03:00 is genuinely quiet — so `--bias` compares partial with
complete bins within the same detector AND the same 15-min slot of day. The effect differs by city
in size and even in sign, so it is a per-city property, not a corpus-wide correction factor —
another reason to record it per cell rather than adjust anything.

Most partiality is rows simply **absent from the file**, not error-flagged, which is why the
denominator is the city's modal RAW row count rather than the count that survived the filter. A
city whose cadence IS 15 minutes (`sub_expected = 1`) has no partial bins.

**The binning must FLOOR.** duckdb's `CAST(interval/900 AS INTEGER)` **rounds**, so a reading at
03:55 would land in the 04:00 bin while `extract_utd19_city`'s `.dt.floor("15min")` puts it at
03:45. With FLOOR the sidecar joins the extract exactly.

Writes `window_completeness.parquet` into each city directory (a SIDECAR rather than a column on
`timeseries.parquet`, so the label inputs keep their bytes) and a summary to
`data/reports/window_completeness.json`.

Run:  python -m syntofi.utd19.window_completeness            # every census city with a directory, one scan
      python -m syntofi.utd19.window_completeness --report   # summarise what is on disk
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

UTD19 = Path("data/UTD19")
#: one row per (detid, 15-min bin): how many sub-interval readings the mean was taken over
SIDECAR = "window_completeness.parquet"
SUMMARY = Path("data/reports/window_completeness.json")

# UTD19 spells losangeles differently in `detectors_public.csv` only; `utd19_u.csv` uses the
# normal spelling, so no citycode mapping is needed here.


def build(citycodes: dict[str, Path], threads: int = 8) -> pd.DataFrame:
    """One pass over `utd19_u.csv` → a per-city sidecar. Returns the per-city summary.

    `citycodes` maps UTD19 citycode → the city directory the sidecar is written into.

    `n_sub` counts the rows that pass the SAME ingest filter `extract_utd19_city` uses, so it is
    exactly the number of readings that fed the 15-min mean. `sub_expected` is the city's modal
    count of RAW rows per bin — the cadence — because a missing row is the dominant cause of
    partiality and a filter-only denominator would score it 1.0.
    """
    import duckdb

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={threads}")
    con.execute("PRAGMA disable_progress_bar")
    codes = ", ".join(f"'{c}'" for c in citycodes)
    con.execute(f"""
        CREATE TEMP TABLE bins AS
        SELECT city, detid,
               -- FLOOR, never CAST: duckdb's CAST(double AS INTEGER) ROUNDS, so a reading at
               -- 03:55 would land in the 04:00 bin here while `extract_utd19_city`'s
               -- `.dt.floor("15min")` puts it at 03:45.
               CAST(day AS DATE)
                 + INTERVAL (CAST(FLOOR(interval / 900.0) AS INTEGER) * 15) MINUTE AS time,
               COUNT(*) AS n_raw,
               SUM(CASE WHEN flow IS NOT NULL AND (error IS NULL OR error = 0) THEN 1 ELSE 0 END)
                   AS n_sub
        FROM read_csv_auto('{UTD19}/utd19_u.csv', header=True)
        WHERE city IN ({codes})
        GROUP BY 1, 2, 3
    """)
    exp = con.execute("SELECT city, MODE(n_raw) AS sub_expected FROM bins GROUP BY 1").df()
    expected = {r.city: int(r.sub_expected) for r in exp.itertuples()}

    rows = []
    for code, cdir in citycodes.items():
        if code not in expected:
            raise ValueError(f"{code}: no rows in {UTD19/'utd19_u.csv'} — the sidecar would be "
                             f"empty, and a missing completeness record reads as 'complete'")
        e = expected[code]
        df = con.execute("SELECT detid, time, n_sub FROM bins WHERE city = ? AND n_sub > 0",
                         [code]).df()
        df["detid"] = df["detid"].astype(str)
        df["sub_expected"] = e
        # clipped at 1: a bin with MORE readings than the mode is not "extra complete"
        df["win_frac"] = (df["n_sub"] / e).clip(upper=1.0).astype("float32")
        cdir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cdir / SIDECAR, index=False)
        part = float((df["win_frac"] < 1.0).mean())
        rows.append({"citycode": code, "city_dir": cdir.name, "sub_expected": e,
                     "n_bins": int(len(df)),
                     "pct_bins_partial": round(100 * part, 2),
                     "win_frac_p50": round(float(df["win_frac"].median()), 4),
                     "win_frac_p05": round(float(df["win_frac"].quantile(0.05)), 4)})
        logger.info("%-22s expected %d readings/bin | %d bins | %.1f%% partial | win_frac p05 %.2f",
                    code, e, len(df), 100 * part, rows[-1]["win_frac_p05"])
    return pd.DataFrame(rows)


def bias_report(cities: list[str]) -> pd.DataFrame:
    """Do partial windows read LOW? Stratified within (detector x 15-min slot of day).

    The stratification is the whole point: raw, much of the gap is the night confound — a detector
    reporting intermittently at 03:00 is genuinely quiet. Fixing the detector AND the exact slot of
    day removes it. A stratum contributes only with >= 3 complete and >= 3 partial bins and a
    complete-bin mean above 50 veh/h.

    A city is left out of the table when it has no partial bins (cadence IS 15 minutes) or fewer
    than 30 contributing strata: there is no bias to measure.
    """
    from syntofi.utils.city_paths import city_dir

    rows = []
    for c in cities:
        d = city_dir(c)
        w = load(d)[["detid", "time", "win_frac"]]
        if (w["win_frac"] >= 1.0).all():
            continue
        ts = pd.read_parquet(d / "timeseries.parquet", columns=["detid", "time", "flow"])
        ts["detid"] = ts["detid"].astype(str)
        m = ts.merge(w, on=["detid", "time"], how="inner")
        m["slot"] = (m["time"].dt.hour * 4 + m["time"].dt.minute // 15).astype("int16")
        m["complete"] = (m["win_frac"] >= 1.0).to_numpy()
        a = m.groupby(["detid", "slot", "complete"])["flow"].agg(["mean", "size"]).unstack("complete")
        if True not in a["mean"].columns or False not in a["mean"].columns:
            continue
        fc, fp = a["mean"][True], a["mean"][False]
        nc, npart = a["size"][True].fillna(0), a["size"][False].fillna(0)
        keep = (nc >= 3) & (npart >= 3) & (fc > 50) & fp.notna()
        if int(keep.sum()) < 30:
            continue
        fc, fp, npart = fc[keep], fp[keep], npart[keep]
        rows.append({"city": c, "strata": int(keep.sum()), "partial_bins": int(npart.sum()),
                     "median_rel_diff_pct": round(100 * float(((fp - fc) / fc).median()), 1),
                     "pct_strata_partial_lower": round(100 * float((fp < fc).mean()), 1)})
    if not rows:
        raise ValueError("no city had enough paired strata to measure the bias")
    return pd.DataFrame(rows).sort_values("median_rel_diff_pct")


def load(city_dir: Path) -> pd.DataFrame:
    """The sidecar for one city. Raises if absent — an absent record must not read as complete."""
    p = city_dir / SIDECAR
    if not p.is_file():
        raise FileNotFoundError(
            f"{p} missing — run `-m syntofi.utd19.window_completeness` first. Building labels without "
            f"it would silently record every 15-min window as complete, while partial windows "
            f"read low in many cities (see the module docstring).")
    df = pd.read_parquet(p)
    df["detid"] = df["detid"].astype(str)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", nargs="*", default=None, help="UTD19 city dir(s), e.g. madrid_2017_core")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--report", action="store_true", help="summarise the sidecars already on disk")
    ap.add_argument("--bias", action="store_true",
                    help="measure whether partial windows read low, stratified within "
                         "(detector x slot of day); appended to the summary artifact")
    args = ap.parse_args()

    from syntofi.provenance import provenance
    from syntofi.utils.rosters import built_census
    from syntofi.utils.city_paths import city_dir

    # it reads UTD19 itself, so a city needs only its directory (`build_city`, which writes the time series, reads
    # the sidecar this writes)
    cities = args.city or built_census()
    if args.report:
        rows = []
        for c in cities:
            df = load(city_dir(c))
            rows.append({"city": c, "n_bins": len(df),
                         "sub_expected": int(df["sub_expected"].iloc[0]),
                         "pct_bins_partial": round(100 * float((df["win_frac"] < 1).mean()), 2),
                         "win_frac_p05": round(float(df["win_frac"].quantile(0.05)), 4)})
        rep = pd.DataFrame(rows).sort_values("pct_bins_partial", ascending=False)
        with pd.option_context("display.width", 200, "display.max_rows", 60):
            print(rep.to_string(index=False))
        return

    # citycode is the city dir minus the `_<year>_core` suffix
    codes = {c.replace("_core", "").rsplit("_", 1)[0]: city_dir(c) for c in cities}
    if args.bias:
        bias = bias_report(cities)
        with pd.option_context("display.width", 200, "display.max_rows", 60):
            print(bias.to_string(index=False))
        prev = json.loads(SUMMARY.read_text()) if SUMMARY.is_file() else {}
        prev["provenance"] = provenance()
        prev["bias"] = bias.to_dict("records")
        SUMMARY.write_text(json.dumps(prev, indent=2, default=str))
        print(f"\n→ {SUMMARY}")
        return

    rep = build(codes, threads=args.threads)
    with pd.option_context("display.width", 200, "display.max_rows", 60):
        print(rep.sort_values("pct_bins_partial", ascending=False).to_string(index=False))
    print(f"\nPOOLED  {int(rep['n_bins'].sum()):,} bins | "
          f"{rep['pct_bins_partial'].median():.1f}% partial (median city)")
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(SUMMARY.read_text()) if SUMMARY.is_file() else {}
    SUMMARY.write_text(json.dumps({"provenance": provenance(),
                                   "cities": rep.to_dict("records"),
                                   "bias": prev.get("bias")}, indent=2, default=str))
    print(f"\n→ {SUMMARY}")


if __name__ == "__main__":
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("window_completeness")
    main()
