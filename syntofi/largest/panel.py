"""The LargeST flow panel: raw 5-minute detector counts of one Caltrans district over a fixed window.

* Reads `data/pems/ca_his_raw_2019.h5` and `data/pems/ca_meta.csv` (LargeST); used by `build_sd`.

**The cadence must be 5 minutes.** KITS's `pems07` code path hardcodes a min-max scaler at `max=1500` and
overwrites the frame index with `pd.date_range(first, last, freq='5T')`. District 11's 2019 flows stay
inside that ceiling at 5-minute cadence but exceed it at 15-minute cadence, which would saturate the
scaler. The `freq='5T'` overwrite would also relabel 15-minute data as 5-minute without an
error. Both failures are silent, and neither can occur at 5-minute cadence.

**The default window has PEMS07's length.** KITS's published PEMS07 dataset has 28 224 five-minute
slots (1 May to 6 August 2017); the default takes the same number of slots from the same season of
2019, so KITS runs at the temporal scale it was published at. The paper's build passes a shorter `--end`
(`scripts/largest/build_districts.sh`). Every method sees the same window and nothing outside it.

Raw counts stay raw: **no gap filling, no interpolation, no zero substitution**. NaN means "no
measurement" and stays NaN; the canonical cell set (`cells.py`) decides once, for every method, what is
excluded.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

H5 = Path("data/pems/ca_his_raw_2019.h5")
META = Path("data/pems/ca_meta.csv")
#: PEMS07's length, shifted to 2019: 28 224 five-minute slots. See the module docstring.
WINDOW_START = "2019-05-01 00:00:00"
WINDOW_END = "2019-08-06 23:55:00"
DISTRICT = 11
#: How many 5-min slots PEMS07 carries; a window of another length is logged as a warning.
PEMS07_SLOTS = 28_224


def stations(district: int = DISTRICT, meta_csv: Path = META,
             bbox: tuple[float, float, float, float] | None = None) -> pd.DataFrame:
    """LargeST metadata for one Caltrans district, in the file's own row order.

    `bbox` = (west, south, east, north) subsets the district. Used for District 4 (Bay Area), which is
    several times San Diego's area and detector count: a sub-region matched to San Diego's detector
    COUNT rather than its area keeps the two districts comparable as benchmarks (same node count,
    same KITS cost, same meaning of alpha), so only the city varies. The sub-region is chosen on
    detector density, never on any outcome.
    """
    meta = pd.read_csv(meta_csv)
    d = meta[meta["District"] == district]
    if bbox is not None:
        w, s_, e, n = bbox
        d = d[(d.Lng >= w) & (d.Lng <= e) & (d.Lat >= s_) & (d.Lat <= n)]
    d = d.reset_index(drop=True)
    if d.empty:
        raise ValueError(f"{meta_csv}: no stations in District {district}")
    kinds = set(d["Type"])
    if kinds != {"Mainline"}:
        raise ValueError(f"District {district} carries non-Mainline stations {kinds} — a mainline "
                         "station reports the cross-section total over all lanes, which is what the "
                         "edge_total means; another type does not")
    logger.info("District %d: %d Mainline stations", district, len(d))
    return d


def panel(district: int = DISTRICT, h5: Path = H5, meta_csv: Path = META,
          start: str = WINDOW_START, end: str = WINDOW_END,
          bbox: tuple[float, float, float, float] | None = None) -> pd.DataFrame:
    """time x station_id 5-minute flow panel for one district and window. NaN = no measurement."""
    ids = stations(district, meta_csv, bbox)["ID"].astype(str).tolist()
    # The store is HDF5 *Fixed* format, so it cannot be queried by index — only sliced by row.
    # The file is a gapless 5-minute year, which makes the row offset exact arithmetic; it is
    # verified against the returned timestamps immediately below rather than trusted.
    year_start = pd.Timestamp(f"{pd.Timestamp(start).year}-01-01 00:00:00")
    row0 = int((pd.Timestamp(start) - year_start) / pd.Timedelta("5min"))
    row1 = int((pd.Timestamp(end) - year_start) / pd.Timedelta("5min")) + 1
    with pd.HDFStore(h5, "r") as st:
        df = st.select("/t", start=row0, stop=row1)[ids]
    df.columns = [int(c) for c in df.columns]
    df = df.sort_index()
    if df.index[0] != pd.Timestamp(start) or df.index[-1] != pd.Timestamp(end):
        raise ValueError(f"row-offset slice landed on {df.index[0]}..{df.index[-1]}, expected "
                         f"{start}..{end} — the file is not the gapless 5-minute year assumed here")

    step = df.index.to_series().diff().dropna().mode().iloc[0]
    if step != pd.Timedelta("5min"):
        raise ValueError(f"expected a 5-minute index, got a modal step of {step}")
    full = pd.date_range(df.index[0], df.index[-1], freq="5min")
    if len(full) != len(df):
        raise ValueError(f"index has gaps: {len(df)} rows span {len(full)} 5-minute slots. KITS "
                         "overwrites the index with a gapless date_range, so a gap here would "
                         "silently shift every timestamp after it")
    if len(df) != PEMS07_SLOTS:
        logger.warning("window is %d slots, PEMS07 has %d — KITS runs on a shorter or longer "
                       "series than it was published with", len(df), PEMS07_SLOTS)

    a = df.to_numpy(np.float32)
    logger.info("panel %s .. %s: %d slots x %d stations | max %.0f | NaN %.2f%% | zero %.2f%%",
                df.index[0], df.index[-1], len(df), df.shape[1], np.nanmax(a),
                100 * np.isnan(a).mean(), 100 * np.nansum(a == 0) / a.size)
    return df
