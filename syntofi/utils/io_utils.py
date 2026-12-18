"""Generic I/O utilities: Parquet writer and a SHA256-keyed Parquet cache."""
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def save_dataframe_parquet(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame to Parquet, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("Saved %d rows to %s", len(df), path)


def cache_key(params: dict) -> str:
    """Stable SHA256 hex digest over a dict of cache-affecting parameters."""
    return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def parquet_cache_path(cache_dir: Path, prefix: str, params: dict) -> Path:
    """Build ``<cache_dir>/<prefix>_<sha256>.parquet`` and ensure the dir exists."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{prefix}_{cache_key(params)}.parquet"


def read_parquet_cache(path: Path) -> pd.DataFrame | None:
    """Return the cached DataFrame if ``path`` exists, else None (a cache miss: the caller computes it)."""
    if Path(path).exists():
        logger.info("Loading cache: %s", path)
        return pd.read_parquet(path)
    return None
