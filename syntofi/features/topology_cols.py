"""Find the id column of a graph table.

Graph tables (`graph_nodes.csv`/`graph_edges.csv`, written by `syntofi.graph.from_osm`) carry ids
with an ``osm_`` prefix, e.g. ``osm_edge_id`` or ``osm_junction_id``.
"""
import pandas as pd

ID_PREFIX = "osm"


def resolve_id_col(df: pd.DataFrame, suffix: str) -> str:
    """Return ``f"osm_{suffix}"``; raises if `df` lacks that column (the caller passed the wrong frame)."""
    col = f"{ID_PREFIX}_{suffix}"
    if col not in df.columns:
        raise ValueError(f"expected column {col!r}, not found (columns: {list(df.columns)})")
    return col
