"""Resolve the label column of a `model_dataset.parquet`.

- The label is ``edge_total``: the measured flow summed over all car lanes of a cross-section
  (`syntofi.utd19.build_city.aggregate_edge_totals`; veh/h on UTD19, veh/5 min on LargeST).
- Lives in `syntofi/utils` so that the data-source packages and `syntofi/model` can share it without importing each other.
"""
from __future__ import annotations

LABEL = "edge_total"


def label_col(columns) -> str:
    """The label column, `edge_total`. Raises when the artifact does not carry it."""
    if LABEL not in set(columns):
        raise ValueError(
            f"no label column: expected {LABEL!r}, got {sorted(set(columns))[:12]}. Rebuild the "
            "city (python -m syntofi.utd19.build_city <city> --rematch).")
    return LABEL
