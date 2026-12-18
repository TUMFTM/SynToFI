"""The model variants compared in the paper, one name each.

A variant's name is also its artifact name: `finetune` writes `preds_<name>.parquet`, and every report reads it.
`MAIN` holds the comparison of the main results, cheapest first; `EXTRA` holds the variants of the prior and
architecture analyses.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    """`model_kind` is the network class; `pretrained` says whether it starts from a pretrained prior."""

    model_kind: str          # "null" | "xgb" | "mlp" | "gnn"
    pretrained: bool
    shows: str               # what a comparison against it isolates


MAIN: dict[str, Variant] = {
    "historical_profile": Variant("null", False, "more than the typical flow of a road class at that time of week"),
    "xgboost": Variant("xgb", False, "that the graph adds to per-segment features"),
    "mlp": Variant("mlp", False, "that the gain comes from relations between segments, not from the features"),
    "mlp_prior": Variant("mlp", True, "the same prior in a network that cannot use relations"),
    "graphsage": Variant("gnn", False, "a standard graph network without turn features"),
    "turngnn": Variant("gnn", False, "the value of pretraining for the same architecture"),
    "syntofi_zeroshot": Variant("gnn", True, "that the prior transfers without city training"),
    "syntofi": Variant("gnn", True, "the method: TurnGNN pretrained on synthetic flows, fine-tuned per city"),
}

EXTRA: dict[str, Variant] = {
    "dirsage": Variant("gnn", False, "the untrained twin of the DirSAGE prior"),
    "dirsage_prior_zeroshot": Variant("gnn", True, "that the DirSAGE prior transfers without city training"),
    "dirsage_prior": Variant("gnn", True, "whether a plain directed graph network also carries the prior"),
    "syntofi_transfer_zeroshot": Variant("gnn", True, "the prior without the evaluated cities, without city training"),
    "syntofi_transfer": Variant("gnn", True, "whether the gain needs synthetic flows of the evaluated city"),
    "syntofi_30city": Variant("gnn", True, "the prior from 30 cities"),
    "syntofi_10city": Variant("gnn", True, "the prior from 10 cities"),
    "syntofi_shuffled": Variant("gnn", True, "whether the synthetic flows carry the gain, not the initialisation"),
    "syntofi_owncity_zeroshot": Variant("gnn", True, "the own-city prior without city training"),
    "syntofi_owncity": Variant("gnn", True, "whether the city's own synthetic flows alone match the multi-city prior"),
    "turngnn_lrsel": Variant("gnn", False, "TurnGNN at its own validation-selected learning rate"),
    "turngnn_best": Variant("gnn", False, "TurnGNN at its validation-selected depth and learning rate"),
}

VARIANTS: dict[str, Variant] = {**MAIN, **EXTRA}


def resolve(name: str) -> Variant:
    """The spec of a variant; raises on an unknown name."""
    if name not in VARIANTS:
        raise KeyError(f"{name!r} is not a variant; known: {sorted(VARIANTS)}")
    return VARIANTS[name]
