"""Helpers shared by pretraining (`pretrain`) and fine-tuning (`finetune`).

- Reveal channels, edge symmetrization and the share-nMAE metric.
"""
import numpy as np
import torch

N_REVEAL_CHANNELS = 2      # input channels: log1p(revealed share) and a revealed flag


def symmetrize_edges(edge_index: torch.Tensor) -> torch.Tensor:
    """Add the reverse of every turn edge, without duplicates: message passing sees both directions,
    so a revealed segment also informs its upstream neighbours. unique() keeps reciprocal turn pairs
    (a→b and b→a) from doubling up."""
    both = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    return torch.unique(both, dim=1)


def share_nmae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Scale-free share error on one (demand scenario, k) unit: normalize each side by its own mean
    over the scored segments, so the scale drops out, then take the pooled nMAE (normalized mean absolute error)."""
    st = y_true / max(float(y_true.mean()), 1e-9)
    sp = y_pred / max(float(y_pred.mean()), 1e-9)
    return float(np.abs(sp - st).sum() / st.sum())
