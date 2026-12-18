"""Shared model pieces used by pretraining and fine-tuning.

- `CityEpisodes`: one city's dual graph and its bank of demand scenarios as device tensors.
- `FlowModel`: graph encoder (TurnGNN or a baseline, `syntofi.model.encoder`) + MLP head, one flow value per segment.
- `MLPBaseline`: the same inputs through an MLP that ignores the graph (the `mlp` variants).
"""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from syntofi.config import SimConfig, ModelConfig
from syntofi.synthetic.city_graph import load_city
from syntofi.model.encoder import GNNEncoder
from syntofi.synthetic.sim_bank import BANK_FILES

logger = logging.getLogger(__name__)


@dataclass
class _EncoderSpec:
    """The config fields GNNEncoder reads; input_dim includes the reveal channels."""
    encoder: str
    input_dim: int
    hidden_dim: int
    num_layers: int
    embed_dim: int
    dropout: float
    norm: str
    attn_heads: int = 1
    edge_dim: int = 0              # turn-feature width (>0 only for turn-aware encoders)
    head_layers: int = 1          # hidden blocks in the MLP head after the encoder
    head_hidden: int = 128        # width of those blocks
    grad_checkpoint: bool = False  # recompute layers in backward: same numbers, less GPU memory, more compute
    residual: bool = False        # add each layer's input to its output where the widths match


class CityEpisodes:
    """One city's dual graph and bank of demand scenarios as device tensors (flow: [scenario, segment])."""

    def __init__(self, city: str, cfg: SimConfig, model_cfg: ModelConfig,
                 device: torch.device) -> None:
        self.city = city
        data = load_city(city, model_cfg)
        self.data = data
        n = data.num_nodes
        bank_dir = cfg.city_sim_dir(city)
        missing = [f for f in BANK_FILES if not (bank_dir / f"{f}.parquet").exists()]
        if missing:
            raise FileNotFoundError(f"{city}: episode bank incomplete at {bank_dir} "
                                    f"(missing {missing}); generate it with python -m syntofi.synthetic.build_bank")

        meta = pd.read_parquet(bank_dir / "episodes.parquet").sort_values("episode")
        self.n_episodes = len(meta)
        flows = pd.read_parquet(bank_dir / "flows.parquet").sort_values(["episode", "node_idx"])
        if len(flows) != self.n_episodes * n:
            raise ValueError(f"{city}: flows.parquet has {len(flows)} rows, expected "
                             f"{self.n_episodes} episodes × {n} nodes — bank/graph mismatch")
        flow = flows["flow"].to_numpy(dtype=np.float32).reshape(self.n_episodes, n)

        self.edge_index = data.edge_index.to(device)
        self.flow = torch.from_numpy(flow).to(device)
        logger.info("%s: %d episodes × %d nodes loaded", city, self.n_episodes, n)

    @property
    def n(self) -> int:
        return self.data.num_nodes


class FlowModel(nn.Module):
    """GNN encoder + shared MLP flow head."""

    def __init__(self, spec: _EncoderSpec) -> None:
        super().__init__()
        self.encoder = GNNEncoder(spec)
        # MLP head after the encoder: `head_layers` hidden blocks (Linear→GELU), then Linear→1.
        h, L = spec.head_hidden, spec.head_layers
        dims = [spec.embed_dim] + [h] * L
        blocks: list[nn.Module] = []
        for i in range(L):
            blocks += [nn.Linear(dims[i], dims[i + 1]), nn.GELU()]
        blocks += [nn.Linear(dims[-1], 1)]
        self.head = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor | None = None,
                grad_checkpoint: bool | None = None,
                batch: torch.Tensor | None = None) -> torch.Tensor:
        # edge_attr (turn features) is used only by encoders that declare NEEDS_EDGE_DIM.
        # grad_checkpoint=None uses the encoder's cfg.grad_checkpoint. `batch` lets GraphNorm
        # normalize each tile of a batch separately (None = one graph).
        z = self.encoder(x, edge_index, edge_attr, grad_checkpoint=grad_checkpoint, batch=batch)
        return self.head(z).squeeze(-1)


class MLPBaseline(nn.Module):
    """No-graph control: the same node inputs through an MLP (ignores edge_index).

    ``n_layers`` = number of hidden blocks (Linear → GELU → Dropout)."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float,
                 n_layers: int = 2) -> None:
        super().__init__()
        dims = [input_dim] + [hidden_dim] * n_layers
        blocks: list[nn.Module] = []
        for i in range(n_layers):
            blocks += [nn.Linear(dims[i], dims[i + 1]), nn.GELU(), nn.Dropout(dropout)]
        blocks += [nn.Linear(dims[-1], 128), nn.GELU(), nn.Linear(128, 1)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor | None = None,
                grad_checkpoint: bool | None = None,
                batch: torch.Tensor | None = None) -> torch.Tensor:
        # edge_attr, grad_checkpoint and batch are ignored; they keep the call signature of FlowModel.
        return self.net(x).squeeze(-1)
