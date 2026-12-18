"""Graph encoders on the dual road graph: node = road segment, edge = turn; output = one embedding per segment.

- Inductive: one shared message-passing function and no per-segment parameters, so the same weights embed
  segments of cities never seen in training (like a CNN kernel applied to any image).
- `FlowSplitTurnAttnConv` is the TurnGNN convolution (encoder name `flowsplit_turn`); `DirSAGEConv` is the
  directed GraphSAGE baseline; `DirGATv2Conv` is the attention baseline of the architecture comparison.
- The graph stays directed: a turn leads from one segment into the next.
"""
import logging

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, SAGEConv
from torch_geometric.nn.norm import GraphNorm

logger = logging.getLogger(__name__)


class DirSAGEConv(nn.Module):
    """Direction-aware GraphSAGE: separate weights for upstream neighbours (segments whose turns
    feed into this one) and downstream neighbours (segments this one feeds). Information flows
    both ways, but unlike a mean over symmetrized edges the model can tell inflow from outflow.
    Call with the directed turn edge_index; the reverse direction is derived internally."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.up = SAGEConv(in_dim, out_dim)                       # in-neighbours + self weight
        self.down = SAGEConv(in_dim, out_dim, root_weight=False)  # out-neighbours, no second self weight

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.up(x, edge_index) + self.down(x, edge_index.flip(0))


class DirGATv2Conv(nn.Module):
    """Standard attention, normalized at the receiving segment, built like the TurnGNN convolution.

    Same structure as `flowsplit_turn`: separate weights for the upstream and downstream branch, a
    self term, and the turn features as edge attributes. Only the attention differs: PyG's `GATv2Conv`
    (Brody et al., ICLR 2022) normalizes over each node's in-neighbours, scores with
    LeakyReLU(W[h_i‖h_j‖e]) · a, and averages its heads (`concat=False`). The self term is `lin_self`.
    """

    NEEDS_EDGE_DIM = True
    MULTIHEAD = True

    def __init__(self, in_dim: int, out_dim: int, edge_dim: int = 0, heads: int = 1) -> None:
        super().__init__()
        if edge_dim <= 0:
            raise ValueError(f"DirGATv2Conv needs edge_dim>0 (turn features); got {edge_dim}")
        mk = lambda: GATv2Conv(in_dim, out_dim, heads=heads, concat=False, edge_dim=edge_dim,
                               add_self_loops=False)
        self.up, self.down = mk(), mk()
        self.lin_self = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        if edge_attr is None:
            raise ValueError("DirGATv2Conv called without edge_attr")
        return (self.up(x, edge_index, edge_attr) + self.down(x, edge_index.flip(0), edge_attr)
                + self.lin_self(x))


class _ProjScorer(nn.Module):
    """Turn scorer in projection form: ``W_o · GELU(P_s h_src + P_d h_dst [+ P_e turn])``.

    Projects node features once per layer to width ``k`` ([N, k]) and gathers them per turn, instead of
    building a wide [E, 2·hidden] concatenation per turn, which does not fit in GPU memory on large graphs.
    The nonlinearity keeps the source term from cancelling in the softmax grouped by source, as it would
    for a linear scorer. One instance per direction: forward and reverse branches have separate weights.
    """

    def __init__(self, in_dim: int, k: int, edge_dim: int = 0, heads: int = 1) -> None:
        super().__init__()
        self.p_src = nn.Linear(in_dim, k)
        self.p_dst = nn.Linear(in_dim, k)
        self.p_edge = nn.Linear(edge_dim, k, bias=False) if edge_dim > 0 else None
        self.p_out = nn.Linear(k, heads)      # one logit per head
        self.act = nn.GELU()

    def forward(self, x, src, dst, edge_attr=None):
        z = self.p_src(x)[src] + self.p_dst(x)[dst]
        if self.p_edge is not None:
            if edge_attr is None:
                raise ValueError("turn-conditioned scorer called without edge_attr")
            z = z + self.p_edge(edge_attr)
        out = self.p_out(self.act(z))
        return out.squeeze(-1) if out.size(-1) == 1 else out      # [E] (1 head) or [E, heads]


class FlowSplitTurnAttnConv(nn.Module):
    """The TurnGNN convolution (`flowsplit_turn`): attention normalized over each segment's outgoing
    turns, i.e. a learned turn split scored from the two segments and the turn itself.

    Standard graph attention (GATv2, Transformer) normalizes over a receiver's in-neighbours: the
    weights of the segments feeding one segment sum to 1. Flow conservation runs the other way: of the
    flow leaving a segment, the fractions taking each turn sum to 1. So this convolution computes a
    logit per turn, applies a softmax grouped by the source segment (split fractions that sum to 1 over
    its outgoing turns), and sums the weighted messages into the target (inflow = sum of upstream
    contributions).

    The reverse branch mirrors it (softmax grouped by target, summed into the source), so a segment
    also learns what its downstream segments imply about it.

    The split fractions are scored from ``[h(src) ‖ h(dst) ‖ turn_features]``, with the turn angle as
    sin/cos plus a straightness rank (`syntofi.features.turn_features`). The turn features make the
    split depend on the turn (straight on vs left) as well as on the two segments.

    ``heads > 1``: each head has its own message map and split fractions over the same outgoing turns;
    the heads are averaged, as in GATv2 with ``concat=False``.

    Requires `edge_dim > 0` (turn features).
    """

    NEEDS_EDGE_DIM = True
    MULTIHEAD = True
    # Scorer width. Small, because the scorer maps a (src, dst, turn) triple to one scalar and per-turn
    # tensors (turns x layers x 2 branches) dominate memory; projecting to SCORER_K before gathering
    # makes them 16x smaller than a [E, 2*256] concatenation.
    SCORER_K = 32

    def __init__(self, in_dim: int, out_dim: int, edge_dim: int = 0, heads: int = 1) -> None:
        if edge_dim <= 0:
            raise ValueError(f"FlowSplitTurnAttnConv needs edge_dim>0 (turn features); got {edge_dim}")
        if heads < 1:
            raise ValueError(f"heads must be >= 1; got {heads}")
        super().__init__()
        self.edge_dim, self.heads, self.out_dim = edge_dim, heads, out_dim
        self.lin_fwd = nn.Linear(in_dim, out_dim)
        self.lin_rev = nn.Linear(in_dim, out_dim)
        self.lin_self = nn.Linear(in_dim, out_dim)
        # Draw and discard two linear layers. They are not used, but their initialisation advances the
        # random-number stream; keeping the draw keeps every later initialisation and dropout mask
        # identical to the runs behind the paper's checkpoints.
        nn.Linear(2 * in_dim, 1), nn.Linear(2 * in_dim, 1)
        if heads > 1:                                         # one message map per head
            self.lin_fwd = nn.Linear(in_dim, heads * out_dim)
            self.lin_rev = nn.Linear(in_dim, heads * out_dim)
        self.att_fwd = _ProjScorer(in_dim, self.SCORER_K, edge_dim, heads)
        self.att_rev = _ProjScorer(in_dim, self.SCORER_K, edge_dim, heads)

    def _branch(self, x, src, dst, lin, att, group, scatter_to, n, edge_attr=None):
        """One direction: logits per edge → softmax grouped by `group` → sum into `scatter_to`.

        ``lin(x)[src]``, not ``lin(x[src])``: the same value (a linear map commutes with a gather), but
        the matrix product runs over the N segments instead of the E turns, which are about twice as many.
        """
        from torch_geometric.utils import softmax as grouped_softmax
        w = grouped_softmax(att(x, src, dst, edge_attr), group, num_nodes=n)
        if self.heads == 1:
            out = x.new_zeros(n, lin.out_features)
            return out.index_add_(0, scatter_to, lin(x)[src] * w.unsqueeze(-1))
        msg = lin(x).view(n, self.heads, self.out_dim)[src] * w.unsqueeze(-1)    # [E, heads, out]
        out = x.new_zeros(n, self.heads, self.out_dim).index_add_(0, scatter_to, msg)
        return out.mean(dim=1)

    def forward(self, x, edge_index, edge_attr=None):
        src, dst, n = edge_index[0], edge_index[1], x.size(0)
        # forward: split fractions normalized over the source's outgoing turns, summed into the target
        fwd = self._branch(x, src, dst, self.lin_fwd, self.att_fwd, src, dst, n, edge_attr)
        # reverse: normalized over the target's incoming turns, summed back into the source
        rev = self._branch(x, dst, src, self.lin_rev, self.att_rev, dst, src, n, edge_attr)
        return fwd + rev + self.lin_self(x)


# Encoder name -> convolution class.
_CONV = {"sage": SAGEConv, "dirsage": DirSAGEConv,
         "flowsplit_turn": FlowSplitTurnAttnConv,        # TurnGNN: turn split from turn features
         "dirgatv2": DirGATv2Conv}                       # GATv2: receiver softmax, turn features

# Encoders that already have separate upstream/downstream weights, so `resolve_encoder` keeps them as they are.
DIR_AWARE = ("dirsage", "flowsplit_turn", "dirgatv2")


def resolve_encoder(encoder: str, edge_mode: str) -> str:
    """(encoder, edge_mode) → the `_CONV` key to build.

    `edge_mode="dirbidir"` means "see both directions with separate weights": `sage` becomes `dirsage`
    and `gat` becomes `dirgatv2` (turn features required); the DIR_AWARE encoders already do it. Any
    other encoder raises, because it would ignore the direction split.
    """
    if edge_mode != "dirbidir":
        return encoder
    if encoder == "sage":
        return "dirsage"
    if encoder == "gat":
        return "dirgatv2"
    if encoder in DIR_AWARE:
        return encoder
    raise ValueError(f"edge_mode='dirbidir' needs a direction-aware encoder: 'sage' (→dirsage), 'gat' (→dirgatv2) or "
                     f"one of {DIR_AWARE}; got {encoder!r}")


class GNNEncoder(nn.Module):
    """``num_layers`` × (Conv → GraphNorm → GELU → Dropout); the last Conv maps to embed_dim (no norm/act).

    ``cfg.grad_checkpoint`` recomputes each layer in the backward pass instead of storing its
    activations. Memory is dominated by per-turn message tensors (turns outnumber segments), so this
    saves most of the GPU memory for some extra compute, with identical numbers.

    GraphNorm normalizes activations between layers using statistics from the current graph,
    without carrying running activation statistics from the pretraining cities into a new city.

    ``cfg.residual`` adds each layer's input to its output where widths match (not the first layer,
    input_dim→hidden, nor the last, hidden→embed_dim). It adds no parameters, so checkpoints load
    either way.
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.encoder not in _CONV:
            raise ValueError(f"unknown encoder {cfg.encoder!r}; expected one of {list(_CONV)}")
        Conv = _CONV[cfg.encoder]
        if cfg.norm != "graph":
            raise ValueError(f"norm {cfg.norm!r}: only 'graph' is implemented")
        dims = [cfg.input_dim] + [cfg.hidden_dim] * (cfg.num_layers - 1) + [cfg.embed_dim]
        # dirgatv2 and flowsplit_turn can use multiple heads, averaged so the output stays out_channels
        # (heads=1 is the plain single-head conv).
        heads, edge_dim = cfg.attn_heads, cfg.edge_dim

        # NEEDS_EDGE_DIM / MULTIHEAD are declared only by this module's convolutions; PyG's SAGEConv has neither.
        def _mk(i):
            if getattr(Conv, "NEEDS_EDGE_DIM", False):
                extra = {"heads": heads} if getattr(Conv, "MULTIHEAD", False) else {}
                return Conv(dims[i], dims[i + 1], edge_dim=edge_dim, **extra)
            return Conv(dims[i], dims[i + 1])
        self.needs_edge_attr = bool(getattr(Conv, "NEEDS_EDGE_DIM", False))
        # a skip is only well-defined where the layer preserves width; the first (input_dim→hidden)
        # and last (hidden→embed_dim) change it, so they stay plain rather than gaining a projection
        self.residual = [bool(cfg.residual) and dims[i] == dims[i + 1]
                         for i in range(cfg.num_layers)]
        self.convs = nn.ModuleList(_mk(i) for i in range(cfg.num_layers))
        self.norms = nn.ModuleList(
            GraphNorm(dims[i + 1]) if i < cfg.num_layers - 1 else nn.Identity()
            for i in range(cfg.num_layers))
        self.act = nn.GELU()
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor | None = None,
                grad_checkpoint: bool | None = None,
                batch: torch.Tensor | None = None) -> torch.Tensor:
        """`grad_checkpoint`, if given, overrides `self.cfg.grad_checkpoint` for this call: the
        per-patch decision (`syntofi.model.tile_patch.Patch.needs_checkpoint`) is made when a patch is
        built. The output is identical either way.
        """
        if self.needs_edge_attr and edge_attr is None:
            raise ValueError(f"encoder {self.cfg.encoder!r} needs turn features but edge_attr is None")
        # Checkpoint only when a backward graph is being built; the input features never require grad,
        # so `x.requires_grad` would be the wrong test.
        flag = self.cfg.grad_checkpoint if grad_checkpoint is None else grad_checkpoint
        ckpt = bool(flag) and self.training and torch.is_grad_enabled()
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    self._layer, x, edge_index, edge_attr, i, batch, use_reentrant=False)
            else:
                x = self._layer(x, edge_index, edge_attr, i, batch)
        return x

    def _layer(self, x: torch.Tensor, edge_index: torch.Tensor,
               edge_attr: torch.Tensor | None, i: int,
               batch: torch.Tensor | None = None) -> torch.Tensor:
        conv, norm = self.convs[i], self.norms[i]
        out = conv(x, edge_index, edge_attr) if self.needs_edge_attr else conv(x, edge_index)
        if i < self.cfg.num_layers - 1:
            # Pass `batch` so a disjoint union of tiles is normalized per tile; batch=None = one graph.
            normed = norm(out, batch) if isinstance(norm, GraphNorm) else norm(out)
            out = self.dropout(self.act(normed))
        return x + out if self.residual[i] else out
