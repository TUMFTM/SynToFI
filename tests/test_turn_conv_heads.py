"""Multi-head TurnGNN convolution: one head keeps the single-head layout, more heads normalise per
head and average, and construction draws a fixed random sequence."""
import torch

from syntofi.model.encoder import FlowSplitTurnAttnConv


def _graph():
    torch.manual_seed(0)
    x = torch.randn(5, 8)
    ei = torch.tensor([[0, 0, 1, 2, 3, 3], [1, 2, 3, 3, 4, 0]])
    return x, ei, torch.randn(ei.size(1), 3)


def test_one_head_keeps_the_recorded_layout_and_output():
    x, ei, ea = _graph()
    conv = FlowSplitTurnAttnConv(8, 6, edge_dim=3)
    shapes = {k: tuple(v.shape) for k, v in conv.state_dict().items()}
    assert shapes["lin_fwd.weight"] == (6, 8) and shapes["att_fwd.p_out.weight"] == (1, 32)
    from torch_geometric.utils import softmax
    src, dst = ei
    w = softmax(conv.att_fwd(x, src, dst, ea), src, num_nodes=5)
    fwd = torch.zeros(5, 6).index_add_(0, dst, conv.lin_fwd(x)[src] * w.unsqueeze(-1))
    w = softmax(conv.att_rev(x, dst, src, ea), dst, num_nodes=5)
    rev = torch.zeros(5, 6).index_add_(0, src, conv.lin_rev(x)[dst] * w.unsqueeze(-1))
    assert torch.equal(conv(x, ei, ea), fwd + rev + conv.lin_self(x))


def test_heads_split_per_head_and_average():
    x, ei, ea = _graph()
    conv = FlowSplitTurnAttnConv(8, 6, edge_dim=3, heads=4)
    assert conv(x, ei, ea).shape == (5, 6)
    from torch_geometric.utils import softmax, scatter
    w = softmax(conv.att_fwd(x, ei[0], ei[1], ea), ei[0], num_nodes=5)
    assert w.shape == (6, 4)
    sums = scatter(w, ei[0], dim=0, dim_size=5, reduce="sum")
    assert torch.allclose(sums[[0, 1, 2, 3]], torch.ones(4, 4))   # node 4 has no out-turn


def test_construction_draws_the_recorded_rng_sequence():
    """The constructor draws two linear scorers (and, for heads>1, single-head message maps) and
    then replaces them. These draws must stay, or every later init and dropout mask shifts and the
    published priors no longer reproduce from their seeds."""
    from torch import nn
    from syntofi.model.encoder import _ProjScorer
    for heads in (1, 4):
        torch.manual_seed(0)
        FlowSplitTurnAttnConv(8, 6, edge_dim=3, heads=heads)
        got = torch.rand(3)
        torch.manual_seed(0)
        for shape in [(8, 6)] * 3 + [(16, 1)] * 2 + ([(8, 24)] * 2 if heads > 1 else []):
            nn.Linear(*shape)
        _ProjScorer(8, 32, 3, heads), _ProjScorer(8, 32, 3, heads)
        assert torch.equal(got, torch.rand(3)), f"heads={heads}: RNG sequence moved"
