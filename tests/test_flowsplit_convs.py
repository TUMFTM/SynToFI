"""The TurnGNN convolution (`flowsplit_turn`): turn-split attention over each segment's outgoing turns.

What defines it is the normalization AXIS: weights sum to 1 over each segment's OUTGOING
turns (a turn split), not over a target's in-neighbours as in GAT. These tests pin that axis and
show that the turn conv's projection scorer lets the split depend on the source segment.
"""
import pytest
import torch
from torch_geometric.utils import softmax as grouped_softmax

from syntofi.features.turn_features import TURN_FEATURES
from syntofi.model.encoder import _CONV, DIR_AWARE, resolve_encoder

TURN_ARMS = ("flowsplit_turn",)

# node 0 has three turns, node 1 has one — an uneven out-degree is the whole point
EDGE_INDEX = torch.tensor([[0, 0, 0, 1], [1, 2, 3, 2]])
N, IN, OUT = 4, 5, 7


def _build(name):
    Conv = _CONV[name]
    if getattr(Conv, "NEEDS_EDGE_DIM", False):
        return Conv(IN, OUT, edge_dim=len(TURN_FEATURES))
    return Conv(IN, OUT)


def _call(conv, x, edge_attr):
    if getattr(type(conv), "NEEDS_EDGE_DIM", False):
        return conv(x, EDGE_INDEX, edge_attr)
    return conv(x, EDGE_INDEX)


@pytest.mark.parametrize("name", TURN_ARMS)
def test_forward_backward_and_shape(name):
    conv = _build(name)
    x = torch.randn(N, IN, requires_grad=True)
    ea = torch.randn(EDGE_INDEX.shape[1], len(TURN_FEATURES))
    out = _call(conv, x, ea)
    assert out.shape == (N, OUT)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("name", TURN_ARMS)
def test_every_arm_is_direction_aware(name):
    """dirbidir must NOT remap these to dirsage — they split direction internally."""
    assert name in DIR_AWARE
    assert resolve_encoder(name, "dirbidir") == name


def test_out_split_fractions_sum_to_one_per_source():
    """The defining property of the family, on the forward branch."""
    w = grouped_softmax(torch.randn(EDGE_INDEX.shape[1]), EDGE_INDEX[0], num_nodes=N)
    for node in (0, 1):
        assert w[EDGE_INDEX[0] == node].sum().item() == pytest.approx(1.0)


def test_projection_scorer_split_depends_on_the_source():
    """`flowsplit_turn`'s projection scorer is nonlinear, so the source term does not factorize
    out of the source-grouped softmax and the split can depend on the (source, target, turn) triple."""
    conv = _build("flowsplit_turn")
    x = torch.randn(N, IN)
    src, dst = EDGE_INDEX[0], EDGE_INDEX[1]
    ea = torch.randn(src.numel(), len(TURN_FEATURES))
    w_before = grouped_softmax(conv.att_fwd(x, src, dst, ea), src, num_nodes=N)
    x2 = x.clone()
    x2[0] = x2[0] + 5.0                           # perturb ONLY the source node
    w_after = grouped_softmax(conv.att_fwd(x2, src, dst, ea), src, num_nodes=N)
    assert not torch.allclose(w_before, w_after, atol=1e-4)


@pytest.mark.parametrize("name", TURN_ARMS)
def test_turn_arms_use_the_turn_features(name):
    """Not inert: changing the turn geometry must move the split.

    Changing edge 0 alone, one of node 0's three competing turns, isolates sensitivity to
    its geometry while the node features and other turns stay fixed.
    """
    conv = _build(name)
    conv.eval()
    x = torch.randn(N, IN)
    ea = torch.randn(EDGE_INDEX.shape[1], len(TURN_FEATURES))
    ea2 = ea.clone()
    ea2[0, 1] += 2.0                              # cos(dtheta) on ONE of node 0's three turns
    assert not torch.allclose(_call(conv, x, ea), _call(conv, x, ea2), atol=1e-5)


@pytest.mark.parametrize("name", TURN_ARMS)
def test_turn_arms_fail_loudly_without_edge_attr(name):
    conv = _build(name)
    with pytest.raises(ValueError, match="edge_attr|turn"):
        conv(torch.randn(N, IN), EDGE_INDEX, None)


@pytest.mark.parametrize("name", TURN_ARMS)
def test_turn_arms_require_edge_dim(name):
    with pytest.raises(ValueError, match="edge_dim"):
        _CONV[name](IN, OUT, edge_dim=0)


def test_supported_convolution_registry():
    assert set(_CONV) == {"sage", "dirsage", "flowsplit_turn", "dirgatv2"}
    assert set(DIR_AWARE) == {"dirsage", "flowsplit_turn", "dirgatv2"}
    with pytest.raises(ValueError, match="unknown_encoder"):
        resolve_encoder("unknown_encoder", "dirbidir")


def test_gatv2_arm_is_direction_aware_turn_aware_and_multihead():
    """`gat` under dirbidir builds the matched GATv2 arm: two branches + self term, turn features required."""
    assert resolve_encoder("gat", "dirbidir") == "dirgatv2" and "dirgatv2" in DIR_AWARE
    Conv, ea = _CONV["dirgatv2"], torch.randn(EDGE_INDEX.shape[1], len(TURN_FEATURES))
    for heads in (1, 4):
        conv = Conv(IN, OUT, edge_dim=len(TURN_FEATURES), heads=heads)
        x = torch.randn(N, IN, requires_grad=True)
        out = conv(x, EDGE_INDEX, ea)
        assert out.shape == (N, OUT)
        out.sum().backward()
        assert torch.isfinite(x.grad).all()
    with pytest.raises(ValueError, match="edge_attr"):
        conv(torch.randn(N, IN), EDGE_INDEX, None)
    with pytest.raises(ValueError, match="edge_dim"):
        Conv(IN, OUT, edge_dim=0)
    # upstream and downstream information both reach a node: perturb a pure sink and a pure source
    conv.eval()
    x = torch.randn(N, IN)
    x_sink = x.clone(); x_sink[2] += 1.0       # node 2 only receives
    x_src = x.clone(); x_src[0] += 1.0         # node 0 only sends
    base = conv(x, EDGE_INDEX, ea)
    assert not torch.allclose(base[0], conv(x_sink, EDGE_INDEX, ea)[0], atol=1e-5)   # reverse branch
    assert not torch.allclose(base[1], conv(x_src, EDGE_INDEX, ea)[1], atol=1e-5)    # forward branch
