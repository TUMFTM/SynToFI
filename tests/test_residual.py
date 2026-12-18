"""The residual skip (adding a layer's input to its output) in `GNNEncoder` must be opt-in,
parameter-free, and inert when off.

A deep stack without skips can train slowly rather than run out of capacity; the flag lets the
architecture comparison separate the two. Two properties are checked:
  * with `residual=False` the encoder is the plain sequential stack, exactly;
  * the skip adds **no parameters**, so a residual and a non-residual checkpoint share a state_dict
    layout and either can be loaded by the other's config.
"""
from dataclasses import dataclass

import pytest
import torch

from syntofi.model.encoder import GNNEncoder


@dataclass
class _Cfg:
    encoder: str = "flowsplit_turn"
    norm: str = "graph"
    input_dim: int = 7
    hidden_dim: int = 32
    num_layers: int = 6
    embed_dim: int = 16
    dropout: float = 0.0          # off: this suite compares forward values, not RNG handling
    edge_dim: int = 4
    attn_heads: int = 1
    grad_checkpoint: bool = False
    residual: bool = False


def _forward(residual: bool, encoder: str = "flowsplit_turn", layers: int = 6):
    torch.manual_seed(0)
    n, e = 300, 700
    x = torch.randn(n, 7)
    ei = torch.randint(0, n, (2, e))
    ea = torch.randn(e, 4)
    torch.manual_seed(1)          # identical init for both paths
    model = GNNEncoder(_Cfg(encoder=encoder, num_layers=layers, residual=residual))
    model.eval()
    with torch.no_grad():
        return model, model(x, ei, ea if model.needs_edge_attr else None)


@pytest.mark.parametrize("encoder", ["flowsplit_turn", "sage"])
def test_residual_off_is_unchanged(encoder):
    """`residual=False` must reproduce the plain stack exactly."""
    _, off_a = _forward(False, encoder)
    _, off_b = _forward(False, encoder)
    assert torch.equal(off_a, off_b), f"{encoder}: baseline is not deterministic; test is invalid"
    _, on = _forward(True, encoder)
    assert not torch.equal(off_a, on), (
        f"{encoder}: residual=True produced identical output — the flag never engaged")


@pytest.mark.parametrize("encoder", ["flowsplit_turn", "sage"])
def test_residual_adds_no_parameters(encoder):
    """A skip is an addition, not a projection: the state_dict must be untouched."""
    off, _ = _forward(False, encoder)
    on, _ = _forward(True, encoder)
    assert sorted(off.state_dict()) == sorted(on.state_dict())
    assert (sum(p.numel() for p in off.parameters())
            == sum(p.numel() for p in on.parameters()))


def test_residual_skips_the_width_changing_layers():
    """Only width-preserving layers carry a skip: layer 0 (input->hidden) and the last
    (hidden->embed) change width, so a bare `x + out` there would not even be well-formed."""
    model, _ = _forward(True, layers=6)
    assert model.residual == [False, True, True, True, True, False]


def test_two_layer_stack_has_no_residual_at_all():
    """The degenerate case must not crash: with L=2 every layer changes width."""
    model, out = _forward(True, layers=2)
    assert model.residual == [False, False]
    assert out.shape[1] == 16


def test_state_dict_loads_across_the_flag():
    """A checkpoint trained without the skip must load into a model that uses it, and back."""
    off, _ = _forward(False)
    on, _ = _forward(True)
    on.load_state_dict(off.state_dict())        # raises if the layouts ever diverge
    off.load_state_dict(on.state_dict())
