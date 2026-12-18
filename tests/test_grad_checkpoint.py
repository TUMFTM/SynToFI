"""Gradient checkpointing must be a pure memory/compute trade — never a numerics change.

GPU memory for this encoder is dominated by per-EDGE message tensors, not nodes: every layer retains
(E, hidden) several times over per direction, and in the dual graph turns outnumber segments. For
a 20 km city with ~225k segments and ~454k turns (15 layers, hidden size 256, fp32) that is ~58 GB.
Checkpointing recomputes each layer in the backward pass instead, cutting it to ~7.8 GB for ~30 %
more compute.

The trade is only acceptable if it is EXACT, so these tests check bit-identical loss and gradients
(dropout included, which needs the checkpoint call to preserve RNG state) and that the flag is
inert outside training.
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
    dropout: float = 0.1          # non-zero on purpose: exercises RNG preservation
    edge_dim: int = 4
    attn_heads: int = 1
    grad_checkpoint: bool = False
    residual: bool = False


def _run(ckpt: bool, encoder: str):
    torch.manual_seed(0)
    n, e = 400, 900
    x0 = torch.randn(n, 7)
    ei = torch.randint(0, n, (2, e))
    ea = torch.randn(e, 4)
    torch.manual_seed(1)
    model = GNNEncoder(_Cfg(encoder=encoder, grad_checkpoint=ckpt))
    model.train()
    # Input does NOT require grad — this is what training actually does (features are data; only
    # parameters need grad). A grad-requiring input here would hide a guard that checks
    # `x.requires_grad` and so never engages checkpointing in training.
    x = x0.clone()
    torch.manual_seed(7)                       # identical dropout draw for both paths
    loss = model(x, ei, ea if model.needs_edge_attr else None).square().mean()
    loss.backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return loss.detach().clone(), grads


@pytest.mark.parametrize("encoder", ["flowsplit_turn", "sage"])
def test_checkpointing_is_bit_identical(encoder):
    """Same loss and same gradients, to the bit — including through dropout."""
    l_off, g_off = _run(False, encoder)
    l_on, g_on = _run(True, encoder)
    assert torch.equal(l_off, l_on), f"{encoder}: loss changed under checkpointing"
    assert torch.equal(g_off, g_on), (
        f"{encoder}: parameter gradients changed, max|diff|={(g_off - g_on).abs().max():.3e}")


def test_flag_is_inert_without_training_or_grad():
    """Under no_grad the flag must no-op rather than raise, because the same encoder runs the
    zero-shot evaluations. Checkpointing needs grad to be ENABLED, not the input to require it."""
    torch.manual_seed(0)
    n, e = 200, 500
    x, ei, ea = torch.randn(n, 7), torch.randint(0, n, (2, e)), torch.randn(e, 4)
    model = GNNEncoder(_Cfg(grad_checkpoint=True))
    model.eval()
    with torch.no_grad():
        assert model(x, ei, ea).shape == (n, 16)
    model.train()                              # training mode, but grad disabled -> still no-op
    with torch.no_grad():
        assert model(x, ei, ea).shape == (n, 16)


def test_forward_override_matches_cfg_and_wins_when_they_disagree():
    """The per-patch policy calls `encoder(..., grad_checkpoint=patch.needs_checkpoint)`
    per forward instead of relying on the single model-wide `cfg.grad_checkpoint`. The override must
    (a) reproduce cfg's bit-identical result when it agrees with cfg, and (b) actually take effect
    when it disagrees — a patch flagged needs_checkpoint=True must checkpoint even if the model's
    cfg.grad_checkpoint is False (and vice versa)."""
    torch.manual_seed(0)
    n, e = 300, 700
    x, ei, ea = torch.randn(n, 7), torch.randint(0, n, (2, e)), torch.randn(e, 4)

    for cfg_flag in (False, True):
        model = GNNEncoder(_Cfg(grad_checkpoint=cfg_flag))
        model.train()
        calls = {"n": 0}
        real = torch.utils.checkpoint.checkpoint

        def spy(*a, **k):
            calls["n"] += 1
            return real(*a, **k)

        torch.utils.checkpoint.checkpoint = spy
        try:
            model(x, ei, ea, grad_checkpoint=None).sum().backward()   # None -> defers to cfg
            assert calls["n"] == (6 if cfg_flag else 0), f"cfg={cfg_flag}: override=None disagreed"
            for p in model.parameters():
                p.grad = None
            calls["n"] = 0
            model(x, ei, ea, grad_checkpoint=not cfg_flag).sum().backward()   # override flips it
            assert calls["n"] == (0 if cfg_flag else 6), f"cfg={cfg_flag}: override failed to flip"
        finally:
            torch.utils.checkpoint.checkpoint = real


@pytest.mark.parametrize("encoder", ["flowsplit_turn", "sage"])
def test_checkpointing_actually_engages_on_the_training_path(encoder):
    """A memory optimisation that silently does nothing is worse than none, because the
    out-of-memory error it should prevent still happens while the flag says it should not. Assert the
    checkpoint call is really made, with an input that does NOT require grad (as in training), and
    really NOT made when grad is disabled (as in the zero-shot evaluations)."""
    calls = {"n": 0}
    real = torch.utils.checkpoint.checkpoint

    def spy(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    torch.manual_seed(0)
    n, e = 300, 700
    x, ei, ea = torch.randn(n, 7), torch.randint(0, n, (2, e)), torch.randn(e, 4)
    cfg = _Cfg(encoder=encoder, grad_checkpoint=True)
    model = GNNEncoder(cfg)
    model.train()
    torch.utils.checkpoint.checkpoint = spy
    try:
        model(x, ei, ea if model.needs_edge_attr else None).sum().backward()
        assert calls["n"] == cfg.num_layers, (
            f"{encoder}: checkpoint() called {calls['n']}x, expected {cfg.num_layers} — "
            "checkpointing is silently OFF on the training path")
        calls["n"] = 0
        with torch.no_grad():                     # the zero-shot eval path
            model(x, ei, ea if model.needs_edge_attr else None)
        assert calls["n"] == 0, f"{encoder}: checkpointing ran under no_grad ({calls['n']}x)"
    finally:
        torch.utils.checkpoint.checkpoint = real
