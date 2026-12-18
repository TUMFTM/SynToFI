"""The fast forms in the training step must give exactly what their plain reference gives.

Three invariants, one per shortcut that could alter a result:

  1. **The message linear runs before the gather.** `FlowSplitTurnAttnConv._branch` computes
     `lin(x)[src]` rather than `lin(x[src])`: the same value, but the matmul runs over segments
     instead of turns. Checked against an explicit gather-then-linear reference on outputs and
     gradients.
  2. **The reveal draw does not depend on where the permutation is sliced.** The trainers slice
     the numpy permutation on the host before moving it to the device, and read a cached
     `n_scored`. Both must select the IDENTICAL segment set for a given seed: a different reveal
     set is a different experiment.
  3. **The curve loss does not depend on when the host syncs.** `CurveRecorder.observe` accepts a
     0-d tensor and defers the host sync to the checkpoint. The interval mean must match eager
     `float()`.
"""
import numpy as np
import pytest
import torch

from syntofi.model.encoder import FlowSplitTurnAttnConv
from syntofi.utils.curve_recorder import CurveRecorder

TOL = 1e-6          # tolerance for "the same result"


def _reference_branch(conv, x, src, dst, lin, att, group, scatter_to, n, edge_attr=None):
    """The reference form: gather to edges FIRST, then apply the linear."""
    from torch_geometric.utils import softmax as grouped_softmax

    w = grouped_softmax(att(x, src, dst, edge_attr), group, num_nodes=n)
    out = x.new_zeros(n, lin.out_features)
    return out.index_add_(0, scatter_to, lin(x[src]) * w.unsqueeze(-1))


def _reference_forward(conv, x, edge_index, edge_attr=None):
    src, dst, n = edge_index[0], edge_index[1], x.size(0)
    fwd = _reference_branch(conv, x, src, dst, conv.lin_fwd, conv.att_fwd, src, dst, n, edge_attr)
    rev = _reference_branch(conv, x, dst, src, conv.lin_rev, conv.att_rev, dst, src, n, edge_attr)
    return fwd + rev + conv.lin_self(x)


def test_hoisted_linear_matches_gather_then_linear():
    """E > N, as in the dual graph — the case the hoist exists for."""
    in_dim, out_dim, n, e = 24, 32, 300, 700
    torch.manual_seed(3)
    conv = FlowSplitTurnAttnConv(in_dim, out_dim, edge_dim=3)
    torch.manual_seed(11)
    x = torch.randn(n, in_dim)
    edge_index = torch.randint(0, n, (2, e))
    ea = torch.randn(e, 3)

    live = conv(x, edge_index, ea)
    ref = _reference_forward(conv, x, edge_index, ea)
    assert torch.allclose(live, ref, atol=TOL, rtol=TOL), "hoisted linear changed the output"

    # gradients too — a forward that matches but a backward that does not would still fork training
    g_live = torch.autograd.grad(live.square().mean(), list(conv.parameters()), retain_graph=True)
    g_ref = torch.autograd.grad(ref.square().mean(), list(conv.parameters()))
    for a, b in zip(g_live, g_ref):
        assert torch.allclose(a, b, atol=TOL, rtol=TOL), "hoisted linear changed a gradient"


def test_reveal_draw_is_unchanged_by_host_side_slicing():
    """Slicing the permutation before the device copy must select the same segments."""
    pool = torch.arange(50, 4000)
    n_scored = 5000

    def old(seed):
        rng = np.random.default_rng(seed)
        frac = float(np.exp(rng.uniform(np.log(0.01), np.log(0.20))))
        n_rev = min(pool.numel() - 1, max(1, int(round(frac * n_scored))))
        perm = torch.from_numpy(rng.permutation(pool.numel()))
        return pool[perm[:n_rev]]

    def new(seed):
        rng = np.random.default_rng(seed)
        frac = float(np.exp(rng.uniform(np.log(0.01), np.log(0.20))))
        n_rev = min(pool.numel() - 1, max(1, int(round(frac * n_scored))))
        perm = torch.from_numpy(rng.permutation(pool.numel())[:n_rev])
        return pool[perm]

    for seed in (0, 1, 42):
        assert torch.equal(old(seed), new(seed))


@pytest.mark.parametrize("module,attr", [
    ("syntofi.model.pretrain", "Pretrainer"),
    ("syntofi.model.finetune", "Finetuner"),
])
def test_every_trainer_seeds_torch(module, attr):
    """Each trainer must pin torch's global RNG, not just numpy's.

    Otherwise weight init and dropout are unseeded and the same command run twice gives different
    numbers. This asserts on the SOURCE rather than by running a trainer (which needs synthetic
    flows on disk), because the failure is silent: an unseeded run still produces plausible
    numbers, just different ones.
    """
    import importlib
    import inspect

    cls = getattr(importlib.import_module(module), attr)
    fn = cls.setup if hasattr(cls, "setup") else cls.__init__
    assert "manual_seed" in inspect.getsource(fn), \
        f"{attr} does not seed torch — its runs will not reproduce from (inputs, commit, seed)"


def test_curve_recorder_defers_the_host_sync():
    """A 0-d tensor and its float must produce the same interval mean."""
    losses = [0.5, 0.25, 0.125, 0.0625]
    eager, lazy = CurveRecorder(), CurveRecorder()
    for v in losses:
        eager.observe(float(v))
        lazy.observe(torch.tensor(v))
    a = eager.checkpoint(step=1, val_nmae=0.3)
    b = lazy.checkpoint(step=1, val_nmae=0.3)
    assert a["train_loss"] == b["train_loss"] == pytest.approx(np.mean(losses))
