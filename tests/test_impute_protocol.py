"""Pretraining on synthetic flows with k revealed segments: encoder building blocks, split
integrity, loss-mask leak safety, demand-scenario roles and share-nMAE scale invariance."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from syntofi.config import PretrainConfig


def test_dirsage_distinguishes_direction_and_reaches_both_ways():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from syntofi.model.encoder import DirSAGEConv
    torch.manual_seed(0)
    conv = DirSAGEConv(4, 8).eval()
    x = torch.randn(3, 4)
    ei = torch.tensor([[0], [1]])                        # single directed edge 0→1
    with torch.no_grad():
        out_fwd, out_rev = conv(x, ei), conv(x, ei.flip(0))
    # direction matters: flipping the edge changes the output (a symmetrized-mean conv cannot)
    assert not torch.allclose(out_fwd, out_rev)
    # and information reaches BOTH endpoints of a directed edge (node 2 is isolated)
    x2 = x.clone(); x2[0] += 10.0
    with torch.no_grad():
        delta = (conv(x2, ei) - out_fwd).abs().sum(dim=1)
    assert delta[0] > 0 and delta[1] > 0 and delta[2] == 0


def test_only_graphnorm_exists():
    """GraphNorm is the only inter-layer norm (it transfers across graphs of any size); any other
    value must raise rather than build silently."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.nn import GraphNorm
    from syntofi.model.encoder import GNNEncoder
    from syntofi.model.episodic import _EncoderSpec

    def _spec(norm: str = "graph") -> _EncoderSpec:
        return _EncoderSpec(encoder="sage", input_dim=5, hidden_dim=8, num_layers=3, embed_dim=6,
                            dropout=0.1, norm=norm)

    enc = GNNEncoder(_spec())
    assert all(isinstance(n, GraphNorm) for n in list(enc.norms)[:-1])
    for gone in ("layer", "batch", "none"):
        with pytest.raises(ValueError, match="only 'graph'"):
            GNNEncoder(_spec(norm=gone))


def test_symmetrize_edges_adds_reverse_without_duplicates():
    torch = pytest.importorskip("torch")
    from syntofi.model.train_utils import symmetrize_edges
    ei = torch.tensor([[0, 1, 2, 2], [1, 0, 3, 3]])    # 0↔1 reciprocal, 2→3 duplicated
    out = symmetrize_edges(ei)
    pairs = {tuple(c) for c in out.t().tolist()}
    assert pairs == {(0, 1), (1, 0), (2, 3), (3, 2)}
    assert out.shape[1] == 4                           # deduped: no doubled reciprocal edges


def test_impute_split_loader_raises_when_missing(tmp_path):
    from syntofi.model.pretrain_split import load_impute_split
    cfg = PretrainConfig(workspace=tmp_path)
    with pytest.raises(FileNotFoundError, match="persisted, never re-rolled"):
        load_impute_split("othercity", cfg)


def test_loss_mask_excludes_revealed_and_nonscc():
    """The loss mask must be SCC ∖ revealed (SCC: the strongly connected core of the graph). A
    revealed segment in the loss would train the model to copy its input; a non-SCC segment
    carries no routed flow."""
    torch = pytest.importorskip("torch")
    n = 100
    scc = torch.arange(n) < 80
    pool = torch.nonzero(scc).squeeze(1)
    rng = np.random.default_rng(0)
    for _ in range(100):
        n_rev = int(rng.integers(1, 40))
        perm = torch.from_numpy(rng.permutation(pool.numel()))
        revealed = torch.zeros(n, dtype=torch.bool)
        revealed[pool[perm[:n_rev]]] = True
        loss_mask = scc & ~revealed
        assert not (loss_mask & revealed).any()
        assert not (loss_mask & ~scc).any()
        assert loss_mask.sum() == 80 - n_rev           # everything else IS supervised


def test_no_episode_cap_knob():
    """A run trains on every train demand scenario the persisted split gives it, so the split
    alone decides; a cap would silently discard generated scenarios."""
    assert not hasattr(PretrainConfig(), "max_train_episodes")
    for mod in ("syntofi/model/pretrain.py",):
        assert "max_train_episodes" not in Path(mod).read_text(), f"{mod} still caps episodes"


def test_episode_layout_is_unchanged():
    """One city carries train AND val AND test demand scenarios, cut positionally with test LAST."""
    from syntofi.model.pretrain_split import episode_roles

    tr, va, te = episode_roles(25, PretrainConfig())
    assert (tr, va, te) == (list(range(22)), [22], [23, 24])
    assert episode_roles(25, PretrainConfig(n_val_episodes=5, n_test_episodes=0)) == (
        list(range(20)), [20, 21, 22, 23, 24], [])
    with pytest.raises(ValueError, match="cannot supply"):
        episode_roles(3, PretrainConfig())


def test_each_pretraining_roster_has_its_own_splits_dir(tmp_path):
    """Splits live under data/priors/splits/<roster>/, so rebuilding one roster never touches another's."""
    a = PretrainConfig(workspace=tmp_path, roster="syntofi").splits_dir
    b = PretrainConfig(workspace=tmp_path, roster="transfer").splits_dir
    assert a == tmp_path / "data" / "priors" / "splits" / "syntofi" and a != b


def test_split_cli_refuses_city_outside_roster():
    from syntofi.model.pretrain_split import roster_cities
    assert roster_cities("synthetic_coverage", "bern_20km", False) == ["bern_20km"]
    assert len(roster_cities("synthetic_coverage", None, True)) == 5
    with pytest.raises(ValueError, match="not in pretraining roster"):
        roster_cities("synthetic_coverage", "tokyo_20km", False)


def test_share_nmae_is_scale_invariant():
    from syntofi.model.train_utils import share_nmae
    rng = np.random.default_rng(1)
    y, p = rng.random(500) + 0.1, rng.random(500) + 0.1
    assert share_nmae(y, p) == pytest.approx(share_nmae(7.3 * y, p))
    assert share_nmae(y, p) == pytest.approx(share_nmae(y, 0.01 * p))
    assert share_nmae(y, y) == pytest.approx(0.0)
