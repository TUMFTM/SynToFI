"""The shuffled prior's control: each demand scenario keeps its flow values, but their link to the network is broken."""
import torch

from syntofi.model.pretrain import shuffled_share


def test_shuffle_permutes_scored_values_only_and_is_seeded():
    share = torch.arange(30, dtype=torch.float32).reshape(3, 10)
    scored = torch.tensor([True] * 8 + [False] * 2)
    out = shuffled_share(share, scored, seed=42, city="adelaide_20km")
    assert torch.equal(out[:, 8:], share[:, 8:])                      # halo untouched
    for ep in range(3):
        assert torch.equal(out[ep, :8].sort().values, share[ep, :8])   # same values, per demand scenario
    assert not torch.equal(out[:, :8], share[:, :8])                    # but moved
    assert torch.equal(out, shuffled_share(share, scored, seed=42, city="adelaide_20km"))
    assert not torch.equal(out, shuffled_share(share, scored, seed=43, city="adelaide_20km"))
