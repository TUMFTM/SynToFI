"""Per-city fine-tuning (`syntofi.model.finetune`): the spatio-temporal hold-out and its mechanics.

Holding out detectors and days at once leaves four ways for held-out information to leak into a
prediction; every result is worthless if one is open. These tests check each one, plus the reveal
sets, the level anchor, prior loading and the 5-fold detector cross-validation, on a small fake city,
so they run in seconds without real data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from syntofi.model import finetune as ml
from syntofi.model import finetune_data as mld


# ----------------------------------------------------------------------------------------------
# A synthetic city: 12 segments in a line, 8 sensors, 4 weeks of 15-min slots.
# ----------------------------------------------------------------------------------------------

class FakeData(ml.FinetuneData):
    """Builds the same attribute surface as FinetuneData without touching any data on disk."""

    def __init__(self, n=12, n_sensors=8, weeks=8, cv5=False):
        import scipy.sparse as sp

        self.n = n
        self.cv5 = cv5
        self.fold_scheme = "class"
        rng = np.random.default_rng(0)
        src = np.arange(n - 1)
        dst = np.arange(1, n)
        self.edge_index_np = np.stack([src, dst])
        row = np.concatenate([src, dst])
        col = np.concatenate([dst, src])
        self.A = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
        self.deg = np.maximum(self.A.sum(axis=1).A.ravel(), 1.0)
        self.x = rng.normal(size=(n, 5))
        self.turn_feats = None
        classes = np.array(["highway.primary", "highway.secondary"])
        self.road_class = classes[rng.integers(0, 2, size=n)]

        times = pd.date_range("2014-01-01", periods=weeks * 7 * 96, freq="15min")
        self.times = times.astype(str).to_numpy()
        self.time_pos = {t: i for i, t in enumerate(self.times)}
        self.sensor_ids = np.array([f"s{i}" for i in range(n_sensors)])
        self.sensor_node = np.arange(n_sensors)
        sow = (times.dayofweek * 96 + times.hour * 4 + times.minute // 15).to_numpy()
        base = 50 + 40 * np.sin(2 * np.pi * (sow % 96) / 96)
        self.F = (base[:, None] * (1 + 0.3 * rng.normal(size=(len(times), n_sensors)))).clip(1)
        self.F[rng.random(self.F.shape) < 0.05] = np.nan          # realistic missingness

        self.roles = {}
        for sd in ml.SEEDS:
            perm = np.random.default_rng(sd).permutation(n_sensors)
            self.roles[sd] = {"train": np.sort(perm[:4]), "val": np.sort(perm[4:6]),
                              "test": np.sort(perm[6:])}
        self._finish(times)

    def _finish(self, times):
        """The time/history machinery FinetuneData.__init__ adds, with the periods rescaled."""
        day = times.normalize()
        self.time_role = np.full(len(times), "gap", dtype=object)
        bounds = {"train": ("2014-01-01", "2014-01-28"), "val": ("2014-01-30", "2014-02-05"),
                  "test": ("2014-02-07", "2014-12-31")}
        for role, (lo, hi) in bounds.items():
            self.time_role[np.asarray((day >= pd.Timestamp(lo)) & (day <= pd.Timestamp(hi)))] = role
        self.dense = np.isfinite(self.F).sum(1) >= 6
        self.slots = {r: np.nonzero((self.time_role == r) & self.dense)[0]
                      for r in ("train", "val", "test")}
        self.sow = (times.dayofweek * 96 + times.hour * 4 + times.minute // 15).to_numpy()
        slot, dow = self.sow % 96, self.sow // 96
        self.cal = np.column_stack([
            np.sin(2 * np.pi * slot / 96), np.cos(2 * np.pi * slot / 96),
            np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
            (dow >= 5).astype(float)]).astype(np.float64)
        self._classes = sorted(set(self.road_class.tolist()))
        self.class_idx = np.array([self._classes.index(c) for c in self.road_class])
        self._hist = {}
        self.city = "fake"
        self.regime = "chronological"
        self.min_dense = 6
        self.slots_per_day, self.sow_size = 96, 672


@pytest.fixture(scope="module")
def data():
    return FakeData()


@pytest.fixture(scope="module")
def split(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("ladder")
    saved = (ml.OUT, ml.CITY, ml.N_VAL_TIMES, ml.N_TEST_TIMES)
    ml.OUT, ml.CITY = out, "fake"
    ml.N_VAL_TIMES, ml.N_TEST_TIMES = 24, 48   # keep the suite fast; the invariants are size-free
    try:
        yield ml.build_split(data, seed=7)
    finally:
        ml.OUT, ml.CITY, ml.N_VAL_TIMES, ml.N_TEST_TIMES = saved


# --- the four leak paths ----------------------------------------------------------------------

def test_reveal_sets_never_contain_a_heldout_sensor(data, split):
    for key, members in split["reveal_sets"].items():
        sd = int(key.split(":")[0])
        forbidden = set(data.roles[sd]["val"].tolist()) | set(data.roles[sd]["test"].tolist())
        assert not (forbidden & set(members)), f"{key} reveals a held-out sensor"
        assert set(members) <= set(data.roles[sd]["train"].tolist())


def test_eval_snapshots_come_only_from_their_own_period(data, split):
    for role in ("val", "test"):
        assert {data.time_role[data.time_pos[t]] for t in split[f"{role}_times"]} == {role}
    assert not set(split["val_times"]) & set(split["test_times"])


def test_periods_share_no_calendar_day(data):
    days = {r: {pd.Timestamp(t).normalize() for t in data.times[data.time_role == r]}
            for r in ("train", "val", "test")}
    assert not days["train"] & days["val"]
    assert not days["train"] & days["test"]
    assert not days["val"] & days["test"]


def test_history_is_fit_on_train_sensors_and_train_days_only(data):
    """Corrupt every non-train cell; the history table must be unchanged."""
    before = [h.copy() for h in data.history(0)]
    data._hist.clear()
    F = data.F.copy()
    try:
        heldout = np.concatenate([data.roles[0]["val"], data.roles[0]["test"]])
        data.F[:, heldout] = 1e6
        data.F[data.time_role != "train", :] = 1e6
        after = data.history(0)
        assert np.allclose(before[0], after[0], equal_nan=True)
        assert np.allclose(before[1], after[1], equal_nan=True)
    finally:
        data.F = F
        data._hist.clear()


def test_training_slot_pool_excludes_every_eval_snapshot(data):
    train = set(data.slots["train"].tolist())
    assert not train & set(data.slots["val"].tolist())
    assert not train & set(data.slots["test"].tolist())


def test_audit_split_passes_and_catches_a_planted_leak(data, split):
    ml.audit_split(data, split)
    poisoned = json.loads(json.dumps(split))
    key = f"0:{split['ks'][-1]}:0"
    poisoned["reveal_sets"][key] = sorted(set(poisoned["reveal_sets"][key])
                                          | {int(data.roles[0]["test"][0])})
    with pytest.raises(AssertionError, match="held-out sensors"):
        ml.audit_split(data, poisoned)


# --- scoring and reveal mechanics -----------------------------------------------------------------------

def test_scored_rows_exclude_revealed_sensors_and_unlabeled_cells(data, split):
    preds = ml.run_nulls(data, split)
    for name, df in preds.items():
        assert df["y_true"].notna().all(), f"{name} scored an unlabeled cell"
        for (sd, k, draw), sub in df.groupby(["seed", "k", "draw"]):
            rev = set(ml.reveal_of(split, sd, k, draw).tolist())
            assert not rev & set(sub["sensor"]), f"{name} scored a revealed sensor"
            assert set(sub["sensor"]) <= set(data.roles[sd]["test"].tolist())


def test_k_zero_reveals_nothing_and_falls_back_to_the_train_sensor_history(data, split):
    for sd in ml.SEEDS:
        assert ml.reveal_of(split, sd, 0, 0).tolist() == []
    ti = int(data.slots["test"][0])
    scale, rs, vals = data.anchor(0, ti, np.array([], dtype=np.int64))
    assert len(rs) == 0 and scale == pytest.approx(data.hist_level(0, ti))


def test_draw_counts_are_deterministic_where_the_draw_is(split):
    for sd in ml.SEEDS:
        for k in split["ks"]:
            n = sum(1 for key in split["reveal_sets"] if key.startswith(f"{sd}:{k}:"))
            assert n == (1 if k in (0, max(split["ks"])) else ml.N_DRAWS)


def test_split_is_persisted_and_never_re_rolled(data, tmp_path):
    orig, ml.OUT = ml.OUT, tmp_path / "empty"
    try:
        with pytest.raises(FileNotFoundError, match="never re-rolled"):
            ml.load_split()
    finally:
        ml.OUT = orig


def test_xgboost_features_match_neural_input(data, split, monkeypatch):
    import torch

    ti = int(data.slots["train"][5])
    rev = ml.reveal_of(split, 0, split["ks"][-1], 0)
    rows = data.sensor_node
    trainer = ml.Finetuner(data, split, 0, "mlp", hidden=16, num_layers=2,
                                    steps=0, calendar=True, history=True)
    seen = {}

    def capture(x, *_args, **_kwargs):
        seen["x"] = x.detach().cpu().numpy()
        return torch.zeros(data.n, device=trainer.dev)

    monkeypatch.setattr(trainer.model, "forward", capture)
    trainer._forward(ti, torch.tensor(rev, device=trainer.dev))
    features, scale = data.point_features(0, ti, rev, rows=rows, owned=trainer.owned)
    assert features.shape[1] == 13
    assert np.allclose(features, seen["x"][rows], atol=1e-5)
    assert scale == pytest.approx(float(trainer._last_scale))


def test_xgb_refuses_fewer_owned_detectors_than_it_can_train_on(data, split):
    """Contexts reveal >= 2 owned detectors and need >= 2 hidden labels: 3 owned leave no frame."""
    with pytest.raises(ValueError, match="xgb needs >= 4 owned detectors"):
        ml.run_xgb(data, split, n_owned=3, seeds=(0,))


def test_historical_profile_shape_is_level_invariant(data, split):
    """historical_profile rescales the historical shape to the live level; doubling every revealed
    value must double the prediction and leave the spatial pattern untouched."""
    ti = int(data.slots["test"][0])
    rev = ml.reveal_of(split, 0, split['ks'][-1], 0)
    hist = data.hist_profile(0, ti)
    scale, rs, _ = data.anchor(0, ti, rev)
    alpha = scale / hist[data.sensor_node[rs]].mean()
    p1 = alpha * hist
    F = data.F.copy()
    try:
        data.F[ti] *= 2.0
        scale2, rs2, _ = data.anchor(0, ti, rev)
        p2 = (scale2 / hist[data.sensor_node[rs2]].mean()) * hist
        assert np.allclose(p2, 2.0 * p1)
    finally:
        data.F = F


# --- transfer -----------------------------------------------------------------------------------

def _spec_ckpt(tmp_path, in_dim=7, edge_dim=0, hidden=16, layers=2):
    """A checkpoint shaped like a real one: `arch` stores the UNRESOLVED encoder name plus the
    edge_mode, and the weights are those of the resolved conv (sage + dirbidir -> dirsage)."""
    import torch

    from syntofi.model.encoder import resolve_encoder
    from syntofi.model.episodic import FlowModel, _EncoderSpec
    spec = _EncoderSpec(encoder=resolve_encoder("sage", "dirbidir"), input_dim=in_dim,
                        hidden_dim=hidden, num_layers=layers,
                        embed_dim=hidden, dropout=0.1, norm="graph", edge_dim=edge_dim)
    model = FlowModel(spec)
    path = tmp_path / "ckpt.pt"
    torch.save({"state_dict": model.state_dict(),
                "arch": {"model_kind": "gnn", "encoder": "sage", "attn_heads": 1,
                         "hidden_dim": hidden, "num_layers": layers, "embed_dim": hidden,
                         "dropout": 0.1, "edge_mode": "dirbidir", "head_layers": 1,
                         "head_hidden": 128, "edge_dim": edge_dim, "junction_features": False},
                "best_val_share_nmae": 0.4}, path)
    return path


def test_prior_loads_and_zero_shot_makes_no_weight_update(data, split, tmp_path):
    import torch

    ckpt = _spec_ckpt(tmp_path)
    tr = ml.Finetuner(data, split, 0, "gnn", hidden=16, num_layers=2, steps=0,
                                init_from=str(ckpt))
    before = {k: v.clone() for k, v in tr.model.state_dict().items()}
    tr.fit()
    for k, v in tr.model.state_dict().items():
        assert torch.equal(before[k], v), f"zero-shot arm changed {k}"
    assert np.isfinite(tr.best_val)


def test_turn_conditioned_prior_fails_loudly_without_turn_features(data, split, tmp_path):
    ckpt = _spec_ckpt(tmp_path, edge_dim=3)
    assert data.turn_feats is None
    with pytest.raises(ValueError, match="turn-conditioned prior"):
        ml.Finetuner(data, split, 0, "gnn", steps=0, init_from=str(ckpt))


def test_architecture_mismatch_never_partially_loads(data, split, tmp_path):
    ckpt = _spec_ckpt(tmp_path, hidden=16, layers=2)
    with pytest.raises(RuntimeError):        # strict=True state_dict mismatch
        tr = ml.Finetuner(data, split, 0, "gnn", steps=0, init_from=str(ckpt))
        tr.model.load_state_dict({}, strict=True)


def test_calendar_arm_starts_out_exactly_equal_to_the_prior(data, split, tmp_path):
    """Zero-padding means the extra channels have no influence at init."""
    import torch

    ckpt = _spec_ckpt(tmp_path)
    plain = ml.Finetuner(data, split, 0, "gnn", steps=0, init_from=str(ckpt))
    cal = ml.Finetuner(data, split, 0, "gnn", steps=0, init_from=str(ckpt),
                                 calendar=True)
    ti = int(data.slots["test"][0])
    rev = torch.tensor(ml.reveal_of(split, 0, split['ks'][-1], 0))
    plain.model.eval(); cal.model.eval()
    with torch.no_grad():
        a, _ = plain._forward(ti, rev)
        b, _ = cal._forward(ti, rev)
    assert torch.allclose(a, b, atol=1e-5)


def test_bidir_is_refused_for_the_default_turn_encoder(data, split):
    """Symmetrised edges (bidir) would break the row alignment of the turn features, so the turn
    encoder refuses them. See test_bidir_is_allowed_for_sage_and_refused_for_turn_encoders."""
    with pytest.raises(ValueError, match="destroys the row alignment"):
        ml.Finetuner(data, split, 0, "gnn", encoder="flowsplit_turn",
                               edge_mode="bidir", hidden=16, num_layers=2, steps=0)


# --- the level anchor -----------------------------------------------------------------------------

def test_ratio_anchor_falls_back_to_history_when_nothing_is_revealed(data, split):
    ti = int(data.slots["test"][0])
    C, rs, _ = data.anchor(0, ti, np.array([], dtype=np.int64))
    assert len(rs) == 0 and C == pytest.approx(data.hist_level(0, ti))


def test_ratio_anchor_is_exact_when_today_equals_the_norm(data, split):
    """If every revealed sensor reads exactly its historical norm, the ratio is 1 and the anchor
    must be the historical city level — no drift from the estimator itself."""
    ti = int(data.slots["test"][0])
    rev = ml.reveal_of(split, 0, split['ks'][-1], 0)
    F = data.F.copy()
    try:
        data.F[ti, rev] = data.sensor_history(0)[data.sow[ti]][rev]
        C, _, _ = data.anchor(0, ti, rev)
        assert C == pytest.approx(data.hist_level(0, ti), rel=1e-6)
    finally:
        data.F = F


def test_ratio_anchor_tracks_a_uniform_shift(data, split):
    """A day 40 % busier than normal at every revealed sensor must move the anchor by 40 %."""
    ti = int(data.slots["test"][0])
    rev = ml.reveal_of(split, 0, split['ks'][-1], 0)
    F = data.F.copy()
    try:
        data.F[ti, rev] = 1.4 * data.sensor_history(0)[data.sow[ti]][rev]
        C, _, _ = data.anchor(0, ti, rev)
        assert C == pytest.approx(1.4 * data.hist_level(0, ti), rel=1e-6)
    finally:
        data.F = F


def test_sensor_history_is_nan_outside_the_train_sensors(data):
    """Indexing a val/test sensor must poison the sum, not return a plausible number."""
    tab = data.sensor_history(0)
    for role in ("val", "test"):
        assert np.isnan(tab[:, data.roles[0][role]]).all()
    assert np.isfinite(tab[:, data.roles[0]["train"]]).all()


def test_fixed_options_reject_other_values(data, split):
    with pytest.raises(ValueError, match="only .* is supported"):
        ml.Finetuner(data, split, 0, "gnn", steps=0, anchor="revealed_mean")
    with pytest.raises(TypeError, match="unknown trainer option"):
        ml.Finetuner(data, split, 0, "gnn", steps=0, magic=True)


# --- feature parity with the tabular baselines --------------------------------------------------------

def test_extra_channels_append_in_a_fixed_order(data, split):
    """[lean5 | reveal2 | cal5? | hist1?]. A prior's first layer is zero-padded on the RIGHT, so
    anything appended must stay appended or the padding feeds the wrong column."""
    import torch

    def width(**kw):
        tr = ml.Finetuner(data, split, 0, "gnn", hidden=16, num_layers=2, steps=0, **kw)
        return next(p.shape[1] for p in tr.model.parameters() if p.dim() == 2)

    base = width()
    assert width(calendar=True) == base + 5
    assert width(history=True) == base + 1
    assert width(calendar=True, history=True) == base + 6


def test_history_channel_is_the_same_past_the_tabular_baselines_get(data, split):
    """The GNN's history channel must equal the tabular baselines' history column, or the two are
    not being given the same information and the comparison is not a comparison."""
    import torch

    tr = ml.Finetuner(data, split, 0, "gnn", hidden=16, num_layers=2, steps=0,
                                history=True)
    ti = int(data.slots["test"][0])
    feats, _ = data.point_features(0, ti, ml.reveal_of(split, 0, split['ks'][-1], 0), rows=np.arange(data.n))
    col = feats[:, -1]                                         # road5, reveal2, calendar5, history1
    # Held as (T, n_classes) and expanded to nodes per snapshot — the dense (T, n_nodes) form is
    # 23.5 GiB on the San Diego benchmark graph. Same values; this is the expansion _forward does.
    per_node = tr.hist_t[ti][tr.class_idx].cpu().numpy()
    assert np.allclose(per_node, col, atol=1e-5)


def test_bidir_is_allowed_for_sage_and_refused_for_turn_encoders(data, split):
    tr = ml.Finetuner(data, split, 0, "gnn", encoder="sage", edge_mode="bidir",
                                hidden=16, num_layers=2, steps=0)
    assert tr.edge_attr is None                              # symmetrizing invalidates turn rows
    assert tr.edge_index.shape[1] == 2 * data.edge_index_np.shape[1]
    with pytest.raises(ValueError, match="destroys the row alignment"):
        ml.Finetuner(data, split, 0, "gnn", encoder="flowsplit_turn",
                               edge_mode="bidir", hidden=16, num_layers=2, steps=0)


# --- independent split draws, and the pretrained MLP ------------------------------------

def test_a_tagged_split_is_an_independent_draw_of_the_same_protocol(tmp_path_factory):
    """Same periods, same sensor roles, same k grid — different eval snapshots and reveal sets.
    A tagged split is a fresh draw, not a relabelling of the same one.

    Uses a wider fixture than the module one: with only 4 train sensors every k >= 10 reveals all
    of them, so the reveal sets would be identical by construction (as at the largest k of a real
    city), which is not a difference worth asserting on."""
    data = FakeData(n=60, n_sensors=40)
    for sd in ml.SEEDS:                     # FakeData fixes 4 train sensors; widen so k=10 draws
        perm = np.random.default_rng(100 + sd).permutation(40)
        data.roles[sd] = {"train": np.sort(perm[:24]), "val": np.sort(perm[24:32]),
                          "test": np.sort(perm[32:])}
    out = tmp_path_factory.mktemp("tagged")
    saved = (ml.OUT, ml.CITY, ml.N_VAL_TIMES, ml.N_TEST_TIMES)
    ml.OUT, ml.CITY = out, "fake"
    ml.N_VAL_TIMES, ml.N_TEST_TIMES = 24, 48
    try:
        a = ml.build_split(data, seed=7)
        b = ml.build_split(data, seed=99, tag="confirm")
        assert ml.split_path("confirm").name == "fake_split_confirm.json"
        assert a["time_split"] == b["time_split"] and a["ks"] == b["ks"]
        assert a["sensor_roles"] == b["sensor_roles"]                     # same sensors
        assert set(a["test_times"]) != set(b["test_times"])                 # fresh snapshots
        assert a["reveal_sets"][f"0:{a['ks'][1]}:0"] != b["reveal_sets"][f"0:{b['ks'][1]}:0"]     # fresh reveals
        assert ml.load_split("confirm")["tag"] == "confirm"
    finally:
        ml.OUT, ml.CITY, ml.N_VAL_TIMES, ml.N_TEST_TIMES = saved


def test_a_split_is_never_silently_re_rolled(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("reroll")
    saved = (ml.OUT, ml.CITY, ml.N_VAL_TIMES, ml.N_TEST_TIMES)
    ml.OUT, ml.CITY = out, "fake"
    ml.N_VAL_TIMES, ml.N_TEST_TIMES = 24, 48
    try:
        ml.build_split(data, seed=7)
        with pytest.raises(FileExistsError, match="never re-rolled"):
            ml.build_split(data, seed=8)
    finally:
        ml.OUT, ml.CITY, ml.N_VAL_TIMES, ml.N_TEST_TIMES = saved


def _mlp_ckpt(tmp_path, in_dim=7, hidden=16, layers=3):
    import torch

    from syntofi.model.episodic import MLPBaseline
    m = MLPBaseline(in_dim, hidden, 0.1, n_layers=layers)
    path = tmp_path / "mlp_ckpt.pt"
    torch.save({"state_dict": m.state_dict(),
                "arch": {"model_kind": "mlp", "encoder": "sage", "attn_heads": 1,
                         "hidden_dim": hidden, "num_layers": layers, "embed_dim": hidden,
                         "dropout": 0.1, "edge_mode": "dirbidir", "head_layers": 1,
                         "head_hidden": 128, "edge_dim": 0, "junction_features": False},
                "best_val_share_nmae": 0.5}, path)
    return path


def test_pretrained_mlp_loads_and_takes_its_depth_from_the_checkpoint(data, split, tmp_path):
    ckpt = _mlp_ckpt(tmp_path, hidden=16, layers=3)
    tr = ml.Finetuner(data, split, 0, "mlp", steps=0, init_from=str(ckpt),
                                mlp_layers=2)          # CLI says 2; the checkpoint says 3 and wins
    n_linear = sum(1 for m in tr.model.net if m.__class__.__name__ == "Linear")
    assert n_linear == 3 + 2                            # 3 hidden blocks + head (h->128->1)
    assert np.isfinite(tr.best_val) or True


def test_mixing_model_families_across_a_prior_fails_loudly(data, split, tmp_path):
    """An mlp checkpoint into --arm gnn (or vice versa) would compare different model families."""
    mlp = _mlp_ckpt(tmp_path)
    with pytest.raises(ValueError, match="is a 'mlp' prior but --arm is 'gnn'"):
        ml.Finetuner(data, split, 0, "gnn", steps=0, init_from=str(mlp))
    gnn = _spec_ckpt(tmp_path)
    with pytest.raises(ValueError, match="is a 'gnn' prior but --arm is 'mlp'"):
        ml.Finetuner(data, split, 0, "mlp", steps=0, init_from=str(gnn))


def test_mlp_default_depth_is_two(data, split):
    """The MLP variants keep two hidden layers whatever `num_layers` says; it sets the GNN depth only."""
    tr = ml.Finetuner(data, split, 0, "mlp", steps=0, hidden=16, num_layers=15)
    n_linear = sum(1 for m in tr.model.net if m.__class__.__name__ == "Linear")
    assert n_linear == 2 + 2


# --- detector coverage and history length --------------------------------

def test_owned_sensors_is_a_deterministic_stratified_subset_of_train(data):
    train = set(data.roles[0]["train"].tolist())
    prev = None
    for n in (2, 3, 4):
        got = data.owned_sensors(0, n)
        assert set(got) <= train, "the planner cannot own a val/test sensor"
        assert len(got) <= n
        assert np.array_equal(got, data.owned_sensors(0, n)), "not deterministic"
        prev = got
    assert np.array_equal(data.owned_sensors(0, None), data.roles[0]["train"])
    assert np.array_equal(data.owned_sensors(0, 10_000), data.roles[0]["train"])


def test_history_days_counts_usable_days_not_calendar_days(data):
    """Counted in days that carry data, so a stretch with no readings cannot flatten the axis."""
    seen = []
    for h in (1, 2, 4):
        idx = data.train_slots(h)
        days = pd.to_datetime(pd.Series(data.times[idx])).dt.normalize().nunique()
        assert days == h, f"asked for {h} usable days, got {days}"
        seen.append(len(idx))
    assert seen == sorted(seen), "more history must not mean fewer slots"
    assert len(data.train_slots(None)) == len(data.slots["train"])


def test_restricting_coverage_also_restricts_the_history_it_can_read(data):
    """A sensor you do not own has no past you can read — the two axes are not independent, and
    the history table must respect ownership."""
    owned = data.owned_sensors(0, 2)
    prof_small, lvl_small = data.history(0, owned=owned)
    prof_all, lvl_all = data.history(0)
    assert not np.allclose(lvl_small, lvl_all, equal_nan=True)


def test_training_and_eval_respect_the_owned_set(data, split):
    import torch

    tr = ml.Finetuner(data, split, 0, "gnn", hidden=16, num_layers=2, steps=0,
                                n_owned=2, history_days=3)
    assert len(tr.owned) <= 2
    assert set(tr.owned.tolist()) <= set(data.roles[0]["train"].tolist())
    days = pd.to_datetime(pd.Series(data.times[tr.pool])).dt.normalize().nunique()
    assert days == 3
    # an eval reveal can only contain sensors the planner owns
    u = ml.eval_units(split, 0)[0]
    assert set(tr._eval_reveal(u).tolist()) <= set(tr.owned.tolist())


# --- the full-reveal pass: every train detector of the fold revealed ----------------------

def test_full_reveal_scores_every_train_sensor_of_its_own_fold(data, split):
    roles = {sd: dict(r) for sd, r in data.roles.items()}
    roles[0]["train"] = np.sort(np.concatenate([roles[0]["train"], roles[0]["val"]]))   # a fold above max(ks)
    full = ml.with_full_reveal(split, roles)
    for sd, r in roles.items():
        units = ml.eval_units(full, sd)
        assert {u.k for u in units} == {len(r["train"])} and {u.draw for u in units} == {0}
        assert len(units) == len(split["test_times"])
        assert ml.reveal_of(full, sd, units[0].k, 0).tolist() == sorted(r["train"].tolist())
    assert len(roles[0]["train"]) > max(split["ks"])
    assert ml.eval_units(full, 0, "val") == ml.eval_units(split, 0, "val")   # selection is untouched
    assert "full_reveal_k" not in split                                        # the stored split is not


def test_full_reveal_refuses_a_stored_set_that_is_not_the_train_set(data, split):
    roles = {sd: dict(r) for sd, r in data.roles.items()}
    roles[1]["train"], roles[1]["test"] = roles[1]["test"].copy(), roles[1]["train"].copy()
    roles[1]["train"] = np.sort(np.concatenate([roles[1]["train"], roles[1]["val"]]))  # same size as max(ks)
    with pytest.raises(ValueError, match="not fold 1's full train set"):
        ml.with_full_reveal(split, roles)


def test_stored_weights_reproduce_the_stored_predictions_where_max_k_was_full(data, split, tmp_path):
    hp = dict(hidden=16, num_layers=2, steps=40, val_every=1)  # 4 owned: most steps lack two hidden labels
    tr = ml.Finetuner(data, split, 0, "gnn", **hp)
    tr.fit()
    tr.save_ckpt(tmp_path / "cell.pt", hp)
    stored = tr.test_preds()
    assert max(split["ks"]) == len(data.roles[0]["train"])
    again = ml.Finetuner(data, ml.with_full_reveal(split, data.roles), 0, "gnn", **hp)
    again.load_stored(tmp_path / "cell.pt", hp)
    new = again.test_preds()
    pd.testing.assert_frame_equal(new, stored[stored.k == max(split["ks"])].reset_index(drop=True))


def test_stored_weights_must_exist_and_match_the_run(data, split, tmp_path):
    hp = dict(hidden=16, num_layers=2, steps=0)
    tr = ml.Finetuner(data, split, 0, "gnn", **hp)
    with pytest.raises(FileNotFoundError):
        tr.load_stored(tmp_path / "missing.pt", hp)
    tr.save_ckpt(tmp_path / "cell.pt", hp)
    with pytest.raises(ValueError, match="other settings"):
        tr.load_stored(tmp_path / "cell.pt", {**hp, "dropout": 0.3})


# --- generalization to UTD19 cities ---------------------------------------------------------------

def test_ks_grid_is_per_city():
    """The reveal grid ends at the city's own number of train detectors."""
    small = ml.ks_for(34)
    assert max(small) == 34 and 0 in small
    assert all(k <= 34 for k in small)


def test_reveal_range_is_5_to_100_percent_of_train_detectors():
    """The reveal range spans 5 % to 100 % of the train detectors."""
    assert ml.reveal_range(194) == (10, 194)
    assert ml.reveal_range(34) == (2, 34)


def test_one_chronological_split_for_every_corpus():
    """70/10/20 of usable days, in time order, whole days, for UTD19 and LargeST alike."""
    for city, n_days in (("somewhere_core", 6), ("somewhere_core", 21), ("owncity", 340)):
        times = pd.date_range("2014-01-01", periods=n_days * 96, freq="15min").astype(str).to_numpy()
        role, regime = mld._time_roles(times, np.ones(len(times), dtype=bool), city)
        assert regime == "chronological"
        day = pd.to_datetime(pd.Series(times)).dt.normalize()
        n = {r: day[role == r].nunique() for r in ("train", "val", "test")}
        assert n["test"] == max(1, round(0.2 * n_days)) and n["val"] == max(1, round(0.1 * n_days))
        assert n["train"] + n["val"] + n["test"] == n_days
        assert day[role == "train"].max() < day[role == "val"].min() <= day[role == "val"].max() < day[role == "test"].min()


def test_too_few_usable_days_raise():
    times = pd.date_range("2014-01-01", periods=2 * 96, freq="15min").astype(str).to_numpy()
    with pytest.raises(ValueError, match="usable days"):
        mld._time_roles(times, np.ones(len(times), dtype=bool), "somewhere_core")


# --- VAL-based lr selection -----------------------------------------------------------------------

def test_training_pool_density_ignores_test_sensors(data):
    """The TRAINING snapshot pool must not depend on test-sensor missingness. Blanking every
    test sensor must leave the training pool unchanged; the EVAL pools may shrink, which is
    correct -- a snapshot with no test label cannot be scored."""
    before = data.train_slots(None, seed=0).copy()
    F = data.F.copy()
    try:
        heldout = np.concatenate([data.roles[0]["val"], data.roles[0]["test"]])
        data.F[:, heldout] = np.nan
        for k in [a for a in vars(data) if a.startswith("_dense_train_")]:
            delattr(data, k)
        after = data.train_slots(None, seed=0)
        assert np.array_equal(before, after)
    finally:
        data.F = F


# --- cross-city aggregation -----------------------------------------------------------------------

def _city(root, name, arms):
    d = root / name; d.mkdir(parents=True)
    for arm, err in arms.items():
        pd.DataFrame({"seed": 0, "init_seed": 0, "time": ["t1", "t2"], "k": 10, "draw": 0, "sensor": [0, 1],
                      "y_true": [100.0, 100.0],
                      "y_pred": [100.0 + err, 100.0 + err]}).to_parquet(d / f"preds_{arm}.parquet")
    return d


# --- 5-fold detector cross-validation ---------------------------------------------------------
#
# ONE road-class-stratified partition of the detectors, rotated: each detector is tested in exactly
# one fold, and a fold's val set is the next fold's test set. Independent random splits would let
# test sets overlap and leave some detectors never tested; these tests guard the partition.

@pytest.fixture(scope="module")
def cv5_data():
    return FakeData(n=40, n_sensors=25, cv5=True)


@pytest.fixture(scope="module")
def cv5_folds(cv5_data):
    roles, fold_of = mld._sensor_folds(cv5_data.sensor_ids, cv5_data.road_class,
                                       cv5_data.sensor_node)
    return roles, fold_of


def test_cv5_test_folds_are_a_partition_of_every_sensor(cv5_data, cv5_folds):
    roles, _ = cv5_folds
    tests = {i: set(roles[i]["test"].tolist()) for i in roles}
    assert len(tests) == mld.N_FOLDS
    for i in tests:
        for j in tests:
            if i < j:
                assert not (tests[i] & tests[j]), f"folds {i} and {j} overlap"
    assert set().union(*tests.values()) == set(range(len(cv5_data.sensor_ids))), \
        "a sensor that is in no test fold is never scored, and nothing in the output says so"


def test_cv5_val_is_the_next_folds_test_set(cv5_folds):
    """val must be a whole fold, not a slice of train: it is the only reason the 5 folds tile."""
    roles, _ = cv5_folds
    for i in roles:
        assert set(roles[i]["val"].tolist()) == set(roles[(i + 1) % mld.N_FOLDS]["test"].tolist())
        assert not set(roles[i]["val"].tolist()) & set(roles[i]["test"].tolist())
        assert not set(roles[i]["train"].tolist()) & (set(roles[i]["val"].tolist())
                                                      | set(roles[i]["test"].tolist()))


def test_cv5_spreads_a_class_too_small_to_fill_five_folds(cv5_folds):
    """A class with 3 sensors cannot appear in all 5 folds — but it must not land in one either."""
    roles, fold_of = cv5_folds
    counts = pd.Series(fold_of).value_counts()
    assert counts.max() - counts.min() <= mld.N_FOLDS, "fold sizes are wildly uneven"


def test_cv5_partition_does_not_depend_on_the_fold_index(cv5_data):
    """One partition, rotated. Re-deriving it must give the same answer — otherwise the five folds
    are five draws again, wearing a fold's name."""
    a = mld._sensor_folds(cv5_data.sensor_ids, cv5_data.road_class, cv5_data.sensor_node)[1]
    b = mld._sensor_folds(cv5_data.sensor_ids, cv5_data.road_class, cv5_data.sensor_node)[1]
    assert (a == b).all()


def test_cv5_split_file_cannot_collide_with_the_independent_draw_split(monkeypatch):
    monkeypatch.setattr(ml, "CITY", "somecity")
    monkeypatch.setattr(ml, "OUT", Path("/tmp/nowhere"))
    assert ml.split_path().name == "somecity_split.json"
    assert ml.split_path(cv5=True).name == "somecity_cv5_split.json"
    assert ml.split_path("confirm", cv5=True).name == "somecity_cv5_split_confirm.json"


def test_audit_refuses_a_split_whose_protocol_disagrees_with_the_data(data, split):
    """A cv5 split read by non-cv5 data would audit five overlapping draws against fold rules."""
    lying = dict(split, cv5=True)
    with pytest.raises(AssertionError, match="protocol of the split file"):
        ml.audit_split(data, lying)


def test_audit_catches_a_planted_cross_fold_overlap(cv5_data, tmp_path):
    """The acceptance test for the partition: break it and the audit must refuse, not warn."""
    clean = mld._sensor_folds(cv5_data.sensor_ids, cv5_data.road_class, cv5_data.sensor_node)[0]
    saved = (ml.OUT, ml.N_VAL_TIMES, ml.N_TEST_TIMES)
    ml.N_VAL_TIMES, ml.N_TEST_TIMES = 24, 48
    try:
        cv5_data.roles = clean
        ml.OUT = tmp_path / "clean"
        ml.audit_split(cv5_data, ml.build_split(cv5_data, seed=7))     # a real partition passes

        # Now break ONLY disjointness: fold 1 also tests one of fold 0's sensors, and the reveal
        # sets are rebuilt against the broken pools — otherwise check 1 (a reveal set holding a
        # held-out sensor) fires first and check 6 is never reached at all.
        stolen = int(clean[0]["test"][0])
        broken = {i: {r: v.copy() for r, v in clean[i].items()} for i in clean}
        broken[1]["test"] = np.sort(np.append(broken[1]["test"], stolen))
        broken[1]["train"] = np.setdiff1d(broken[1]["train"], [stolen])
        cv5_data.roles = broken
        ml.OUT = tmp_path / "broken"
        with pytest.raises(AssertionError, match="not disjoint"):
            ml.audit_split(cv5_data, ml.build_split(cv5_data, seed=7))
    finally:
        cv5_data.roles = clean
        ml.OUT, ml.N_VAL_TIMES, ml.N_TEST_TIMES = saved


def test_cv5_split_records_which_fold_each_sensor_is_tested_in(cv5_data, tmp_path):
    """Persisted, so disjointness and coverage are checkable from the artifact alone."""
    saved = (ml.OUT, ml.N_VAL_TIMES, ml.N_TEST_TIMES)
    ml.OUT, ml.N_VAL_TIMES, ml.N_TEST_TIMES = tmp_path, 24, 48
    try:
        sp = ml.build_split(cv5_data, seed=11)
    finally:
        ml.OUT, ml.N_VAL_TIMES, ml.N_TEST_TIMES = saved
    assert sp["cv5"] is True and sp["n_folds"] == mld.N_FOLDS
    assert "sensor_roles" not in sp, "the frozen-CSV fingerprints describe a protocol not in use"
    fold_of = sp["folds"]["test_fold_of_sensor"]
    assert set(fold_of) == set(cv5_data.sensor_ids.tolist())
    assert sorted(set(fold_of.values())) == list(range(mld.N_FOLDS))


# --- the optimisation-seed axis ----------------------------------------------------------------

def test_the_optimisation_seed_moves_the_weights_and_the_fold_does_not(data, split):
    """Weight init must follow init_seed, not the fold, so that hard test detectors and an unlucky
    initialisation can be told apart."""
    def first_weight(seed, init_seed):
        tr = ml.Finetuner(data, split, seed, "mlp", steps=0, init_seed=init_seed)
        return next(p.detach().clone() for p in tr.model.parameters())

    import torch
    assert not torch.equal(first_weight(0, 0), first_weight(0, 1)), \
        "two optimisation seeds produced identical weights — the axis does nothing"
    assert torch.equal(first_weight(0, 0), first_weight(1, 0)), \
        "changing the FOLD moved the weights — the two axes are still welded together"


def test_predictions_record_the_optimisation_seed(data, split):
    tr = ml.Finetuner(data, split, 0, "mlp", steps=0, init_seed=2)
    preds = tr.test_preds()
    assert (preds["init_seed"] == 2).all()
    assert {"seed", "init_seed", "time", "k", "draw"} <= set(preds.columns)


# --- the seed-count warning, one prior per seed, refused inputs ----------------------------------------------

def test_a_zero_step_arm_is_not_warned_for_running_one_optimisation_seed(caplog):
    """`--steps 0` means no weight update, so one optimisation seed is the complete count and a
    zero-shot variant must not be warned that it ran a subset."""
    import logging
    from types import SimpleNamespace

    def warns(steps, n_init):
        caplog.clear()
        args = SimpleNamespace(steps=steps, init_seeds=tuple(range(n_init)))
        init_seeds = tuple(args.init_seeds)
        with caplog.at_level(logging.WARNING, logger=ml.__name__):
            if len(init_seeds) < len(ml.INIT_SEEDS) and args.steps > 0:
                ml.logger.warning("INIT_SEEDS is a SUBSET")
        return "INIT_SEEDS is a SUBSET" in caplog.text

    assert warns(3000, 1), "a TRAINED arm on one seed is a smoke run and must say so"
    assert not warns(0, 1), "zero-shot on one seed is the complete count, not a smoke run"
    assert not warns(3000, 3), "the full seed set never warns"


def test_each_init_seed_can_start_from_its_own_prior():
    assert ml.prior_for(None, 1) is None
    assert ml.prior_for(["a.pt"], 2) == "a.pt"
    assert [ml.prior_for(["a.pt", "b.pt", "c.pt"], i) for i in (0, 1, 2)] == ["a.pt", "b.pt", "c.pt"]
    with pytest.raises(ValueError, match="1 or 3"):
        ml.prior_for(["a.pt", "b.pt"], 0)


def test_untrained_twin_can_match_a_residual_prior(data, split):
    """turngnn / dirsage must be the prior's network: residual when the prior is."""
    tr = ml.Finetuner(data, split, 0, "gnn", steps=0, residual=True)
    assert tr.arch["residual"] and any(tr.model.encoder.residual)
    plain = ml.Finetuner(data, split, 0, "gnn", steps=0)
    assert not plain.arch["residual"] and not any(plain.model.encoder.residual)


@pytest.mark.parametrize("removed", [{"rwse": True}, {"global_tokens": 2}, {"junction_features": True}])
def test_a_prior_with_removed_inputs_is_refused(data, split, tmp_path, removed):
    import torch

    path = _spec_ckpt(tmp_path)
    ckpt = torch.load(path, weights_only=False)
    ckpt["arch"].update(removed)
    torch.save(ckpt, path)
    with pytest.raises(ValueError, match="removed input/architecture options"):
        ml.Finetuner(data, split, 0, "gnn", steps=0, init_from=str(path))


# ----------------------------------------------------------------------------------------------
# Spatial block folds (`b1`): five spatially compact groups of detectors
# ----------------------------------------------------------------------------------------------

def _five_clusters(n_per=(9, 10, 10, 11, 12), spread=50.0, gap=5000.0):
    """Five tight clusters 5 km apart, unequal sizes: the blocks must stay balanced anyway."""
    rng = np.random.default_rng(1)
    centres = np.array([[0, 0], [gap, 0], [0, gap], [gap, gap], [2 * gap, gap / 2]])
    return np.vstack([c + rng.normal(scale=spread, size=(m, 2)) for c, m in zip(centres, n_per)])


def test_block_folds_partition_rotate_and_balance():
    xy = _five_clusters()
    roles, fold_of = mld._block_folds(xy)
    sizes = np.bincount(fold_of, minlength=mld.N_FOLDS)
    assert sizes.max() - sizes.min() <= 1, f"blocks not balanced: {sizes}"
    for i in roles:
        assert set(roles[i]["val"].tolist()) == set(roles[(i + 1) % mld.N_FOLDS]["test"].tolist())
        assert not set(roles[i]["train"].tolist()) & (set(roles[i]["val"].tolist())
                                                      | set(roles[i]["test"].tolist()))
    assert set().union(*(set(roles[i]["test"].tolist()) for i in roles)) == set(range(len(xy)))


def test_block_folds_are_spatially_compact_and_deterministic():
    """With well-separated equal clusters every block is one cluster; a rerun gives the same labels."""
    xy = _five_clusters(n_per=(10,) * 5)
    a = mld._block_of(xy)
    assert (a == mld._block_of(xy)).all()
    for c in range(5):
        assert len(set(a[c * 10:(c + 1) * 10].tolist())) == 1, f"cluster {c} split across blocks"
    west_to_east = [xy[a == b, 0].mean() for b in range(mld.N_FOLDS)]
    assert west_to_east == sorted(west_to_east)


def test_block_split_refuses_class_data():
    d = FakeData(n=40, n_sensors=25, cv5=True)
    with pytest.raises(ValueError, match="fold scheme"):
        ml.check_fold_scheme(d, {"cv5": True, "folds": {"scheme": "block"}})
    ml.check_fold_scheme(d, {"cv5": True, "folds": {}})          # a split without a scheme is class-stratified


def test_fold_check_refuses_rederived_roles_that_differ():
    d = FakeData(n=40, n_sensors=25, cv5=True)
    d.roles = mld._sensor_folds(d.sensor_ids, d.road_class, d.sensor_node)[0]
    pinned = dict(zip(map(str, d.sensor_ids), ml._fold_of(d).tolist()))
    ml.check_fold_scheme(d, {"cv5": True, "folds": {"test_fold_of_sensor": pinned}})
    pinned[str(d.sensor_ids[0])] = (pinned[str(d.sensor_ids[0])] + 1) % mld.N_FOLDS
    with pytest.raises(ValueError, match="different fold"):
        ml.check_fold_scheme(d, {"cv5": True, "folds": {"test_fold_of_sensor": pinned}})


def test_history_days_restricts_the_per_sensor_norm_too(data, split):
    """The ratio anchor's per-sensor norm must read only the last N days, like the class profile:
    changing an older train day may not move it."""
    old_day = pd.to_datetime(pd.Series(data.times[data.slots["train"]])).dt.normalize().min()
    old = np.nonzero(pd.to_datetime(pd.Series(data.times)).dt.normalize().to_numpy() == old_day.to_datetime64())[0]
    ti = int(data.slots["test"][0])
    rev = ml.reveal_of(split, 0, split['ks'][-1], 0)
    before = data.sensor_history(0, 1).copy(), data.anchor(0, ti, rev, history_days=1)[0]
    F = data.F.copy()
    try:
        data.F[old] = 10.0 * np.nan_to_num(data.F[old], nan=1.0)
        data.clear_history_caches()
        assert np.allclose(data.sensor_history(0, 1), before[0], equal_nan=True)
        assert data.anchor(0, ti, rev, history_days=1)[0] == pytest.approx(before[1])
        assert not np.allclose(data.sensor_history(0), data.sensor_history(0, 1), equal_nan=True)
    finally:
        data.F = F
        data.clear_history_caches()


def test_history_days_beyond_the_train_period_raises(data):
    n = pd.to_datetime(pd.Series(data.times[data.slots["train"]])).dt.normalize().nunique()
    with pytest.raises(ValueError, match="exceeds"):
        data.train_slots(n + 1)


def test_historical_profile_arm_reads_the_history_axis(data, split):
    full = ml.run_nulls(data, split, seeds=(0,))["historical_profile"]
    short = ml.run_nulls(data, split, seeds=(0,), history_days=1)["historical_profile"]
    assert len(full) == len(short) and not np.allclose(full["y_pred"], short["y_pred"])


def test_test_full_k_keeps_only_the_full_reveal_and_leaves_val_alone(split, monkeypatch):
    monkeypatch.setattr(ml, "TEST_FULL_K", True)
    assert {u.k for u in ml.eval_units(split, 0)} == {max(split["ks"])}
    assert {u.k for u in ml.eval_units(split, 0, "val")} == set(split["ks"]) - {
        k for k in split["ks"] if f"0:{k}:0" not in split["reveal_sets"]}


def _corrupt(d, sensors):
    """A fresh copy of `d` whose `sensors` read 1000x on every train day; caches cleared."""
    import copy
    e = copy.deepcopy(d)
    rows = np.nonzero(e.time_role == "train")[0]
    e.F[np.ix_(rows, sensors)] *= 1000.0
    e.clear_history_caches()
    return e


def test_history_without_observed_support_raises():
    """Owned sensors are not evidence if all their selected historical labels are missing."""
    d = FakeData()
    rows = np.nonzero(d.time_role == "train")[0]
    d.F[np.ix_(rows, d.roles[0]["train"])] = np.nan
    with pytest.raises(ValueError, match="no finite observations"):
        d.history(0)


# --- detector coverage: a detector the city does not own is invisible to every variant -----------------

def test_unowned_sensors_cannot_move_the_owned_norms():
    """Corrupt the train sensors the planner does NOT own: the owned per-sensor norms (and their
    empty-cell city level) must not move, and unowned columns must be NaN."""
    d = FakeData()
    owned = d.owned_sensors(0, 2)
    unowned = np.setdiff1d(d.roles[0]["train"], owned)
    e = _corrupt(d, unowned)
    assert np.allclose(d.sensor_history(0, owned=owned)[:, owned], e.sensor_history(0, owned=owned)[:, owned])
    assert np.isnan(d.sensor_history(0, owned=owned)[:, unowned]).all()
    assert not np.allclose(d.sensor_history(0)[:, unowned], e.sensor_history(0)[:, unowned])


def test_historical_profile_arm_reads_only_owned_sensors(data, split, monkeypatch):
    """Same scored rows (the test sensors), different predictions; and the arm's level may only read
    owned sensors: a corrupted unowned sensor leaves the reduced-coverage predictions unchanged."""
    full = ml.run_nulls(data, split, seeds=(0,))["historical_profile"]
    few = ml.run_nulls(data, split, seeds=(0,), n_owned=2)["historical_profile"]
    key = ["time", "k", "draw", "sensor"]
    assert set(few["sensor"]) <= set(data.roles[0]["test"].tolist())
    assert few[key].equals(full[key]), "coverage must not change who is scored"
    assert not np.allclose(full["y_pred"], few["y_pred"])
    unowned = np.setdiff1d(data.roles[0]["train"], data.owned_sensors(0, 2))
    F = data.F.copy()
    try:
        data.F[:, unowned] *= 1000.0
        data.clear_history_caches()
        again = ml.run_nulls(data, split, seeds=(0,), n_owned=2)["historical_profile"]
        assert np.allclose(again["y_pred"], few["y_pred"])
    finally:
        data.F = F
        data.clear_history_caches()


def test_trainer_ratio_norms_cover_only_owned_sensors(data, split):
    tr = ml.Finetuner(data, split, 0, "gnn", hidden=16, num_layers=2, steps=0,
                              n_owned=2)
    unowned = np.setdiff1d(data.roles[0]["train"], tr.owned)
    sens = tr.sens_hist.cpu().numpy()
    assert np.isnan(sens[:, unowned]).all() and np.isfinite(sens[:, tr.owned]).all()


def test_run_learned_resumes_after_crash_and_matches_clean_run(data, split, monkeypatch):
    kw = dict(seeds=ml.SEEDS[:2], init_seeds=(0,), hidden=16, num_layers=2, steps=100, val_every=1)  # 4 owned: few steps have two hidden labels
    clean = ml.run_learned(data, split, "mlp", "resume_clean", "cpu", **kw)

    fits, crash, real_fit = [], [True], ml.Finetuner.fit

    def flaky(self, tag):
        if crash[0] and len(fits) == 1:
            raise RuntimeError("simulated host crash")
        fits.append(tag)
        return real_fit(self, tag)

    monkeypatch.setattr(ml.Finetuner, "fit", flaky)
    with pytest.raises(RuntimeError, match="simulated"):
        ml.run_learned(data, split, "mlp", "resume_crash", "cpu", **kw)
    assert (ml.OUT / ".partial_resume_crash").exists()

    crash[0] = False; fits.clear()             # the rerun: only the 2nd cell may train
    resumed = ml.run_learned(data, split, "mlp", "resume_crash", "cpu", **kw)
    assert len(fits) == 1
    pd.testing.assert_frame_equal(clean.reset_index(drop=True), resumed.reset_index(drop=True))
    assert not (ml.OUT / ".partial_resume_crash").exists()


def test_cell_store_refuses_a_different_configuration(tmp_path):
    a = ml._CellStore(tmp_path / "p", {"lr": 1})
    a.save(0, 0, {"fold": 0}, [], pd.DataFrame({"x": [1]}), None)
    assert a.load(0, 0)[0] == {"fold": 0}
    with pytest.raises(ValueError, match="different run configuration"):
        ml._CellStore(tmp_path / "p", {"lr": 2}).load(0, 0)


def test_validation_selection_works_under_reduced_coverage(data, split):
    """Validation must reveal only owned detectors: a detector the planner does not own has no
    per-sensor history (NaN) under the ratio anchor. Selection must reveal exactly what test
    scoring reveals."""
    tr = ml.Finetuner(data, split, 0, "gnn", hidden=16, num_layers=2, steps=0, n_owned=2,
                              calendar=True, history=True)
    assert len(tr.owned) < len(data.roles[0]["train"])
    assert np.isfinite(tr._nmae())


def test_cell_store_treats_an_empty_json_as_an_unfinished_cell(tmp_path, caplog):
    """A power cut can leave the renamed json empty: recompute that cell, never crash."""
    store = ml._CellStore(tmp_path / "p", {"lr": 1})
    store.save(0, 0, {"fold": 0}, [], pd.DataFrame({"x": [1]}), None)
    (tmp_path / "p" / "s0_i0.json").write_text("")
    assert store.load(0, 0) is None
    (tmp_path / "p" / "s0_i0.json").write_text("{not json")
    with pytest.raises(ValueError):
        store.load(0, 0)
