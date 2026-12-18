"""Fine-tune and score every variant on one city with real detectors (the main results table).

The task: at a snapshot from a day the model never trained on, estimate flow on road segments whose
detectors it has never seen. Writes `preds_<variant>.parquet` (one row per scored detector and snapshot),
`train_<variant>.json` (validation scores, provenance) and the weights `models/<variant>_s<fold>_i<seed>.pt`
to `--preds-dir` (the job lists use `data/runs/<split tag>/<city>/`; default: the city's split folder).

**Held out: detectors AND days.** Detectors are split by one road-class-stratified 5-fold partition,
rotated (`--cv5`): fold i is tested, fold i+1 selects the model, the other three train it. Days are
split chronologically over usable days: train = first 70 %, validation = next 10 %, test = last 20 %.

                      | TRAIN days       | VAL days          | TEST days
    3 train folds     | training labels  | reveal set only   | reveal set only
    1 val fold        | never used       | model selection   | never used
    1 test fold       | never used       | never used        | scored

Any statistic used at test time is fit only on train detectors x train days, plus the live values of the
reveal set. `--audit-split` checks this on the stored split.

**The reveal set** is the train-fold detectors whose live value the model sees at the evaluated
snapshot. Scores are reported per revealed count k (`ks_for`); the headline is k = all train detectors.

**The level anchor (paper Eq. 5).** Every variant predicts `C * shape`. C = c_bar(t) * sum F_r / sum F_bar_r:
the city's historical level at this slot of the week, rescaled by how far the revealed detectors sit
above or below their own history. With nothing revealed, C is the historical level. The networks
predict the shape; their L1 loss is divided by C.

**The prior.** `--init-from` starts a network from a pretrained checkpoint (`syntofi.model.pretrain`);
`--steps 0` scores it without fine-tuning (zero-shot). One optimisation seed per prior seed.

**Variants** (`syntofi.model.variants`): `--arm nulls` writes `historical_profile` and three simple
baselines; `--arm xgb` is `xgboost`; `--arm mlp` is `mlp` (or `mlp_prior` with a prior); `--arm gnn`
covers `graphsage`, `turngnn`, `syntofi`, `syntofi_zeroshot` and the extra variants. The exact flags
of each variant are in `syntofi.jobs`. Metric: pooled flow-nMAE = sum|y_hat - y| / sum y.

Run (split once per city, then one call per variant):
    python -m syntofi.model.finetune --city <city> --cv5 --build-split --audit-split
    python -m syntofi.model.finetune --city <city> --cv5 --arm nulls
    python -m syntofi.model.finetune --city <city> --cv5 --arm gnn --name syntofi \\
        --init-from data/priors/syntofi_s42.pt data/priors/syntofi_s43.pt data/priors/syntofi_s44.pt --lr 3e-4
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.utils.city_paths import dataset
from syntofi.utils.curve_recorder import CurveRecorder

logger = logging.getLogger(__name__)

#: Output directory (`dataset(city).out_dir`): one per city, so a glob never pools two cities' predictions.
#: Set by `main` (or a caller) before use; None fails loudly.
OUT: Path | None = None


#: The city this process is running. Set once by `main`; `split_path` names the split file after it
#: (`<city>_split.json`).
CITY: str | None = None


def out_dir(city: str) -> Path:
    return dataset(city).out_dir


from syntofi.utils.device import CHOICES as DEVICES, resolve_device
from syntofi.model.finetune_data import (
    BLOCK_SEED, INIT_SEEDS, N_DRAWS, N_FOLDS, N_TEST_TIMES, N_VAL_TIMES,
    SEEDS, TEST_FRAC, VAL_FRAC,
    FinetuneData, EvalUnit, _draws_for, ks_for, reveal_range,
)


def _fold_of(d: FinetuneData) -> np.ndarray:
    """Which fold each sensor is TESTED in — read back off the roles, so it cannot drift from them."""
    out = np.full(len(d.sensor_ids), -1, dtype=np.int64)
    for i in sorted(d.roles):
        out[d.roles[i]["test"]] = i
    if (out < 0).any():
        raise ValueError(f"{int((out < 0).sum())} sensors are in no fold's test set — not a partition")
    return out


# ----------------------------------------------------------------------------------------------
# The stored split: built once per city and never redrawn, so every variant is scored on the same cells
# ----------------------------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stratified_times(d: FinetuneData, role: str, n_want: int, rng) -> list[str]:
    """`n_want` dense snapshots from `role`'s days, stratified by hour x weekend (synthetic flows have
    no clock: `sample_times` draws demand scenarios instead)."""
    if d.synthetic:
        return d.sample_times(role, n_want, rng)
    idx = d.slots[role]
    ts = pd.to_datetime(pd.Series(d.times[idx]))
    strat = ts.dt.hour.astype(str) + "_" + (ts.dt.dayofweek >= 5).astype(str)
    groups = pd.Series(idx, index=strat.to_numpy()).groupby(level=0)
    per = max(1, n_want // groups.ngroups)
    picks: list[int] = []
    for _, grp in groups:
        take = min(per, len(grp))
        picks.extend(rng.choice(grp.to_numpy(), size=take, replace=False).tolist())
    return sorted(d.times[sorted(picks)].tolist())


def split_path(tag: str | None = None, cv5: bool = False) -> Path:
    """Where a split lives. `tag` names an independent draw of the same design: new evaluation
    snapshots and reveal sets, the same periods, detector roles and k grid.

    Cross-validated (`cv5`) splits have their own file names, so they never collide with the
    independent-draw split of the same city."""
    stem = f"{CITY}_cv5_split" if cv5 else f"{CITY}_split"
    return OUT / (f"{stem}_{tag}.json" if tag else f"{stem}.json")


def build_split(d: FinetuneData, seed: int = 42, tag: str | None = None) -> dict:
    """Draw the validation/test snapshots and every reveal set, and write them once to `split_path`."""
    rng = np.random.default_rng([seed, 11])
    val_times = _stratified_times(d, "val", N_VAL_TIMES, rng)
    test_times = _stratified_times(d, "test", N_TEST_TIMES, rng)

    ks = (d.split_ks() if d.synthetic else
          ks_for(int(np.median([len(d.roles[sd]["train"]) for sd in d.roles]))))
    reveal_sets: dict[str, list[int]] = {}
    for sd in d.roles:
        train = d.roles[sd]["train"]
        for k in ks:
            for draw in range(_draws_for(k, ks)):
                r = np.random.default_rng([seed, 13, sd, k, draw])
                if k == 0:
                    pick: np.ndarray = np.array([], dtype=np.int64)
                elif k >= len(train):
                    pick = train
                else:
                    pick = r.choice(train, size=k, replace=False)
                reveal_sets[f"{sd}:{k}:{draw}"] = sorted(int(x) for x in pick)

    split = {
        "protocol": "spatio-temporal hold-out: detector folds x date-ordered days",
        "tag": tag,
        "seed": seed,
        "time_split": {"rule": "chronological over usable days", "test_frac": TEST_FRAC,
                       "val_frac": VAL_FRAC},
        "ks": ks,
        "decider_ks": [k for k in ks if k > 0],
        "city": d.city,
        "regime": d.regime,
        "min_dense": d.min_dense,
        "n_draws": N_DRAWS,
        "val_times": val_times,
        "test_times": test_times,
        "reveal_sets": reveal_sets,
        "cv5": d.cv5,
        "n_folds": N_FOLDS if d.cv5 else None,
    }
    if d.cv5:
        # Which fold each detector is tested in: disjointness and full coverage can then be checked
        # from the split file alone, without rebuilding the data.
        fold_of = {str(sid): int(f) for sid, f in zip(d.sensor_ids, _fold_of(d))}
        block = d.fold_scheme == "block"
        split["folds"] = {
            "scheme": d.fold_scheme,
            "source": ("syntofi.model.finetune_data._block_folds (balanced spatial k-means, rotated)"
                       if block else
                       "syntofi.model.finetune_data._sensor_folds (one partition, rotated)"),
            "n_folds": N_FOLDS,
            "fold_assignment_seed": BLOCK_SEED if block else [99, 5],
            "counts": {f"fold{i}": {r: int(len(v)) for r, v in d.roles[i].items()}
                       for i in sorted(d.roles)},
            "test_fold_of_sensor": fold_of,
        }
    else:
        split["sensor_roles"] = {"counts": {f"seed{sd}": {r: int(len(v)) for r, v in d.roles[sd].items()}
                                            for sd in SEEDS}}
    OUT.mkdir(parents=True, exist_ok=True)
    path = split_path(tag, cv5=d.cv5)
    if path.exists():
        raise FileExistsError(
            f"{path} already exists — a split is written once and never re-rolled; "
            f"redrawing it would invalidate every paired comparison over it. Delete it "
            f"deliberately, or use a new --split-tag.")
    path.write_text(json.dumps(split, indent=1))
    logger.info("split -> %s | %d val times, %d test times, %d reveal sets",
                path, len(val_times), len(test_times), len(reveal_sets))
    return split


def load_split(tag: str | None = None, cv5: bool = False) -> dict:
    """The stored split of `CITY`; raises if it was never built."""
    p = split_path(tag, cv5=cv5)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} missing — run `python -m syntofi.model.finetune --build-split` once. "
            "It is written once and never re-rolled: regenerating it would invalidate every "
            "paired comparison over it.")
    return json.loads(p.read_text())


def check_fold_scheme(d: FinetuneData, split: dict) -> None:
    """A block split must run on block roles and vice versa: the reveal sets index train detectors
    of ONE fold scheme, so a mismatch would reveal held-out detectors. A split without a recorded
    scheme uses class folds."""
    scheme = split.get("folds", {}).get("scheme", "class") if split.get("cv5") else "class"
    if scheme != d.fold_scheme:
        raise ValueError(f"split fold scheme {scheme!r} but data built with {d.fold_scheme!r} — "
                         f"pass --block-folds exactly when the split was built with it")
    # The roles are re-derived on every machine (k-means for blocks); they must equal the stored ones.
    pinned = split.get("folds", {}).get("test_fold_of_sensor")
    if pinned is not None:
        here = dict(zip(map(str, d.sensor_ids), _fold_of(d).tolist()))
        if here != pinned:
            n_bad = sum(here.get(k) != v for k, v in pinned.items())
            raise ValueError(f"{n_bad} sensors sit in a different fold than the persisted split "
                             f"says — this machine re-derived other roles; do not run on it")


#: `--test-full-k`: score TEST only at k = all train detectors. Validation keeps the whole k grid, so
#: checkpoint selection is the same as in a full-grid run.
TEST_FULL_K = False


def with_full_reveal(split: dict, roles: dict) -> dict:
    """In-memory copy of `split` whose TEST units reveal every train detector of their fold, one draw
    (k_full = that fold's train count): the headline "k = all train detectors".

    The stored maximum k follows the MEDIAN fold, so larger folds would not reveal all their train
    detectors. Validation keeps the stored grid, so checkpoint selection is unchanged; the split file is
    not rewritten. A stored reveal set already at k_full must be the whole train set."""
    out = {**split, "reveal_sets": dict(split["reveal_sets"]), "full_reveal_k": {}}
    for sd, r in roles.items():
        train = sorted(int(x) for x in r["train"])
        key = f"{sd}:{len(train)}:0"
        if out["reveal_sets"].setdefault(key, train) != train:
            raise ValueError(f"stored reveal set {key} is not fold {sd}'s full train set")
        out["full_reveal_k"][str(sd)] = len(train)
    return out


def eval_units(split: dict, seed: int, role: str = "test") -> list[EvalUnit]:
    """Every (snapshot, k, reveal draw) of one fold scored in `role`."""
    times = split[f"{role}_times"]
    if role == "test" and "full_reveal_k" in split:
        return [EvalUnit(seed, t, split["full_reveal_k"][str(seed)], 0) for t in times]
    ks = [max(split["ks"])] if role == "test" and TEST_FULL_K else split["ks"]
    return [EvalUnit(seed, t, k, draw)
            for t in times for k in ks for draw in range(_draws_for(k, split["ks"]))
            if f"{seed}:{k}:{draw}" in split["reveal_sets"]]


def reveal_of(split: dict, seed: int, k: int, draw: int) -> np.ndarray:
    return np.array(split["reveal_sets"][f"{seed}:{k}:{draw}"], dtype=np.int64)


def dense_units(split: dict, seed: int, n_times: int) -> list[EvalUnit]:
    """Test units at `n_times` evenly spaced test times, every (k, draw): the snapshots whose
    prediction is kept for EVERY segment (flow-conservation diagnostic)."""
    times = sorted(split["test_times"])
    if not 0 < n_times <= len(times):
        raise ValueError(f"--dense-preds {n_times}: the split has {len(times)} test times")
    keep = {times[i] for i in np.linspace(0, len(times) - 1, n_times).round().astype(int)}
    return [u for u in eval_units(split, seed) if u.time in keep]


def _dense_rows(d: FinetuneData, u: EvalUnit, pred_nodes: np.ndarray,
                init_seed: int = 0) -> pd.DataFrame:
    """One row per segment of one eval unit, clipped at 0 as `_pred_rows` clips."""
    return pd.DataFrame({"seed": u.seed, "init_seed": init_seed, "time": u.time, "k": u.k,
                         "draw": u.draw, "node": np.arange(d.n, dtype=np.int32),
                         "y_pred": np.clip(pred_nodes, 0.0, None).astype(np.float32)})


def _pred_rows(d: FinetuneData, u: EvalUnit, target: np.ndarray,
               pred_nodes: np.ndarray, rev: np.ndarray,
               init_seed: int = 0) -> pd.DataFrame | None:
    """Rows for the labelled, non-revealed target detectors of one eval unit; None when no target is
    labelled at that snapshot (missing labels are excluded, never imputed).

    `init_seed` is the OPTIMISATION seed (weight init, batch order), an axis independent of the
    detector fold in `u.seed`. A variant that does no fitting writes the constant 0; the column is
    always present."""
    ti = d.time_pos[u.time]
    tgt = np.setdiff1d(target, rev)
    lab = tgt[np.isfinite(d.F[ti][tgt])]
    if not len(lab):
        return None
    if not np.isfinite(pred_nodes[d.sensor_node[lab]]).all():
        raise ValueError(f"non-finite prediction at {u.time}, k={u.k}")
    return pd.DataFrame({"seed": u.seed, "init_seed": init_seed, "time": u.time, "k": u.k,
                         "draw": u.draw,
                         "sensor": lab, "y_true": d.F[ti][lab],
                         "y_pred": np.clip(pred_nodes[d.sensor_node[lab]], 0.0, None)})


# ----------------------------------------------------------------------------------------------
# Leak audit: checks that neither held-out detectors nor held-out days reach a fit
# ----------------------------------------------------------------------------------------------

def audit_split(d: FinetuneData, split: dict) -> dict:
    """Check every way the two-axis hold-out could leak (six checks). Raises on the first failure."""
    checks: dict[str, str] = {}
    if d.cv5 != bool(split.get("cv5", False)):
        raise AssertionError(f"data cv5={d.cv5} but split cv5={split.get('cv5', False)} — the "
                             f"protocol of the split file and of the data disagree")
    check_fold_scheme(d, split)

    # 1. No val/test sensor is ever revealed.
    for sd in sorted(d.roles):
        forbidden = set(d.roles[sd]["val"].tolist()) | set(d.roles[sd]["test"].tolist())
        for key, members in split["reveal_sets"].items():
            if int(key.split(":")[0]) != sd:
                continue
            bad = forbidden & set(members)
            if bad:
                raise AssertionError(f"reveal set {key} contains held-out sensors {sorted(bad)}")
        pool = set(d.roles[sd]["train"].tolist())
        for key, members in split["reveal_sets"].items():
            if int(key.split(":")[0]) == sd and not set(members) <= pool:
                raise AssertionError(f"reveal set {key} leaves the train-sensor pool")
    checks["reveal_sets_exclude_heldout_sensors"] = "OK"

    # 2. Eval snapshots come only from their own period, and periods are disjoint.
    for role in ("val", "test"):
        roles_seen = {d.time_role[d.time_pos[t]] for t in split[f"{role}_times"]}
        if roles_seen != {role}:
            raise AssertionError(f"{role}_times draw on periods {roles_seen}")
    overlap = set(split["val_times"]) & set(split["test_times"])
    if overlap:
        raise AssertionError(f"{len(overlap)} timestamps are in both val_times and test_times")
    # Whole days are held out, and in time order (train < val < test).
    days = {r: {pd.Timestamp(t).normalize() for t in d.times[d.time_role == r]}
            for r in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if days[a] & days[b]:
            raise AssertionError(f"{a} and {b} share calendar days")
    if not (max(days["train"]) < min(days["val"]) and max(days["val"]) < min(days["test"])):
        raise AssertionError("time roles are not in chronological order")
    checks["periods_disjoint_by_day_and_ordered"] = "OK"

    # 3. The history table is fit on train sensors x train days only.
    rows = np.nonzero(d.time_role == "train")[0]
    if {d.time_role[i] for i in rows} != {"train"}:
        raise AssertionError("history rows are not all train-day")
    for sd in sorted(d.roles):
        d.history(sd)
        used = set(d.roles[sd]["train"].tolist())
        if used & (set(d.roles[sd]["val"].tolist()) | set(d.roles[sd]["test"].tolist())):
            raise AssertionError(f"seed{sd}: sensor roles overlap")
    checks["history_train_sensors_train_days_only"] = "OK"

    # 4. Training draws never touch a val/test snapshot.
    if set(d.slots["train"].tolist()) & (set(d.slots["val"].tolist())
                                         | set(d.slots["test"].tolist())):
        raise AssertionError("training slot pool overlaps an evaluation slot pool")
    checks["training_slots_exclude_eval_snapshots"] = "OK"

    # 5. Every scored row is (test sensor, test day) and was not revealed.
    for sd in sorted(d.roles):
        test = set(d.roles[sd]["test"].tolist())
        for u in eval_units(split, sd)[:200]:
            rev = set(reveal_of(split, sd, u.k, u.draw).tolist())
            if test & rev:
                raise AssertionError(f"unit {u} would score a revealed sensor")
            if d.time_role[d.time_pos[u.time]] != "test":
                raise AssertionError(f"unit {u} is not on a test day")
    checks["scored_cells_are_heldout_in_both_axes"] = "OK"

    # 6. Under cross-validation the five index sets are ONE partition, rotated. Otherwise pooling
    # the folds would count some detectors twice and never score others.
    if d.cv5:
        folds = sorted(d.roles)
        if folds != list(range(N_FOLDS)):
            raise AssertionError(f"cv5 expects fold indices 0..{N_FOLDS - 1}, got {folds}")
        test = {i: set(d.roles[i]["test"].tolist()) for i in folds}
        for i in folds:
            for j in folds:
                if i < j and test[i] & test[j]:
                    raise AssertionError(f"test folds {i} and {j} share "
                                         f"{len(test[i] & test[j])} sensors — not disjoint")
        never = set(range(len(d.sensor_ids))) - set().union(*test.values())
        if never:
            raise AssertionError(f"{len(never)} sensors are never tested by any fold")
        for i in folds:
            val = set(d.roles[i]["val"].tolist())
            if val & test[i]:
                raise AssertionError(f"fold {i}: val intersects its own test fold")
            if val != test[(i + 1) % N_FOLDS]:
                raise AssertionError(f"fold {i}: val is not exactly fold "
                                     f"{(i + 1) % N_FOLDS}'s test set")
        checks["cv5_folds_partition_and_rotate"] = "OK"

    counts = {r: int(len(d.slots[r])) for r in ("train", "val", "test")}
    logger.info("LEAK AUDIT PASSED — %s | dense slots %s", " | ".join(checks), counts)
    first = sorted(d.roles)[0]
    return {"checks": checks, "dense_slots": counts,
            "n_val_units": len(eval_units(split, first, "val")),
            "n_test_units": len(eval_units(split, first, "test"))}


# ----------------------------------------------------------------------------------------------
# Simple baselines (`--arm nulls`): historical_profile and three reference predictors
# ----------------------------------------------------------------------------------------------

NULLS = ("reveal_mean", "class_mean", "historical_profile", "graph_diffusion")


def run_nulls(d: FinetuneData, split: dict, seeds=SEEDS, dense_n: int = 0, history_days: int | None = None,
              n_owned: int | None = None) -> dict[str, pd.DataFrame]:
    """Detector-row predictions per baseline; with `dense_n`, also `dense_<baseline>` frames for every segment.

    `n_owned` (detector-coverage study) restricts reveal, anchor and history to the owned detectors,
    exactly as the learned variants see them; test detectors are unchanged.
    """
    outs: dict[str, list[pd.DataFrame]] = {name: [] for name in NULLS}
    dense: dict[str, list[pd.DataFrame]] = {f"dense_{name}": [] for name in NULLS}
    for sd in seeds:
        test = d.roles[sd]["test"]
        owned = None if n_owned is None else d.owned_sensors(sd, n_owned)
        keep = set(dense_units(split, sd, dense_n)) if dense_n else set()
        for u in eval_units(split, sd):
            ti = d.time_pos[u.time]
            rev = reveal_of(split, sd, u.k, u.draw)
            if owned is not None:
                rev = np.intersect1d(rev, owned)
            scale, rs, vals = d.anchor(sd, ti, rev, owned=owned, history_days=history_days)
            hist = d.hist_profile(sd, ti, owned=owned, history_days=history_days)
            # Rescale the historical shape to what the live detectors say right now. A class profile
            # can be exactly 0 at night; the floor of 1 vehicle is the one `history` and
            # `sensor_history` apply, and keeps alpha finite.
            alpha = (scale / max(float(hist[d.sensor_node[rs]].mean()), 1.0)) if len(rs) else 1.0
            preds = {
                "reveal_mean": np.full(d.n, scale),
                "class_mean": d.class_mean_at(rs, vals, scale),
                "historical_profile": alpha * hist,
                "graph_diffusion": d.diffusion_at(ti, rs, vals, scale),
            }
            for name, p in preds.items():
                rows = _pred_rows(d, u, test, p, rev)
                if rows is not None:
                    outs[name].append(rows)
                if u in keep:
                    dense[f"dense_{name}"].append(_dense_rows(d, u, p))
    if dense_n:
        outs |= dense
    return {name: pd.concat(chunks, ignore_index=True) for name, chunks in outs.items()}


# ----------------------------------------------------------------------------------------------
# xgboost: gradient-boosted trees on per-segment features
# ----------------------------------------------------------------------------------------------

#: Fewest owned detectors any trained variant learns from: training contexts reveal >= 2 owned detectors
#: (`reveal_range`) and need >= 2 hidden labels, so with 2-3 a network never takes a step (`fit` raises).
MIN_OWNED = 4
XGB_MIN_OWNED = MIN_OWNED


def run_xgb(d: FinetuneData, split: dict, n_train_contexts: int = 250, n_owned: int | None = None,
            history_days: int | None = None, seeds=SEEDS, init_seed: int = 0) -> pd.DataFrame:
    """XGBoost on `point_features` (the networks' 13 input channels), trained on random reveal sets
    drawn on TRAIN days x TRAIN detectors.

    It regresses flow / C and multiplies back, the same target as the networks' loss.
    Hyperparameters are selected on VAL days x VAL detectors, never on test.
    """
    from xgboost import XGBRegressor

    frames = []
    for sd in seeds:
        # the same information as the networks: the owned detectors and their past, nothing more
        train = d.owned_sensors(sd, n_owned)
        if len(train) < XGB_MIN_OWNED:
            # fewer owned detectors leave no training frame at all (see XGB_MIN_OWNED)
            raise ValueError(f"xgb needs >= {XGB_MIN_OWNED} owned detectors, fold {sd} owns {len(train)}")
        pool = d.train_slots(history_days, sd)
        feat = dict(owned=train, history_days=history_days)
        rng = np.random.default_rng([42, 17, sd, init_seed])
        Xs, ys = [], []
        for _ in range(n_train_contexts):
            ti = int(rng.choice(pool))
            k = int(round(np.exp(rng.uniform(*np.log(reveal_range(len(train)))))))
            rev = rng.choice(train, size=min(k, len(train) - 1), replace=False)
            hidden = np.setdiff1d(train, rev)
            lab = hidden[np.isfinite(d.F[ti][hidden])]
            if len(lab) < 2:
                continue        # too few labelled hidden detectors at this snapshot: no training rows
            feats, scale = d.point_features(sd, ti, rev, rows=d.sensor_node[lab], **feat)
            Xs.append(feats)
            ys.append(d.F[ti][lab] / scale)
        X, y = np.concatenate(Xs), np.concatenate(ys)
        logger.info("xgb seed%d: frame %s", sd, X.shape)

        def _cells(role: str, sensors: np.ndarray) -> dict:
            """Features for one role's eval cells, restricted to the sensors that get scored."""
            out = {}
            for u in eval_units(split, sd, role):
                ti = d.time_pos[u.time]
                rev = np.intersect1d(reveal_of(split, sd, u.k, u.draw), train)
                feats, scale = d.point_features(sd, ti, rev, rows=d.sensor_node[sensors], **feat)
                out[(u.time, u.k, u.draw)] = (feats, scale)
            return out

        val_sensors, test_sensors = d.roles[sd]["val"], d.roles[sd]["test"]
        val_cells = _cells("val", val_sensors)
        test_cells = _cells("test", test_sensors)

        best, best_err = None, np.inf
        for hp in [dict(max_depth=dd, learning_rate=lr) for dd in (4, 6) for lr in (0.05, 0.1)]:
            m = XGBRegressor(n_estimators=400, subsample=0.8, colsample_bytree=0.8,
                             objective="reg:absoluteerror", tree_method="hist",
                             n_jobs=0, random_state=42 + init_seed, **hp)
            m.fit(X, y)
            num = den = 0.0
            for u in eval_units(split, sd, "val"):
                feats, scale = val_cells[(u.time, u.k, u.draw)]
                ti = d.time_pos[u.time]
                ok = np.isfinite(d.F[ti][val_sensors])
                if not ok.any():
                    continue
                p = np.clip(m.predict(feats[ok]), 0.0, None) * scale
                num += float(np.abs(p - d.F[ti][val_sensors[ok]]).sum())
                den += float(d.F[ti][val_sensors[ok]].sum())
            if den <= 0:
                raise ValueError(f"xgb seed{sd}: validation has no labelled flow; flow-nMAE undefined")
            err = num / den
            logger.info("xgb seed%d grid %s: val flow-nMAE %.4f", sd, hp, err)
            if err < best_err:
                best, best_err = m, err
        logger.info("xgb seed%d: selected val flow-nMAE %.4f", sd, best_err)

        for u in eval_units(split, sd):
            feats, scale = test_cells[(u.time, u.k, u.draw)]
            rev = np.intersect1d(reveal_of(split, sd, u.k, u.draw), train)
            pred = np.zeros(d.n)
            pred[d.sensor_node[test_sensors]] = np.clip(best.predict(feats), 0.0, None) * scale
            rows = _pred_rows(d, u, test_sensors, pred, rev, init_seed=init_seed)
            if rows is not None:
                frames.append(rows)
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------------------------
# One trainer for every network variant: MLP or GNN, from scratch, from a prior, or zero-shot
# ----------------------------------------------------------------------------------------------

#: Trainer settings fixed at the one value every paper run uses. Run fingerprints and stored checkpoints
#: record them, so `main` puts them in `hp` and the trainer accepts them at that value only.
FIXED_HP = dict(dropout=0.1, lr_schedule="cosine", freeze="full", calibrate=False, shuffle_reveals=False,
                anchor="ratio", mlp_layers=2, history_folds=0)
#: AdamW weight decay of fine-tuning (the pretraining value, `PretrainConfig.impute_weight_decay`). Kept out of
#: FIXED_HP so the run fingerprints of the paper's runs stay unchanged.
FINETUNE_WEIGHT_DECAY = 5e-4
#: Checkpoint metadata accepted at the recorded constant value; it does not configure training.
CHECKPOINT_METADATA = {"position": None}


def _check_fixed(options: dict) -> None:
    """Refuse a fixed setting at any value but the one it is fixed to."""
    allowed = {**FIXED_HP, **CHECKPOINT_METADATA}
    for k, v in options.items():
        if k not in allowed:
            raise TypeError(f"unknown trainer option {k!r}")
        if v != allowed[k]:
            raise ValueError(f"trainer option {k}={v!r}: only {allowed[k]!r} is supported")


class Finetuner:
    """Trains and scores one network variant on one detector fold; MLP, GNN and prior differ by flags only.

    Input (the same for every variant, and the same the prior was pretrained on): five static segment
    features (road class, link flag, lanes, speed limit, length), plus two reveal channels: `log1p(flow / C)`
    at the revealed detectors and a 0/1 mask. Output is `C * softplus(raw)`; the L1 loss is divided by C.
    Training repeatedly hides part of the train detectors, reveals the rest, and fits the hidden ones.
    `--calendar` adds five cyclic channels AFTER the reveal channels and zero-pads a prior's first
    layer, so the model starts exactly at the prior and fine-tuning decides whether to use them.
    """

    def __init__(self, d: FinetuneData, split: dict, seed: int, model_kind: str = "gnn",
                 device: str = "cpu", encoder: str = "sage", edge_mode: str = "dirbidir",
                 num_layers: int = 4, hidden: int = 128, embed: int | None = None,
                 lr: float = 1e-3, steps: int = 12000,
                 val_every: int = 500, patience: int = 8, init_from: str | None = None,
                 calendar: bool = False, history: bool = False,
                 n_owned: int | None = None, history_days: int | None = None,
                 grad_checkpoint: bool = False, init_seed: int = 0,
                 residual: bool = False, **fixed) -> None:
        """`fixed`: the fixed settings (`FIXED_HP`, `CHECKPOINT_METADATA`), accepted only at their fixed value.

        `grad_checkpoint` recomputes each encoder layer in the backward pass. Results are unchanged; it
        trades extra compute for much less GPU memory, because memory is dominated by the per-turn
        message tensors and the road graph has more turns than segments. The LargeST graph needs it.
        """
        import torch

        from syntofi.model.episodic import FlowModel, MLPBaseline, _EncoderSpec
        from syntofi.model.encoder import resolve_encoder
        from syntofi.model.lr_schedule import make_lr_scheduler

        self.d, self.split, self.seed, self.kind = d, split, seed, model_kind
        # Two separate random axes: the fold decides which detectors the model sees; `init_seed`
        # decides everything else that is random (weight init, batch order), so a fold effect can be
        # told apart from optimisation noise.
        self.init_seed = int(init_seed)
        torch.manual_seed(self.init_seed)   # torch draws its own random numbers; numpy seeding alone is not enough
        _check_fixed(fixed)
        self.steps, self.val_every, self.patience = steps, val_every, patience
        dropout, mlp_layers = FIXED_HP["dropout"], FIXED_HP["mlp_layers"]
        # Extra input channels beyond the 5 segment features + 2 reveal channels the prior was trained on.
        # ORDER IS FIXED: [segment5 | reveal2 | cal5? | hist1?], zero-padded
        # on the right, so anything appended must stay appended.
        self.n_cal = 5 if calendar else 0
        self.n_hist = 1 if history else 0
        self.n_extra = self.n_cal + self.n_hist
        self.torch = torch
        self.dev = torch.device(device)

        arch = None
        if init_from is not None:
            ckpt = torch.load(init_from, map_location="cpu", weights_only=False)
            arch = dict(ckpt["arch"])
            ckpt_kind = arch.pop("model_kind")
            if ckpt_kind != model_kind:
                raise ValueError(
                    f"{init_from} is a {ckpt_kind!r} prior but --arm is {model_kind!r}. The "
                    f"mlp_prior variant needs `--arm mlp` with an mlp checkpoint; mixing "
                    f"them would silently compare different model families.")
            # the checkpoint's architecture overrides the CLI flags: a prior loads only into the
            # shape it was trained in
            num_layers, hidden, dropout = arch["num_layers"], arch["hidden_dim"], arch["dropout"]
            mlp_layers = num_layers
            if ckpt_kind == "gnn":
                encoder, edge_mode = arch["encoder"], arch["edge_mode"]
                embed = arch["embed_dim"]
            removed = {k: arch[k] for k in ("junction_features", "rwse", "global_tokens") if arch.get(k)}
            if removed:
                raise ValueError(f"{init_from} uses removed input/architecture options {removed}")

        # `bidir` symmetrizes the edge set, which destroys the row alignment turn features depend
        # on, so it is refused for a turn-conditioned encoder and allowed (without turn features)
        # for the others; the graphsage variant uses it.
        from syntofi.model.encoder import _CONV
        self.edge_index = torch.from_numpy(d.edge_index_np).to(self.dev)
        self.edge_attr = (None if d.turn_feats is None
                          else torch.tensor(d.turn_feats, dtype=torch.float32, device=self.dev))
        if edge_mode == "bidir":
            conv_cls = _CONV[resolve_encoder(encoder, "directed")]
            if getattr(conv_cls, "NEEDS_EDGE_DIM", False):
                raise ValueError(
                    f"edge_mode='bidir' rebuilds the edge set and destroys the row alignment that "
                    f"{encoder!r} needs for its turn features — use 'dirbidir'")
            from syntofi.model.train_utils import symmetrize_edges
            self.edge_index = symmetrize_edges(self.edge_index)
            self.edge_attr = None

        # Coverage and history first: everything below depends on which detectors are owned and how
        # many days of their past are available (the detector-coverage and training-days studies).
        self.owned = d.owned_sensors(seed, n_owned)
        self.pool = d.train_slots(history_days, seed)
        prof, level = d.history(seed, owned=self.owned, history_days=history_days)

        in_dim = int(d.x.shape[1]) + 2 + self.n_extra
        # Numeric features are z-scored by THIS city's statistics (see `FinetuneData._init_graph`).
        self.x = torch.tensor(d.x, dtype=torch.float32, device=self.dev)
        if self.n_cal:
            self.cal_x = torch.tensor(d.cal, dtype=torch.float32, device=self.dev)
        if self.n_hist:
            # The slot-of-week x road-class profile as a per-node channel, i.e. exactly the history
            # xgboost gets, so a network is not compared against a model with a clock while having none.
            #
            # Held as (T, n_classes) and expanded to nodes per snapshot in `_forward`, NOT
            # materialised as (T, n_nodes), which does not fit in GPU memory on the LargeST graph.
            # Same values, memory linear in road classes instead of in segments.
            self.hist_t = torch.tensor(np.log1p(prof[d.sow]), dtype=torch.float32, device=self.dev)
            self.class_idx = torch.tensor(d.class_idx, device=self.dev)
        F = d.F.copy()
        self.lab = torch.tensor(np.isfinite(F), device=self.dev)
        F[~np.isfinite(F)] = 0.0
        self.F = torch.tensor(F, dtype=torch.float32, device=self.dev)
        self.snode = torch.tensor(d.sensor_node, device=self.dev)
        self.roles = {r: torch.tensor(v, device=self.dev) for r, v in d.roles[seed].items()}
        self.roles["train"] = torch.tensor(self.owned, device=self.dev)
        self.c_hist = torch.tensor(level[d.sow], dtype=torch.float32, device=self.dev)
        # (T, S) each TRAIN detector's own slot-of-week mean, for the level anchor. NaN at val/test
        # columns by construction, so using one would poison the sum rather than pass unnoticed.
        self.sens_hist = torch.tensor(d.sensor_history(seed, history_days, owned=self.owned)[d.sow],
                                      dtype=torch.float32, device=self.dev)

        if model_kind == "mlp":
            # n_layers matters: pretraining builds MLPBaseline with n_layers=cfg.num_layers. The
            # scratch `mlp` variant uses 2; a prior overrides it from its stored architecture.
            self.residual = False
            self.model = MLPBaseline(in_dim, hidden, dropout, n_layers=mlp_layers).to(self.dev)
        else:
            edge_dim = 0 if self.edge_attr is None else int(self.edge_attr.shape[1])
            if arch is not None and arch.get("edge_dim", 0):
                if self.edge_attr is None:
                    raise ValueError(
                        f"{init_from} is a turn-conditioned prior (edge_dim={arch['edge_dim']}) but "
                        f"{d.city} has no turn features — its graph_nodes carry no chord_bearing_deg")
                if edge_dim != arch["edge_dim"]:
                    raise ValueError(f"turn-feature width mismatch: ckpt expects {arch['edge_dim']}, "
                                     f"{d.city} builds {edge_dim}")
            # scratch variants pass `residual` to match their prior's network; a loaded prior's own
            # flag wins, or a residual prior would reload WITHOUT its skip connections
            self.residual = residual if arch is None else bool(arch.get("residual", False))
            spec = _EncoderSpec(
                encoder=resolve_encoder(encoder, edge_mode), input_dim=in_dim, hidden_dim=hidden,
                num_layers=num_layers, embed_dim=embed if embed is not None else hidden,
                dropout=dropout, norm="graph",
                attn_heads=1 if arch is None else arch.get("attn_heads", 1),
                edge_dim=edge_dim,
                head_layers=1 if arch is None else arch.get("head_layers", 1),
                head_hidden=128 if arch is None else arch.get("head_hidden", 128),
                # read the skip flag or a residual prior reloads WITHOUT its skip
                residual=self.residual, grad_checkpoint=grad_checkpoint)
            self.model = FlowModel(spec).to(self.dev)
        # Everything needed to rebuild this exact network in another process. `input_dim` tells a
        # prior (narrow first layer, needs padding) from a fine-tuned model (already wide); the
        # channel counts are recorded so a reloader can refuse a checkpoint whose channel layout
        # does not match the data it is pointed at.
        self.arch = {
            "model_kind": model_kind, "input_dim": in_dim, "hidden_dim": hidden,
            "num_layers": num_layers, "dropout": dropout, "mlp_layers": mlp_layers,
            "encoder": encoder, "edge_mode": edge_mode,
            "embed_dim": embed if embed is not None else hidden,
            "attn_heads": 1 if arch is None else arch.get("attn_heads", 1),
            "head_layers": 1 if arch is None else arch.get("head_layers", 1),
            "head_hidden": 128 if arch is None else arch.get("head_hidden", 128),
            "edge_dim": 0 if self.edge_attr is None else int(self.edge_attr.shape[1]),
            "junction_features": False,
            "n_cal": self.n_cal, "n_hist": self.n_hist, "lags": 0,
            "anchor": FIXED_HP["anchor"], "calibrate": False,
            "residual": self.residual,
            "rwse": False, "global_tokens": 0, "global_every": 5}

        if init_from is not None:
            state = dict(ckpt["state_dict"])
            # A prior was trained on the 5 segment features + 2 reveal channels; the calendar/history
            # channels are appended on the right and their weights start at zero, so fine-tuning
            # begins exactly AT the prior. A checkpoint that already carries `input_dim == in_dim`
            # is a fine-tuned model being reloaded: its first layer is already wide, and
            # padding it again would be a shape error rather than a no-op.
            if self.n_extra and arch.get("input_dim") != in_dim:
                want = self.model.state_dict()
                padded = 0
                for key, v in list(state.items()):
                    base = in_dim - self.n_extra
                    if v.dim() == 2 and v.shape[1] == base and want[key].shape[1] == in_dim:
                        state[key] = torch.cat([v, v.new_zeros(v.shape[0], self.n_extra)], dim=1)
                        padded += 1
                if padded == 0:
                    raise ValueError("--calendar/--history: found no first-layer weight to "
                                     "zero-pad — the checkpoint layout changed; refusing to load "
                                     "silently")
                logger.info("seed%d: zero-padded %d first-layer weight(s) for %d extra channel(s)",
                            seed, padded, self.n_extra)
            self.model.load_state_dict(state, strict=True)
            logger.info("seed%d: loaded prior %s (pretraining val share-nMAE %.4f)", seed, init_from,
                        ckpt.get("best_val_share_nmae", float("nan")))

        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=FINETUNE_WEIGHT_DECAY)
        self.sched = make_lr_scheduler(self.opt, FIXED_HP["lr_schedule"], steps, lr)
        self.best_val = float("nan")
        self.curve: list[dict] = []
        logger.info("seed%d: %s in_dim=%d params=%d (trainable %d) steps=%d", seed,
                    "MLP" if model_kind == "mlp" else f"GNN {encoder}/{edge_mode} L{num_layers}",
                    in_dim, sum(p.numel() for p in self.model.parameters()),
                    sum(p.numel() for p in params), steps)

    # --- forward -----------------------------------------------------------------------------

    def _forward(self, ti: int, rev):
        t = self.torch
        c_hist = self.c_hist[ti]
        rs = rev[self.lab[ti][rev]] if rev.numel() else rev
        if rs.numel():
            vals = self.F[ti][rs]
            hist = self.sens_hist[ti][rs]
            if not bool(t.isfinite(hist).all()):
                raise ValueError("ratio anchor: a revealed sensor has no train-day history")
            scale = (c_hist * vals.sum() / hist.sum()).clamp(min=1.0)
        else:
            vals, scale = None, c_hist
        chan = t.zeros(self.d.n, 2, device=self.dev)
        if rs.numel():
            chan[self.snode[rs], 0] = t.log1p(vals / scale)
            chan[self.snode[rs], 1] = 1.0
        x = t.cat([self.x, chan], dim=1)
        if self.n_cal:
            x = t.cat([x, self.cal_x[ti].expand(self.d.n, -1)], dim=1)
        if self.n_hist:
            x = t.cat([x, self.hist_t[ti][self.class_idx][:, None]], dim=1)
        self._last_scale = scale        # the anchor these channels were normalised by
        pred = scale * t.nn.functional.softplus(self.model(x, self.edge_index, self.edge_attr))
        return pred, scale

    # --- selection ---------------------------------------------------------------------------

    def _nmae(self, every: int = 4) -> float:
        """Pooled flow-nMAE on VAL days x VAL detectors at the stored reveal sets (model selection
        only), on every `every`-th validation snapshot."""
        t = self.torch
        was_training = self.model.training
        self.model.eval()
        num = den = 0.0
        units = [u for u in eval_units(self.split, self.seed, "val") if u.draw == 0]
        times = sorted({u.time for u in units})[::every]
        keep = set(times)
        with t.no_grad():
            for u in units:
                if u.time not in keep:
                    continue
                ti = self.d.time_pos[u.time]
                rev = t.tensor(self._eval_reveal(u), device=self.dev)
                idx = self.roles["val"]
                lab = idx[self.lab[ti][idx]]
                if not lab.numel():
                    continue
                pred, _ = self._forward(ti, rev)
                num += float((pred[self.snode[lab]] - self.F[ti][lab]).abs().sum())
                den += float(self.F[ti][lab].sum())
        if was_training:
            self.model.train()
        if den <= 0:
            raise ValueError("validation has no labelled flow; flow-nMAE undefined")
        return num / den

    def fit(self, curve: Path | None = None) -> None:
        """Train with random reveal sets on train days; keep the weights with the best validation flow-nMAE."""
        t = self.torch
        if self.steps <= 0:                      # zero-shot variant: no weight update, and say so
            self.best_val = self._nmae()
            logger.info("seed%d: zero-shot (no weight update) — val flow-nMAE %.4f",
                        self.seed, self.best_val)
            return
        rng = np.random.default_rng([42, 23, self.seed, self.init_seed])
        train_sensors = self.owned
        pool = self.pool
        rec = CurveRecorder(curve,
                            meta={"trainer": type(self).__name__, "seed": self.seed,
                                  "model_kind": self.kind, "steps": self.steps,
                                  "freeze": FIXED_HP["freeze"]},
                            metric="flow_nmae")
        best, best_state, waited = float("inf"), None, 0
        for step in range(1, self.steps + 1):
            ti = int(rng.choice(pool))
            k = int(round(np.exp(rng.uniform(*np.log(reveal_range(len(train_sensors)))))))
            rev_np = rng.choice(train_sensors, size=min(k, len(train_sensors) - 1), replace=False)
            hidden = np.setdiff1d(train_sensors, rev_np)
            lab = hidden[np.isfinite(self.d.F[ti][hidden])]
            if len(lab) < 2:
                continue        # too few labelled hidden detectors here; the step (and any validation due) is skipped
            self.opt.zero_grad()
            pred, scale = self._forward(ti, t.tensor(rev_np, device=self.dev))
            labt = t.tensor(lab, device=self.dev)
            loss = (pred[self.snode[labt]] - self.F[ti][labt]).abs().mean() / scale
            loss.backward()
            t.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            self.sched.step()
            rec.observe(loss.detach())      # host sync deferred to the checkpoint
            if step % self.val_every == 0:
                v = self._nmae()
                rec.log(rec.checkpoint(step, val_nmae=v),
                        label=f"seed{self.seed}")
                if v < best - 1e-4:
                    best, waited = v, 0
                    best_state = {kk: p.detach().cpu().clone()
                                  for kk, p in self.model.state_dict().items()}
                else:
                    waited += 1
                    if waited >= self.patience:
                        logger.info("seed%d: early stop at step %d (best val %.4f)",
                                    self.seed, step, best)
                        break
        if best_state is None:              # e.g. 2–3 owned detectors never leave two hidden labels
            raise RuntimeError(f"seed{self.seed}: no validation checkpoint in {self.steps} steps "
                               f"({len(train_sensors)} owned detectors); the model never trained")
        self.model.load_state_dict(best_state)
        self.best_val = best
        self.curve = rec.points

    def save_ckpt(self, path: Path, hp: dict) -> None:
        """Save the selected weights and the architecture needed to rebuild them, for later inference.

        `hp` is stored verbatim because the channel flags (`calendar`, `history`, `anchor`) are
        constructor arguments, not architecture, and a reloader has to reproduce them exactly.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self.torch.save({"state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                         "arch": self.arch, "hp": hp, "city": self.d.city, "seed": self.seed,
                         "best_val_flow_nmae": self.best_val},
                        path)
        logger.info("checkpoint → %s", path)

    def load_stored(self, path: Path, hp: dict) -> None:
        """Reload one cell's saved weights for inference; `hp` must match what the cell trained with
        (a key the checkpoint lacks must sit at its constructor default; a key `CHECKPOINT_METADATA` lists
        must sit at its value there)."""
        ckpt = self.torch.load(path, map_location="cpu", weights_only=False)
        defaults = {k: p.default for k, p in inspect.signature(Finetuner.__init__).parameters.items()} | FIXED_HP
        bad = {k: (ckpt["hp"].get(k, defaults[k]), v) for k, v in hp.items() if ckpt["hp"].get(k, defaults[k]) != v}
        extra = {k: v for k, v in ckpt["hp"].items() if k not in hp and CHECKPOINT_METADATA.get(k, object()) != v}
        if bad or extra:
            raise ValueError(f"{path}: trained with other settings {bad or extra}")
        if ckpt["seed"] != self.seed or ckpt["city"] != self.d.city:
            raise ValueError(f"{path}: fold {ckpt['seed']} of {ckpt['city']}, not fold {self.seed} of {self.d.city}")
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.best_val = float(ckpt["best_val_flow_nmae"])
        logger.info("seed%d init%d: stored weights %s", self.seed, self.init_seed, path)

    def _eval_reveal(self, u: EvalUnit) -> np.ndarray:
        """What is revealed at an eval snapshot. With reduced coverage fewer detectors are owned,
        so the stored reveal set is intersected with the owned ones."""
        rev = reveal_of(self.split, self.seed, u.k, u.draw)
        return (np.intersect1d(rev, self.owned)
                if len(self.owned) < len(self.d.roles[self.seed]["train"]) else rev)

    def test_preds(self) -> pd.DataFrame:
        """Predictions at every test unit of this fold, for the test detectors only."""
        t = self.torch
        self.model.eval()
        frames = []
        with t.no_grad():
            for u in eval_units(self.split, self.seed):
                ti = self.d.time_pos[u.time]
                rev_np = self._eval_reveal(u)
                pred, _ = self._forward(ti, t.tensor(rev_np, device=self.dev))
                rows = _pred_rows(self.d, u, self.d.roles[self.seed]["test"],
                                  pred.cpu().numpy(), rev_np, init_seed=self.init_seed)
                if rows is not None:
                    frames.append(rows)
        return pd.concat(frames, ignore_index=True)

    def dense_preds(self, n_times: int) -> pd.DataFrame:
        """Every segment's prediction at the `dense_units` snapshots (flow-conservation diagnostic)."""
        t = self.torch
        self.model.eval()
        with t.no_grad():
            return pd.concat(
                [_dense_rows(self.d, u, self._forward(self.d.time_pos[u.time], t.tensor(
                    self._eval_reveal(u), device=self.dev))[0].cpu().numpy(), self.init_seed)
                 for u in dense_units(self.split, self.seed, n_times)], ignore_index=True)


def prior_for(init_from: list[str] | None, init_seed: int) -> str | None:
    """The prior an optimisation seed starts from: one path for every seed, or one per seed (index =
    init seed), so the variance between pretraining seeds is inside the error bar."""
    if not init_from:
        return None
    if len(init_from) == 1:
        return init_from[0]
    if len(init_from) != len(INIT_SEEDS):
        raise ValueError(f"--init-from takes 1 or {len(INIT_SEEDS)} priors, got {len(init_from)}")
    return init_from[init_seed]


class _CellStore:
    """Finished (fold, init-seed) cells of ONE run, so a crash costs one cell, not the whole run.

    Every cell is seeded by (fold, init seed) alone, so a restored cell equals a recomputed one. The
    fingerprint of the run's settings is stored with the cells; a directory left by a different
    configuration raises instead of being reused.
    """

    def __init__(self, dir_: Path, settings: dict):
        self.dir = dir_
        self.fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    def _stem(self, sd: int, isd: int) -> Path:
        return self.dir / f"s{sd}_i{isd}"

    def save(self, sd: int, isd: int, cell: dict, curve: list, preds: pd.DataFrame,
             dense: pd.DataFrame | None) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        stem = self._stem(sd, isd)
        preds.to_parquet(f"{stem}.preds.parquet", index=False)
        self._fsync(f"{stem}.preds.parquet")
        if dense is not None:
            dense.to_parquet(f"{stem}.dense.parquet", index=False)
            self._fsync(f"{stem}.dense.parquet")
        tmp = Path(f"{stem}.json.tmp")      # the json lands last: a cell without it is incomplete
        tmp.write_text(json.dumps({"fingerprint": self.fingerprint, "cell": cell, "curve": curve}))
        self._fsync(tmp)                    # a power cut after the rename must not leave an empty json
        tmp.rename(f"{stem}.json")

    @staticmethod
    def _fsync(path) -> None:
        import os
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def load(self, sd: int, isd: int):
        stem = self._stem(sd, isd)
        meta = Path(f"{stem}.json")
        if not meta.exists():
            return None
        if meta.stat().st_size == 0:        # rename survived a power cut that the data did not: never completed
            logger.warning("%s is empty (interrupted write); cell s%d_i%d is recomputed", meta, sd, isd)
            return None
        rec = json.loads(meta.read_text())
        if rec["fingerprint"] != self.fingerprint:
            raise ValueError(f"{self.dir} was written by a different run configuration; delete it "
                             f"only if that run is abandoned")
        dense = Path(f"{stem}.dense.parquet")
        return (rec["cell"], rec["curve"], pd.read_parquet(f"{stem}.preds.parquet"),
                pd.read_parquet(dense) if dense.exists() else None)

    def clear(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def run_learned(d: FinetuneData, split: dict, kind: str, name: str, device: str,
                seeds=SEEDS, init_seeds=INIT_SEEDS, save_model: bool = False,
                dense_n: int = 0, weights: Path | None = None, grad_checkpoint: bool = False,
                **hp) -> pd.DataFrame:
    """Train one variant over every (fold, optimisation seed) cell and return the pooled predictions.

    Two separate axes: `seeds` is the detector fold (which detectors the model may see), `init_seeds`
    the optimisation seed (weight init and batch order). Keeping them apart lets a per-fold difference
    be told apart from optimisation noise: 5 folds x 3 seeds = 15 trainings per city and variant.

    `weights`: a run directory whose `models/` holds every cell's saved weights; they are scored
    instead of trained (used to re-score at k = all train detectors). A missing cell file raises.
    `grad_checkpoint` trades compute for GPU memory; it is not a hyperparameter and is not stored.
    """
    import torch

    from syntofi.provenance import machine, provenance

    frames, dense, cells, curves = [], [], [], {}
    priors = hp.pop("init_from", None)
    # the split itself (times, reveal grid, full-reveal flags) and the fold roles: a resume under another
    # split or rebuilt labels must not reuse finished cells
    protocol = hashlib.sha256(json.dumps({"split": split, "roles": {str(f): {r: np.asarray(v).tolist() for r, v in rr.items()}
                                                                    for f, rr in d.roles.items()}},
                                         sort_keys=True, default=str).encode()).hexdigest()
    part = _CellStore(OUT / f".partial_{name}", {"kind": kind, "name": name, "hp": {k: str(v) for k, v in hp.items()},
                                                 "init_from": priors, "dense_n": dense_n, "protocol": protocol,
                                                 "weights": None if weights is None else str(weights)})
    for sd in seeds:
        for isd in init_seeds:
            done = part.load(sd, isd)
            if done is not None:
                cell, curve, preds, dpreds = done
                cells.append(cell), frames.append(preds)
                curves[f"seed{sd}_init{isd}"] = curve
                if dense_n:
                    dense.append(dpreds)
                logger.info("fold%d init%d restored from %s", sd, isd, part.dir)
                continue
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            tr = Finetuner(d, split, sd, kind, device=device, init_seed=isd,
                                   init_from=prior_for(priors, isd), grad_checkpoint=grad_checkpoint, **hp)
            stored = None if weights is None else weights / "models" / f"{name}_s{sd}_i{isd}.pt"
            if stored is None:
                tr.fit(OUT / "curves" / f"{name}_s{sd}_i{isd}.jsonl")
            else:
                tr.load_stored(stored, hp)
            peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else None
            if save_model and stored is None:
                tr.save_ckpt(OUT / "models" / f"{name}_s{sd}_i{isd}.pt", hp)
            cells.append({"fold": int(sd), "init_seed": int(isd), "val": float(tr.best_val),
                          "peak_vram_gib": peak} | ({} if stored is None else {"weights_sha256": _sha256(stored)}))
            curves[f"seed{sd}_init{isd}"] = tr.curve
            frames.append(tr.test_preds())
            if dense_n:
                dense.append(tr.dense_preds(dense_n))
            part.save(sd, isd, cells[-1], tr.curve, frames[-1], dense[-1] if dense_n else None)
            logger.info("fold%d init%d done (best val flow-nMAE %.4f)", sd, isd, tr.best_val)
    by_fold = pd.DataFrame(cells).groupby("fold")["val"].mean()
    OUT.mkdir(parents=True, exist_ok=True)
    if dense:
        pd.concat(dense, ignore_index=True).to_parquet(OUT / f"dense_{name}.parquet", index=False)
    (OUT / f"train_{name}.json").write_text(json.dumps(
        {"model": name, "kind": kind, "hp": {**{k: str(v) for k, v in hp.items()}, "init_from": priors},
         "seeds": list(seeds), "init_seeds": list(init_seeds),
         # Per cell, so stability across folds and seeds can be read back; a mean alone cannot show it.
         "val_by_cell": cells,
         "val_mean_by_fold": {str(f): float(v) for f, v in by_fold.items()},
         "val_fold_mean": float(by_fold.mean()),
         "val_fold_std": float(by_fold.std(ddof=0)),
         "curve_per_cell": curves, "curve_metric": "flow_nmae",
         "provenance": {**provenance(), "machine": machine()}}, indent=1))
    part.clear()
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------------------------

def main() -> None:
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("finetune")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-split", action="store_true")
    ap.add_argument("--split-seed", type=int, default=42,
                    help="RNG seed for --build-split. A tagged draw MUST use a different seed or "
                         "it reproduces the untagged split exactly and confirms nothing.")
    ap.add_argument("--split-tag", default=None,
                    help="name an INDEPENDENT draw of the same design (the paper uses p1, b1 and syn): "
                         "fresh eval snapshots and reveal sets, identical periods/roles/k grid")
    ap.add_argument("--audit-split", action="store_true", help="check that the hold-out does not leak")
    ap.add_argument("--arm", default=None, choices=("nulls", "xgb", "gnn", "mlp"))
    ap.add_argument("--name", default=None, help="variant name, used in the output file names (default: the --arm value)")
    ap.add_argument("--device", default="auto", choices=DEVICES)
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="recompute each encoder layer in the backward pass: less GPU memory, same results")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="subset of the 5 detector splits (folds under --cv5); the paper runs fold 0 "
                         "alone only for the selection screen and the flow-conservation diagnostic")
    ap.add_argument("--cv5", action="store_true",
                    help="5-fold detector cross-validation (the paper): ONE road-class-stratified "
                         "partition, rotated (test=fold i, val=fold i+1, train=the rest), so every "
                         "detector is tested exactly once. Without it the 5 splits are independent "
                         "draws whose test sets overlap.")
    ap.add_argument("--block-folds", action="store_true",
                    help="spatial block folds (balanced k-means) instead of road-class folds; "
                         "needs --cv5")
    ap.add_argument("--init-seeds", type=int, nargs="*", default=None,
                    help="optimisation seeds per fold (weight init, batch order), an axis "
                         "independent of which detectors the model sees. Default 0 1 2 (the paper).")
    ap.add_argument("--city", required=True,
                    help="a UTD19 _core city (e.g. luzern_2015_core), or a `_20km` synthetic-flow city with --synthetic")
    # architecture (ignored when --init-from is given: the checkpoint's arch wins)
    ap.add_argument("--encoder", default="sage")
    ap.add_argument("--edges", default="dirbidir", choices=("dirbidir", "bidir"))
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--n-owned", type=int, default=None,
                    help="detector-coverage study: how many of the fold's train detectors are owned "
                         "(road-class stratified, deterministic). Default = all.")
    ap.add_argument("--history-days", type=int, default=None,
                    help="training-days study: how many of the most recent USABLE train days are "
                         "available. Default = all.")
    ap.add_argument("--embed", type=int, default=None)
    # optimisation (cosine schedule, T_max = --steps)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=12000, help="0 = zero-shot, no weight update")
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=8)
    # transfer
    ap.add_argument("--residual", action="store_true",
                    help="residual encoder for a SCRATCH GNN (a loaded prior's own flag wins)")
    ap.add_argument("--init-from", nargs="+", default=None,
                    help="prior checkpoint(s) from pretraining: one for every init seed, or one per init seed")
    ap.add_argument("--calendar", action="store_true", help="+5 cyclic calendar input channels")
    ap.add_argument("--history", action="store_true",
                    help="+1 channel: the slot-of-week x road-class historical profile, i.e. the "
                         "same past xgboost is given")
    ap.add_argument("--synthetic", action="store_true",
                    help="a `_20km` city's synthetic flows: demand scenarios as time slots, every "
                         "segment a potential detector (synthetic detector-coverage study); needs --cv5")
    ap.add_argument("--test-full-k", action="store_true",
                    help="score TEST only at k = all train detectors; validation keeps the full grid")
    ap.add_argument("--full-reveal", action="store_true",
                    help="score TEST at k = this fold's own train-detector count, one draw "
                         "(the headline k); needs --cv5")
    ap.add_argument("--from-weights", type=Path, default=None, metavar="RUN_DIR",
                    help="score the cells saved under RUN_DIR/models/ instead of training them")
    ap.add_argument("--dense-preds", type=int, default=0, metavar="N_TIMES",
                    help="also write dense_<name>.parquet: every segment's prediction at N evenly "
                         "spaced test times (flow-conservation diagnostic)")
    # xgboost
    ap.add_argument("--xgb-target", default="share", choices=("share",),
                    help="regress flow / C (the networks' training target)")
    ap.add_argument("--anchor", default="ratio", choices=("ratio",),
                    help="how the snapshot level C is estimated from the revealed sensors (paper Eq. 5)")
    ap.add_argument("--preds-dir", type=Path, default=None,
                    help="where predictions are written (default: the city's output dir); use a "
                         "subdir to keep a secondary analysis apart from the main results")
    ap.add_argument("--xgb-features", default="point", choices=("point",),
                    help="the networks' 13 input channels")
    args = ap.parse_args()
    args.device = resolve_device(args.device)

    if args.synthetic:
        if not args.cv5 or args.block_folds:
            raise SystemExit("--synthetic needs --cv5 and class folds")
        from syntofi.model.synthetic_finetune_data import SyntheticFinetuneData
        globals()["OUT"], globals()["CITY"] = Path("data/runs/synthetic") / args.city, args.city
        d = SyntheticFinetuneData(args.city)
    else:
        globals()["OUT"], globals()["CITY"] = out_dir(args.city), args.city
        d = FinetuneData(args.city, cv5=args.cv5, folds="block" if args.block_folds else "class")
    if args.build_split:
        if args.split_tag is not None and args.split_seed == 42:
            raise SystemExit(
                "--split-tag with the default --split-seed 42 would redraw the untagged split "
                "exactly (same random stream). Pass another --split-seed.")
        build_split(d, seed=args.split_seed, tag=args.split_tag)
    if args.audit_split:
        report = audit_split(d, load_split(args.split_tag, cv5=args.cv5))
        OUT.mkdir(parents=True, exist_ok=True)
        name = f"split_audit_{args.split_tag}.json" if args.split_tag else "split_audit.json"
        (OUT / name).write_text(json.dumps(report, indent=1))
    if not args.arm:
        return

    n_owned, history_days = args.n_owned, args.history_days
    split = load_split(args.split_tag, cv5=args.cv5)   # read BEFORE --preds-dir redirects OUT
    check_fold_scheme(d, split)
    if args.full_reveal:
        if not args.cv5:
            raise SystemExit("--full-reveal needs --cv5")
        split_file = split_path(args.split_tag, cv5=True)
        split = with_full_reveal(split, d.roles)
        reveal_record = {"split": str(split_file), "split_sha256": _sha256(split_file),
                         "full_reveal_k": split["full_reveal_k"]}
    seeds = tuple(args.seeds) if args.seeds is not None else SEEDS
    if args.seeds is not None and set(seeds) < set(SEEDS):
        logger.warning("SEEDS is a SUBSET of %s (%s): a quick test, not a full run",
                       SEEDS, seeds)
    init_seeds = tuple(args.init_seeds) if args.init_seeds is not None else INIT_SEEDS
    # A variant with `--steps 0` does no weight update, so its optimisation seeds are identical by
    # construction and one seed is the full run: no warning there.
    if len(init_seeds) < len(INIT_SEEDS) and args.steps > 0:
        logger.warning("INIT_SEEDS is a SUBSET of %s (%s): a quick test for the main results; only the "
                       "training-days and detector-coverage studies use one seed",
                       INIT_SEEDS, init_seeds)
    name = args.name or args.arm
    if args.preds_dir is not None:
        # A secondary analysis writes to its own directory so the report's
        # glob cannot pool two designs into one results table.
        globals()["OUT"] = args.preds_dir
        logger.info("preds -> %s", args.preds_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.full_reveal:
        rec = OUT / "full_reveal.json"
        if rec.exists() and json.loads(rec.read_text()) != reveal_record:
            raise ValueError(f"{rec} records another split or reveal set than this run")
        rec.write_text(json.dumps(reveal_record, indent=1))
    if args.from_weights is not None and args.arm in ("nulls", "xgb"):
        raise SystemExit(f"--from-weights: --arm {args.arm} saves no weights")
    if args.test_full_k:
        globals()["TEST_FULL_K"] = True
        logger.info("test scored at k = all train sensors only (--test-full-k)")

    if args.arm == "nulls":
        for null_name, preds in run_nulls(d, split, seeds=seeds,
                                          dense_n=args.dense_preds, history_days=history_days,
                                          n_owned=n_owned).items():
            stem = null_name if null_name.startswith("dense_") else f"preds_{null_name}"
            preds.to_parquet(OUT / f"{stem}.parquet", index=False)
            logger.info("%s -> %d rows", null_name, len(preds))
        return
    if args.arm == "xgb":
        preds = pd.concat(
            [run_xgb(d, split, n_owned=n_owned, history_days=history_days, seeds=seeds, init_seed=isd)
             for isd in init_seeds], ignore_index=True)
        preds.to_parquet(OUT / f"preds_{name}.parquet", index=False)
        logger.info("%s -> %d rows", name, len(preds))
        return

    hp = dict(encoder=args.encoder, edge_mode=args.edges, num_layers=args.layers,
              hidden=args.hidden, embed=args.embed, lr=args.lr,
              steps=args.steps, val_every=args.val_every, patience=args.patience,
              init_from=args.init_from, calendar=args.calendar, history=args.history,
              n_owned=n_owned, history_days=history_days, residual=args.residual, **FIXED_HP)
    # a --steps 0 variant saves nothing: its weights are the prior named in train_<name>.json
    preds = run_learned(d, split, args.arm, name, args.device, seeds=seeds,
                        init_seeds=init_seeds, save_model=args.steps > 0,
                        dense_n=args.dense_preds, weights=args.from_weights,
                        grad_checkpoint=args.grad_checkpoint, **hp)
    preds.to_parquet(OUT / f"preds_{name}.parquet", index=False)
    logger.info("%s -> %d rows -> %s", name, len(preds), OUT / f"preds_{name}.parquet")


if __name__ == "__main__":
    main()
