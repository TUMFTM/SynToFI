"""Synthetic flows of one city as fine-tuning data: demand scenarios play the role of time slots.

For the synthetic detector-coverage study (`python -m syntofi.model.finetune --synthetic`). Reads
`data/sim/bank/<city>_spt/flows.parquet` (one mean flow per demand scenario and road segment); every
segment is a potential detector and every demand scenario a snapshot. The class fills the same
attributes as `FinetuneData` (roles, slots, F, history tables), so training, scoring and the
`--n-owned` coverage setting run through the same code; only the hold-out axes differ:

* demand scenarios -> `train` / `val` / `test` (60 / 20 / 20 %, one seeded permutation);
* segments -> five road-class-stratified folds (`_sensor_folds`: fold i is the test set, 20 %), and
  per fold a 10 % validation set drawn from the other segments; the remaining 70 % is the train pool
  (the most detectors one can own);
* no clock: slot-of-week is one cell (`sow_size = 1`), calendar channels are zero, the history
  channel is the class mean over train scenarios of the owned segments.

Owning no detector leaves no history to read, so the level anchor is the constant 1: the study's
metric (share-nMAE, error on flow shares) does not depend on the level.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from syntofi.model.finetune_data import FinetuneData, N_FOLDS, _sensor_folds

SCENARIO_FRACS = (0.60, 0.20, 0.20)        # train / val / test scenarios
VAL_SEGMENT_FRAC = 0.10                    # of ALL segments, per fold
ROLE_SEED = 21_10_2026


def scenario_roles(n: int, seed: int = ROLE_SEED) -> np.ndarray:
    """train/val/test label per demand scenario: one seeded permutation, 60/20/20 with at least one each."""
    if n < 5:
        raise ValueError(f"{n} scenarios cannot fill train/val/test")
    n_val, n_test = max(1, round(SCENARIO_FRACS[1] * n)), max(1, round(SCENARIO_FRACS[2] * n))
    order = np.random.default_rng([seed, n]).permutation(n)
    role = np.full(n, "train", dtype=object)
    role[order[:n_val]] = "val"
    role[order[n_val:n_val + n_test]] = "test"
    return role


def segment_roles(fold_of: np.ndarray, road_class: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    """Per fold: test = the fold (20 %), val = 10 % of ALL segments from the rest, train = the other 70 %."""
    out = {}
    for i in range(N_FOLDS):
        rest = np.nonzero(fold_of != i)[0]
        rng = np.random.default_rng([99, 7, i])
        take = VAL_SEGMENT_FRAC * len(fold_of) / len(rest)
        val: list[int] = []
        for c in np.unique(road_class[rest]):
            members = rest[road_class[rest] == c]
            val.extend(rng.choice(members, size=max(1, round(take * len(members))), replace=False).tolist())
        val_a = np.sort(np.array(val, dtype=np.int64))
        out[i] = {"test": np.sort(np.nonzero(fold_of == i)[0]), "val": val_a,
                  "train": np.setdiff1d(rest, val_a)}
    return out


def read_flows(bank_dir: Path, city: str, bank_tag: str = "spt") -> pd.DataFrame:
    """Columns episode (demand scenario), node_idx (segment), flow of one city's synthetic flows."""
    path = Path(bank_dir) / f"{city}_{bank_tag}" / "flows.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no synthetic flows for {city}; generate them with "
                                f"python -m syntofi.synthetic.build_bank --city {city}")
    return pd.read_parquet(path, columns=["episode", "node_idx", "flow"])


class SyntheticFinetuneData(FinetuneData):
    """One city's synthetic flows as fine-tuning data. `city` is the `_20km` graph name (`lisbon_20km`)."""

    synthetic = True

    def __init__(self, city: str, bank_dir: Path = Path("data/sim/bank"), bank_tag: str = "spt",
                 graph: tuple | None = None,
                 flows: pd.DataFrame | None = None) -> None:
        nodes, id_col = self._init_graph(city, True, "class", graph=graph)
        flows = read_flows(bank_dir, city, bank_tag) if flows is None else flows
        wide = flows.pivot(index="episode", columns="node_idx", values="flow").sort_index()
        wide = wide.reindex(columns=range(self.n))
        complete = np.isfinite(wide.to_numpy()).all(axis=0)
        if complete.sum() < 10 * N_FOLDS:
            raise ValueError(f"{city}: only {int(complete.sum())} segments carry a flow in every demand scenario")
        self.n_dropped = int((~complete).sum())
        sensor_node = np.nonzero(complete)[0].astype(np.int64)
        self.sensor_node = sensor_node
        self.sensor_ids = nodes[id_col].to_numpy()[sensor_node]
        self.F = wide.to_numpy(float)[:, sensor_node]
        scen = wide.index.to_numpy()
        self.times = np.array([f"scenario_{int(e):03d}" for e in scen])
        self.time_pos = {t: i for i, t in enumerate(self.times)}
        self.time_role = scenario_roles(len(self.times))
        self.regime = "scenario"

        _, fold_of = _sensor_folds(self.sensor_ids, self.road_class, self.sensor_node)
        self.roles = segment_roles(fold_of, self.road_class[self.sensor_node])
        self.min_dense = 2
        self.dense = np.ones(len(self.times), dtype=bool)
        self.slots = {r: np.nonzero(self.time_role == r)[0] for r in ("train", "val", "test")}
        self.slots_per_day, self.sow_size = 1, 1
        self.sow = np.zeros(len(self.times), dtype=np.int64)
        self.cal = np.zeros((len(self.times), 5))
        classes = sorted(set(self.road_class.tolist()))
        self._classes = classes
        self.class_idx = np.array([classes.index(c) for c in self.road_class], dtype=np.int64)
        self._hist = {}

    # --- split-building hooks read by finetune -----------------------------------------------

    def split_ks(self) -> list[int]:
        """Reveal counts: nothing, or every train segment of the largest fold (coverage is owned-only)."""
        return [0, max(len(r["train"]) for r in self.roles.values())]

    def sample_times(self, role: str, n_want: int, rng) -> list[str]:
        """Up to `n_want` demand scenarios of `role`, drawn without replacement."""
        idx = self.slots[role]
        return sorted(self.times[rng.choice(idx, size=min(n_want, len(idx)), replace=False)].tolist())

    # --- detector coverage ---------------------------------------------------------------------

    def owned_sensors(self, seed: int, n_owned: int | None) -> np.ndarray:
        """As `FinetuneData.owned_sensors`; `n_owned=0` (coverage level 0, prior only) owns none."""
        if n_owned == 0:
            return np.array([], dtype=np.int64)
        return super().owned_sensors(seed, n_owned)

    def history(self, seed: int, owned: np.ndarray | None = None, history_days: int | None = None):
        if history_days is not None:
            raise ValueError("demand scenarios have no days: history_days is undefined for synthetic flows")
        if owned is not None and len(owned) == 0:
            # By design (module docstring): no owned detector, no history; the level is the constant 1.
            return np.ones((self.sow_size, len(self._classes))), np.ones(self.sow_size)
        return super().history(seed, owned=owned, history_days=None)
