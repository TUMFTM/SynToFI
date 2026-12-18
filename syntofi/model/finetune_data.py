"""Fine-tuning data: one city with real detectors as arrays the variants in `finetune.py` train on.

- Loads `graph_nodes.csv`, `graph_edges.csv` and `model_dataset.parquet` of a city (`syntofi.utils.city_paths`):
  the road graph (segment = node, turn = edge), five static segment features, turn features, and the
  [time slot x detector] flow matrix.
- Assigns the two held-out axes: detectors to 5 road-class-stratified folds (`_sensor_folds`; spatial
  blocks with `folds="block"`), days chronologically to train (70 %) / validation (10 %) / test (20 %).
- Computes what may be learned from the past: slot-of-week profiles fit on train detectors x train days
  only, and the level anchor C of paper Eq. 5 (`FinetuneData.anchor`).
- `finetune.py` builds the stored split, the variants and the trainer on top of this.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from syntofi.utils.city_paths import dataset

logger = logging.getLogger(__name__)

#: Detector-split indices. Under `cv5` they are the FOLDS of one disjoint partition, otherwise five
#: independent draws.
SEEDS = (0, 1, 2, 3, 4)
N_FOLDS = 5
#: Optimisation seeds per fold: weight init and batch order. A second axis, independent of the fold
#: (which detectors a model may see). Three per fold in the main results.
INIT_SEEDS = (0, 1, 2)
#: Fold schemes. `class`: road-class-stratified random folds (the main results). `block`: balanced
#: spatial k-means blocks, a robustness split for "a district without detectors". Same rotation,
#: same roles, same k grid.
FOLD_SCHEMES = ("class", "block")
BLOCK_SEED = 2026_10_09

#: Time split, every corpus: chronological over usable days. Test = the last 20 %, validation = the
#: 10 % before it (each rounded, >= 1 day), train = everything earlier.
TEST_FRAC, VAL_FRAC = 0.20, 0.10
#: Usable day = has >= 1 slot where this fraction of the city's labelled sensors report.
MIN_DENSE_FRAC = 0.50
N_DRAWS = 3                     # reveal draws per (fold, k); k = 0 and k = max are deterministic -> 1
N_VAL_TIMES = 96                # validation snapshots per split
N_TEST_TIMES = 240              # test snapshots per split
def reveal_range(n_train: int) -> tuple[int, int]:
    """Range of the training-time reveal count, drawn log-uniform: 5 %-100 % of the train detectors
    (194 -> (10, 194))."""
    return max(2, round(0.05 * n_train)), n_train
DIFFUSION_ROUNDS = 30           # smoothing rounds of the graph_diffusion baseline
#: Fractions of the train detectors revealed at evaluation (`ks_for`).
K_FRACS = (0.05, 0.12, 0.25, 0.50, 1.0)


def ks_for(n_train: int) -> list[int]:
    """The revealed-detector counts k to evaluate at, derived from the city's OWN train-detector count
    (a 56-detector city cannot reveal 100), which puts every corpus on one "% of train detectors" axis.
    """
    ks = {0} | {max(1, round(f * n_train)) for f in K_FRACS}
    return sorted(ks)


def _draws_for(k: int, ks: list[int]) -> int:
    """One stored draw at k=0 and max(ks); the maximum may be below a fold's train count."""
    return 1 if k in (0, max(ks)) else N_DRAWS


@dataclass(frozen=True)
class EvalUnit:
    """One scored cell: detector fold `seed`, snapshot `time`, `k` revealed detectors, reveal draw `draw`."""
    seed: int
    time: str
    k: int
    draw: int



# ----------------------------------------------------------------------------------------------
# Data: graph and features, the time axis, and the train-detector history
# ----------------------------------------------------------------------------------------------

# --- city loading ------------------------------------------------------------------------------

def _load_graph(city: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(nodes, edges, edge-id column) of a city."""
    from syntofi.features.topology_cols import resolve_id_col

    ds = dataset(city)
    root, id_col = ds.graph_root, ds.id_col
    nodes = pd.read_csv(root / "graph_nodes.csv", dtype={id_col: str})
    nodes = nodes.sort_values("node_idx").reset_index(drop=True)
    edges = pd.read_csv(root / "graph_edges.csv")
    return nodes, edges, resolve_id_col(nodes, "edge_id")


def _load_labels(city: str, id_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times, sensor edge-ids, [slot x sensor] flow matrix), from the `syntofi.utils.labels` column."""
    from syntofi.utils.labels import label_col

    md = pd.read_parquet(dataset(city).graph_root / "model_dataset.parquet")
    col = label_col(md)
    wide = md.pivot_table(index="time", columns="edge_id", values=col, aggfunc="mean").sort_index()
    return wide.index.astype(str).to_numpy(), wide.columns.astype(str).to_numpy(), wide.to_numpy(np.float64)


def dense_slots(F: np.ndarray, frac: float = MIN_DENSE_FRAC) -> np.ndarray:
    """Slots where at least `frac` of the labelled sensors report (never fewer than 2)."""
    return np.isfinite(F).sum(1) >= max(2, int(frac * F.shape[1]))


def usable_days(times: np.ndarray, F: np.ndarray) -> int:
    """Distinct calendar days with >= 1 dense slot — the unit of the time split and the roster rule."""
    return int(pd.to_datetime(pd.Series(times[dense_slots(F)])).dt.normalize().nunique())


def _folds_from(fold_of: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    """Fold i: test = fold i, val = fold (i+1) % 5, train = the other three."""
    out: dict[int, dict[str, np.ndarray]] = {}
    for i in range(N_FOLDS):
        nxt = (i + 1) % N_FOLDS
        got = {"test": np.sort(np.nonzero(fold_of == i)[0]),
               "val": np.sort(np.nonzero(fold_of == nxt)[0]),
               "train": np.sort(np.nonzero(~np.isin(fold_of, [i, nxt]))[0])}
        for r, v in got.items():
            if not len(v):
                raise ValueError(f"fold {i}: role {r!r} is empty — too few labelled edges "
                                 f"({len(fold_of)}) for {N_FOLDS}-fold cross-validation")
        out[i] = got
    return out


def _sensor_folds(sensor_ids: np.ndarray, road_class: np.ndarray,
                  sensor_node: np.ndarray) -> tuple[dict[int, dict[str, np.ndarray]], np.ndarray]:
    """Five road-class-stratified DISJOINT folds, and the fold each sensor is tested in.

    Fold i: test = fold i, val = fold (i+1) % 5, train = the other three (~60/20/20). Every detector
    is tested exactly once, which matters for small cities: with 52 detectors, five independent
    25 % draws would leave many never scored.

    ONE partition, rotated, not five draws: the assignment random stream is fixed (`[99, 5]`) and
    does not depend on the fold index. A class with fewer than five detectors cannot fill every fold,
    and `array_split` gives its remainder to the LEADING chunks; handing chunk j to fold j would make
    fold 0 collect the leftovers of every class at once. Offsetting each class by its own index
    spreads the remainders instead.
    """
    cls = pd.Series(road_class[sensor_node])
    fold_of = np.full(len(sensor_ids), -1, dtype=np.int64)
    rng = np.random.default_rng([99, 5])
    for c, (_, idx) in enumerate(sorted(cls.groupby(cls).groups.items())):
        idx = rng.permutation(np.asarray(idx))
        for j, chunk in enumerate(np.array_split(idx, N_FOLDS)):
            fold_of[chunk] = (j + c) % N_FOLDS
    if (fold_of < 0).any():
        raise ValueError(f"fold assignment left {int((fold_of < 0).sum())} sensors unassigned")
    return _folds_from(fold_of), fold_of


def _block_of(xy: np.ndarray, max_iter: int = 100) -> np.ndarray:
    """Balanced k-means: the spatial block (0..4) of each point; block sizes differ by at most one.

    Seeded k-means start, then Lloyd iterations whose assignment step is a capacity-constrained
    optimal assignment (each block holds n // 5 or n // 5 + 1 points) until the labels stop moving.
    Blocks are numbered west to east by centroid, so the numbering is deterministic.
    """
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans

    n = len(xy)
    if n < 2 * N_FOLDS:
        raise ValueError(f"{n} sensors are too few for {N_FOLDS} spatial blocks")
    cent = KMeans(N_FOLDS, n_init=10, random_state=BLOCK_SEED).fit(xy).cluster_centers_
    cap = np.full(N_FOLDS, n // N_FOLDS)
    cap[: n % N_FOLDS] += 1
    slots = np.repeat(np.arange(N_FOLDS), cap)
    lab = None
    for _ in range(max_iter):
        cost = ((xy[:, None, :] - cent[None, slots, :]) ** 2).sum(-1)
        new = slots[linear_sum_assignment(cost)[1]]
        if lab is not None and (new == lab).all():
            break
        lab = new
        cent = np.stack([xy[lab == b].mean(0) for b in range(N_FOLDS)])
    else:
        raise ValueError(f"balanced k-means did not converge in {max_iter} iterations")
    rank = np.empty(N_FOLDS, dtype=np.int64)
    rank[np.argsort(cent[:, 0], kind="stable")] = np.arange(N_FOLDS)
    return rank[lab]


def _block_folds(sensor_xy: np.ndarray) -> tuple[dict[int, dict[str, np.ndarray]], np.ndarray]:
    """Five spatial-block folds (balanced k-means on sensor coordinates in metres), rotated."""
    fold_of = _block_of(sensor_xy)
    return _folds_from(fold_of), fold_of


def sensor_xy_m(city: str, nodes: pd.DataFrame, id_col: str, sensor_node: np.ndarray) -> np.ndarray:
    """Sensor-segment coordinates in metres, for spatial blocks only.

    The segment's lat/lon in a local equirectangular frame (distances only, < 0.1 % error at city scale).
    """
    if not {"lat", "lon"} <= set(nodes.columns):
        raise ValueError(f"{city}: graph_nodes has no lat/lon — spatial blocks are undefined")
    lat = nodes["lat"].to_numpy(float)[sensor_node]
    lon = nodes["lon"].to_numpy(float)[sensor_node]
    r = 6_371_000.0
    lat0 = np.radians(lat.mean())
    return np.column_stack([r * np.radians(lon - lon.mean()) * np.cos(lat0),
                            r * np.radians(lat - lat.mean())])


def _sensor_roles(city: str, sensor_ids: np.ndarray, road_class: np.ndarray,
                  sensor_node: np.ndarray, seeds, cv5: bool = False,
                  sensor_xy: np.ndarray | None = None) -> dict[int, dict[str, np.ndarray]]:
    """Per-fold train/val/test detector roles: `_sensor_folds` under `cv5` (spatial-block folds when
    `sensor_xy` is passed), else five independent road-class-stratified 60/15/25 draws.
    """
    if sensor_xy is not None:
        if not cv5:
            raise ValueError("spatial block folds exist only under cv5")
        return _block_folds(sensor_xy)[0]
    if cv5:
        return _sensor_folds(sensor_ids, road_class, sensor_node)[0]

    cls = pd.Series(road_class[sensor_node])
    out = {}
    for sd in seeds:
        rng = np.random.default_rng([sd, 5])
        roles = np.array(["train"] * len(sensor_ids), dtype=object)
        for _, idx in cls.groupby(cls).groups.items():
            idx = rng.permutation(np.asarray(idx))
            n_test, n_val = int(round(0.25 * len(idx))), int(round(0.15 * len(idx)))
            roles[idx[:n_test]] = "test"
            roles[idx[n_test:n_test + n_val]] = "val"
        got = {r: np.nonzero(roles == r)[0] for r in ("train", "val", "test")}
        for r, v in got.items():
            if not len(v):
                raise ValueError(f"{city} seed{sd}: role {r!r} is empty — too few labelled edges "
                                 f"({len(sensor_ids)}) for a 60/15/25 split")
        out[sd] = got
    return out


def _time_roles(times: np.ndarray, dense: np.ndarray, city: str) -> tuple[np.ndarray, str]:
    """(role per slot, "chronological"). One rule for every corpus: see TEST_FRAC / VAL_FRAC."""
    role = np.full(len(times), "gap", dtype=object)
    day = pd.to_datetime(pd.Series(times)).dt.normalize().to_numpy()
    usable = np.unique(day[dense])
    n_test, n_val = max(1, round(TEST_FRAC * len(usable))), max(1, round(VAL_FRAC * len(usable)))
    if len(usable) - n_test - n_val < 1:
        raise ValueError(f"{city}: {len(usable)} usable days leave no train day (roster rule: >= 6)")
    for r, days in (("train", usable[:-(n_test + n_val)]), ("val", usable[-(n_test + n_val):-n_test]),
                    ("test", usable[-n_test:])):
        role[np.isin(day, days)] = r
    return role, "chronological"


class FinetuneData:
    """One city's graph, five segment features, turn features, flow matrix, detector roles and time
    roles (a UTD19 `_core` city: OpenStreetMap graph, flow in veh/h, `chord_bearing_deg` a node column;
    LargeST cities pass their own roles).
    """

    #: True only for `SyntheticFinetuneData` (demand scenarios as time slots).
    synthetic = False

    def __init__(self, city: str, seeds=SEEDS, min_dense_frac: float | None = None, cv5: bool = False,
                 folds: str = "class", roles_override: dict | None = None,
                 time_roles_override: np.ndarray | None = None) -> None:
        """`*_override` let an external benchmark supply the two hold-out axes.

        Used for LargeST (`syntofi/largest/run.py`), where the benchmark's own seeded draw decides
        which detectors are unobserved and which timestamps are the test window; SynToFI adopts that
        split. Both default to None: the roles are then derived here.
        """
        if folds not in FOLD_SCHEMES:
            raise ValueError(f"folds={folds!r}; expected one of {FOLD_SCHEMES}")
        if folds == "block" and not cv5:
            raise ValueError("folds='block' needs cv5: blocks are five rotated folds")
        nodes, id_col = self._init_graph(city, cv5, folds)
        self.times, self.sensor_ids, self.F = _load_labels(city, id_col)
        pos = pd.Series(nodes.index.to_numpy(), index=nodes[id_col])
        if not pd.Index(self.sensor_ids).isin(pos.index).all():
            raise ValueError(f"{city}: model_dataset edge_ids missing from graph_nodes")
        self.sensor_node = pos.loc[self.sensor_ids].to_numpy(np.int64)
        self.time_pos = {t: i for i, t in enumerate(self.times)}
        xy = sensor_xy_m(city, nodes, id_col, self.sensor_node) if folds == "block" else None
        self.roles = (roles_override if roles_override is not None
                      else _sensor_roles(city, self.sensor_ids, self.road_class,
                                         self.sensor_node, seeds, cv5=cv5, sensor_xy=xy))

        # Density floor: a snapshot is usable when this many labelled detectors report (same for every corpus).
        frac = min_dense_frac if min_dense_frac is not None else MIN_DENSE_FRAC
        self.min_dense = max(2, int(frac * len(self.sensor_ids)))
        # Two density masks, deliberately different.
        #   `dense`       counts labelled detectors across ALL roles. Used to pick EVAL snapshots:
        #                 a snapshot with no test labels cannot be scored.
        #   `dense_train` counts only TRAIN detectors. Used for the TRAINING pool, so that the
        #                 missingness of test detectors never decides what the model trains on.
        self.dense = dense_slots(self.F, frac)
        if time_roles_override is not None:
            if len(time_roles_override) != len(self.times):
                raise ValueError(f"time_roles_override has {len(time_roles_override)} entries for "
                                 f"{len(self.times)} timestamps")
            self.time_role, self.regime = np.asarray(time_roles_override), "external"
        else:
            self.time_role, self.regime = _time_roles(self.times, self.dense, city)
        self.slots = {r: np.nonzero((self.time_role == r) & self.dense)[0]
                      for r in ("train", "val", "test")}
        for role, idx in self.slots.items():
            if len(idx) < 10:
                raise ValueError(f"{city}: period {role!r} has only {len(idx)} dense slots "
                                 f"(>= {self.min_dense} labelled detectors) — too few to run on")

        # slot-of-week, sized from the city's own cadence: 15-min corpora give 672, an hourly city 168
        ts = pd.to_datetime(pd.Series(self.times))
        step = pd.Series(ts).diff().dt.total_seconds().mode()
        self.slots_per_day = int(round(86400 / float(step.iloc[0])))
        self.sow_size = 7 * self.slots_per_day
        sec = (ts.dt.hour * 3600 + ts.dt.minute * 60).to_numpy()
        self.sow = (ts.dt.dayofweek.to_numpy() * self.slots_per_day
                    + sec // int(86400 / self.slots_per_day))
        slot, dow = self.sow % self.slots_per_day, self.sow // self.slots_per_day
        self.cal = np.column_stack([
            np.sin(2 * np.pi * slot / self.slots_per_day),
            np.cos(2 * np.pi * slot / self.slots_per_day),
            np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
            (dow >= 5).astype(float)]).astype(np.float64)

        classes = sorted(set(self.road_class.tolist()))
        self._classes = classes
        self.class_idx = np.array([classes.index(c) for c in self.road_class], dtype=np.int64)
        self._hist: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

        logger.info("%s [%s]: %d segments, %d detectors, dense slots train=%d val=%d test=%d "
                    "(floor %d, %d slots/day)", city, self.regime, self.n, len(self.sensor_ids),
                    len(self.slots["train"]), len(self.slots["val"]), len(self.slots["test"]),
                    self.min_dense, self.slots_per_day)

    def _init_graph(self, city: str, cv5: bool, folds: str, graph: tuple | None = None) -> tuple[pd.DataFrame, str]:
        """Graph, five segment features, turn features and segment attributes of `city` (everything in
        `__init__` that does not depend on labels). `graph=(nodes, edges, id_col)` replaces the
        on-disk load, for callers whose graph is built elsewhere (synthetic flows, tests)."""
        import scipy.sparse as sp

        from syntofi.features.road_class import encode_frame
        from syntofi.features.turn_features import build_turn_features

        self.city = city
        self.cv5 = cv5
        self.fold_scheme = folds
        nodes, edges, id_col = graph if graph is not None else _load_graph(city)
        self.n = len(nodes)
        self.edge_index_np = np.stack([edges["source_node_idx"].to_numpy(np.int64),
                                       edges["target_node_idx"].to_numpy(np.int64)])
        row = np.concatenate([self.edge_index_np[0], self.edge_index_np[1]])
        col = np.concatenate([self.edge_index_np[1], self.edge_index_np[0]])
        self.A = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=(self.n, self.n))
        self.A.data[:] = 1.0
        self.deg = np.maximum(self.A.sum(axis=1).A.ravel(), 1.0)

        # Optional by design: a graph without segment bearings has no turn features. A variant that
        # needs them raises (`FlowSplitTurnAttnConv` without edge_dim, or `Finetuner` loading a turn prior).
        self.turn_feats = (build_turn_features(nodes, edges)
                           if "chord_bearing_deg" in nodes.columns else None)

        cls = encode_frame(nodes["road_type"].fillna("unclassified").astype(str))
        num = np.column_stack([nodes["num_lanes"].to_numpy(float),
                               nodes["speed"].to_numpy(float) * 3.6,      # m/s -> km/h, both corpora
                               np.log1p(nodes["length"].to_numpy(float))])
        num = (num - num.mean(0)) / (num.std(0) + 1e-9)
        self.x = np.column_stack([cls.to_numpy(float), num])
        self.road_class = nodes["road_type"].fillna("unclassified").astype(str).to_numpy()
        return nodes, id_col

    def _clamped(self, ti: int, rev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(revealed detectors labelled at t, their flows): a revealed detector without a value is dropped."""
        vals = self.F[ti][rev]
        ok = np.isfinite(vals)
        return rev[ok], vals[ok]

    # --- detector coverage and training days: how many detectors are owned, how much past exists -

    def owned_sensors(self, seed: int, n_owned: int | None) -> np.ndarray:
        """The `n_owned` owned train detectors, road-class stratified. None = all of them.

        Reducing coverage reduces everything downstream: supervision, the reveal pool, and the
        history table (a detector that is not owned has no past to read).
        """
        train = self.roles[seed]["train"]
        if n_owned is None or n_owned >= len(train):
            return train
        cls = self.class_idx[self.sensor_node[train]]
        rng = np.random.default_rng([seed, 31, n_owned])
        keep: list[int] = []
        for c in np.unique(cls):
            members = train[cls == c]
            take = max(1, round(n_owned * len(members) / len(train)))
            keep.extend(rng.choice(members, size=min(take, len(members)), replace=False).tolist())
        return np.sort(np.array(keep[:n_owned], dtype=np.int64))

    def dense_train(self, seed: int) -> np.ndarray:
        """Density mask for the TRAINING pool, counted on THIS fold's train detectors only.

        `self.dense` counts every role and is right for choosing EVAL snapshots (one with no test
        label cannot be scored). Using it for the training pool would let the missingness of test
        detectors decide what the model trains on. The mask is per fold, since a detector that is
        train in fold 0 is test in another fold.
        """
        key = f"_dense_train_{seed}"
        if not hasattr(self, key):
            tr = self.roles[seed]["train"]
            floor = max(2, int(round(self.min_dense * len(tr) / len(self.sensor_ids))))
            setattr(self, key, np.isfinite(self.F[:, tr]).sum(1) >= floor)
        return getattr(self, key)

    def train_slots(self, history_days: int | None, seed: int | None = None) -> np.ndarray:
        """Dense TRAIN slots from the most recent `history_days` days that CARRY DATA.

        Counted in usable days, not calendar days: a train period can end inside a gap in the data,
        where "the last 30 calendar days" holds barely more dense slots than "the last 7". `usable_days`
        counts days the same way. With `seed`, density is counted on that fold's train detectors
        (`dense_train`).
        """
        idx = (self.slots["train"] if seed is None
               else np.nonzero((self.time_role == "train") & self.dense_train(seed))[0])
        if history_days is None:
            return idx
        day = pd.to_datetime(pd.Series(self.times[idx])).dt.normalize().to_numpy()
        if history_days > len(np.unique(day)):
            raise ValueError(f"history_days={history_days} exceeds the {len(np.unique(day))} usable "
                             "train days; it would silently mean 'all days'")
        recent = np.unique(day)[-history_days:]      # np.isin, not a set: .tolist() on datetime64
        return idx[np.isin(day, recent)]             # yields python datetimes and never matches

    # --- history: what the owned detectors measured on train days ----------------------------

    def history_rows(self, history_days: int | None) -> np.ndarray:
        """ALL train-day slots (dense or not) on the days `train_slots(history_days)` keeps."""
        rows = np.nonzero(self.time_role == "train")[0]
        if history_days is None:
            return rows
        recent = pd.to_datetime(pd.Series(self.times[self.train_slots(history_days)])).dt.normalize().unique()
        day = pd.to_datetime(pd.Series(self.times[rows])).dt.normalize().to_numpy()
        return rows[np.isin(day, recent)]

    def history(self, seed: int, owned: np.ndarray | None = None,
                history_days: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """`(class_profile[sow_size, n_classes], city_level[sow_size])` fit on TRAIN sensors x TRAIN days.

        A held-out location has no history of its own, so what past data can give it is the typical
        weekly shape of its road class and the typical city level. Both are computed from the owned
        train detectors on days before the evaluation period, never from a val/test detector or day.
        """
        key = (seed, None if owned is None else len(owned), history_days)
        if key in self._hist:
            return self._hist[key]
        train_sensors = self.roles[seed]["train"] if owned is None else owned
        rows = self.history_rows(history_days)
        sub = self.F[np.ix_(rows, train_sensors)]            # (T_train, n_train), NaN = missing
        if not np.isfinite(sub).any():
            raise ValueError(f"seed{seed} history: no finite observations after sensor/day selection")
        sow = self.sow[rows]
        sensor_class = self.class_idx[self.sensor_node[train_sensors]]

        # A slot with no train detector reporting is an all-NaN slice; nanmean warns and returns NaN,
        # which is the signal the fill-in below acts on. The NaNs are counted and logged below.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
            city = pd.Series(np.nanmean(sub, axis=1)).groupby(sow).mean()
            class_slot = {c: np.nanmean(sub[:, sensor_class == c], axis=1)
                          for c in range(len(self._classes)) if (sensor_class == c).any()}
        level = city.reindex(range(self.sow_size)).to_numpy()
        if not np.isfinite(level).all():
            # A slot-of-week with no train-day observation at all: use the weekly mean. Logged and
            # counted, never silent.
            n_gap = int((~np.isfinite(level)).sum())
            logger.warning("seed%d history: %d of %d slot-of-week cells had no train-day "
                           "observation — filled with the weekly mean", seed, n_gap, self.sow_size)
            level = np.where(np.isfinite(level), level, np.nanmean(level))
        level = np.maximum(level, 1.0)

        profile = np.full((self.sow_size, len(self._classes)), np.nan)
        empty: list[str] = []
        n_cell_gap = 0
        for c in range(len(self._classes)):
            if c not in class_slot:
                empty.append(self._classes[c])
                continue
            col = pd.Series(class_slot[c]).groupby(sow).mean().reindex(range(self.sow_size)).to_numpy()
            n_cell_gap += int((~np.isfinite(col)).sum())
            profile[:, c] = np.where(np.isfinite(col), col, level)
        if n_cell_gap:
            logger.info("seed%d history: %d class x slot-of-week cells had no observation — city "
                        "level used for them", seed, n_cell_gap)
        if empty:
            # A road class present in the graph but carrying no train detector (e.g. motorway ramps)
            # has no class history; the city level is used, and the classes are logged.
            logger.info("seed%d history: %d/%d road classes carry no train sensor (%s) — city level "
                        "used for them", seed, len(empty), len(self._classes), ", ".join(empty))
            for c, name in enumerate(self._classes):
                if name in empty:
                    profile[:, c] = level
        self._hist[key] = (profile, level)
        return self._hist[key]

    def hist_profile(self, seed: int, ti: int, owned: np.ndarray | None = None,
                     history_days: int | None = None) -> np.ndarray:
        """Per-node historical expected flow at this snapshot's slot-of-week."""
        profile, _ = self.history(seed, owned=owned, history_days=history_days)
        return profile[self.sow[ti]][self.class_idx]

    def hist_level(self, seed: int, ti: int, owned: np.ndarray | None = None,
                   history_days: int | None = None) -> float:
        return float(self.history(seed, owned=owned, history_days=history_days)[1][self.sow[ti]])

    def sensor_history(self, seed: int, history_days: int | None = None,
                       owned: np.ndarray | None = None) -> np.ndarray:
        """`(sow_size, n_sensors)` per-detector slot-of-week mean over TRAIN days (the most recent
        `history_days` of them, as `history` reads).

        Only the owned detectors are filled (`owned`, default every TRAIN detector); every other
        column is NaN, so a val/test or unowned detector cannot be used by accident: indexing one
        propagates NaN instead of returning a plausible number. Each column is the detector's OWN past;
        empty cells take the city level of the same owned detectors.
        """
        cols = self.roles[seed]["train"] if owned is None else owned
        n_owned = None if owned is None else len(owned)
        cache = self.__dict__.setdefault("_sensor_hist", {})
        key = (seed, history_days, n_owned)
        if key not in cache:
            raw = self._sensor_raw(seed, history_days)
            _, level = self.history(seed, owned=owned, history_days=history_days)
            # a detector with no history in some slot-of-week takes the city level, so the level
            # anchor treats it as "this detector looks like the city" rather than returning NaN
            tab = np.full_like(raw, np.nan)
            tab[:, cols] = np.where(np.isfinite(raw[:, cols]), raw[:, cols], level[:, None])
            cache[key] = np.maximum(tab, 1.0)
        return cache[key]

    def clear_history_caches(self) -> None:
        """Drop every cached history table (tests that edit `F` in place)."""
        for name in ("_sensor_hist", "_sensor_raw_cache"):
            self.__dict__.pop(name, None)
        self._hist.clear()

    def _sensor_raw(self, seed: int, history_days: int | None) -> np.ndarray:
        """`(sow_size, n_sensors)` raw per-detector slot-of-week means, NaN outside TRAIN and in empty cells."""
        cache = self.__dict__.setdefault("_sensor_raw_cache", {})
        key = (seed, history_days)
        if key not in cache:
            rows = self.history_rows(history_days)
            tab = np.full((self.sow_size, len(self.sensor_ids)), np.nan)
            sow = self.sow[rows]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
                for s in self.roles[seed]["train"]:
                    col = pd.Series(self.F[rows, s]).groupby(sow).mean().reindex(range(self.sow_size))
                    tab[:, s] = col.to_numpy()
            cache[key] = tab
        return cache[key]

    # --- the level anchor every variant shares ------------------------------------------------

    def anchor(self, seed: int, ti: int, rev: np.ndarray, owned: np.ndarray | None = None,
               history_days: int | None = None) -> tuple[float, np.ndarray, np.ndarray]:
        """`(C, revealed detector indices labelled at t, their flows)`: the level anchor (paper Eq. 5).

        C scales the slot-of-week historical city level by how far the revealed detectors are above or
        below THEIR OWN historical mean. With nothing revealed, C is that historical level.

        Why a ratio: the plain mean of the revealed flows varies strongly at small k, because the
        revealed detectors span road classes and a motorway and a residential street have very
        different levels. Comparing each revealed detector to its own history cancels that between-detector
        variance; `sum(live) / sum(hist)` is used rather than the mean of per-detector ratios because it
        is stable when a detector's historical value is small.
        """
        rs, vals = self._clamped(ti, rev)
        level = self.hist_level(seed, ti, owned, history_days)
        if not len(rs):
            return level, rs, vals
        hist = self.sensor_history(seed, history_days, owned)[self.sow[ti]][rs]
        if not np.isfinite(hist).all():
            raise ValueError(f"ratio anchor: {int((~np.isfinite(hist)).sum())} revealed sensors "
                             f"have no train-day history — a val/test detector was revealed")
        return max(level * float(vals.sum() / hist.sum()), 1.0), rs, vals

    def diffusion_at(self, ti: int, rs: np.ndarray, vals: np.ndarray, fill: float) -> np.ndarray:
        """Harmonic interpolation of the revealed flows over the dual graph, `fill` where unreached."""
        x = np.full(self.n, fill, dtype=np.float64)
        if not len(rs):
            return x
        nodes = self.sensor_node[rs]
        x[nodes] = vals
        for _ in range(DIFFUSION_ROUNDS):
            x = self.A.dot(x) / self.deg
            x[nodes] = vals
        return x

    def class_mean_at(self, rs: np.ndarray, vals: np.ndarray, fill: float) -> np.ndarray:
        """Per-road-class mean of the revealed flows, `fill` for a class with none revealed."""
        if not len(rs):
            return np.full(self.n, fill, dtype=np.float64)
        by = pd.Series(vals).groupby(self.road_class[self.sensor_node[rs]]).mean()
        return np.array([by.get(c, fill) for c in self.road_class], dtype=np.float64)

    # --- the xgboost input vector -------------------------------------------------------------

    def point_features(self, seed: int, ti: int, rev: np.ndarray, rows: np.ndarray,
                       owned: np.ndarray | None = None,
                       history_days: int | None = None) -> tuple[np.ndarray, float]:
        """Per-segment features in the networks' channel layout: segment5, reveal2, calendar5, history1.

        A hidden target's reveal channels are zero. The level C enters through the target (flow / C)
        and the output multiplication, exactly as in `Finetuner`.
        """
        scale, rs, vals = self.anchor(seed, ti, rev, owned=owned, history_days=history_days)
        reveal = np.zeros((self.n, 2), dtype=np.float64)
        reveal[self.sensor_node[rs], 0] = np.log1p(vals / scale)
        reveal[self.sensor_node[rs], 1] = 1.0
        features = np.column_stack((self.x[rows], reveal[rows],
                                    np.broadcast_to(self.cal[ti], (len(rows), 5)),
                                    np.log1p(self.hist_profile(seed, ti, owned, history_days)[rows])))
        return features, scale
