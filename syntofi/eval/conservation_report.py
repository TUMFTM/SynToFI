"""Junction flow conservation of predicted flows: does the inflow of a junction match its outflow?

* Reads dense predictions (every segment) `data/runs/conservation/<city>/dense_<variant>.parquet`; feeds
  the junction-conservation figure via `results_figures`. Descriptive; Wilcoxon signed-rank tests paired per city.
* Junctions come from the turn table (one rule for every graph): in = turn sources, out = turn
  targets, `dead_end` dropped.
* CVR (conservation violation ratio) per snapshot = Σ_J |in_J − out_J| / Σ_J ½(in_J + out_J). Scale-free.
* share_viol = share of junctions with max(in, out) ≥ 50 veh/h whose |in − out| > 10 % of max (label-QC values).
* References: `uniform_field` (equal flow on every segment: the CVR the topology alone produces) and
  `sim_truth` (the bank twin's synthetic flows on the junctions whose segments all map by OSM id).
* A k > 0 snapshot whose revealed detectors all lack a reading at that time has no hop distance: it stays in every
  other stratum, leaves the hop strata, and is counted per city (`empty_reveal_snapshots`).
* Writes `data/runs/conservation_report.json` (with commit provenance) and `data/runs/conservation/conservation_rows.parquet`.

    python -m syntofi.eval.conservation_report
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import wilcoxon

from syntofi.eval.bank_twin import twin_flows, twin_name
from syntofi.provenance import provenance
from syntofi.eval.hops_report import distances
from syntofi.eval.paper_report import TOPOLOGY_UNSEEN_EVERYWHERE, paper_cities
from syntofi.features.topology_cols import resolve_id_col
from syntofi.utd19.label_qc import LabelQcConfig

logger = logging.getLogger(__name__)
ROOT = Path("data/runs/conservation")
OUT = Path("data/runs/conservation_report.json")
ARMS = ("historical_profile", "graphsage", "syntofi_zeroshot", "syntofi")
#: (report key, variant, control): Δ = CVR(control) − CVR(variant), positive = the variant conserves better.
CONTRASTS = (("H1", "syntofi_zeroshot", "graphsage"),            # zero-shot prior vs GraphSAGE from scratch
             ("H2", "syntofi", "syntofi_zeroshot"),              # fine-tuning vs the zero-shot prior
             ("H3_sage", "graphsage", "historical_profile"),     # each model vs the historical profile
             ("H3_zs", "syntofi_zeroshot", "historical_profile"),
             ("H3_ft", "syntofi", "historical_profile"))
NO_TWIN = TOPOLOGY_UNSEEN_EVERYWHERE   # Bern and Taipei (reserved hold-out pair, not reported): no `sim_truth` reference
HOP_EDGES, HOP_LABELS = (0, 1, 3, 9), ("hop0", "hop1-2", "hop3-8", "hop9+")
QC = LabelQcConfig()


def incidence(edges: pd.DataFrame, n: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """(B_in, B_out), junction × segment 0/1 matrices from the turn table; `dead_end` dropped."""
    e = edges[edges[resolve_id_col(edges, "junction_type")] != "dead_end"]
    j, _ = pd.factorize(e[resolve_id_col(edges, "junction_id")])

    def mat(nodes: pd.Series) -> sp.csr_matrix:
        pairs = pd.DataFrame({"j": j, "node": nodes.to_numpy()}).drop_duplicates()
        return sp.csr_matrix((np.ones(len(pairs)), (pairs.j, pairs.node)), shape=(j.max() + 1, n))

    return mat(e["source_node_idx"]), mat(e["target_node_idx"])


def violation(b_in: sp.csr_matrix, b_out: sp.csr_matrix, y: np.ndarray,
              mask: np.ndarray | None = None) -> dict:
    """CVR and share_viol of one flow vector over the junctions in `mask` (all if None)."""
    i, o = b_in @ y, b_out @ y
    if mask is not None:
        i, o = i[mask], o[mask]
    thr = (i + o).sum() / 2
    if not thr > 0:
        raise ValueError("zero total junction throughput: nothing to measure conservation on")
    big = np.maximum(i, o)
    ok = big >= QC.conservation_min_flow
    gap = np.abs(i - o)
    return {"cvr": float(gap.sum() / thr), "n_junctions": int(len(i)),
            "share_viol": float((gap[ok] > QC.conservation_tol * big[ok]).mean()) if ok.any() else np.nan}


def junction_hops(b_in: sp.csr_matrix, b_out: sp.csr_matrix, node_hops: np.ndarray) -> np.ndarray:
    """Per junction: hops from its nearest incident segment to the nearest revealed segment."""
    inc = (b_in + b_out).tocoo()
    return pd.Series(node_hops[inc.col]).groupby(inc.row).min().reindex(range(inc.shape[0])).to_numpy()


def strata(deg: np.ndarray, mapped: np.ndarray | None, hops: np.ndarray | None) -> dict[str, np.ndarray | None]:
    out = {"all": None, "branching": deg >= 3, "through": deg < 3}
    if mapped is not None:
        out["sim_mapped"] = mapped
    if hops is not None:
        idx = np.searchsorted(HOP_EDGES, hops, side="right") - 1
        out |= {lab: idx == b for b, lab in enumerate(HOP_LABELS)}
    return out


def city_rows(city: str) -> pd.DataFrame:
    """One row per (variant, snapshot, stratum) for one city, plus the synthetic-flow floor (`sim_truth`)."""
    from syntofi.model import finetune as cl
    from syntofi.model.finetune_data import FinetuneData, _load_graph

    cl.CITY, cl.OUT = city, cl.out_dir(city)
    split = cl.load_split("p1", cv5=True)
    d = FinetuneData(city, cv5=True)
    nodes, edges, id_col = _load_graph(city)
    b_in, b_out = incidence(edges, d.n)
    deg = np.asarray((b_in + b_out).sum(axis=1)).ravel()
    mapped, sim = (None, None) if city in NO_TWIN else bank_twin(city, nodes, id_col, b_in, b_out)
    src, dst = d.edge_index_np
    hop_cache: dict[tuple, np.ndarray] = {}
    rows, empty = [], 0
    for arm in ARMS:
        dense = pd.read_parquet(ROOT / city / f"dense_{arm}.parquet")
        for (seed, time, k, draw), g in dense.groupby(["seed", "time", "k", "draw"], sort=False):
            y = g.sort_values("node")["y_pred"].to_numpy(np.float64)
            if len(y) != d.n:
                raise ValueError(f"{city}/{arm}: {len(y)} dense rows for {d.n} segments")
            hops = None
            if k > 0:
                rev, _ = d._clamped(d.time_pos[time], cl.reveal_of(split, seed, k, draw))
                if not len(rev):
                    empty += 1
                else:
                    key = tuple(sorted(set(d.sensor_node[rev].tolist())))
                    if key not in hop_cache:
                        node_hops = distances(d.n, src, dst, np.array(key, dtype=np.int64))["hops"]
                        hop_cache[key] = junction_hops(b_in, b_out, node_hops)
                    hops = hop_cache[key]
            for name, mask in strata(deg, mapped, hops).items():
                if mask is not None and not mask.any():      # an empty stratum (e.g. no junction in a hop bin)
                    continue
                rows.append({"city": city, "arm": arm, "seed": seed, "time": time, "k": k, "draw": draw,
                             "stratum": name, **violation(b_in, b_out, y, mask)})
    rows += [{"city": city, "arm": "uniform_field", "seed": -1, "time": "", "k": -1, "draw": -1,
              "stratum": name, **violation(b_in, b_out, np.ones(d.n), mask)}
             for name, mask in strata(deg, mapped, None).items()]
    if sim is not None:
        rows += [{"city": city, "arm": "sim_truth", "seed": -1, "time": f"episode{e}", "k": -1, "draw": -1,
                  "stratum": "sim_mapped", **violation(b_in, b_out, sim[:, e], mapped)}
                 for e in range(sim.shape[1])]
    if empty:
        logger.warning("%s: %d k > 0 snapshots had no labelled revealed detector — left out of the hop strata only",
                       city, empty)
    return pd.DataFrame(rows).assign(empty_reveal_snapshots=empty)


def bank_twin(city: str, nodes: pd.DataFrame, id_col: str, b_in, b_out) -> tuple[np.ndarray, np.ndarray]:
    """(junction mask: every incident segment exists in the bank twin, segment × demand-scenario synthetic flows).

    Unmapped segments carry 0; they never touch a junction in the mask, so the 0 is never read."""
    hit, Y, _ = twin_flows(city, nodes, id_col)
    complete = np.asarray((b_in + b_out) @ (~hit).astype(float)).ravel() == 0
    if not complete.any():
        raise ValueError(f"{city}: no junction maps completely onto bank twin {twin_name(city)}")
    return complete, np.where(hit[:, None], Y, 0.0)


def summary(rows: pd.DataFrame) -> dict:
    """City medians (k > 0 snapshots) per variant and stratum, and paired Wilcoxon contrasts over cities."""
    live = rows[(rows.k > 0) | (rows.seed == -1)]
    med = live.groupby(["stratum", "arm", "city"])["cvr"].median()
    out = {"city_median_cvr": {s: {a: g.droplevel([0, 1]).round(4).to_dict()
                                   for a, g in ms.groupby(level=1)} for s, ms in med.groupby(level=0)}}
    # k grids are per city (counts); the k index (0 = no reveal) is comparable across cities
    allr = rows[rows.stratum == "all"].assign(
        k_index=lambda r: r.groupby("city")["k"].rank(method="dense").astype(int) - 1)
    by_k = allr.groupby(["arm", "k_index", "city"])["cvr"].median().groupby(level=[0, 1]).median()
    out["median_over_cities_by_k_index"] = {a: g.droplevel(0).round(4).to_dict()
                                            for a, g in by_k.groupby(level=0)}
    allc = med.loc["all"].unstack("arm")
    tests = {}
    for cid, arm, ctrl in CONTRASTS:
        delta = (allc[ctrl] - allc[arm]).dropna()
        tests[cid] = {"arm": arm, "control": ctrl, "n_cities": int(len(delta)),
                      "n_arm_better": int((delta > 0).sum()), "median_delta": float(delta.median()),
                      "p_wilcoxon": float(wilcoxon(delta).pvalue) if len(delta) >= 6 else None}   # too few cities: no test
    out["contrasts"] = tests
    out["empty_reveal_snapshots"] = rows.groupby("city")["empty_reveal_snapshots"].first().astype(int).to_dict()
    out["sim_floor_median_over_cities"] = float(med.loc["sim_mapped"].loc["sim_truth"].median())
    return out


def main() -> None:
    cities = paper_cities()
    missing = [c for c in cities for a in ARMS if not (ROOT / c / f"dense_{a}.parquet").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} dense files absent, first: {missing[:3]}")
    rows = pd.concat([city_rows(c) for c in cities], ignore_index=True)
    rows.to_parquet(ROOT / "conservation_rows.parquet", index=False)
    OUT.write_text(json.dumps({"provenance": provenance(), **summary(rows)}, indent=1))


if __name__ == "__main__":
    main()
