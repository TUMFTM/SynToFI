"""Every command behind the paper's numbers, as job lists for `syntofi.run`.

A job line is `<done marker> <command>`; the command writes the marker, so finished jobs are skipped on a re-run.
A `wait` line separates stages: a stage starts when the previous one has finished. Studies, in pipeline order:

    graphs              OpenStreetMap road graphs of the pretraining cities (configs/graphs.json)
    synthetic           synthetic flows: 25 demand scenarios per city
    pretrain            pretraining splits, then every prior of the paper (3 seeds each)
    splits              the sensor folds of the UTD19 cities (sha256 pinned in checksums/splits_*.json)
    finetune            every variant, sub-study and full-reveal re-score on the UTD19 cities
    retune2             TurnGNN at its selected settings (after `finetune` ran the selection screen), then re-scores
    synthetic_coverage  the detector-coverage study on synthetic flows

    python -m syntofi.jobs --study finetune > finetune.txt
    python -m syntofi.run finetune.txt --gpus 0 --per-gpu 2
"""
from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from syntofi.eval.bank_twin import twin_name
from syntofi.eval.paper_report import TOPOLOGY_UNSEEN_EVERYWHERE, paper_cities
from syntofi.model.finetune import MIN_OWNED, XGB_MIN_OWNED
from syntofi.utils.rosters import pretraining, pretraining_names, synthetic_coverage

PY = ".venv/bin/python -m syntofi.model.finetune"


def priors(stem: str) -> str:
    return " ".join(f"data/priors/{stem}_s{s}.pt" for s in (42, 43, 44))


TURN = "--arm gnn --encoder flowsplit_turn --edges dirbidir --layers 25 --hidden 256 --embed 128"
DIRSAGE = "--arm gnn --encoder sage --edges dirbidir --layers 25 --hidden 256 --embed 128"
#: group -> [(done-marker name, fine-tune arguments, device)]; names follow syntofi.model.variants
#: (`graph_diffusion` is the marker of the `--arm nulls` job, which also writes historical_profile)
ARMS = {
    1: [("graph_diffusion", "--arm nulls", "cpu"),                       # writes historical_profile too
        ("xgboost", "--name xgboost --arm xgb --xgb-target share --xgb-features point", "cpu"),
        ("mlp", "--name mlp --arm mlp --hidden 128 --lr 3e-4", "auto"),
        ("graphsage", "--name graphsage --arm gnn --encoder sage --edges bidir --layers 4 "
                            "--hidden 128 --lr 1e-3", "auto"),
        ("turngnn", f"--name turngnn {TURN} --residual --lr 1e-3", "auto"),
        ("syntofi_zeroshot", f"--name syntofi_zeroshot --arm gnn --init-from {priors('syntofi')} --steps 0", "auto"),
        ("syntofi", f"--name syntofi --arm gnn --init-from {priors('syntofi')} --lr 3e-4", "auto"),
        ("dirsage", f"--name dirsage {DIRSAGE} --residual --lr 1e-3", "auto"),
        ("dirsage_prior_zeroshot", f"--name dirsage_prior_zeroshot --arm gnn --init-from {priors('dirsage')} "
                                   "--steps 0", "auto"),
        ("dirsage_prior", f"--name dirsage_prior --arm gnn --init-from {priors('dirsage')} --lr 3e-4", "auto")],
    2: [("mlp_prior", f"--name mlp_prior --arm mlp --init-from {priors('mlp')} --lr 3e-4", "auto"),
        ("syntofi_transfer_zeroshot", f"--name syntofi_transfer_zeroshot --arm gnn --init-from {priors('transfer')} "
                                   "--steps 0", "auto"),
        ("syntofi_transfer", f"--name syntofi_transfer --arm gnn --init-from {priors('transfer')} --lr 3e-4", "auto"),
        ("syntofi_shuffled", f"--name syntofi_shuffled --arm gnn --init-from {priors('shuffled')} --lr 3e-4", "auto")],
    3: [("syntofi_30city", f"--name syntofi_30city --arm gnn --init-from {priors('transfer30')} --lr 3e-4", "auto"),
        ("syntofi_10city", f"--name syntofi_10city --arm gnn --init-from {priors('transfer10')} --lr 3e-4", "auto")],
}
#: Flow-conservation diagnostic: four group-1 variants, fold 0 x init seed 0, predictions on every segment
#: at 24 test times. Done marker = the dense prediction file.
CONSERVATION = [a for a in ARMS[1] if a[0] in ("graph_diffusion", "graphsage", "syntofi_zeroshot", "syntofi")]
DENSE_TIMES = 24
#: Spatial block hold-out (split tag b1, folds are spatial blocks): SynToFI, TurnGNN from scratch,
#: the zero-shot prior and the historical profile.
BLOCK = [a for a in ARMS[1] if a[0] in ("graph_diffusion", "syntofi_zeroshot", "syntofi", "turngnn")]
#: Training-days sub-study: SynToFI, TurnGNN, XGBoost and the historical profile trained on the N most recent
#: usable train days, for each N below the city's number of train days.
#: Sub-studies run 5 folds x one optimisation seed (init 0, i.e. the prior with seed 42).
DAYS_ARMS = [a for a in ARMS[1] if a[0] in ("graph_diffusion", "xgboost", "turngnn", "syntofi")]
DAYS_LEVELS = (1, 3, 7, 14, 30)
SUBSTUDY_INIT_SEEDS = "0"
#: Detector-coverage sub-study (percent of road segments): same variants as the training-days study; the city
#: keeps round(level % x road segments) train detectors, run only where MIN_OWNED (4) <= that < every fold's train
#: count. The paper has no results below four (Lucerne and Speyer at 0.1 %): no network can train there.
COVERAGE_LEVELS = ("0.1", "0.2", "0.5", "1", "2")
#: Detector coverage on synthetic flows (percent of segments): cities the prior never saw, demand scenarios as
#: time slots, coverage = share of all segments that carry a train detector.
SYN_COVERAGE_LEVELS = (0.1, 0.5, 1, 2, 5, 10, 20, 40, 70)
SYN_TAG = "syn"
SYN_ARMS = [a for a in ARMS[1] if a[0] in ("syntofi", "turngnn", "mlp")]
SYN_ZEROSHOT = next(a for a in ARMS[1] if a[0] == "syntofi_zeroshot")
#: Further variants for the synthetic coverage study: the interpolation baselines and the DirSAGE prior with
#: DirSAGE from scratch.
SYN_EXT_ARMS = [a for a in ARMS[1] if a[0] in ("graph_diffusion", "xgboost", "dirsage", "dirsage_prior")]
SYN_EXT_ZEROSHOT = next(a for a in ARMS[1] if a[0] == "dirsage_prior_zeroshot")
#: Further coverage levels so the curve has every 10 % step up to 70 %, for the three variants in the figure.
SYN_ADDED_LEVELS = (30, 50, 60)
#: Validation-selected settings for TurnGNN from scratch: config -> (layers, lr), in tie-break order
#: (the main setting first, then 25 layers, then the higher learning rate).
RETUNE = {"L25_lr1e3": (25, "1e-3"), "L25_lr3e4": (25, "3e-4"), "L25_lr1e4": (25, "1e-4"),
          "L8_lr1e3": (8, "1e-3"), "L8_lr3e4": (8, "3e-4"), "L8_lr1e4": (8, "1e-4")}
def split_lines(city: str) -> list[str]:
    """Build the sensor-fold split (p1) and the spatial-block split (b1); checksums/splits_*.json pin their sha256."""
    return [f"{split_file(city, tag)} {PY} --city {city} --cv5{blocks} --build-split --split-seed 2026 --split-tag {tag} "
            "--audit-split" for tag, blocks in (("p1", ""), ("b1", " --block-folds"))]


def run_dir(city: str, tag: str) -> str:
    return f"data/runs/{tag}/{city}"


def substudy_dir(city: str, study: str, cell: str) -> str:
    return f"{run_dir(city, f'p1_{study}')}/{cell}"


def split_file(city: str, tag: str) -> Path:
    return Path("data/splits") / city / f"{city}_cv5_split_{tag}.json"


def steps_flags(args: str) -> str:
    return "" if "--steps 0" in args else "--steps 12000 --val-every 250 --patience 8"


def line(city: str, done: str, args: str, device: str, tag: str = "p1", days: int | None = None,
         full_k: bool = False, init_seeds: str = "0 1 2", coverage: tuple[str, int] | None = None,
         folds: str | None = None, out: str | None = None) -> str:
    out = out or run_dir(city, tag)
    if days is not None:
        out = substudy_dir(city, "days", f"d{days}")
        args = f"{args} --history-days {days}"
    if coverage is not None:
        level, n_owned = coverage
        out = substudy_dir(city, "cov", f"c{level.replace('.', 'p')}")
        args = f"{args} --n-owned {n_owned}"
    if full_k or days is not None or coverage is not None:
        args = f"{args} --test-full-k"
    blocks = " --block-folds" if tag == "b1" else ""
    subset = f" --seeds {folds}" if folds is not None else ""
    common = (f"--city {city} --cv5{blocks}{subset} --split-tag {tag} --init-seeds {init_seeds} "
              "--anchor ratio --calendar --history")
    return f"{out}/preds_{done}.parquet {PY} {args} {steps_flags(args)} {common} --device {device} --preds-dir {out}"


def conservation_line(city: str, name: str, args: str, device: str) -> str:
    out = f"data/runs/conservation/{city}"
    done = "historical_profile" if name == "graph_diffusion" else name
    steps = "" if "nulls" in args else steps_flags(args)
    common = (f"--city {city} --cv5 --split-tag p1 --seeds 0 --init-seeds 0 --dense-preds {DENSE_TIMES} "
              "--anchor ratio --calendar --history")
    return f"{out}/dense_{done}.parquet {PY} {args} {steps} {common} --device {device} --preds-dir {out}"


def rescore(job: str) -> str:
    """The same command scored with every train detector revealed, into data/runs/fullk/...; trained variants reuse their saved weights."""
    out = shlex.split(job)[-1]                                       # every line ends with --preds-dir <out>
    trained = not any(f in job for f in ("--steps 0", "--arm nulls", "--arm xgb"))
    return job.replace(out, out.replace("data/runs/", "data/runs/fullk/", 1)) + " --full-reveal" + \
        (f" --from-weights {out}" if trained else "")


def _city_rows() -> list[dict]:
    rows = json.loads(Path("paper/figures/data/cities/provenance.json").read_text())["rows"]
    return [r for r in rows if not r["city"].endswith("_pems")]


def train_days() -> dict[str, int]:
    """{city: usable train days} from the generated cities table (syntofi.eval.cities_table)."""
    return {r["city"]: int(r["days"]["train"]) for r in _city_rows()}


def coverage_cells(cities: list[str] | None = None) -> dict[str, list[tuple[str, int]]]:
    """{city: [(level, n_owned)]} for every level with MIN_OWNED <= round(level % x segments) < the smallest fold's
    train count."""
    out = {}
    for r in _city_rows():
        if cities is not None and r["city"] not in cities:
            continue
        city, n_seg = r["city"], int(r["segments"])
        counts = json.loads(split_file(city, "p1").read_text())["folds"]["counts"]
        n_train = min(c["train"] for c in counts.values())
        cells = [(lv, round(float(lv) / 100 * n_seg)) for lv in COVERAGE_LEVELS]
        out[city] = [(lv, n) for lv, n in cells if MIN_OWNED <= n < n_train]
    return out


def coverage_arms(n_owned: int) -> list:
    """Variants at one coverage level; `xgboost` needs at least XGB_MIN_OWNED train detectors and is skipped below."""
    return [a for a in DAYS_ARMS if not (a[0] == "xgboost" and n_owned < XGB_MIN_OWNED)]


def owncity_arms(city: str) -> list[tuple[str, str, str]]:
    """SynToFI started from a prior pretrained only on the city's own synthetic flows (zero-shot and fine-tuned)."""
    own = priors(f"owncity_{twin_name(city)}")
    return [("syntofi_owncity_zeroshot", f"--name syntofi_owncity_zeroshot --arm gnn --init-from {own} --steps 0", "auto"),
            ("syntofi_owncity", f"--name syntofi_owncity --arm gnn --init-from {own} --lr 3e-4", "auto")]


def scratch_args(name: str, config: str) -> str:
    layers, lr = RETUNE[config]
    return f"--name {name} {TURN.replace('--layers 25', f'--layers {layers}')} --residual --lr {lr}"


def retune_stage1_line(city: str, config: str) -> str:
    """Selection screen for one TurnGNN setting: fold 0 x init seed 0."""
    name = f"turngnn_{config}"
    return line(city, name, scratch_args(name, config), "auto", init_seeds="0", folds="0",
                out=substudy_dir(city, "retune", "stage1"))


def retune_selection(city: str) -> dict[str, str]:
    """Pick the setting with the lowest validation flow-nMAE (4 decimals), ties broken in RETUNE order:
    `lrsel` among the 25-layer settings, `best` among all."""
    out = Path(substudy_dir(city, "retune", "stage1"))
    val = {c: round(json.loads((out / f"train_turngnn_{c}.json").read_text())["val_fold_mean"], 4) for c in RETUNE}
    pick = lambda cs: min(cs, key=lambda c: (val[c], list(RETUNE).index(c)))
    return {"lrsel": pick([c for c in RETUNE if c.startswith("L25")]), "best": pick(list(RETUNE))}


def retune2_lines(city: str) -> list[str]:
    return [line(city, f"turngnn_{kind}", scratch_args(f"turngnn_{kind}", cfg), "auto")
            for kind, cfg in retune_selection(city).items()]


def retune2_stages(cities: list[str]) -> list[list[str]]:
    """TurnGNN at its selected settings, then (after every training job has saved its weights) the full-reveal re-score
    every report reads."""
    jobs = [j for c in cities for j in retune2_lines(c)]
    return [jobs, [rescore(j) for j in jobs]]


def ladder_lines(city: str) -> list[str]:
    """Every variant on the p1 split; group 3 and the own-city priors are scored with all train detectors revealed only."""
    full_k = {a[0] for a in ARMS[3]}
    return [line(city, *a, full_k=a[0] in full_k or "owncity" in a[0]) for a in ARMS[1] + ARMS[2] + ARMS[3] + owncity_arms(city)]


def days_lines(city: str, days: dict[str, int]) -> list[str]:
    return [line(city, *a, days=n, init_seeds=SUBSTUDY_INIT_SEEDS) for n in DAYS_LEVELS if n < days[city] for a in DAYS_ARMS]


def coverage_lines(city: str, cov: dict[str, list[tuple[str, int]]]) -> list[str]:
    return [line(city, *a, coverage=cell, init_seeds=SUBSTUDY_INIT_SEEDS) for cell in cov[city] for a in coverage_arms(cell[1])]


def city_stages(city: str, days: dict[str, int], cov: dict[str, list[tuple[str, int]]]) -> list[list[str]]:
    """Every real-data job of one city, in stage order: selection screen, all variants, their full-reveal re-score,
    spatial blocks + re-score, conservation, training days + re-score, coverage + re-score. Re-scores reuse saved weights."""
    ladder = ladder_lines(city)
    b1 = [line(city, *a, tag="b1") for a in BLOCK]
    dy, cv = days_lines(city, days), coverage_lines(city, cov)
    return [[retune_stage1_line(city, cfg) for cfg in RETUNE], ladder, [rescore(j) for j in ladder],
            b1 + [rescore(j) for j in b1], [conservation_line(city, *a) for a in CONSERVATION],
            dy + [rescore(j) for j in dy], cv + [rescore(j) for j in cv]]


def syn_out(city: str, level) -> str:
    return f"data/runs/synthetic/{city}/c{str(level).replace('.', 'p')}"


def syn_lines(city: str, n_segments: int, arms=SYN_ARMS, zeroshot=SYN_ZEROSHOT, levels=SYN_COVERAGE_LEVELS) -> list[str]:
    """Level 0 (prior only, no detectors; skipped when `zeroshot` is None), then every level x variant."""
    out = [] if zeroshot is None else [
        line(city, zeroshot[0], f"{zeroshot[1]} --n-owned 0", "auto", tag=SYN_TAG, init_seeds="0",
             out=syn_out(city, 0)).replace("--cv5 ", "--cv5 --synthetic ", 1)]
    for level in levels:
        n_owned = round(level / 100 * n_segments)
        for name, args, device in arms:
            if name == "xgboost" and n_owned < XGB_MIN_OWNED:
                raise ValueError(f"{city} {level} %: {n_owned} owned < XGB_MIN_OWNED")
            out.append(line(city, name, f"{args} --n-owned {n_owned} --test-full-k", device, tag=SYN_TAG,
                            init_seeds="0", out=syn_out(city, level)).replace("--cv5 ", "--cv5 --synthetic ", 1))
    return out


def syn_split_line(city: str) -> str:
    out = f"data/runs/synthetic/{city}"
    return (f"{out}/{city}_cv5_split_{SYN_TAG}.json {PY} --city {city} --cv5 --synthetic --build-split "
            f"--split-tag {SYN_TAG} --split-seed 43 --device cpu")


# --- graphs, synthetic flows, pretraining ---------------------------------------------------------------------------
GRAPHS = Path("configs/graphs.json")
PRETRAIN = ".venv/bin/python -m syntofi.model.pretrain"
PRIOR_SEEDS = (42, 43, 44)
#: the recipe every prior shares (flag -> values); a prior overrides some of them
PRIOR_BASE = {"--scope": "tile", "--patch-mode": "fixed", "--patch-km": "4.0", "--halo-km": "1.0",
              "--reveal-range": "0.01 0.20", "--val-mode": "episodes", "--residual": "", "--cache-patches": "",
              "--grad-checkpoint": "", "--select-on": "val", "--val-every": "50000", "--patience": "10",
              "--archive-checkpoints": "8", "--encoder": "flowsplit_turn", "--edges": "dirbidir", "--hidden": "256",
              "--lr": "0.0003", "--dropout": "0.1", "--head-layers": "1", "--encoder-norm": "graph",
              "--steps": "3000000", "--layers": "25"}
#: prior -> (pretraining roster, flag overrides)
PRIORS = {
    "syntofi": ("syntofi", {}),
    "dirsage": ("syntofi", {"--encoder": "sage"}),
    "mlp": ("syntofi", {"--model": "mlp", "--hidden": "128", "--layers": "2"}),
    "shuffled": ("syntofi", {"--shuffle-targets": ""}),
    "transfer": ("transfer", {}),
    "transfer30": ("transfer30", {}),
    "transfer10": ("transfer10", {}),
    "syntofi_4heads": ("syntofi", {"--attn-heads": "4", "--lr": "3e-4"}),
    "gatv2_4heads": ("syntofi", {"--encoder": "gat", "--attn-heads": "4", "--lr": "1e-4"}),
}
#: an own-city prior trains on one city's synthetic flows, with a shorter budget
OWNCITY = {"--steps": "100000", "--val-every": "2500", "--patience": "8"}
SPLIT_FLAGS = "--roleless --tile-min-segments 500 --n-val-episodes 5 --n-test-episodes 0"


def bank_cities() -> list[str]:
    """Every city with synthetic flows: the pretraining rosters and the synthetic coverage study."""
    return sorted({c for name in pretraining_names() for c in pretraining(name)} | set(synthetic_coverage()))


def graph_line(city: str) -> str:
    spec = json.loads(GRAPHS.read_text())
    if city in spec["detector_centred"]:
        raise ValueError(f"{city}: its graph is centred on UTD19 detectors; take it from the archive")
    g = spec["osm"][city]
    return (f"data/cities/bank/{city}/graph_nodes.csv .venv/bin/python -m syntofi.graph.build_world_city {city} "
            f"--lat {g['lat']} --lon {g['lon']} --extent-km {g['extent_km']} --buffer-km {g['buffer_km']} --per-city-defaults")


def bank_line(city: str) -> str:
    return f"data/sim/bank/{city}_spt/gate_report.json .venv/bin/python -m syntofi.synthetic.build_bank --city {city}"


def pretrain_split_line(roster: str) -> str:
    done = f"data/priors/splits/{roster}/{sorted(pretraining(roster))[-1]}.json"
    return f"{done} .venv/bin/python -m syntofi.model.pretrain_split --roster {roster} --all-cities {SPLIT_FLAGS}"


def prior_line(name: str, roster: str, cities: list[str], overrides: dict, seed: int) -> str:
    flags = {**PRIOR_BASE, **overrides}
    args = " ".join(f"{k} {v}".strip() for k, v in flags.items())
    return (f"data/priors/{name}_s{seed}.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PRETRAIN} "
            f"--cities {' '.join(cities)} --device auto --roster {roster} {args} --seed {seed} --step-name {name}_s{seed}")


def prior_lines() -> list[str]:
    """Every prior of the paper, three seeds each; own-city priors for every evaluated city's synthetic twin."""
    out = [prior_line(n, r, pretraining(r), o, s) for n, (r, o) in PRIORS.items() for s in PRIOR_SEEDS]
    own = pretraining("owncity")
    out += [prior_line(f"owncity_{c.removesuffix('_20km')}", "owncity", [c], OWNCITY, s) for c in own for s in PRIOR_SEEDS]
    return out


def finetune_stages(cities: list[str]) -> list[list[str]]:
    """Every real-data line, stage by stage across all cities (`city_stages`)."""
    days, cov = train_days(), coverage_cells(cities)
    per = [city_stages(c, days, cov) for c in cities]
    return [[j for p in per for j in p[i]] for i in range(len(per[0]))]


def synthetic_coverage_stages() -> list[list[str]]:
    """Split builds, then the coverage levels of the main study, its added variants and its added levels."""
    from syntofi.model.synthetic_finetune_data import SyntheticFinetuneData
    cities = synthetic_coverage()
    n = {c: len(SyntheticFinetuneData(c).sensor_ids) for c in cities}
    runs = [j for c in cities for j in (syn_lines(c, n[c]) + syn_lines(c, n[c], SYN_EXT_ARMS, SYN_EXT_ZEROSHOT)
                                       + syn_lines(c, n[c], SYN_ARMS, None, SYN_ADDED_LEVELS))]
    return [[syn_split_line(c) for c in cities], runs]


#: study -> fn(evaluation cities) -> stages (lists of job lines; a stage starts when the previous one has finished)
STUDIES = {
    "graphs": lambda cities: [[graph_line(c) for c in bank_cities()
                               if c not in json.loads(GRAPHS.read_text())["detector_centred"]]],
    "synthetic": lambda cities: [[bank_line(c) for c in bank_cities()]],
    "pretrain": lambda cities: [[pretrain_split_line(r) for r in pretraining_names()], prior_lines()],
    "splits": lambda cities: [[j for c in cities for j in split_lines(c)]],
    "finetune": finetune_stages,
    "retune2": retune2_stages,
    "synthetic_coverage": lambda cities: synthetic_coverage_stages(),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", required=True, choices=list(STUDIES))
    ap.add_argument("--cities", nargs="+", help="evaluation cities (default: the paper's)")
    args = ap.parse_args()
    stages = [s for s in STUDIES[args.study](args.cities or paper_cities()) if s]
    print("\nwait\n".join("\n".join(s) for s in stages))


if __name__ == "__main__":
    main()
