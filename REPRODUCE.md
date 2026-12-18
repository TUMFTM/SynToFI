# Reproducing the paper

Every stage, in order. `python` means `.venv/bin/python`, run from the repository root. Stages 1–3 can be skipped with
the Zenodo archive (graphs, synthetic flows, priors; doi:10.5281/zenodo.24789793). A job list is written with `python -m syntofi.jobs --study <name>`
and run with `python -m syntofi.run <list> --gpus <ids> --per-gpu <n>` (or `--workers <n>` on CPU); finished jobs are
skipped, so an interrupted list can be run again.

## 1. Road graphs of the pretraining cities (optional: archive)

    python -m syntofi.jobs --study graphs > graphs.txt && python -m syntofi.run graphs.txt --workers 4

* Builds 100 graphs from OpenStreetMap at the centres in `configs/graphs.json` (20 km domain, 0.5 km ring).
* OpenStreetMap changes over time, so a rebuild can differ from the archived graph. Five pretraining graphs are centred
  on UTD19 detectors (`detector_centred` in `configs/graphs.json`); take those from the archive.

## 2. Synthetic flows (optional: archive)

    python -m syntofi.jobs --study synthetic > synthetic.txt && python -m syntofi.run synthetic.txt --workers 1

* 25 demand scenarios per city; one job uses all CPU cores but two. On an archived graph the flows are bit-identical to
  the archive.

## 3. Pretraining (optional: archived priors)

    python -m syntofi.jobs --study pretrain > pretrain.txt && python -m syntofi.run pretrain.txt --gpus 0

* First the pretraining splits of every roster (`configs/rosters.json`), then 87 runs: nine priors with 3 seeds each
  (SynToFI, DirSAGE, MLP, shuffled flows, the transfer rosters of 77, 30 and 10 cities, 4-head TurnGNN, 4-head GATv2)
  and the own-city prior of each of the 20 UTD19 cities with 3 seeds each.
* `checksums/priors.json` holds the sha256 of every prior of the paper. Retrained priors differ from them in the
  last bits (GPU arithmetic is not deterministic), not in their results.
* The archive holds the priors, not the pretraining splits. With the archived priors, build the splits of the SynToFI
  roster before stage 9 (the TurnGNN and tile figures read them); this trains nothing:

      python -m syntofi.model.pretrain_split --roster syntofi --all-cities --roleless --tile-min-segments 500 --n-val-episodes 5 --n-test-episodes 0

## 4. UTD19 detector labels

    python -m syntofi.utd19.window_completeness
    python -m syntofi.utd19.build_city <code> --out-name <city> --rematch      # per city, e.g. speyer speyer_2016_core

* `build_city` applies the flow convention of `configs/flow_convention.json` (whether UTD19's `flow` is per lane or
  the total over a detector's lanes). `python -m syntofi.utd19.flow_convention` recomputes these verdicts from the
  built cities (it reads their match tables) into `data/reports/flow_convention.json`.
* `--rematch` matches the detectors onto the archived graph; on it, the labels of all 20 cities are identical to the
  paper's (checked city by city).
* `window_completeness` and the checks below run, by default, on every census city with a directory under
  `data/cities`: the paper's 20 with the archive (the other census cities are named in a warning). `--city` picks cities.
* `python -m syntofi.eval.cities_table` recomputes the cities table; its check refuses detector folds that differ from
  the paper's. `python -m syntofi.eval.paper_roster` recomputes the roster rule over all 37 cities of the UTD19 census
  (`configs/rosters.json`), so it needs the 17 cities outside the archive built as well; with the archive alone, use
  the shipped `configs/paper_roster.json`.
* `configs/paper_roster.json` lists the 22 UTD19 cities that meet the roster rule. Bern and Taipei were reserved as a
  hold-out pair and are not reported in the paper; the reports leave them out, so the paper shows 20 cities.

Checks on the labels and graphs (`build_city` calls the same code, these commands only report). They are optional
except `lane_audit`: the label-sensitivity report of stage 9 reads `data/reports/lane_audit.json`.

    python -m syntofi.utd19.link_recovery --all --write      # repairs of UTD19's detector-to-link join -> data/reports/link_recovery/
    python -m syntofi.utd19.detector_edge_match --all        # detector-to-segment match quality -> data/reports/utd19_match_summary.json
    python -m syntofi.utd19.cross_section --all              # cross-sections and lane coverage -> data/reports/cross_section/summary.json
    python -m syntofi.utd19.label_qc                         # label diagnostics of the appendix -> data/reports/label_qc.json
    python -m syntofi.utd19.lane_audit                       # effect of the car-lane rule on coverage -> data/reports/lane_audit.json
    python -m syntofi.graph.driving_side --check             # driving side and turn-angle sign -> data/reports/driving_side.json

* `lane_audit` reads the OSM vintage of each graph from the osmnx HTTP cache of the original download; without that
  cache it marks the city `no_cached_response` and does not audit it, and the label-sensitivity report counts the city
  as unverified (`legacy_lane`).

## 5. Detector folds

    python -m syntofi.jobs --study splits > splits.txt && python -m syntofi.run splits.txt --workers 4

* Split identifiers: `p1` uses random detector folds with road-class strata; `b1` uses spatial-block
  detector folds; `cv5` denotes five-fold detector cross-validation. Days split 70/10/20 in date order.
  `checksums/splits_*.json` pins every file; the rebuilt files match these pins.

## 6. Fine-tuning and scoring (UTD19)

    python -m syntofi.jobs --study finetune > finetune.txt && python -m syntofi.run finetune.txt --gpus 0 --per-gpu 2
    python -m syntofi.jobs --study retune2  > retune2.txt  && python -m syntofi.run retune2.txt  --gpus 0 --per-gpu 2

* `finetune` runs, stage by stage: the TurnGNN tuning screen, every variant (5 folds x 3 seeds per city), the spatial
  block hold-out, the conservation check, the training-days and detector-coverage studies, and each run's re-score with
  every training detector revealed.
* Write `finetune.txt` after stage 5 has run: the job list reads the detector folds. Write `retune2.txt` after
  `finetune` has finished: the job list reads the screen's result. `retune2` trains first, then re-scores every run
  with all training detectors revealed.
* A coverage level runs only where the city keeps at least four training detectors: with two or three, no training
  step can hide two labelled detectors. This leaves out 0.1 % in Lucerne and Speyer, which have no result in the paper.
* The spatial-block, training-days and coverage stages each hold the training jobs and their re-scores, which load
  the saved weights. With more than one slot a re-score can start before its training job has saved the weights and
  then fails. Run the list again: finished training jobs are skipped and the re-scores run. With one slot
  (`--per-gpu 1`) the jobs run in list order, training first.
* Graph-network fine-tuning is not deterministic on a GPU: early stopping lands on different steps, so single runs
  differ by about 0.01 flow-nMAE and a city's pooled value by a few thousandths (Speyer, SynToFI: paper 0.243, two
  repeats 0.245 and 0.247). On the CPU the code is deterministic. The other variants are reproduced exactly. The paper's
  XGBoost runs used XGBoost 3.3.0 (pinned in `requirements.txt`) or 3.2.0, depending on the machine; the
  version moves XGBoost's flow-nMAE in the third decimal.

## 7. Synthetic detector coverage

    python -m syntofi.jobs --study synthetic_coverage > syncov.txt && python -m syntofi.run syncov.txt --gpus 0 --per-gpu 2

## 8. LargeST

See [scripts/largest/README.md](scripts/largest/README.md): district panels and labels, KITS and IGNNK inputs, the
hold-out cells, KITS (its own conda environment; CUDA 10.2, so a GPU up to the Turing generation or the CPU), SynToFI,
IGNNK, ordinary kriging, and the reports.

* The district build, cell sets, ordinary kriging, IGNNK and KITS reproduce the paper's files and errors. SynToFI on
  the full road network does not repeat exactly on a GPU: four runs of one cell (San Diego, 50 % held out, seed 1)
  gave flow-nMAE 0.183–0.199. The code is deterministic on the CPU (identical weights after the first training
  steps); the spread comes from non-deterministic GPU arithmetic, amplified over 3,000–6,000 fine-tuning steps.

## 9. Reports, tables and figure data

Run in this order; each writes `paper/figures/data/<module>/` and/or `data/reports/`:

    python -m syntofi.eval.paper_report
    python -m syntofi.eval.paper_report --block
    python -m syntofi.eval.analysis_report
    python -m syntofi.eval.hops_report
    python -m syntofi.eval.conservation_report
    python -m syntofi.eval.substudy_report
    python -m syntofi.eval.weekday_report
    python -m syntofi.eval.step_ceiling
    python -m syntofi.eval.paper_context
    python -m syntofi.eval.label_sensitivity --out paper/figures/data/label_sensitivity
    python -m syntofi.eval.label_stats
    python -m syntofi.eval.synthetic_coverage_report
    python -m syntofi.eval.attention_table
    python -m syntofi.eval.cities_table
    python -m syntofi.eval.results_figures
    python -m syntofi.eval.flow_scatter
    python -m syntofi.eval.detector_mapping_figure
    python -m syntofi.eval.evaluation_protocol_figure
    python -m syntofi.eval.study_area_figure
    python -m syntofi.eval.synthetic_flow_maps
    python -m syntofi.eval.turngnn_figures predict && python -m syntofi.eval.turngnn_figures render
    python -m syntofi.eval.tile_figures
    python -m syntofi.eval.finetune_figures predict && python -m syntofi.eval.finetune_figures render

* The two `predict` steps run a model; use a GPU machine. Everything else runs on a CPU.
* `paper_context` times fine-tuning on the paper's GPU (RTX 5090), read from the GPU each training record names. On
  other hardware pass `--finetune-gpu "<name>"`; the fine-tuning time then describes that GPU.
* The shipped figure data include one city whose detector data are not public. Regenerating the figure data
  from this repository leaves that city out.
