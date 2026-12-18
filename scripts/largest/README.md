# LargeST comparison: pipeline

* Two districts: `sd` = San Diego (Caltrans District 11, `data/runs/largest_sd`), `gba` = Bay Area subset (District 4, `data/runs/largest_gba`).
* Paper cells: alpha (KITS's held-out sensor share) 0.25, 0.5, 0.75, 0.9 × mask seeds 1, 2, 3, per district.
* Methods: SynToFI (the prior fine-tuned per district, on the full road graph and on the freeway subgraph), KITS (routing graph), IGNNK (better of kernel/routing per cell set), ordinary kriging.
* Run from anywhere; every script resolves the repo root itself. KITS steps need `CONDA_SH` (path to `conda.sh`) and `KITS_ENV` (conda env name); see `kits/README.md`.

| step | command | writes |
|---|---|---|
| inputs | LargeST `ca_his_raw_2019.h5`, `ca_meta.csv`, `ca_rn_adj.npy` in `data/pems/`; district road graphs in `data/cities/pems/<city>/` (archive) | — |
| 1 panel, match, labels | `bash scripts/largest/build_districts.sh` | `data/cities/pems/<city>/{panel_nodes,nodes,model_dataset}.parquet`, `qc_pems.json` |
| 2-4 KITS inputs, hold-outs, cells | `bash scripts/largest/prepare_cells.sh sd` (and `gba`) | `<eval>/kits_input*/`, `kits_state/<tag>.npz`, `cellset_<tag>.parquet` |
| 5 KITS | `bash scripts/largest/run_kits.sh sd` (and `gba`) | `<eval>/kits_preds_routing/<tag>.{npz,json}` |
| 6 SynToFI | `bash scripts/largest/run_syntofi.sh sd` (and `gba`) | `<eval>/preds/preds_syntofi_lr{3e4,1e4}[__freeway]_<tag>.*`, `<eval>/preds/models/` |
| 7 IGNNK | `bash scripts/largest/run_ignnk.sh sd` (and `gba`) | `<eval>/preds/preds_ignnk_{kernel,routing}_<tag>.*` |
| 8-9 kriging, reports | `bash scripts/largest/report.sh` | `<eval>/preds/preds_okriging_<tag>.*`, `<eval>/<eval name>_report.json`, `data/reports/largest_matrix.json` |
| 10 paper data | `python -m syntofi.eval.results_figures` | `paper/figures/data/results/largest_{SD,GBA}.csv` |

* Steps 5-7 are independent of each other once step 4 is done.
* Step 6 needs the three priors `data/priors/syntofi_s{42,43,44}.pt` (pretraining, top-level README).
