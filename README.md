# SynToFI: pretraining graph neural networks on synthetic flows for traffic flow estimation at unmonitored urban roads

Code for the paper of the same title (Mutter, Zacher, Cubides-Herrera, Lienkamp; *Transportation Research Part C*, submitted).

SynToFI pretrains a turn-aware graph neural network (TurnGNN) on synthetic traffic flows from the OpenStreetMap road
networks of 100 cities, then fine-tunes it per city to estimate flow on road segments that carry no detector.
This repository regenerates the paper's numbers, tables and figures from UTD19 (available from its authors on request),
LargeST (for the freeway comparison) and the archived artifacts. The results for the one city whose detector data are
not public are shipped with the figure data but cannot be regenerated.

## Contents

| stage | code |
|---|---|
| road graphs (segment = node, turn = edge) from OpenStreetMap | `syntofi/graph`, `syntofi/features` |
| synthetic flows (random gravity demand, shortest-path assignment with turn costs) | `syntofi/synthetic` |
| pretraining on synthetic flows | `syntofi/model/pretrain.py`, `pretrain_split.py`, `encoder.py` (TurnGNN) |
| fine-tuning and scoring on held-out detectors | `syntofi/model/finetune.py`, `finetune_data.py`, `variants.py` |
| UTD19 detector labels | `syntofi/utd19` |
| LargeST comparison with KITS, IGNNK and ordinary kriging | `syntofi/largest`, `scripts/largest` |
| reports, tables and figure data | `syntofi/eval` → `paper/figures/data` |
| every command of the paper, and a local job runner | `syntofi/jobs.py`, `syntofi/run.py` |

`paper/figures/data` holds the data behind every figure and table of the paper, with one exception. The paper also
reports one city whose detector data cannot be shared: its city-level results are included there, its per-detector
data are not, so the map of estimated flow (drawn on that city) and that city's panel of the flow scatter are missing.

## Setup

Python 3.12 and, for training, an NVIDIA GPU. Install PyTorch for your CUDA version first, then the rest:

    git submodule update --init      # KITS and IGNNK at the versions of the paper (LargeST comparison only)
    python3.12 -m venv .venv
    .venv/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # or .../whl/cpu
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m pytest -q

The submodules come only with a git clone: a release archive (GitHub, Zenodo) leaves `third_party/` empty, so
clone the repository or fetch KITS and IGNNK from the URLs in `.gitmodules`.

Run every module from the repository root, e.g. `.venv/bin/python -m syntofi.jobs --help`. Training and inference take
`--device auto` (the GPU when one is visible, otherwise the CPU).

## Data

| data | source | location |
|---|---|---|
| road graphs: 105 pretraining and synthetic-coverage cities, 20 UTD19 cities, 2 LargeST districts | Zenodo archive; the pretraining graphs can be rebuilt (`--study graphs`) | `data/cities/` |
| synthetic flows | Zenodo archive, or regenerated (`--study synthetic`, bit-identical on the archived graphs) | `data/sim/bank/` |
| pretrained priors | Zenodo archive, or retrained (`--study pretrain`) | `data/priors/` |
| UTD19 detector data | on request from its authors (utd19.ethz.ch); not redistributed | `data/UTD19/` |
| LargeST | its authors' release (`ca_his_raw_2019.h5`, `ca_meta.csv`, `ca_rn_adj.npy`) | `data/pems/` |
| Natural Earth 50 m land (study-area map only) | naturalearthdata.com | `data/basemap/` |

Zenodo archive: [doi:10.5281/zenodo.24789793](https://doi.org/10.5281/zenodo.24789793). Unpack the three Zenodo archives in the repository root (`tar -xzf syntofi_graphs.tar.gz`, likewise
`syntofi_synthetic_flows` and `syntofi_priors`). `checksums/priors.json` and `checksums/splits_*.json` hold the sha256 of the paper's priors and detector folds.

## Quick start: one city from the released priors

With the archived graphs and priors in place and UTD19 in `data/UTD19/`:

    .venv/bin/python -m syntofi.utd19.window_completeness --city speyer_2016_core
    .venv/bin/python -m syntofi.utd19.build_city speyer --out-name speyer_2016_core --rematch     # detector labels
    .venv/bin/python -m syntofi.jobs --study splits --cities speyer_2016_core > splits.txt
    .venv/bin/python -m syntofi.run splits.txt --workers 2
    .venv/bin/python -m syntofi.jobs --study finetune --cities speyer_2016_core > finetune.txt   # reads the folds
    .venv/bin/python -m syntofi.run finetune.txt --gpus 0 --per-gpu 2

[REPRODUCE.md](REPRODUCE.md) lists every stage of the paper in order, with inputs, outputs and compute.

## Compute

| stage | cost of the paper's runs |
|---|---|
| synthetic flows, one city (25 demand scenarios) | about 16 CPU core-hours (median); 2,218 core-hours for all pretraining cities |
| pretraining, one prior and seed (3 million steps) | about 118 GPU-hours on a data-centre GPU (summed over the chained jobs), about 32 GB GPU memory |
| own-city prior, one city and seed (100,000 steps) | about 4 GPU-hours |
| fine-tuning, one variant, fold and seed | about 11 minutes (median) on an RTX 5090 |
| SynToFI, one LargeST cell, full road network | about 12 GB GPU memory, about 3 hours |
| SynToFI, one LargeST cell, freeway subgraph | under 8 GB GPU memory, about 20 minutes |
| KITS, one LargeST cell | 4–5 GB GPU memory, 4.5–8 hours |

Fine-tuning needs up to about 24 GB of GPU memory (London); `--grad-checkpoint` lowers that at the cost of time.
The released priors make pretraining optional.

## Licence and citation

Code: Apache License 2.0 (`LICENSE`), except `scripts/largest/kits/`.
That folder modifies files of KITS and stays under KITS's S-Lab License 1.0 (`scripts/largest/kits/LICENSE`), which permits non-commercial use only.
The KITS and IGNNK submodules keep their own terms.
Road graphs and synthetic flows (Zenodo archive) are derived from OpenStreetMap data, © OpenStreetMap contributors,
and are available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The
pretrained priors are produced works of these data and are available under CC BY 4.0. Maps in `paper/figures/data`
show OpenStreetMap data, © OpenStreetMap contributors.
Please cite the paper (`CITATION.cff`).
