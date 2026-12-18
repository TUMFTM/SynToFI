# KITS run files behind the LargeST comparison

* Upstream: `third_party/KITS` submodule at `957e20179758ea97cce17cf40bc08c668287724f`.
* Licence: `train.patch` and `pems07_point_bs4_accum4.yaml` modify KITS files, so they stay under KITS's S-Lab License 1.0 (`LICENSE` here; non-commercial use only), not under the repository's Apache 2.0.
* `pems07_point_bs4_accum4.yaml`: KITS's `pems07_point.yaml` with batch 4; `train.patch` adds `accumulate_grad_batches=4` (effective batch 16, 8 GB card) and removes a leftover `sys.exit(0)` before KITS's metric block.
* Prepare once: in `third_party/KITS`, `git apply ../../scripts/largest/kits/train.patch`, `mkdir -p config/kits` and copy the YAML there; create a conda env from KITS's requirements (torch 1.8.1 / cu10.2).
* Launch: `prepare_cells.sh` (hold-out states) and `run_kits.sh` (training), with `CONDA_SH` and `KITS_ENV` set (`../README.md`).
