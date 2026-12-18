#!/usr/bin/env bash
# LargeST steps 8-9: ordinary-kriging floor for both districts, then each district's report and the two tables.
# Then `python -m syntofi.eval.results_figures` writes paper/figures/data/results/largest_{SD,GBA}.csv from them.
set -euo pipefail
cd "$(dirname "$0")/../.."
for D in sd gba; do .venv/bin/python -m syntofi.largest.kriging_floor --district "$D"; done
.venv/bin/python -m syntofi.eval.largest_report --cells data/runs/largest_sd
.venv/bin/python -m syntofi.eval.largest_report --cells data/runs/largest_gba
.venv/bin/python -m syntofi.eval.largest_matrix --markdown
