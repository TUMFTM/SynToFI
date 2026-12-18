#!/usr/bin/env bash
# LargeST step 1: flow panel, station match and node labels for both districts (syntofi.largest.build_sd).
# Arguments as recorded in each district's qc_pems.json. Needs data/pems/{ca_his_raw_2019.h5,ca_meta.csv}
# (LargeST) and the district's road graph in data/cities/pems/<city>/.
set -euo pipefail
cd "$(dirname "$0")/../.."
END="2019-05-30 23:55:00"
.venv/bin/python -m syntofi.largest.build_sd --city san_diego_2019_pems --district 11 --end "$END" --direction-ref chain
.venv/bin/python -m syntofi.largest.build_sd --city bay_area_2019_pems --district 4 --end "$END" --direction-ref chain \
  --subset " -122.404,37.657,-121.949,38.062"
