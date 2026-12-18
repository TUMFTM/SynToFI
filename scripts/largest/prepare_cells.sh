#!/usr/bin/env bash
# LargeST steps 2-4 for one district: KITS inputs, KITS's realized hold-out per (alpha, seed), canonical cell sets.
#   bash scripts/largest/prepare_cells.sh sd|gba        (needs CONDA_SH and KITS_ENV, see district.sh)
# The hold-out states were recorded on the kernel-graph input (edges_sha256 in each state's meta); KITS trains on
# the routing graph (run_kits.sh). Existing states are kept.
set -euo pipefail
source "$(dirname "$0")/district.sh" "${1:-}"
cd "$REPO"
for G in kernel routing; do
  OUTDIR="$EVAL/kits_input"; [ "$G" = routing ] && OUTDIR="$EVAL/kits_input_routing"
  "$PY" -m syntofi.largest.kits_export --city "$CITY" --district "$CALTRANS" --graph "$G" --out "$OUTDIR"
done
mkdir -p "$EVAL/kits_state"
(
  kits_env
  cd "$KITS"
  mkdir -p datasets/pems07                       # not in the upstream checkout
  cp "$REPO/$EVAL/kits_input/PEMS07_wrapped.csv" "$REPO/$EVAL/kits_input/PEMS07.csv" datasets/pems07/
  rm -f datasets/pems07/pems07_dist.npy          # KITS's loader prefers this cache silently
  for A in $ALPHAS; do for S in $SEEDS; do
    OUT="$REPO/$EVAL/kits_state/$(tag "$A" "$S").npz"
    [ -f "$OUT" ] && { echo "keep $OUT"; continue; }
    PYTHONPATH="$KITS" python "$REPO/scripts/largest/kits_extract_state.py" --miss-rate "$A" --seed "$S" --out "$OUT"
  done; done
)
"$PY" -m syntofi.largest.cells --state-dir "$EVAL/kits_state" --out "$EVAL" --city "$CITY"
