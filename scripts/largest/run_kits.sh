#!/usr/bin/env bash
# LargeST step 5: train KITS on the routing graph, one run per (alpha, seed), and export its per-cell predictions
# to <eval>/kits_preds_routing/<tag>.{npz,json}.
#   bash scripts/largest/run_kits.sh sd|gba             (needs CONDA_SH and KITS_ENV, see district.sh)
# KITS's stack is torch 1.8.1 / cu10.2 (GPUs up to sm_75). Sequential: one run takes ~4-5 GB of GPU memory.
# Measured median wall 4 h 30 m per run. Restartable: a run whose .done marker exists is not retrained.
# The dataset is swapped in per district and pems07_dist.npy deleted: KITS's loader prefers that cache silently.
set -uo pipefail
source "$(dirname "$0")/district.sh" "${1:-}"
FAILS=0
SRC="$REPO/$EVAL/kits_input_routing"
DST="$REPO/$EVAL/kits_preds_routing"
RUNS="$REPO/$EVAL/kits_runs_routing"           # done markers, logdir pointers, logs
CONFIG="config/kits/pems07_point_bs4_accum4.yaml"
EXPORT="$REPO/scripts/largest/kits_predict_export.py"
[ -f "$SRC/PEMS07.csv" ] || { echo "missing $SRC/PEMS07.csv: run prepare_cells.sh first" >&2; exit 1; }
kits_env
cd "$KITS" || exit 1
export PYTHONPATH="$KITS"
mkdir -p "$RUNS" "$DST"
cp "$SRC/PEMS07_wrapped.csv" "$SRC/PEMS07.csv" "$KITS/datasets/pems07/"
rm -f "$KITS/datasets/pems07/pems07_dist.npy"

for A in $ALPHAS; do
  for S in $SEEDS; do
    TAG="$(tag "$A" "$S")"
    PRED="$DST/${TAG}.npz"
    if [ -f "$RUNS/${TAG}.done" ] && [ -f "$PRED" ]; then echo "skip $TAG (done)"; continue; fi
    echo "=== $1 $TAG  $(date -Is) ==="
    if [ ! -f "$RUNS/${TAG}.done" ]; then
      BEFORE=$(ls -1 logs/pems07_point/kits 2>/dev/null | sort | tail -1)
      python -u train.py --config "$CONFIG" --miss-rate "$A" --seed "$S" > "$RUNS/${TAG}.log" 2>&1
      RC=$?
      AFTER=$(ls -1 logs/pems07_point/kits 2>/dev/null | sort | tail -1)
      if [ "$RC" -ne 0 ] || [ "$AFTER" = "$BEFORE" ]; then
        echo "FAILED $TAG rc=$RC — no done-marker, a rerun retries it" >&2; FAILS=$((FAILS + 1))
        tr '\r' '\n' < "$RUNS/${TAG}.log" | grep -Ei "error|Traceback|KeyError|out of memory" | tail -3 >&2
        continue
      fi
      echo "$AFTER" > "$RUNS/${TAG}.logdir"; echo "$RC" > "$RUNS/${TAG}.done"
    fi
    CUDA_VISIBLE_DEVICES= python "$EXPORT" --logdir "logs/pems07_point/kits/$(cat "$RUNS/${TAG}.logdir")" \
        --miss-rate "$A" --seed "$S" --out "$PRED" > "$RUNS/${TAG}.export.log" 2>&1 \
      || { echo "FAILED export $TAG" >&2; FAILS=$((FAILS + 1)); tail -3 "$RUNS/${TAG}.export.log" >&2; }
  done
done
echo "=== KITS $1 finished $(date -Is) ==="
[ "$FAILS" -eq 0 ] || { echo "$FAILS job(s) failed" >&2; exit 1; }
