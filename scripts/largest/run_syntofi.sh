#!/usr/bin/env bash
# LargeST step 6: fine-tune the SynToFI prior, one run per (run configuration, graph, alpha, seed), on the canonical cells.
#   bash scripts/largest/run_syntofi.sh sd|gba
# Run configurations = the two learning rates largest_report selects between on validation; graphs = full road
# network and the freeway subgraph. Needs the three priors data/priors/syntofi_s{42,43,44}.pt (mask seed n loads
# prior seed 41 + n). With gradient checkpointing a full-network run holds about 12 GB of GPU memory, a freeway
# run fits in 8 GB. Restartable: an existing prediction file is skipped.
set -uo pipefail
source "$(dirname "$0")/district.sh" "${1:-}"
FAILS=0
cd "$REPO"
ARMS="syntofi_lr3e4 syntofi_lr1e4"
DEVICE="${DEVICE:-auto}"
mkdir -p "$EVAL/preds" logs

for A in $ALPHAS; do
  for S in $SEEDS; do
    TAG="$(tag "$A" "$S")"
    CELLS="$EVAL/cellset_${TAG}.parquet"
    STATE="$EVAL/kits_state/${TAG}.npz"
    [ -f "$CELLS" ] || { echo "missing $CELLS: run prepare_cells.sh first" >&2; exit 1; }
    for G in full freeway; do
      SUF=""; SUBGRAPH=()
      [ "$G" = freeway ] && { SUF="__freeway"; SUBGRAPH=(--subgraph freeway); }
      for ARM in $ARMS; do
        NAME="${ARM}${SUF}_${TAG}"
        if [ -f "$EVAL/preds/preds_${NAME}.parquet" ]; then echo "skip $NAME"; continue; fi
        echo "=== $1 $NAME  $(date -Is) ==="
        "$PY" -m syntofi.largest.run --cellset "$CELLS" --state "$STATE" --arm "$ARM" --device "$DEVICE" \
            --city "$CITY" --out "$EVAL/preds" "${SUBGRAPH[@]}" > "logs/syntofi_$1_${NAME}.log" 2>&1 \
          || { echo "FAILED $NAME" >&2; FAILS=$((FAILS + 1)); grep -E "Error|Traceback|out of memory" "logs/syntofi_$1_${NAME}.log" | tail -3 >&2; }
      done
    done
  done
done
echo "=== SynToFI $1 finished $(date -Is) ==="
[ "$FAILS" -eq 0 ] || { echo "$FAILS job(s) failed" >&2; exit 1; }
