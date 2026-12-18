#!/usr/bin/env bash
# LargeST step 7: train IGNNK on one district, one run per (graph, alpha, seed), fanned out over CPU cores.
#   PARALLEL=6 THREADS=4 bash scripts/largest/run_ignnk.sh sd|gba
# IGNNK is CPU-only and tiny, so it runs in the repo's .venv; PARALLEL x THREADS should stay under the core count.
# Each graph gets a patched working copy of third_party/IGNNK (apply_ignnk_deviations.py; the submodule stays
# unchanged). largest_report scores the better graph per cell set (ignnk_best).
set -uo pipefail
source "$(dirname "$0")/district.sh" "${1:-}"
FAILS=0
cd "$REPO"
GRAPHS="routing kernel"
PARALLEL="${PARALLEL:-6}"
THREADS="${THREADS:-4}"
MAX_ITER=750
DATASET=pems_sd                     # the patched trainer's explicit-files branch, NOT a corpus name
WORK="$REPO/$EVAL/ignnk_work"       # patched code copies and per-run logs/markers
export PYTHONPATH="$REPO" OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
[ -f third_party/IGNNK/IGNNK_train.py ] || { echo "third_party/IGNNK missing: git submodule update --init" >&2; exit 1; }

for G in $GRAPHS; do
  rm -rf "$WORK/code_$G" && mkdir -p "$WORK" && cp -r third_party/IGNNK "$WORK/code_$G"
  "$PY" scripts/largest/apply_ignnk_deviations.py "$WORK/code_$G" || { echo "deviation apply FAILED ($G)" >&2; FAILS=$((FAILS + 1)); exit 1; }
  mkdir -p "$WORK/runs_$G" "$EVAL/ignnk_pred_$G"
done

run_one() {                                            # (graph, alpha, seed) — write -> train -> extract
  local G=$1 A=$2 S=$3
  local TAG; TAG="$(tag "$A" "$S")"
  local RUN="$WORK/code_$G" DONE="$WORK/runs_$G" IN="$REPO/$EVAL/ignnk_input_$G/$TAG"
  local PRED="$REPO/$EVAL/ignnk_pred_$G/${TAG}.npz"
  [ -f "$DONE/${TAG}.done" ] && [ -f "$EVAL/preds/preds_ignnk_${G}_${TAG}.parquet" ] && { echo "skip ${G}_${TAG}"; return; }
  echo "=== $G $TAG  $(date -Is) ==="
  "$PY" -m syntofi.largest.ignnk_export --mode write --graph "$G" --tag "$TAG" --out "$IN" \
    --cells "$EVAL" --city "$CITY" --district "$CALTRANS" > "$DONE/${TAG}.log" 2>&1 \
    || { echo "write FAILED ${G}_${TAG}" >&2; return; }
  read -r TEST_FIRST N_TEST N_O N_M E_MAX < "$IN/params.txt"
  ( cd "$RUN" && PYTHONPATH="$RUN" "$PY" IGNNK_train.py "$DATASET" \
      --data_file "$IN/panel.npy" --dist_file "$IN/distance.csv" --test_file "$IN/test_node.npy" \
      --pred_file "$PRED" --test_first "$TEST_FIRST" --n_test "$N_TEST" \
      --n_o "$N_O" --n_m "$N_M" --E_maxvalue "$E_MAX" --seed "$S" \
      --max_iter "$MAX_ITER" --to_plot False ) >> "$DONE/${TAG}.log" 2>&1
  [ -f "$PRED" ] || { echo "TRAIN FAILED ${G}_${TAG}" >&2; tail -3 "$DONE/${TAG}.log" >&2; return; }
  "$PY" -m syntofi.largest.ignnk_export --mode extract --graph "$G" --tag "$TAG" --out "$PRED" --seed "$S" \
    --cells "$EVAL" --city "$CITY" >> "$DONE/${TAG}.log" 2>&1 \
    && echo 0 > "$DONE/${TAG}.done" || { echo "EXTRACT FAILED ${G}_${TAG}" >&2; }
}

for G in $GRAPHS; do for A in $ALPHAS; do for S in $SEEDS; do
  run_one "$G" "$A" "$S" &
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do wait -n; done
done; done; done
wait
for G in $GRAPHS; do for A in $ALPHAS; do for S in $SEEDS; do   # run_one runs in a subshell: count by done marker
  [ -f "$WORK/runs_$G/$(tag "$A" "$S").done" ] || FAILS=$((FAILS + 1))
done; done; done
echo "=== IGNNK $1 finished $(date -Is) ==="
[ "$FAILS" -eq 0 ] || { echo "$FAILS job(s) failed" >&2; exit 1; }
