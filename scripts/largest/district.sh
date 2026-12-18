# Sourced by the LargeST launchers: repo root and per-district paths for DISTRICT=sd|gba.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$REPO/.venv/bin/python"
case "${1:-}" in
  sd)  CITY=san_diego_2019_pems; CALTRANS=11; EVAL=data/runs/largest_sd ;;
  gba) CITY=bay_area_2019_pems;  CALTRANS=4;  EVAL=data/runs/largest_gba ;;
  *)   echo "usage: $0 sd|gba" >&2; exit 2 ;;
esac
#: the paper's cells: KITS miss rates (alpha) and mask seeds
ALPHAS="${ALPHAS:-0.25 0.5 0.75 0.9}"   # override to run a subset, e.g. ALPHAS=0.5 SEEDS=1
SEEDS="${SEEDS:-1 2 3}"
tag() { echo "a$(echo "$1" | tr -d .)_s$2"; }     # 0.25 1 -> a025_s1

# KITS's stack (torch 1.8.1 / cu10.2) lives in its own conda env; both must be named, never guessed.
kits_env() {
  : "${CONDA_SH:?set CONDA_SH to your conda.sh (<conda root>/etc/profile.d/conda.sh)}"
  : "${KITS_ENV:?set KITS_ENV to the conda env with the KITS requirements}"
  KITS="$REPO/third_party/KITS"
  [ -f "$KITS/config/kits/pems07_point_bs4_accum4.yaml" ] \
    || { echo "KITS not prepared: see scripts/largest/kits/README.md" >&2; exit 1; }
  set +u                                         # conda's activate hooks read unset variables
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate "$KITS_ENV"
  set -u
}
