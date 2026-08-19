#!/usr/bin/env bash
# =============================================================================
# run_fs2_matrix.sh -- drive the whole T2.18 matrix
# =============================================================================
# Run A (gap 1: the missing dimensions of the T2.15 geometry contrast)
#   family{margin_lorentz, margin_euclid} x dataset{hpo, do}
#   x protocol{full, inductive} x dim{64, 128} x seed{0,1,2}       = 48 cells
#   (d=32 and d=256 already exist in data_R1/fullscale, same base, same code.)
#
# Run B (gap 2: the random-walk family at full ontology scale)
#   family{rwalk} x dataset{hpo, do} x protocol{full, inductive}
#   x dim{32, 64, 128, 256} x seed{0,1,2}                          = 48 cells
#
# `edge_holdout` is deliberately skipped in both: T2.15 established that it
# lies strictly between `full` and `inductive` on every cell it measured, and
# the GPU budget is better spent on the missing dimensions.
#
# Seeds follow T2.15's convention exactly: subset_seed = train_seed = s in
# {0,1,2}, and the 01-03 base is hard-linked from T2.15's, so a T2.18 cell and
# the T2.15 cell it is compared against see the identical query set.
#
# Usage: bash exp_basic/run_fs2_matrix.sh [stage: all|A|B] [parallel]
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

STAGE=${1:-all}
PAR=${2:-3}
FS2_ROOT=data_R1/fs2
LOG_DIR="${FS2_ROOT}/_logs"
mkdir -p "${LOG_DIR}"

run_cell () {  # ds family proto dim seed
  local ds=$1 f=$2 p=$3 d=$4 s=$5
  local tag="${f}_${ds}_${p}_d${d}_s${s}"
  if [ -f "${FS2_ROOT}/${tag}/timing.json" ]; then
    echo "[skip] ${tag}"; return 0
  fi
  local t0=$SECONDS
  bash exp_basic/run_fs2_R1.sh "$ds" "$f" "$p" "$d" "$s" cuda 20000 "$FS2_ROOT" \
    > "${LOG_DIR}/${tag}.log" 2>&1 \
    && echo "[ok  ] ${tag}  ($((SECONDS - t0))s)" \
    || { echo "[FAIL] ${tag} -- see ${LOG_DIR}/${tag}.log"; return 1; }
}
export -f run_cell
export FS2_ROOT LOG_DIR

JOBS="${LOG_DIR}/.jobs"
: > "$JOBS"

if [ "$STAGE" = all ] || [ "$STAGE" = A ]; then
  for ds in hpo do; do for f in margin_lorentz margin_euclid; do
    for p in full inductive; do for d in 64 128; do
      for s in 0 1 2; do echo "$ds $f $p $d $s" >> "$JOBS"; done
    done; done; done; done
fi

if [ "$STAGE" = all ] || [ "$STAGE" = B ]; then
  for ds in hpo do; do for p in full inductive; do
    for d in 32 64 128 256; do
      for s in 0 1 2; do echo "$ds rwalk $p $d $s" >> "$JOBS"; done
    done; done; done
fi

wc -l < "$JOBS" | xargs echo "cells queued:"
xargs -a "$JOBS" -n 5 -P "$PAR" bash -c 'run_cell "$@"' _ \
  || echo "(some cells failed; see ${LOG_DIR})"

echo "===== matrix done $(date) ====="
ls -d ${FS2_ROOT}/*/ 2>/dev/null | grep -v '_logs\|_base' | wc -l | xargs echo "cfg dirs:"
find ${FS2_ROOT} -name timing.json | wc -l | xargs echo "finished cells:"
