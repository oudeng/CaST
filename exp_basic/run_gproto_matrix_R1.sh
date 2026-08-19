#!/usr/bin/env bash
# =============================================================================
# run_gproto_matrix_R1.sh -- drive the whole T2.13 / T2.14 run matrix
# =============================================================================
# Stage 0  pre-build the shared 01-03 base for every (dataset, subset_seed).
#          Done serially and up front so the per-cell flock never actually
#          contends and so 03_encode_text.py never runs concurrently on the GPU.
# Stage 1  T2.13: geometry{2} x protocol{3} x dim{4} x dataset{2}  at s0t0 = 48
# Stage 2  T2.14: the decisive cells (dim in {32,256}) over 9 seed configs:
#            subset-seed arm  (s,0) for s in 0..4   -> data varies
#            train-seed  arm  (0,t) for t in 0..4   -> data fixed
#          (0,0) is shared, so 24 + 8*24 = 216 cells, 24 of which stage 1 built.
#
# Usage: bash exp_basic/run_gproto_matrix_R1.sh [stage] [parallel]
#          stage    all | base | t213 | t214   (default all)
#          parallel number of concurrent cells  (default 3)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

STAGE=${1:-all}
PAR=${2:-3}
GP_ROOT=data_R1/gproto
LOG_DIR="${GP_ROOT}/_logs"
mkdir -p "${LOG_DIR}"

DATASETS=(hpo do)
GEOMS=(lorentz euclidean)
PROTOS=(full holdout inductive)
DIMS_FULL=(32 64 128 256)
DIMS_KEY=(32 256)
SEEDS=(0 1 2 3 4)

run_cell () {  # ds geom proto dim sseed tseed
  local ds=$1 g=$2 p=$3 d=$4 s=$5 t=$6
  local tag="${g}_${ds}_${p}_d${d}_s${s}t${t}"
  if [ -f "${GP_ROOT}/${tag}/timing.json" ]; then
    echo "[skip] ${tag}"; return 0
  fi
  bash exp_basic/run_gproto_R1.sh "$ds" "$g" "$p" "$d" "$s" "$t" cuda 5000 "$GP_ROOT" \
    > "${LOG_DIR}/${tag}.log" 2>&1 \
    && echo "[ok  ] ${tag}" \
    || { echo "[FAIL] ${tag} -- see ${LOG_DIR}/${tag}.log"; return 1; }
}
export -f run_cell
export GP_ROOT LOG_DIR

if [ "$STAGE" = all ] || [ "$STAGE" = base ]; then
  echo "===== stage 0: shared bases ====="
  for ds in "${DATASETS[@]}"; do
    for s in "${SEEDS[@]}"; do
      if [ ! -f "${GP_ROOT}/_base/${ds}/5000_seed${s}/emb_nodes.npy" ]; then
        echo "-- base ${ds} seed${s}"
        # cheapest cell that builds the base as a side effect
        run_cell "$ds" lorentz full 32 "$s" "$s" || true
      fi
    done
  done
fi

JOBS="${LOG_DIR}/.jobs"

if [ "$STAGE" = all ] || [ "$STAGE" = t213 ]; then
  echo "===== stage 1: T2.13 matrix ====="
  : > "$JOBS"
  for ds in "${DATASETS[@]}"; do for g in "${GEOMS[@]}"; do
    for p in "${PROTOS[@]}"; do for d in "${DIMS_FULL[@]}"; do
      echo "$ds $g $p $d 0 0" >> "$JOBS"
    done; done; done; done
  wc -l < "$JOBS" | xargs echo "cells:"
  xargs -a "$JOBS" -n 6 -P "$PAR" bash -c 'run_cell "$@"' _
fi

if [ "$STAGE" = all ] || [ "$STAGE" = t214 ]; then
  echo "===== stage 2: T2.14 matrix ====="
  : > "$JOBS"
  for ds in "${DATASETS[@]}"; do for g in "${GEOMS[@]}"; do
    for p in "${PROTOS[@]}"; do for d in "${DIMS_KEY[@]}"; do
      for s in "${SEEDS[@]}"; do echo "$ds $g $p $d $s 0" >> "$JOBS"; done
      for t in "${SEEDS[@]}"; do echo "$ds $g $p $d 0 $t" >> "$JOBS"; done
    done; done; done; done
  sort -u "$JOBS" -o "$JOBS"
  wc -l < "$JOBS" | xargs echo "cells:"
  xargs -a "$JOBS" -n 6 -P "$PAR" bash -c 'run_cell "$@"' _
fi

echo "===== matrix done ====="
ls -d ${GP_ROOT}/*/ | wc -l | xargs echo "cfg dirs:"
