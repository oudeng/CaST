#!/usr/bin/env bash
# =============================================================================
# run_rwalk_matrix_R1.sh -- drive the whole T2.19 run matrix
# =============================================================================
# Stage 0  build the shared 01-03 base for every (dataset, subset_seed),
#          serially, so 03_encode_text.py never runs concurrently on the GPU.
# Stage 1  main matrix: family{margin_lorentz, margin_euclid, rwalk}
#                     x dataset{hpo, do} x protocol{full, inductive}
#                     x dim{32,64,128,256} x seed{0,1,2}   = 144 cells
#          (the TransE-style `euclid_kg` arm is produced INSIDE every cell by
#           the unmodified step 04, so it needs no cells of its own)
# Stage 2  robustness: family{rwalkraw} x dataset{2} x protocol{full}
#                     x dim{4} x seed{0}                   = 8 cells
#
# Seeds are matched (subset_seed = train_seed = s), i.e. each seed resamples
# BOTH the 5k concept subset and the training randomness -- the wider, more
# honest error bar. Queries are shared across families within a seed, so
# per-query paired tests between families are exact.
#
# Usage: bash exp_basic/run_rwalk_matrix_R1.sh [stage] [parallel]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

STAGE=${1:-all}
PAR=${2:-3}
RW_ROOT=data_R1/rwalk
LOG_DIR="${RW_ROOT}/_logs"
mkdir -p "${LOG_DIR}"

DATASETS=(hpo do)
FAMILIES=(${FAMILIES_OVERRIDE:-margin_lorentz margin_euclid rwalk})
PROTOS=(full inductive)
DIMS=(32 64 128 256)
SEEDS=(0 1 2)

run_cell () {  # ds family proto dim sseed tseed
  local ds=$1 f=$2 p=$3 d=$4 s=$5 t=$6
  local tag="${f}_${ds}_${p}_d${d}_s${s}t${t}"
  if [ -f "${RW_ROOT}/${tag}/timing.json" ]; then
    echo "[skip] ${tag}"; return 0
  fi
  bash exp_basic/run_rwalk_R1.sh "$ds" "$f" "$p" "$d" "$s" "$t" cuda 5000 "$RW_ROOT" \
    > "${LOG_DIR}/${tag}.log" 2>&1 \
    && echo "[ok  ] ${tag}" \
    || { echo "[FAIL] ${tag} -- see ${LOG_DIR}/${tag}.log"; return 1; }
}
export -f run_cell
export RW_ROOT LOG_DIR

if [ "$STAGE" = all ] || [ "$STAGE" = base ]; then
  echo "===== stage 0: shared bases ====="
  for ds in "${DATASETS[@]}"; do
    for s in "${SEEDS[@]}"; do
      if [ ! -f "${RW_ROOT}/_base/${ds}/5000_seed${s}/emb_nodes.npy" ]; then
        echo "-- base ${ds} seed${s}"
        run_cell "$ds" margin_lorentz full 32 "$s" "$s" || true
      fi
    done
  done
fi

JOBS="${LOG_DIR}/.jobs"

if [ "$STAGE" = all ] || [ "$STAGE" = main ]; then
  echo "===== stage 1: main matrix ====="
  : > "$JOBS"
  for ds in "${DATASETS[@]}"; do for f in "${FAMILIES[@]}"; do
    for p in "${PROTOS[@]}"; do for d in "${DIMS[@]}"; do
      for s in "${SEEDS[@]}"; do echo "$ds $f $p $d $s $s" >> "$JOBS"; done
    done; done; done; done
  wc -l < "$JOBS" | xargs echo "cells:"
  xargs -a "$JOBS" -n 6 -P "$PAR" bash -c 'run_cell "$@"' _ || echo "(some cells failed; see ${LOG_DIR})"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = raw ]; then
  echo "===== stage 2: rwalkraw / rwalkdir diagnostics ====="
  # rwalkraw  = no L2 normalisation (is the reported family helped by cosine?)
  # rwalkdir  = walks that follow is-a parent->child only (justifies the
  #             undirected choice empirically instead of by assertion)
  : > "$JOBS"
  for ds in "${DATASETS[@]}"; do for d in "${DIMS[@]}"; do
    echo "$ds rwalkraw full $d 0 0" >> "$JOBS"
    echo "$ds rwalkdir full $d 0 0" >> "$JOBS"
  done; done
  wc -l < "$JOBS" | xargs echo "cells:"
  xargs -a "$JOBS" -n 6 -P "$PAR" bash -c 'run_cell "$@"' _ || echo "(some cells failed; see ${LOG_DIR})"
fi

echo "===== matrix done ====="
ls -d ${RW_ROOT}/*/ 2>/dev/null | wc -l | xargs echo "cfg dirs:"
