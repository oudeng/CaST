#!/usr/bin/env bash
# T2.15 driver: the full matrix, run serially.
#   dataset {hpo, do} x geometry {lorentz, euclidean} x
#   protocol {full, edge_holdout, inductive} x dim {32, 256} x seed {0,1,2}
# Bases (01-03) are built first, per (dataset, seed), so that the parallel-safe
# hard-link step in run_fullscale5k_R1.sh never races.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

LOG=data_R1/fullscale5k/_matrix.log
mkdir -p data_R1/fullscale5k
: > "$LOG"

for DS in do hpo; do
  for SEED in 0 1 2; do
    if [ ! -f "data_R1/fullscale5k/_base/${DS}/5000_seed${SEED}/emb_nodes.npy" ]; then
      echo "### base ${DS} seed${SEED}" | tee -a "$LOG"
      bash exp_basic/run_fullscale5k_R1.sh "$DS" lorentz full 32 "$SEED" cuda 5000 >>"$LOG" 2>&1 \
        || echo "!!! FAILED base ${DS} s${SEED}" | tee -a "$LOG"
    fi
  done
done

for DS in do hpo; do
  for SEED in 0 1 2; do
    for PROTO in inductive full edge_holdout; do
      for DIM in 32 256; do
        for GEOM in lorentz euclidean; do
          CFG="data_R1/fullscale5k/${DS}_${GEOM}_${PROTO}_d${DIM}_s${SEED}"
          if [ -f "${CFG}/timing.json" ]; then
            echo "### skip (done) ${CFG}" | tee -a "$LOG"; continue
          fi
          echo "### $(date +%H:%M:%S) ${DS} ${GEOM} ${PROTO} d${DIM} s${SEED}" | tee -a "$LOG"
          bash exp_basic/run_fullscale5k_R1.sh "$DS" "$GEOM" "$PROTO" "$DIM" "$SEED" cuda 5000 \
            >>"$LOG" 2>&1 || echo "!!! FAILED ${CFG}" | tee -a "$LOG"
        done
      done
    done
  done
done
echo "### ALL DONE $(date)" | tee -a "$LOG"
