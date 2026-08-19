#!/usr/bin/env bash
# T2.24 driver: the GO matrix, run serially.
#   geometry {lorentz, euclidean} x protocol {full, inductive} x
#   dim {32, 256} x seed {0,1,2}  = 24 cells
# Bases (01-03) are built first, per seed, so the hard-link step in
# run_go_R1.sh never races. edge_holdout is NOT run: T2.15 showed it lands
# strictly between `full` and `inductive` on every cell, and T2.18 already
# dropped it for the same reason.
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

LOG=data_R1/go/_matrix.log
mkdir -p data_R1/go
: > "$LOG"

for SEED in 0 1 2; do
  if [ ! -f "data_R1/go/_base/go/60000_seed${SEED}/emb_nodes.npy" ]; then
    echo "### base go seed${SEED}" | tee -a "$LOG"
    bash exp_basic/run_go_R1.sh lorentz full 32 "$SEED" cuda 60000 >>"$LOG" 2>&1 \
      || echo "!!! FAILED base go s${SEED}" | tee -a "$LOG"
  fi
done

for SEED in 0 1 2; do
  for PROTO in inductive full; do
    for DIM in 32 256; do
      for GEOM in lorentz euclidean; do
        CFG="data_R1/go/go_${GEOM}_${PROTO}_d${DIM}_s${SEED}"
        if [ -f "${CFG}/timing.json" ]; then
          echo "### skip (done) ${CFG}" | tee -a "$LOG"; continue
        fi
        echo "### $(date +%H:%M:%S) go ${GEOM} ${PROTO} d${DIM} s${SEED}" | tee -a "$LOG"
        bash exp_basic/run_go_R1.sh "$GEOM" "$PROTO" "$DIM" "$SEED" cuda 60000 \
          >>"$LOG" 2>&1 || echo "!!! FAILED ${CFG}" | tee -a "$LOG"
      done
    done
  done
done
echo "### ALL DONE $(date)" | tee -a "$LOG"
