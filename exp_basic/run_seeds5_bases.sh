#!/usr/bin/env bash
# =============================================================================
# run_seeds5_bases.sh -- build the 01-03 bases T2.5.4 / T2.5.5 need
# =============================================================================
# Steps 01-03 depend on the SUBSET seed only (they know nothing about geometry,
# protocol, dim or train_seed), so they are built once per
# (dataset, subset_size, subset_seed) and hard-linked into every cell.
#
# Bases that already exist elsewhere are NOT rebuilt -- the cell runner picks
# them up read-only from data_R1/fullscale/_base (hpo|do @20000),
# data_R1/fullscale5k/_base (hpo|do @5000) and data_R1/go/_base (go @60000),
# which is also what keeps the new cells per-query paired with T2.15 / T2.24.
#
# What is missing and therefore built here:
#   data_R1/seeds5/_base : hpo|do @20000 seeds 3,4   (T2.5.4 top-up to 5 seeds)
#                          go       @60000 seeds 3,4
#   data_R1/gocap/_base  : go        @5000 seeds 0,1,2 (T2.5.5's 5k GO point)
#
# DEVICE. 03_encode_text (S-BioBERT over ~88k texts per HPO base) is the one
# stage that would normally want the GPU, but with four other CUDA contexts
# resident on this shared A6000 it did not complete a single batch of 304 in
# twelve minutes. On 16 CPU threads the same encoder runs at 194 texts/s, i.e.
# ~7.5 min for an HPO base. So this runs on the CPU too, by default.
#
# LOCKING. Each base is built under the SAME flock file and path that
# run_seeds5_R1.sh uses for its own fallback base build, so the matrix driver
# can be launched at the same time as this script: a cell that needs a base
# still being built blocks on the lock instead of racing it.
#
# Usage: bash exp_basic/run_seeds5_bases.sh [device] [threads]
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DEVICE=${1:-cpu}
THREADS=${2:-16}
MODEL_NAME=pritamdeka/S-BioBERT-snli-multinli-stsb
NODE_TEXT_MODE=label_def_1syn
PY=python
# The encoder is cached locally (decision D3); going offline stops HF from
# stalling on a network round trip before every load.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS

raw_of () {
  case "$1" in
    hpo) echo data_R1/raw_pinned/hp.obo ;;
    do)  echo data_R1/raw_pinned/doid.obo ;;
    go)  echo data_R1/raw_pinned/go-basic.obo ;;
  esac
}

build () {
  local ds="$1" subset="$2" seed="$3" out="$4"
  local run="${out}/${ds}/${subset}_seed${seed}"
  mkdir -p "$out"
  (
    exec 9>"${out}/.${ds}_${subset}_${seed}.lock"; flock 9
    if [ -f "${run}/emb_nodes.npy" ]; then
      echo "### skip (exists) ${run}"; exit 0
    fi
    echo "### $(date +%H:%M:%S) base ${ds} subset=${subset} subset_seed=${seed} -> ${out}"
    $PY scripts/01_build_subset.py --dataset "$ds" --subset_size "$subset" --seed "$seed" \
        --raw_path "$(raw_of "$ds")" --out_dir "$out" || exit 1
    $PY scripts/02_build_queries.py --dataset "$ds" --subset_size "$subset" --seed "$seed" \
        --data_dir "$out" || exit 1
    $PY scripts/03_encode_text.py --dataset "$ds" --subset_size "$subset" --seed "$seed" \
        --data_dir "$out" --model_name "$MODEL_NAME" --node_text_mode "$NODE_TEXT_MODE" \
        --device "$DEVICE" || exit 1
  )
}

mkdir -p data_R1/seeds5 data_R1/gocap
LOG=data_R1/seeds5/_bases.log
exec > >(tee -a "$LOG") 2>&1

for SEED in 3 4; do
  for DS in hpo do; do build "$DS" 20000 "$SEED" data_R1/seeds5/_base; done
  build go 60000 "$SEED" data_R1/seeds5/_base
done

for SEED in 0 1 2; do
  build go 5000 "$SEED" data_R1/gocap/_base
done

echo "### BASES DONE $(date)"
