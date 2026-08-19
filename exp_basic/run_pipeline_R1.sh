#!/usr/bin/env bash
# =============================================================================
# run_pipeline_R1.sh — full pipeline (01 -> 10) with an explicit data directory
# =============================================================================
# Differs from run_basic_pipeline.sh in three ways:
#   1. --data_dir is a required first-class argument. run_basic_pipeline.sh does
#      not expose it, so it always writes to data/processed, which now holds the
#      frozen R0 artifacts (see README_R1.md).
#   2. The text encoder is a parameter and defaults to S-BioBERT (decision D3),
#      not the all-MiniLM-L6-v2 default baked into 03_encode_text.py.
#   3. Every step's wall-clock is recorded to <data_dir>/timing.json. R0 left no
#      timing records at all because utils.timed() was never called.
#
# Usage:
#   bash exp_basic/run_pipeline_R1.sh <dataset> <subset_size> <seed> <device> <data_dir> [model_name]
#
# Example:
#   bash exp_basic/run_pipeline_R1.sh hpo 5000 0 cuda data_R1/smoke
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DATASET=${1:-hpo}
SUBSET_SIZE=${2:-5000}
SEED=${3:-0}
DEVICE=${4:-cuda}
DATA_DIR=${5:-}
MODEL_NAME=${6:-pritamdeka/S-BioBERT-snli-multinli-stsb}
# R0's 5k artifacts were produced with label_def_1syn (one synonym indexed per
# entity) via exp_ext2/run_qe_high_baseline.sh, not with 03_encode_text.py's
# label_def default. Verified: label_def_1syn reproduces R0 emb_nodes.npy
# bit-for-bit, label_def does not.
NODE_TEXT_MODE=${7:-label_def_1syn}

if [ -z "$DATA_DIR" ]; then
  echo "ERROR: data_dir is required (refusing to fall back to data/processed)." >&2
  echo "Usage: bash exp_basic/run_pipeline_R1.sh <dataset> <subset_size> <seed> <device> <data_dir> [model_name]" >&2
  exit 2
fi

case "$(cd "${REPO_ROOT}" && realpath -m "$DATA_DIR")" in
  "$(realpath -m "${REPO_ROOT}/data/processed")"*)
    echo "ERROR: refusing to write into the frozen R0 directory data/processed." >&2
    exit 2
    ;;
esac

cd "${REPO_ROOT}"
mkdir -p "${DATA_DIR}"
TIMING="${DATA_DIR}/timing.json"
RUN_ROOT="${DATA_DIR}/${DATASET}/${SUBSET_SIZE}_seed${SEED}"

echo "=========================================="
echo " HyEm R1 pipeline"
echo " dataset : $DATASET     subset: $SUBSET_SIZE     seed: $SEED"
echo " device  : $DEVICE"
echo " data_dir: $DATA_DIR"
echo " encoder : $MODEL_NAME"
echo " node txt: $NODE_TEXT_MODE"
echo "=========================================="

: > "${DATA_DIR}/.timing.tsv"

run_step () {
  local name="$1"; shift
  echo ""
  echo "== ${name} =="
  local t0 t1
  t0=$(date +%s.%N)
  "$@"
  t1=$(date +%s.%N)
  local dt
  dt=$(echo "$t1 - $t0" | bc -l)
  printf '%s\t%.3f\n' "$name" "$dt" >> "${DATA_DIR}/.timing.tsv"
  printf '   -> %s took %.3f s\n' "$name" "$dt"
}

PY=python

run_step "01_build_subset" $PY scripts/01_build_subset.py \
  --dataset "$DATASET" --subset_size "$SUBSET_SIZE" --seed "$SEED" \
  --raw_path "data_R1/raw_pinned/$([ "$DATASET" = hpo ] && echo hp.obo || echo doid.obo)" \
  --out_dir "$DATA_DIR"

run_step "02_build_queries" $PY scripts/02_build_queries.py \
  --dataset "$DATASET" --subset_size "$SUBSET_SIZE" --seed "$SEED" --data_dir "$DATA_DIR"

run_step "03_encode_text" $PY scripts/03_encode_text.py \
  --dataset "$DATASET" --subset_size "$SUBSET_SIZE" --seed "$SEED" --data_dir "$DATA_DIR" \
  --model_name "$MODEL_NAME" --node_text_mode "$NODE_TEXT_MODE" --device "$DEVICE"

run_step "04_train_embeddings" $PY scripts/04_train_embeddings.py \
  --dataset "$DATASET" --subset_size "$SUBSET_SIZE" --seed "$SEED" --data_dir "$DATA_DIR" \
  --epochs 10 --dim 32 --radius_budget 3.0 --device "$DEVICE"

run_step "05_train_adapters" $PY scripts/05_train_adapters.py \
  --dataset "$DATASET" --subset_size "$SUBSET_SIZE" --seed "$SEED" --data_dir "$DATA_DIR" \
  --epochs 5 --device "$DEVICE"

run_step "06_train_gate" $PY scripts/06_train_gate.py \
  --dataset "$DATASET" --subset_size "$SUBSET_SIZE" --seed "$SEED" --data_dir "$DATA_DIR" \
  --epochs 5 --device "$DEVICE"

run_step "07_build_indexes" $PY scripts/07_build_indexes.py \
  --dataset "$DATASET" --subset_size "$SUBSET_SIZE" --seed "$SEED" --data_dir "$DATA_DIR"

run_step "08_eval_retrieval" $PY scripts/08_eval_retrieval.py \
  --dataset "$DATASET" --subset_size "$SUBSET_SIZE" --seed "$SEED" --data_dir "$DATA_DIR" \
  --k 10 --L_h 200 --L_e 200 --device "$DEVICE"

run_step "09_indexability_test" $PY scripts/09_indexability_test.py \
  --dataset "$DATASET" --subset_size "$SUBSET_SIZE" --seed "$SEED" --data_dir "$DATA_DIR" \
  --device "$DEVICE"

run_step "10_efficiency_benchmark" $PY scripts/10_efficiency_benchmark.py \
  --dataset "$DATASET" --subset_size "$SUBSET_SIZE" --seed "$SEED" --data_dir "$DATA_DIR"

$PY - "$DATA_DIR" "$DATASET" "$SUBSET_SIZE" "$SEED" "$DEVICE" "$MODEL_NAME" "$NODE_TEXT_MODE" <<'PYEOF'
import json, sys, subprocess, datetime, pathlib
data_dir, dataset, subset, seed, device, model, node_text_mode = sys.argv[1:8]
steps = {}
total = 0.0
for line in open(pathlib.Path(data_dir) / ".timing.tsv"):
    name, dt = line.rstrip("\n").split("\t")
    steps[name] = round(float(dt), 3)
    total += float(dt)
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True).strip()
except Exception:
    gpu = "unknown"
out = {
    "dataset": dataset, "subset_size": int(subset), "seed": int(seed),
    "device": device, "encoder": model, "node_text_mode": node_text_mode,
    "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "gpu": gpu,
    "steps_seconds": steps,
    "total_seconds": round(total, 3),
}
p = pathlib.Path(data_dir) / "timing.json"
p.write_text(json.dumps(out, indent=2))
print("\n=== timing ===")
for k, v in steps.items():
    print(f"  {k:26s} {v:8.2f} s")
print(f"  {'TOTAL':26s} {total:8.2f} s")
print(f"written to {p}")
PYEOF

rm -f "${DATA_DIR}/.timing.tsv"

echo ""
echo "=========================================="
echo " done. results: ${RUN_ROOT}/results/"
echo "=========================================="
