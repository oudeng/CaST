#!/usr/bin/env bash
# =============================================================================
# run_probe_R1.sh -- one capacity-probe configuration (task T1.7)
# =============================================================================
# Same safety contract as run_pipeline_R1.sh (explicit data dir, refuses to
# touch the frozen data/processed, writes timing.json), with two differences:
#
#   1. Steps 01-03 (subset, queries, text encoding) do not depend on any probe
#      knob, and 03 alone costs ~15 s of the ~31 s pipeline. They are run ONCE
#      per dataset into a shared base directory and hard-linked into each
#      configuration directory, which also guarantees every probe sees byte-
#      identical inputs.
#   2. It exposes the three probe axes: --dim (a), --adapter_type (b) and
#      --lambda_text (c).
#
# Steps 08/09/10 are skipped: 12_rescore_R1.py recomputes the same retrieval
# with richer per-query records, which is what the stratified tables need.
#
# Usage:
#   bash exp_basic/run_probe_R1.sh <dataset> <base_dir> <cfg_dir> <dim> \
#        <adapter_type> <lambda_text> [device] [subset] [seed]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DATASET=${1:?dataset}
BASE_DIR=${2:?base_dir}
CFG_DIR=${3:?cfg_dir}
DIM=${4:-32}
ADAPTER=${5:-linear}
LAMBDA_TEXT=${6:-0.0}
DEVICE=${7:-cuda}
SUBSET=${8:-5000}
SEED=${9:-0}

MODEL_NAME=pritamdeka/S-BioBERT-snli-multinli-stsb
NODE_TEXT_MODE=label_def_1syn   # reproduces R0's 5k artifacts bit-for-bit

cd "${REPO_ROOT}"
for d in "$BASE_DIR" "$CFG_DIR"; do
  case "$(realpath -m "$d")" in
    "$(realpath -m "${REPO_ROOT}/data/processed")"*)
      echo "ERROR: refusing to write into the frozen R0 directory data/processed." >&2
      exit 2 ;;
  esac
done

SUB="${SUBSET}_seed${SEED}"
BASE_RUN="${BASE_DIR}/${DATASET}/${SUB}"
CFG_RUN="${CFG_DIR}/${DATASET}/${SUB}"
PY=python

: > "${CFG_DIR}.timing.tsv" 2>/dev/null || true
mkdir -p "${CFG_DIR}"
TSV="${CFG_DIR}/.timing.tsv"
: > "$TSV"

run_step () {
  local name="$1"; shift
  local t0 t1 dt
  t0=$(date +%s.%N); "$@"; t1=$(date +%s.%N)
  dt=$(echo "$t1 - $t0" | bc -l)
  printf '%s\t%.3f\n' "$name" "$dt" >> "$TSV"
  printf '   -> %s took %.3f s\n' "$name" "$dt"
}

# ---- 1. shared base (01-03), built once per dataset -------------------------
if [ ! -f "${BASE_RUN}/emb_nodes.npy" ]; then
  echo "== building shared base for ${DATASET} in ${BASE_DIR} =="
  mkdir -p "${BASE_DIR}"
  $PY scripts/01_build_subset.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" \
      --raw_path "data_R1/raw_pinned/$([ "$DATASET" = hpo ] && echo hp.obo || echo doid.obo)" \
      --out_dir "$BASE_DIR"
  $PY scripts/02_build_queries.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" \
      --data_dir "$BASE_DIR"
  $PY scripts/03_encode_text.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" \
      --data_dir "$BASE_DIR" --model_name "$MODEL_NAME" --node_text_mode "$NODE_TEXT_MODE" \
      --device "$DEVICE"
fi

echo "=========================================="
echo " T1.7 probe: ${DATASET}  dim=${DIM}  adapter=${ADAPTER}  lambda_text=${LAMBDA_TEXT}"
echo " cfg_dir: ${CFG_DIR}"
echo "=========================================="

mkdir -p "${CFG_RUN}"
# hard-link the base artifacts in (cheap, read-only in practice)
for f in "${BASE_RUN}"/*; do
  b="$(basename "$f")"
  [ -d "$f" ] && continue
  ln -f "$f" "${CFG_RUN}/${b}"
done

# ---- 2. probe-dependent stages ---------------------------------------------
run_step "04_train_embeddings" $PY scripts/04_train_embeddings.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 10 --dim "$DIM" --radius_budget 3.0 --lambda_text "$LAMBDA_TEXT" --device "$DEVICE"

run_step "05_train_adapters" $PY scripts/05_train_adapters.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 5 --adapter_type "$ADAPTER" --device "$DEVICE"

run_step "06_train_gate" $PY scripts/06_train_gate.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 5 --device "$DEVICE"

run_step "07_build_indexes" $PY scripts/07_build_indexes.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR"

run_step "12_rescore" $PY scripts/12_rescore_R1.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --out_dir "$CFG_DIR" --device "$DEVICE" --skip_cache

$PY - "$CFG_DIR" "$DATASET" "$SUBSET" "$SEED" "$DEVICE" "$DIM" "$ADAPTER" "$LAMBDA_TEXT" <<'PYEOF'
import json, sys, subprocess, datetime, pathlib
cfg_dir, dataset, subset, seed, device, dim, adapter, lam = sys.argv[1:9]
steps, total = {}, 0.0
for line in open(pathlib.Path(cfg_dir) / ".timing.tsv"):
    name, dt = line.rstrip("\n").split("\t")
    steps[name] = round(float(dt), 3); total += float(dt)
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
except Exception:
    gpu = "unknown"
out = {"probe_config": {"dim": int(dim), "adapter_type": adapter, "lambda_text": float(lam)},
       "dataset": dataset, "subset_size": int(subset), "seed": int(seed), "device": device,
       "encoder": "pritamdeka/S-BioBERT-snli-multinli-stsb", "node_text_mode": "label_def_1syn",
       "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "gpu": gpu,
       "steps_seconds": steps, "total_seconds": round(total, 3),
       # "training" = the stages a probe knob actually changes the cost of.
       "train_seconds": round(steps.get("04_train_embeddings", 0.0)
                              + steps.get("05_train_adapters", 0.0), 3)}
pathlib.Path(cfg_dir, "timing.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out["steps_seconds"], indent=2))
PYEOF

rm -f "$TSV"
echo "done: ${CFG_RUN}"
