#!/usr/bin/env bash
# =============================================================================
# run_geomctl_R1.sh -- one (geometry, dim, dataset) cell of the T2.1 control
# =============================================================================
# T2.1 asks whether the d=32 -> d=256 jump is about hyperbolic geometry or just
# about capacity. The control is a Euclidean *twin*: the same model with
# ||z_p - z_c||_2 in place of arcosh(-<y1,y2>_L) and NOTHING else changed. R0's
# euclid_kg is not a twin (no radial term, no radius budget, no radius penalty
# in its adapter), so it cannot answer the question.
#
# Same safety contract as run_probe_R1.sh: explicit dirs, refuses to touch the
# frozen data/processed, records timing.json. Steps 01-03 are dataset-only and
# are shared through BASE_DIR (default: the probe base, so T1.7 and T2.1 see
# byte-identical inputs), then hard-linked into each cell.
#
# Both geometries run the identical script with one flag flipped; --geometry
# lorentz must reproduce the T1.7 / R0 artifacts bit-for-bit (checked by
# exp_basic/t21_check_reproduction.sh).
#
# Usage:
#   bash exp_basic/run_geomctl_R1.sh <dataset> <geometry> <dim> [cfg_dir] \
#        [base_dir] [device] [subset] [seed]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DATASET=${1:?dataset}
GEOMETRY=${2:?geometry: lorentz|euclidean}
DIM=${3:?dim}
CFG_DIR=${4:-data_R1/geomctl/${GEOMETRY}_${DATASET}_dim${DIM}}
BASE_DIR=${5:-data_R1/probe/_base}
DEVICE=${6:-cuda}
SUBSET=${7:-5000}
SEED=${8:-0}

MODEL_NAME=pritamdeka/S-BioBERT-snli-multinli-stsb
NODE_TEXT_MODE=label_def_1syn   # reproduces R0's 5k artifacts bit-for-bit

case "$GEOMETRY" in
  lorentz|euclidean) ;;
  *) echo "ERROR: geometry must be lorentz or euclidean, got '$GEOMETRY'" >&2; exit 2 ;;
esac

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
echo " T2.1 geometry control: ${DATASET}  geometry=${GEOMETRY}  dim=${DIM}"
echo " cfg_dir: ${CFG_DIR}"
echo "=========================================="

mkdir -p "${CFG_RUN}"
for f in "${BASE_RUN}"/*; do
  b="$(basename "$f")"
  [ -d "$f" ] && continue
  ln -f "$f" "${CFG_RUN}/${b}"
done

# ---- 2. geometry-dependent stages -------------------------------------------
# Every hyperparameter below is the R0/T1.7 value and is passed identically for
# both geometries; --geometry is the only thing that differs between the two.
run_step "04_train_embeddings" $PY scripts/04_train_embeddings.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 10 --dim "$DIM" --radius_budget 3.0 --lambda_text 0.0 \
  --geometry "$GEOMETRY" --device "$DEVICE"

run_step "05_train_adapters" $PY scripts/05_train_adapters.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 5 --adapter_type linear --geometry "$GEOMETRY" --device "$DEVICE"

run_step "06_train_gate" $PY scripts/06_train_gate.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 5 --device "$DEVICE"

run_step "07_build_indexes" $PY scripts/07_build_indexes.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR"

run_step "12_rescore" $PY scripts/12_rescore_R1.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --out_dir "$CFG_DIR" --device "$DEVICE" --skip_cache

$PY - "$CFG_DIR" "$DATASET" "$SUBSET" "$SEED" "$DEVICE" "$DIM" "$GEOMETRY" <<'PYEOF'
import json, sys, subprocess, datetime, pathlib
cfg_dir, dataset, subset, seed, device, dim, geometry = sys.argv[1:8]
steps, total = {}, 0.0
for line in open(pathlib.Path(cfg_dir) / ".timing.tsv"):
    name, dt = line.rstrip("\n").split("\t")
    steps[name] = round(float(dt), 3); total += float(dt)
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
except Exception:
    gpu = "unknown"
out = {"geomctl_config": {"geometry": geometry, "dim": int(dim), "adapter_type": "linear",
                          "lambda_text": 0.0},
       "dataset": dataset, "subset_size": int(subset), "seed": int(seed), "device": device,
       "encoder": "pritamdeka/S-BioBERT-snli-multinli-stsb", "node_text_mode": "label_def_1syn",
       "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "gpu": gpu,
       "steps_seconds": steps, "total_seconds": round(total, 3),
       "train_seconds": round(steps.get("04_train_embeddings", 0.0)
                              + steps.get("05_train_adapters", 0.0), 3)}
pathlib.Path(cfg_dir, "timing.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out["steps_seconds"], indent=2))
PYEOF

rm -f "$TSV"
echo "done: ${CFG_RUN}"
