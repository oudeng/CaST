#!/usr/bin/env bash
# =============================================================================
# run_gproto_R1.sh -- one (geometry x protocol) cell of tasks T2.13 / T2.14
# =============================================================================
# WHY THIS SCRIPT EXISTS
#
# T2.1 (run_geomctl_R1.sh) varied --geometry but only under the `full` (leaky)
# protocol. T2.2 (run_memtest_R1.sh) varied the protocol but only on the
# hyperbolic arm. The surviving headline of Block A -- "the full routed system
# still beats euclid_text by +0.163 / +0.170 under the strictest protocol" --
# therefore has NO GEOMETRY CONTROL. This script fills that cell by crossing the
# two flags, which are orthogonal in scripts/04 and scripts/07.
#
# It is deliberately a merge of the two runners rather than a new pipeline:
#   * from run_geomctl_R1.sh : --geometry passed to 04 AND 05 (05 must score
#     u_hyem with the same distance the coordinates were trained with).
#   * from run_memtest_R1.sh : --edge_holdout for 04 and --restrict_to_train
#     for 07.
# Everything else is the R0/T1.7 hyperparameter set, passed identically to both
# geometries, so `--geometry` and `--protocol` are the ONLY moving parts.
#
# ALIGNMENT CONTRACT (the thing that makes the control valid)
#
# The held-out edge set and the inductive node set are functions of splits.json
# + edges.csv + node2idx.json ONLY -- none of which depends on the geometry or
# on the training seed. Steps 01-03 are built once per (dataset, subset_seed)
# into a shared base and HARD-LINKED into every cell, so both geometry arms
# consume literally the same inodes. exp_basic/t213_verify_alignment.py checks
# this after the fact by hashing edge_holdout.json / edges_heldout.csv /
# edges_train.csv / index_allowed_nodes.npy across arms.
#
# SEEDS (task T2.14). Two seeds, reported separately:
#   subset_seed  seeds 01_build_subset.py's BFS sample -> changes WHICH
#                CONCEPTS EXIST, and names the run directory.
#   train_seed   seeds init / negative sampling / shuffling in 04, 05, 06 only.
# train_seed defaults to subset_seed, so `s0t0` reproduces the pre-T2.14 runs
# bit-for-bit.
#
# Usage:
#   bash exp_basic/run_gproto_R1.sh <dataset> <geometry> <protocol> <dim> \
#        [subset_seed] [train_seed] [device] [subset] [root]
#
# Example:
#   bash exp_basic/run_gproto_R1.sh hpo euclidean inductive 256 0 0 cuda
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DATASET=${1:?dataset (hpo|do)}
GEOMETRY=${2:?geometry (lorentz|euclidean)}
PROTOCOL=${3:?protocol (full|holdout|inductive)}
DIM=${4:?dim}
SSEED=${5:-0}
TSEED=${6:-$SSEED}
DEVICE=${7:-cuda}
SUBSET=${8:-5000}
GP_ROOT=${9:-data_R1/gproto}

BASE_DIR="${GP_ROOT}/_base"
CFG_DIR="${GP_ROOT}/${GEOMETRY}_${DATASET}_${PROTOCOL}_d${DIM}_s${SSEED}t${TSEED}"

case "$GEOMETRY" in
  lorentz|euclidean) ;;
  *) echo "ERROR: geometry must be lorentz or euclidean, got '$GEOMETRY'" >&2; exit 2 ;;
esac

case "$PROTOCOL" in
  full)      HOLDOUT=none;       RESTRICT="" ;;
  holdout)   HOLDOUT=child_test; RESTRICT="" ;;
  inductive) HOLDOUT=node_test;  RESTRICT="--restrict_to_train" ;;
  *) echo "ERROR: unknown protocol '$PROTOCOL'" >&2; exit 2 ;;
esac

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

SUB="${SUBSET}_seed${SSEED}"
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

# ---- 1. shared base (01-03), built once per (dataset, subset_seed) ----------
# Guarded by a lock so parallel cells cannot race on the same base.
mkdir -p "${BASE_DIR}"
exec 9>"${BASE_DIR}/.${DATASET}_${SSEED}.lock"
flock 9
if [ ! -f "${BASE_RUN}/emb_nodes.npy" ]; then
  echo "== building shared base for ${DATASET} subset_seed=${SSEED} in ${BASE_DIR} =="
  $PY scripts/01_build_subset.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" \
      --raw_path "data_R1/raw_pinned/$([ "$DATASET" = hpo ] && echo hp.obo || echo doid.obo)" \
      --out_dir "$BASE_DIR"
  $PY scripts/02_build_queries.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" \
      --data_dir "$BASE_DIR"
  $PY scripts/03_encode_text.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" \
      --data_dir "$BASE_DIR" --model_name "$MODEL_NAME" --node_text_mode "$NODE_TEXT_MODE" \
      --device "$DEVICE"
fi
flock -u 9
exec 9>&-

echo "=========================================="
echo " T2.13/T2.14 gproto: ${DATASET}  geometry=${GEOMETRY}  protocol=${PROTOCOL}  dim=${DIM}"
echo " subset_seed=${SSEED}  train_seed=${TSEED}"
echo " edge_holdout=${HOLDOUT}   index_restrict='${RESTRICT}'"
echo " cfg_dir: ${CFG_DIR}"
echo "=========================================="

mkdir -p "${CFG_RUN}"
for f in "${BASE_RUN}"/*; do
  b="$(basename "$f")"
  [ -d "$f" ] && continue
  ln -f "$f" "${CFG_RUN}/${b}"
done

# ---- 2. geometry- and protocol-dependent stages ----------------------------
run_step "04_train_embeddings" $PY scripts/04_train_embeddings.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" --train_seed "$TSEED" \
  --data_dir "$CFG_DIR" \
  --epochs 10 --dim "$DIM" --radius_budget 3.0 --lambda_text 0.0 \
  --edge_holdout "$HOLDOUT" --geometry "$GEOMETRY" --device "$DEVICE"

run_step "05_train_adapters" $PY scripts/05_train_adapters.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" --train_seed "$TSEED" \
  --data_dir "$CFG_DIR" \
  --epochs 5 --adapter_type linear --geometry "$GEOMETRY" --device "$DEVICE"

run_step "06_train_gate" $PY scripts/06_train_gate.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" --train_seed "$TSEED" \
  --data_dir "$CFG_DIR" --epochs 5 --device "$DEVICE"

run_step "07_build_indexes" $PY scripts/07_build_indexes.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" --data_dir "$CFG_DIR" $RESTRICT

run_step "12_rescore" $PY scripts/12_rescore_R1.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" --data_dir "$CFG_DIR" \
  --out_dir "$CFG_DIR" --device "$DEVICE" --skip_cache

$PY - "$CFG_DIR" "$DATASET" "$SUBSET" "$SSEED" "$TSEED" "$DEVICE" "$DIM" "$GEOMETRY" \
     "$PROTOCOL" "$HOLDOUT" <<'PYEOF'
import json, sys, subprocess, datetime, pathlib
(cfg_dir, dataset, subset, sseed, tseed, device, dim, geometry,
 protocol, holdout) = sys.argv[1:11]
steps, total = {}, 0.0
for line in open(pathlib.Path(cfg_dir) / ".timing.tsv"):
    name, dt = line.rstrip("\n").split("\t")
    steps[name] = round(float(dt), 3); total += float(dt)
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
except Exception:
    gpu = "unknown"
out = {"gproto_config": {"geometry": geometry, "protocol": protocol,
                         "edge_holdout": holdout, "dim": int(dim),
                         "adapter_type": "linear", "lambda_text": 0.0,
                         "restrict_to_train": protocol == "inductive"},
       "dataset": dataset, "subset_size": int(subset),
       "seed": int(sseed), "subset_seed": int(sseed), "train_seed": int(tseed),
       "device": device,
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
