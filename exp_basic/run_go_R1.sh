#!/usr/bin/env bash
# =============================================================================
# run_go_R1.sh -- one cell of the T2.24 Gene Ontology matrix
# =============================================================================
# A verbatim copy of run_fullscale_R1.sh's code path with two substitutions:
#   FS_ROOT   data_R1/fullscale -> data_R1/go
#   raw file  hp.obo / doid.obo -> go-basic.obo (pinned, md5 2505dfd5...)
# Everything else -- encoder, node_text_mode, hyperparameters, protocol
# semantics, the shared-base hard-link trick -- is identical, so GO cells are
# comparable to the HPO/DO cells of T2.15 line for line.
#
# GO is a FOREST: go-basic.obo has three roots (biological_process,
# molecular_function, cellular_component). Nothing in the pipeline assumes a
# single root -- find_roots/compute_min_depths/sample_subset_bfs all take a root
# LIST -- so all three namespaces are kept and the run is a 3-root forest.
# Verified before running: all 38,245 non-obsolete terms are reachable from the
# three roots, and only 2 of 57,824 is_a edges cross a namespace boundary.
#
# Scale: --subset_size 60000 > 38,245, so BFS exhausts the graph == full GO.
#
# Usage:
#   bash exp_basic/run_go_R1.sh <geometry> <protocol> <dim> <seed> [device] [subset]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DATASET=go
GEOMETRY=${1:?geometry (lorentz|euclidean)}
PROTOCOL=${2:?protocol (full|edge_holdout|inductive)}
DIM=${3:-32}
SEED=${4:-0}
DEVICE=${5:-cuda}
SUBSET=${6:-60000}

FS_ROOT="data_R1/go"
BASE_DIR="${FS_ROOT}/_base"
CFG_DIR="${FS_ROOT}/${DATASET}_${GEOMETRY}_${PROTOCOL}_d${DIM}_s${SEED}"

case "$GEOMETRY" in
  lorentz|euclidean) ;;
  *) echo "ERROR: geometry must be lorentz or euclidean, got '$GEOMETRY'" >&2; exit 2 ;;
esac

case "$PROTOCOL" in
  full)         HOLDOUT=none;       RESTRICT="" ;;
  edge_holdout) HOLDOUT=child_test; RESTRICT="" ;;
  inductive)    HOLDOUT=node_test;  RESTRICT="--restrict_to_train" ;;
  *) echo "ERROR: unknown protocol '$PROTOCOL'" >&2; exit 2 ;;
esac

MODEL_NAME=pritamdeka/S-BioBERT-snli-multinli-stsb
NODE_TEXT_MODE=label_def_1syn
RAW=data_R1/raw_pinned/go-basic.obo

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

# ---- 1. shared base (01-03), built once per seed -----------------------------
if [ ! -f "${BASE_RUN}/emb_nodes.npy" ]; then
  echo "== building shared base for ${DATASET} seed ${SEED} in ${BASE_DIR} =="
  mkdir -p "${BASE_DIR}"
  $PY scripts/01_build_subset.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" \
      --raw_path "$RAW" --out_dir "$BASE_DIR"
  $PY scripts/02_build_queries.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" \
      --data_dir "$BASE_DIR"
  $PY scripts/03_encode_text.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" \
      --data_dir "$BASE_DIR" --model_name "$MODEL_NAME" --node_text_mode "$NODE_TEXT_MODE" \
      --device "$DEVICE"
fi

echo "=========================================="
echo " T2.24 GO: geom=${GEOMETRY} proto=${PROTOCOL} d=${DIM} seed=${SEED}"
echo " subset=${SUBSET}  edge_holdout=${HOLDOUT}  index_restrict='${RESTRICT}'"
echo " cfg_dir: ${CFG_DIR}"
echo "=========================================="

mkdir -p "${CFG_RUN}"
for f in "${BASE_RUN}"/*; do
  b="$(basename "$f")"
  [ -d "$f" ] && continue
  ln -f "$f" "${CFG_RUN}/${b}"
done

# ---- 2. geometry- and protocol-dependent stages ------------------------------
run_step "04_train_embeddings" $PY scripts/04_train_embeddings.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 10 --dim "$DIM" --radius_budget 3.0 --lambda_text 0.0 \
  --geometry "$GEOMETRY" --edge_holdout "$HOLDOUT" --device "$DEVICE"

run_step "05_train_adapters" $PY scripts/05_train_adapters.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 5 --adapter_type linear --geometry "$GEOMETRY" --device "$DEVICE"

run_step "06_train_gate" $PY scripts/06_train_gate.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 5 --device "$DEVICE"

run_step "07_build_indexes" $PY scripts/07_build_indexes.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" $RESTRICT

run_step "12_rescore" $PY scripts/12_rescore_R1.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --out_dir "$CFG_DIR" --device "$DEVICE" --skip_cache

$PY - "$CFG_DIR" "$DATASET" "$SUBSET" "$SEED" "$DEVICE" "$DIM" "$GEOMETRY" "$PROTOCOL" "$HOLDOUT" <<'PYEOF'
import json, sys, subprocess, datetime, pathlib
cfg_dir, dataset, subset, seed, device, dim, geometry, protocol, holdout = sys.argv[1:10]
steps, total = {}, 0.0
for line in open(pathlib.Path(cfg_dir) / ".timing.tsv"):
    name, dt = line.rstrip("\n").split("\t")
    steps[name] = round(float(dt), 3); total += float(dt)
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
except Exception:
    gpu = "unknown"
out = {"fullscale_config": {"geometry": geometry, "protocol": protocol,
                            "edge_holdout": holdout, "dim": int(dim),
                            "adapter_type": "linear", "lambda_text": 0.0},
       "dataset": dataset, "subset_size": int(subset), "seed": int(seed), "device": device,
       "encoder": "pritamdeka/S-BioBERT-snli-multinli-stsb", "node_text_mode": "label_def_1syn",
       "ontology_release": "go-basic releases/2026-06-15 (md5 2505dfd5f7158c757252c53059fcf2e5)",
       "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "gpu": gpu,
       "steps_seconds": steps, "total_seconds": round(total, 3),
       "train_seconds": round(steps.get("04_train_embeddings", 0.0)
                              + steps.get("05_train_adapters", 0.0), 3)}
pathlib.Path(cfg_dir, "timing.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out["steps_seconds"], indent=2))
PYEOF

rm -f "$TSV"
echo "done: ${CFG_RUN}"
