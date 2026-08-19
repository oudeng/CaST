#!/usr/bin/env bash
# =============================================================================
# run_fullscale_R1.sh -- one cell of the T2.15 full-ontology matrix
# =============================================================================
# Combines the two 5k runners:
#   run_geomctl_R1.sh  gave (geometry, dim)          with protocol == full
#   run_memtest_R1.sh  gave (protocol, dim)          with geometry == lorentz
# T2.15 needs the product, at full ontology scale, over 3 seeds, all under a
# single text encoder (S-BioBERT). Phase-0 finding H-7: R0's "20k" artifacts
# were all-MiniLM-L6-v2 (384d) while the 5k ones were S-BioBERT (768d), so no
# cross-scale comparison in this project has ever been valid. This runner is
# what makes it valid.
#
# Scale fact (verified Phase 0): BFS exhausts the graph before reaching 20000,
# so --subset_size 20000 == the complete ontology (HPO 19408 nodes / DO 12001).
#
# Protocols (identical semantics to run_memtest_R1.sh):
#   full          edge_holdout=none        index = all nodes         TRANSDUCTIVE
#   edge_holdout  edge_holdout=child_test  index = all nodes
#   inductive     edge_holdout=node_test   index = train nodes only
#
# Same safety contract as the other R1 runners: explicit dirs, refuses to write
# into the frozen data/processed, steps 01-03 built once per (dataset, seed)
# into a shared base and hard-linked into each cell.
#
# Usage:
#   bash exp_basic/run_fullscale_R1.sh <dataset> <geometry> <protocol> <dim> <seed> [device] [subset]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DATASET=${1:?dataset (hpo|do)}
GEOMETRY=${2:?geometry (lorentz|euclidean)}
PROTOCOL=${3:?protocol (full|edge_holdout|inductive)}
DIM=${4:-32}
SEED=${5:-0}
DEVICE=${6:-cuda}
SUBSET=${7:-20000}

FS_ROOT="data_R1/fullscale"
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

# ---- 1. shared base (01-03), built once per (dataset, seed) ------------------
# The BFS node set is seed-invariant at full scale (the graph is exhausted), but
# splits.json / queries_*.jsonl are seed-dependent, so the base is per-seed.
if [ ! -f "${BASE_RUN}/emb_nodes.npy" ]; then
  echo "== building shared base for ${DATASET} seed ${SEED} in ${BASE_DIR} =="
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
echo " T2.15 fullscale: ${DATASET} geom=${GEOMETRY} proto=${PROTOCOL} d=${DIM} seed=${SEED}"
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
# Hyperparameters are the R0/T1.7 values, passed identically for every cell;
# --geometry and --edge_holdout are the only things that vary.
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
       "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "gpu": gpu,
       "steps_seconds": steps, "total_seconds": round(total, 3),
       "train_seconds": round(steps.get("04_train_embeddings", 0.0)
                              + steps.get("05_train_adapters", 0.0), 3)}
pathlib.Path(cfg_dir, "timing.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out["steps_seconds"], indent=2))
PYEOF

rm -f "$TSV"
echo "done: ${CFG_RUN}"
