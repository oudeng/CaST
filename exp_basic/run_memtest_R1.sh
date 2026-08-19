#!/usr/bin/env bash
# =============================================================================
# run_memtest_R1.sh -- one memorization-test configuration (task T2.2 b/c/d)
# =============================================================================
# Three supervision protocols, selected by <protocol>:
#
#   full        R0 / Phase-1 behaviour. L_hier sees the entire edges.csv, so
#               100.0% of test Q-H gold edges are training samples (T2.2a).
#               Retrieval target set = all nodes. TRANSDUCTIVE.
#   holdout     T2.2b. Every is-a edge whose CHILD is a test-split node is
#               removed from L_hier (rank AND radial term). Test nodes remain
#               in the graph and can still be the parent of a train node.
#               Retrieval target set unchanged (all nodes).
#   inductive   T2.2c. Every edge touching a test-split node is removed, i.e.
#               test concepts are absent from the training graph. The retrieval
#               target set is restricted to non-test nodes so a model can never
#               "answer" with a concept it never saw.
#
# The holdout is applied inside 04_train_embeddings.py, after edges.csv is read
# and before any loss, so u_hyem / u_noR / z_euckg all consume the SAME filtered
# edge array -- otherwise the geometry comparison would be meaningless.
#
# Same safety contract as run_probe_R1.sh: explicit dirs, refuses data/processed,
# steps 01-03 built once per dataset into a shared base and hard-linked in.
#
# Usage:
#   bash exp_basic/run_memtest_R1.sh <dataset> <protocol> <dim> [device] [subset] [seed]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DATASET=${1:?dataset (hpo|do)}
PROTOCOL=${2:?protocol (full|holdout|inductive)}
DIM=${3:-32}
DEVICE=${4:-cuda}
SUBSET=${5:-5000}
SEED=${6:-0}

MEM_ROOT="data_R1/memtest"
BASE_DIR="${MEM_ROOT}/_base"
CFG_DIR="${MEM_ROOT}/${DATASET}_${PROTOCOL}_d${DIM}"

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
echo " T2.2 memtest: ${DATASET}  protocol=${PROTOCOL}  dim=${DIM}"
echo " edge_holdout=${HOLDOUT}   index_restrict='${RESTRICT}'"
echo " cfg_dir: ${CFG_DIR}"
echo "=========================================="

mkdir -p "${CFG_RUN}"
for f in "${BASE_RUN}"/*; do
  b="$(basename "$f")"
  [ -d "$f" ] && continue
  ln -f "$f" "${CFG_RUN}/${b}"
done

# ---- 2. protocol-dependent stages ------------------------------------------
run_step "04_train_embeddings" $PY scripts/04_train_embeddings.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 10 --dim "$DIM" --radius_budget 3.0 --edge_holdout "$HOLDOUT" --device "$DEVICE"

run_step "05_train_adapters" $PY scripts/05_train_adapters.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 5 --adapter_type linear --device "$DEVICE"

run_step "06_train_gate" $PY scripts/06_train_gate.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --epochs 5 --device "$DEVICE"

run_step "07_build_indexes" $PY scripts/07_build_indexes.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" $RESTRICT

run_step "12_rescore" $PY scripts/12_rescore_R1.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --out_dir "$CFG_DIR" --device "$DEVICE" --skip_cache

$PY - "$CFG_DIR" "$DATASET" "$SUBSET" "$SEED" "$DEVICE" "$DIM" "$PROTOCOL" "$HOLDOUT" <<'PYEOF'
import json, sys, subprocess, datetime, pathlib
cfg_dir, dataset, subset, seed, device, dim, protocol, holdout = sys.argv[1:9]
steps, total = {}, 0.0
for line in open(pathlib.Path(cfg_dir) / ".timing.tsv"):
    name, dt = line.rstrip("\n").split("\t")
    steps[name] = round(float(dt), 3); total += float(dt)
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
except Exception:
    gpu = "unknown"
out = {"memtest_config": {"protocol": protocol, "edge_holdout": holdout, "dim": int(dim)},
       "dataset": dataset, "subset_size": int(subset), "seed": int(seed), "device": device,
       "encoder": "pritamdeka/S-BioBERT-snli-multinli-stsb", "node_text_mode": "label_def_1syn",
       "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "gpu": gpu,
       "steps_seconds": steps, "total_seconds": round(total, 3),
       "train_seconds": round(steps.get("04_train_embeddings", 0.0)
                              + steps.get("05_train_adapters", 0.0), 3)}
pathlib.Path(cfg_dir, "timing.json").write_text(json.dumps(out, indent=2))
PYEOF

rm -f "$TSV"
echo "done: ${CFG_RUN}"
