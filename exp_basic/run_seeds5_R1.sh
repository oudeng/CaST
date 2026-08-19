#!/usr/bin/env bash
# =============================================================================
# run_seeds5_R1.sh -- one cell of T2.5.4 (5-seed top-up) / T2.5.5 (GO capacity)
# =============================================================================
# WHY THIS SCRIPT EXISTS
#
# T2.15 (run_fullscale_R1.sh) and T2.24 (run_go_R1.sh) each ran 3 seeds with
# subset_seed == train_seed, so the two seed sources are CONFOUNDED. Phase 2's
# T2.14 showed they must be separated: HPO's variance is train-seed dominated
# (77%), DO's is subset-seed dominated (94%, and 94% of THAT is one collapsed
# cell). T2.5.4 tops the full-ontology evidence up to 5 seeds AND splits the two
# sources, so it needs a runner that takes them independently.
#
# It is deliberately the union of three existing runners rather than a new
# pipeline:
#   * from run_fullscale_R1.sh / run_go_R1.sh : the exact command lines,
#     hyperparameters, encoder and protocol semantics.
#   * from run_gproto_R1.sh                   : --train_seed threaded into
#     04 / 05 / 06, and the sXtY cell naming.
#   * from run_fs2_R1.sh                      : the shared base is HARD-LINKED
#     in from the task that first built it (a read of a read-only tree; linking
#     never writes to the source), so every cell here is per-query paired with
#     the T2.15 / T2.24 cells it is compared against, and index pruning.
#
# SEEDS
#   subset_seed  seeds 01_build_subset.py's BFS sample -> WHICH CONCEPTS EXIST,
#                hence graph, splits, held-out edges and queries. Names the run
#                directory (${SUBSET}_seed${SSEED}), so the base is per-subset-seed.
#   train_seed   seeds init / negative sampling / batch shuffling in 04, 05, 06
#                only. The data are byte-identical across a train arm.
#   train_seed defaults to subset_seed, so sXtX reproduces the pre-existing runs.
#
#   NOTE at full ontology scale the BFS exhausts the graph, so the NODE SET is
#   seed-invariant; subset_seed still changes splits.json and the query sets,
#   which is what the "is your result specific to this slice?" question is about.
#
# BASE REUSE (this is what makes the cells comparable)
#   (dataset, subset, subset_seed)      -> base tree
#   hpo|do, 20000                       -> data_R1/fullscale/_base    (T2.15)
#   hpo|do,  5000                       -> data_R1/fullscale5k/_base  (T2.15-5k)
#   go,     60000                       -> data_R1/go/_base           (T2.24)
#   anything else / missing             -> ${ROOT}/_base, built here
#
# Usage:
#   bash exp_basic/run_seeds5_R1.sh <dataset> <geometry> <protocol> <dim> \
#        [subset_seed] [train_seed] [device] [subset] [root]
# Example:
#   bash exp_basic/run_seeds5_R1.sh hpo lorentz inductive 256 3 0 cuda 20000 \
#        data_R1/seeds5
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0
# The encoder is cached locally (decision D3); going offline stops HF from
# stalling on a network round trip before every load.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

DATASET=${1:?dataset (hpo|do|go)}
GEOMETRY=${2:?geometry (lorentz|euclidean)}
PROTOCOL=${3:?protocol (full|edge_holdout|inductive)}
DIM=${4:?dim}
SSEED=${5:-0}
TSEED=${6:-$SSEED}
DEVICE=${7:-cuda}
SUBSET=${8:-20000}
ROOT=${9:-data_R1/seeds5}

# Indexes are pure derived artefacts of step 07; nothing downstream of 12 reads
# them and the disk is 94% full. Pruned by default, as in run_fs2_R1.sh.
PRUNE_INDEXES=${SEEDS5_PRUNE_INDEXES:-1}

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

case "$DATASET" in
  hpo) RAW=data_R1/raw_pinned/hp.obo ;;
  do)  RAW=data_R1/raw_pinned/doid.obo ;;
  go)  RAW=data_R1/raw_pinned/go-basic.obo ;;
  *) echo "ERROR: unknown dataset '$DATASET'" >&2; exit 2 ;;
esac

MODEL_NAME=pritamdeka/S-BioBERT-snli-multinli-stsb
NODE_TEXT_MODE=label_def_1syn

cd "${REPO_ROOT}"

# The subset size is part of the cell name. T2.5.5 runs GO at BOTH 5000 and
# 60000 with the same (geometry, protocol, dim, seed); without n${SUBSET} the two
# share a cfg directory, timing.json is overwritten and the driver's
# already-done check silently skips the second one.
CFG_DIR="${ROOT}/${DATASET}_n${SUBSET}_${GEOMETRY}_${PROTOCOL}_d${DIM}_s${SSEED}t${TSEED}"
OWN_BASE="${ROOT}/_base"

# ---- write-safety: this task may write ONLY under $ROOT ---------------------
for d in "$OWN_BASE" "$CFG_DIR"; do
  real="$(realpath -m "$d")"
  case "$real" in
    "$(realpath -m "${REPO_ROOT}/${ROOT}")"*) ;;
    *) echo "ERROR: refusing to write outside ${ROOT} (got $real)." >&2; exit 2 ;;
  esac
done
case "$(realpath -m "${REPO_ROOT}/${ROOT}")" in
  "$(realpath -m "${REPO_ROOT}/data/processed")"*)
    echo "ERROR: refusing to write into the frozen R0 directory data/processed." >&2; exit 2 ;;
esac

SUB="${SUBSET}_seed${SSEED}"
CFG_RUN="${CFG_DIR}/${DATASET}/${SUB}"
PY=python

# ---- 1. locate (or build) the shared base ----------------------------------
BASE_RUN=""
BASE_SRC=""
# A base counts as complete only when 03_encode_text's LAST array is on disk.
# emb_nodes.npy is written first, so testing for it accepts a base that is still
# being encoded: T2.5.5 lost one cell that way (hard-linked a half-written base,
# then 05_train_adapters died on a missing emb_queries_train.npy).
base_ready () { [ -f "$1/emb_nodes.npy" ] && [ -f "$1/emb_queries_test.npy" ]; }
try_base () {
  local tree="$1" tag="$2"
  if [ -z "$BASE_RUN" ] && base_ready "${tree}/${DATASET}/${SUB}"; then
    BASE_RUN="${tree}/${DATASET}/${SUB}"
    BASE_SRC="${tag} (${tree}, hard-linked read-only)"
  fi
}
if [ "$DATASET" = go ]; then
  [ "$SUBSET" = 60000 ] && try_base "data_R1/go/_base" "T2.24"
else
  [ "$SUBSET" = 20000 ] && try_base "data_R1/fullscale/_base"   "T2.15"
  [ "$SUBSET" = 5000  ] && try_base "data_R1/fullscale5k/_base" "T2.15-5k"
fi
try_base "$OWN_BASE" "own"

if [ -z "$BASE_RUN" ]; then
  BASE_RUN="${OWN_BASE}/${DATASET}/${SUB}"
  BASE_SRC="own (${OWN_BASE}, built here)"
  mkdir -p "${OWN_BASE}"
  exec 9>"${OWN_BASE}/.${DATASET}_${SUBSET}_${SSEED}.lock"; flock 9
  if ! base_ready "${BASE_RUN}"; then
    echo "== building base for ${DATASET} subset=${SUBSET} subset_seed=${SSEED} in ${OWN_BASE} =="
    $PY scripts/01_build_subset.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" \
        --raw_path "$RAW" --out_dir "$OWN_BASE"
    $PY scripts/02_build_queries.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" \
        --data_dir "$OWN_BASE"
    $PY scripts/03_encode_text.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" \
        --data_dir "$OWN_BASE" --model_name "$MODEL_NAME" --node_text_mode "$NODE_TEXT_MODE" \
        --device "$DEVICE"
  fi
  flock -u 9; exec 9>&-
fi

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

echo "=========================================="
echo " ${DATASET} geom=${GEOMETRY} proto=${PROTOCOL} d=${DIM}"
echo " subset_seed=${SSEED} train_seed=${TSEED} subset=${SUBSET}"
echo " edge_holdout=${HOLDOUT} index_restrict='${RESTRICT}'"
echo " base: ${BASE_SRC}"
echo " cfg_dir: ${CFG_DIR}"
echo "=========================================="

mkdir -p "${CFG_RUN}"
for f in "${BASE_RUN}"/*; do
  b="$(basename "$f")"
  [ -d "$f" ] && continue
  ln -f "$f" "${CFG_RUN}/${b}"
done

# ---- 2. geometry-, protocol- and train-seed-dependent stages ----------------
run_step "04_train_embeddings" $PY scripts/04_train_embeddings.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" --train_seed "$TSEED" \
  --data_dir "$CFG_DIR" \
  --epochs 10 --dim "$DIM" --radius_budget 3.0 --lambda_text 0.0 \
  --geometry "$GEOMETRY" --edge_holdout "$HOLDOUT" --device "$DEVICE"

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

$PY - "$CFG_DIR" "$DATASET" "$SUBSET" "$SSEED" "$TSEED" "$DEVICE" "$DIM" \
     "$GEOMETRY" "$PROTOCOL" "$HOLDOUT" "$BASE_RUN" "$ROOT" <<'PYEOF'
import json, sys, subprocess, datetime, pathlib
(cfg_dir, dataset, subset, sseed, tseed, device, dim,
 geometry, protocol, holdout, base_run, root) = sys.argv[1:13]
steps, total = {}, 0.0
for line in open(pathlib.Path(cfg_dir) / ".timing.tsv"):
    name, dt = line.rstrip("\n").split("\t")
    steps[name] = round(float(dt), 3); total += float(dt)
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
except Exception:
    gpu = "unknown"
out = {"seeds5_config": {"geometry": geometry, "protocol": protocol,
                         "edge_holdout": holdout, "dim": int(dim),
                         "adapter_type": "linear", "lambda_text": 0.0,
                         "restrict_to_train": protocol == "inductive",
                         "base_run": base_run, "root": root},
       "task": "T2.5.4/T2.5.5",
       "dataset": dataset, "subset_size": int(subset),
       "seed": int(sseed), "subset_seed": int(sseed), "train_seed": int(tseed),
       "device": device,
       "encoder": "pritamdeka/S-BioBERT-snli-multinli-stsb",
       "node_text_mode": "label_def_1syn",
       "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
       "gpu": gpu, "steps_seconds": steps, "total_seconds": round(total, 3),
       "train_seconds": round(steps.get("04_train_embeddings", 0.0)
                              + steps.get("05_train_adapters", 0.0), 3)}
pathlib.Path(cfg_dir, "timing.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out["steps_seconds"], indent=2))
PYEOF

rm -f "$TSV"

if [ "$PRUNE_INDEXES" = 1 ]; then
  rm -f "${CFG_RUN}"/indexes/*.bin
fi

echo "done: ${CFG_RUN}"
