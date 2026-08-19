#!/usr/bin/env bash
# =============================================================================
# run_fs2_R1.sh -- one cell of the T2.18 full-scale capacity-curve completion
# =============================================================================
# T2.18 fills two holes in the full-ontology evidence produced by T2.15/T2.19:
#
#   Gap 1  T2.15 measured the full-ontology matrix only at d in {32, 256}, and
#          the lorentz-vs-euclidean-twin effect REVERSES SIGN between them.
#          The crossover dimension cannot be located without d in {64, 128}.
#   Gap 2  T2.19's random-walk family (DeepWalk/node2vec + SGNS) was only ever
#          run at 5k. Whether it collapses from 5k to full the way the margin
#          family does is unknown, and it decides whether an untuned 2014
#          baseline beats the paper's structural branch at deployment scale.
#
# This runner is the union of `run_fullscale_R1.sh` (T2.15) and
# `run_rwalk_R1.sh` (T2.19): the T2.15 command lines, at subset_size 20000,
# with T2.19's `u_hyem.npy` swap for the random-walk family.
#
# ALIGNMENT / DISK
#   * Steps 01-03 are NOT rebuilt. The shared base of T2.15 is hard-linked in
#     from `data_R1/fullscale/_base/<ds>/20000_seed<S>/` -- a READ of that
#     read-only tree (hard-linking never writes to the source) which costs zero
#     disk and guarantees that every T2.18 cell sees the *identical* concept
#     set, splits, query sets and S-BioBERT text vectors as the T2.15 cells it
#     is compared against. Cells are therefore per-query paired with T2.15.
#   * `scripts/04_train_embeddings.py` is NOT modified (three agents share it).
#     A random-walk cell runs the unmodified 04 exactly as a margin cell does,
#     and `exp_basic/t219_train_rwalk.py` then swaps `u_hyem.npy`, keeping the
#     margin twin at `u_margin.npy`. Identical mechanism to T2.19.
#   * The random-walk word2vec `sample` (subsample=1e-3) and MAX_EXP (=6) stay
#     ENABLED -- they are RandomWalkConfig defaults and T2.19 established that
#     DO diverges to NaN without them (degree-771 hub, 4.9% of walk tokens).
#
# families: margin_lorentz | margin_euclid | rwalk
# protocols: full (edge_holdout=none) | inductive (node_test + --restrict_to_train)
#   edge_holdout is deliberately NOT run here: T2.15 showed it lies strictly
#   between the two, and the GPU budget is spent on the missing dimensions.
#
# Usage:
#   bash exp_basic/run_fs2_R1.sh <dataset> <family> <protocol> <dim> [seed] \
#        [device] [subset] [root]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DATASET=${1:?dataset (hpo|do)}
FAMILY=${2:?family (margin_lorentz|margin_euclid|rwalk)}
PROTOCOL=${3:?protocol (full|inductive)}
DIM=${4:?dim}
SEED=${5:-0}
DEVICE=${6:-cuda}
SUBSET=${7:-20000}
FS2_ROOT=${8:-data_R1/fs2}

# Pruning the HNSW .bin files after a cell finishes keeps the whole T2.18 tree
# ~10 GB smaller on a disk that is 96% full and shared with another agent. They
# are pure derived artefacts of step 07 and nothing downstream of 12 reads them.
PRUNE_INDEXES=${FS2_PRUNE_INDEXES:-1}

case "$FAMILY" in
  margin_lorentz) GEOMETRY=lorentz;   RWALK=0 ;;
  margin_euclid)  GEOMETRY=euclidean; RWALK=0 ;;
  rwalk)          GEOMETRY=euclidean; RWALK=1 ;;
  *) echo "ERROR: unknown family '$FAMILY'" >&2; exit 2 ;;
esac

case "$PROTOCOL" in
  full)      HOLDOUT=none;       RESTRICT="" ;;
  inductive) HOLDOUT=node_test;  RESTRICT="--restrict_to_train" ;;
  *) echo "ERROR: unknown protocol '$PROTOCOL' (full|inductive)" >&2; exit 2 ;;
esac

MODEL_NAME=pritamdeka/S-BioBERT-snli-multinli-stsb
NODE_TEXT_MODE=label_def_1syn

cd "${REPO_ROOT}"

CFG_DIR="${FS2_ROOT}/${FAMILY}_${DATASET}_${PROTOCOL}_d${DIM}_s${SEED}"
OWN_BASE="${FS2_ROOT}/_base"
T215_BASE="data_R1/fullscale/_base"

# ---- write-safety: T2.18 may write ONLY under data_R1/fs2 -------------------
for d in "$OWN_BASE" "$CFG_DIR"; do
  real="$(realpath -m "$d")"
  case "$real" in
    "$(realpath -m "${REPO_ROOT}/${FS2_ROOT}")"*) ;;
    *) echo "ERROR: T2.18 refuses to write outside ${FS2_ROOT} (got $real)." >&2; exit 2 ;;
  esac
done

SUB="${SUBSET}_seed${SEED}"
CFG_RUN="${CFG_DIR}/${DATASET}/${SUB}"
PY=python

# ---- 1. locate the shared base ---------------------------------------------
# Prefer T2.15's, so that T2.18 and T2.15 cells are query-for-query identical.
if [ -f "${T215_BASE}/${DATASET}/${SUB}/emb_nodes.npy" ]; then
  BASE_RUN="${T215_BASE}/${DATASET}/${SUB}"
  BASE_SRC="T2.15 (data_R1/fullscale/_base, hard-linked read-only)"
else
  BASE_RUN="${OWN_BASE}/${DATASET}/${SUB}"
  BASE_SRC="own (${OWN_BASE})"
  mkdir -p "${OWN_BASE}"
  exec 9>"${OWN_BASE}/.${DATASET}_${SEED}.lock"; flock 9
  if [ ! -f "${BASE_RUN}/emb_nodes.npy" ]; then
    echo "== building base for ${DATASET} seed ${SEED} in ${OWN_BASE} =="
    $PY scripts/01_build_subset.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" \
        --raw_path "data_R1/raw_pinned/$([ "$DATASET" = hpo ] && echo hp.obo || echo doid.obo)" \
        --out_dir "$OWN_BASE"
    $PY scripts/02_build_queries.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" \
        --data_dir "$OWN_BASE"
    $PY scripts/03_encode_text.py --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" \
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
echo " T2.18 fs2: ${DATASET} family=${FAMILY} proto=${PROTOCOL} d=${DIM} seed=${SEED}"
echo " geometry=${GEOMETRY} subset=${SUBSET} edge_holdout=${HOLDOUT} restrict='${RESTRICT}'"
echo " base: ${BASE_SRC}"
echo " cfg_dir: ${CFG_DIR}"
echo "=========================================="

mkdir -p "${CFG_RUN}"
for f in "${BASE_RUN}"/*; do
  b="$(basename "$f")"
  [ -d "$f" ] && continue
  ln -f "$f" "${CFG_RUN}/${b}"
done

# ---- 2. family- and protocol-dependent stages ------------------------------
# Step 04 is run IDENTICALLY for every family at a given (ds, proto, dim, seed)
# and geometry, so u_noR / z_euckg / gate_linear / adapter_euckg are shared.
run_step "04_train_embeddings" $PY scripts/04_train_embeddings.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --train_seed "$SEED" \
  --data_dir "$CFG_DIR" \
  --epochs 10 --dim "$DIM" --radius_budget 3.0 --lambda_text 0.0 \
  --geometry "$GEOMETRY" --edge_holdout "$HOLDOUT" --device "$DEVICE"

if [ "$RWALK" = 1 ]; then
  run_step "04b_train_rwalk" $PY exp_basic/t219_train_rwalk.py \
    --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --train_seed "$SEED" \
    --data_dir "$CFG_DIR" --dim "$DIM" --device "$DEVICE"
fi

run_step "05_train_adapters" $PY scripts/05_train_adapters.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --train_seed "$SEED" \
  --data_dir "$CFG_DIR" \
  --epochs 5 --adapter_type linear --geometry "$GEOMETRY" --device "$DEVICE"

run_step "06_train_gate" $PY scripts/06_train_gate.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --train_seed "$SEED" \
  --data_dir "$CFG_DIR" --epochs 5 --device "$DEVICE"

run_step "07_build_indexes" $PY scripts/07_build_indexes.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" $RESTRICT

run_step "12_rescore" $PY scripts/12_rescore_R1.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
  --out_dir "$CFG_DIR" --device "$DEVICE" --skip_cache

$PY - "$CFG_DIR" "$DATASET" "$SUBSET" "$SEED" "$DEVICE" "$DIM" "$FAMILY" \
     "$GEOMETRY" "$PROTOCOL" "$HOLDOUT" "$BASE_RUN" <<'PYEOF'
import json, sys, subprocess, datetime, pathlib
(cfg_dir, dataset, subset, seed, device, dim, family,
 geometry, protocol, holdout, base_run) = sys.argv[1:12]
steps, total = {}, 0.0
for line in open(pathlib.Path(cfg_dir) / ".timing.tsv"):
    name, dt = line.rstrip("\n").split("\t")
    steps[name] = round(float(dt), 3); total += float(dt)
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
except Exception:
    gpu = "unknown"
out = {"fs2_config": {"family": family, "geometry": geometry, "protocol": protocol,
                      "edge_holdout": holdout, "dim": int(dim),
                      "adapter_type": "linear", "lambda_text": 0.0,
                      "restrict_to_train": protocol == "inductive",
                      "base_run": base_run},
       "task": "T2.18",
       "dataset": dataset, "subset_size": int(subset), "seed": int(seed),
       "subset_seed": int(seed), "train_seed": int(seed), "device": device,
       "encoder": "pritamdeka/S-BioBERT-snli-multinli-stsb", "node_text_mode": "label_def_1syn",
       "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "gpu": gpu,
       "steps_seconds": steps, "total_seconds": round(total, 3),
       "train_seconds": round(steps.get("04_train_embeddings", 0.0)
                              + steps.get("04b_train_rwalk", 0.0)
                              + steps.get("05_train_adapters", 0.0), 3)}
pathlib.Path(cfg_dir, "timing.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out["steps_seconds"], indent=2))
PYEOF

rm -f "$TSV"

if [ "$PRUNE_INDEXES" = 1 ]; then
  rm -f "${CFG_RUN}"/indexes/*.bin
fi

echo "done: ${CFG_RUN}"
