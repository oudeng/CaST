#!/usr/bin/env bash
# =============================================================================
# run_rwalk_R1.sh -- one (family x protocol x dim x seed) cell of task T2.19
# =============================================================================
# T2.19 adds a THIRD structural-embedding family -- random walks + skip-gram --
# next to the margin-ranking twin (T2.1, both geometries) and R0's TransE-style
# `euclid_kg`. Reviewer 1 comment 13 asked for OWL2Vec*; decision D10 replaces
# it with this family, whose objective is completely different from the other
# two (window co-occurrence over walks, not a per-edge margin).
#
# ALIGNMENT CONTRACT -- the thing that makes the control valid
#
# Every family runs the SAME pipeline. `scripts/04_train_embeddings.py` is not
# modified at all: a random-walk cell runs it exactly as a margin cell does and
# then `t219_train_rwalk.py` swaps `u_hyem.npy` for the random-walk embedding,
# keeping the margin one at `u_margin.npy`. So within a cell:
#   * edges.csv / edges_train.csv / edge_holdout.json -- same file, same code
#   * u_noR.npy, z_euckg.npy, gate_linear.pt, adapter_euckg.pt -- bit-identical
#     across ALL families at the same (ds, protocol, dim, seed)
#   * steps 05 / 06 / 07 / 12 -- unmodified, so the adapter architecture and
#     objective, HNSW M/ef, candidate pooling L_h=L_e=200, the reranker and the
#     evaluation are literally the same lines for all three families.
# `exp_basic/t219_verify_alignment.py` checks all of this by hashing.
#
# families:  margin_lorentz | margin_euclid | rwalk | rwalkraw
#   margin_*   = T2.1's margin-ranking model, geometry as named
#   rwalk      = DeepWalk/node2vec(p=q=1) + SGNS, L2-normalised (cosine metric)
#   rwalkraw   = the same without normalisation (robustness check)
# The random-walk arms run 04/05 with --geometry euclidean, because the
# random-walk coordinates ARE points of R^d scored by ||.||_2 -- the same
# distance the Euclidean twin uses, so the downstream code path is shared.
#
# Usage:
#   bash exp_basic/run_rwalk_R1.sh <dataset> <family> <protocol> <dim> \
#        [subset_seed] [train_seed] [device] [subset] [root]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DATASET=${1:?dataset (hpo|do)}
FAMILY=${2:?family (margin_lorentz|margin_euclid|rwalk|rwalkraw)}
PROTOCOL=${3:?protocol (full|holdout|inductive)}
DIM=${4:?dim}
SSEED=${5:-0}
TSEED=${6:-$SSEED}
DEVICE=${7:-cuda}
SUBSET=${8:-5000}
RW_ROOT=${9:-data_R1/rwalk}

BASE_DIR="${RW_ROOT}/_base"
CFG_DIR="${RW_ROOT}/${FAMILY}_${DATASET}_${PROTOCOL}_d${DIM}_s${SSEED}t${TSEED}"

case "$FAMILY" in
  margin_lorentz) GEOMETRY=lorentz;   RWALK=0; RW_FLAGS="" ;;
  margin_euclid)  GEOMETRY=euclidean; RWALK=0; RW_FLAGS="" ;;
  rwalk)          GEOMETRY=euclidean; RWALK=1; RW_FLAGS="" ;;
  rwalkraw)       GEOMETRY=euclidean; RWALK=1; RW_FLAGS="--no_normalize" ;;
  rwalkdir)       GEOMETRY=euclidean; RWALK=1; RW_FLAGS="--directed_walks" ;;
  *) echo "ERROR: unknown family '$FAMILY'" >&2; exit 2 ;;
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
    "$(realpath -m "${REPO_ROOT}/data_R1/gproto")"*|\
    "$(realpath -m "${REPO_ROOT}/data_R1/fullscale")"*|\
    "$(realpath -m "${REPO_ROOT}/data_R1/recov")"*)
      echo "ERROR: those directories belong to other agents." >&2; exit 2 ;;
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
echo " T2.19 rwalk: ${DATASET}  family=${FAMILY}  protocol=${PROTOCOL}  dim=${DIM}"
echo " subset_seed=${SSEED}  train_seed=${TSEED}  geometry=${GEOMETRY}"
echo " edge_holdout=${HOLDOUT}   index_restrict='${RESTRICT}'"
echo " cfg_dir: ${CFG_DIR}"
echo "=========================================="

mkdir -p "${CFG_RUN}"
for f in "${BASE_RUN}"/*; do
  b="$(basename "$f")"
  [ -d "$f" ] && continue
  ln -f "$f" "${CFG_RUN}/${b}"
done

# ---- 2. family- and protocol-dependent stages ------------------------------
# Step 04 is run IDENTICALLY for every family (same flags, same seed): it is
# what produces the shared u_noR / z_euckg / edges_train artefacts.
run_step "04_train_embeddings" $PY scripts/04_train_embeddings.py \
  --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" --train_seed "$TSEED" \
  --data_dir "$CFG_DIR" \
  --epochs 10 --dim "$DIM" --radius_budget 3.0 --lambda_text 0.0 \
  --edge_holdout "$HOLDOUT" --geometry "$GEOMETRY" --device "$DEVICE"

if [ "$RWALK" = 1 ]; then
  # shellcheck disable=SC2086
  run_step "04b_train_rwalk" $PY exp_basic/t219_train_rwalk.py \
    --dataset "$DATASET" --subset_size "$SUBSET" --seed "$SSEED" --train_seed "$TSEED" \
    --data_dir "$CFG_DIR" --dim "$DIM" --device "$DEVICE" $RW_FLAGS
fi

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

$PY - "$CFG_DIR" "$DATASET" "$SUBSET" "$SSEED" "$TSEED" "$DEVICE" "$DIM" "$FAMILY" \
     "$GEOMETRY" "$PROTOCOL" "$HOLDOUT" <<'PYEOF'
import json, sys, subprocess, datetime, pathlib
(cfg_dir, dataset, subset, sseed, tseed, device, dim, family,
 geometry, protocol, holdout) = sys.argv[1:12]
steps, total = {}, 0.0
for line in open(pathlib.Path(cfg_dir) / ".timing.tsv"):
    name, dt = line.rstrip("\n").split("\t")
    steps[name] = round(float(dt), 3); total += float(dt)
try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
except Exception:
    gpu = "unknown"
out = {"rwalk_config": {"family": family, "geometry": geometry, "protocol": protocol,
                        "edge_holdout": holdout, "dim": int(dim),
                        "adapter_type": "linear", "lambda_text": 0.0,
                        "restrict_to_train": protocol == "inductive"},
       "dataset": dataset, "subset_size": int(subset),
       "seed": int(sseed), "subset_seed": int(sseed), "train_seed": int(tseed),
       "device": device,
       "encoder": "pritamdeka/S-BioBERT-snli-multinli-stsb", "node_text_mode": "label_def_1syn",
       "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "gpu": gpu,
       "steps_seconds": steps, "total_seconds": round(total, 3)}
pathlib.Path(cfg_dir, "timing.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out["steps_seconds"], indent=2))
PYEOF

rm -f "$TSV"
echo "done: ${CFG_RUN}"
