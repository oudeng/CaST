#!/usr/bin/env bash
# =============================================================================
# run_owl2vec_cell.sh -- evaluate an OWL2Vec* embedding through the shared pipeline
# =============================================================================
# T13.0a answers R1-13 by running OWL2Vec* itself rather than a surrogate. The
# alignment contract is the one T2.19 wrote for the random-walk family, and this
# script keeps it literally: an existing seeds5 cell is copied, `u_hyem.npy` is
# replaced by the OWL2Vec* vectors, and steps 05 / 06 / 07 / 12 then run
# unmodified. So the adapter architecture and objective, the HNSW settings, the
# candidate pooling, the reranker and the evaluation are the same lines of code
# for OWL2Vec* as for every other family; the structural embedding is the only
# thing that differs.
#
# Copying rather than rebuilding also means steps 01-04 are not re-run: the
# queries, the text encodings, the splits, `edges_train.csv` and the shared
# `u_noR` / `z_euckg` / gate artefacts are bit-identical to the margin cell's.
#
# Usage:
#   bash exp_basic/run_owl2vec_cell.sh <dataset> <protocol> <seed> <embedding> [owl_filtered]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DATASET=${1:?dataset (hpo|do|go)}
PROTOCOL=${2:?protocol (full|edge_holdout|inductive)}
SEED=${3:?seed}
EMBEDDING=${4:?OWL2Vec* embedding file}
OWL_FILTERED=${5:-}
DEVICE=${6:-cuda}

cd "${REPO_ROOT}"
PY=python

case "$DATASET" in
  go) SUBSET=60000 ;;
  *)  SUBSET=20000 ;;
esac
case "$PROTOCOL" in
  full)         RESTRICT="" ;;
  edge_holdout) RESTRICT="" ;;
  inductive)    RESTRICT="--restrict_to_train" ;;
esac

SRC="data_R1/seeds5/${DATASET}_n${SUBSET}_euclidean_${PROTOCOL}_d256_s${SEED}t${SEED}"
DST="data_R1/owl2vec/cells/${DATASET}_${PROTOCOL}_s${SEED}"
RUN="${DST}/${DATASET}/${SUBSET}_seed${SEED}"

[ -d "$SRC" ] || { echo "ERROR: no source cell $SRC" >&2; exit 2; }
rm -rf "$DST"; mkdir -p "$(dirname "$DST")"
cp -r "$SRC" "$DST"
echo "[copy] $SRC -> $DST"

$PY exp_basic/t130a_owl2vec_align.py --embedding "$EMBEDDING" --run "$RUN" \
    --ontology "$DATASET" --protocol "$PROTOCOL" --seed "$SEED" --l2 \
    ${OWL_FILTERED:+--owl-filtered "$OWL_FILTERED"} --write

for step in "05_train_adapters --epochs 5 --adapter_type linear --geometry euclidean" \
            "06_train_gate --epochs 5" ; do
  name=${step%% *}; flags=${step#* }
  echo "[step] $name"
  # shellcheck disable=SC2086
  $PY "scripts/${name}.py" --dataset "$DATASET" --subset_size "$SUBSET" \
      --seed "$SEED" --train_seed "$SEED" --data_dir "$DST" $flags --device "$DEVICE"
done

echo "[step] 07_build_indexes"
# shellcheck disable=SC2086
$PY scripts/07_build_indexes.py --dataset "$DATASET" --subset_size "$SUBSET" \
    --seed "$SEED" --data_dir "$DST" $RESTRICT

echo "[step] 12_rescore"
$PY scripts/12_rescore_R1.py --dataset "$DATASET" --subset_size "$SUBSET" \
    --seed "$SEED" --data_dir "$DST" --out_dir "$DST" --device "$DEVICE" --skip_cache

echo "OWL2VEC_CELL_DONE ${DATASET} ${PROTOCOL} s${SEED}"
