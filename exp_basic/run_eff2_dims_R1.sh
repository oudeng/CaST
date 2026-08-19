#!/usr/bin/env bash
# =============================================================================
# run_eff2_dims_R1.sh -- T2.20: fill the d in {64,128} gap of the T2.15 matrix
# =============================================================================
# T2.15 (data_R1/fullscale) trained only d in {32, 256}. The R1-5 / R1-14
# efficiency answer needs a d-vs-latency-vs-accuracy Pareto frontier, which
# needs at least four dimensions. This runner produces the two missing
# dimensions at FULL ontology scale, protocol=full, seed 0, both geometries,
# both datasets -- 8 cells -- into data_R1/eff2/cells/ (T2.20 owns that dir;
# data_R1/fullscale belongs to T2.15 and is read-only here).
#
# It is a byte-for-byte copy of exp_basic/run_fullscale_R1.sh's stage list and
# hyperparameters; only FS_ROOT and the (dim, seed, protocol) sweep differ, so
# the new cells are directly comparable with the T2.15 d=32/d=256 cells.
#
# The 01-03 base (subset, queries, S-BioBERT text embeddings) is *hard-linked*
# from data_R1/fullscale/_base -- creating a hard link reads the source and
# writes only into our own directory, so T2.15's artifacts are untouched.
#
# Usage:  bash exp_basic/run_eff2_dims_R1.sh [device]
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

DEVICE=${1:-cuda}
SUBSET=20000
SEED=0
PROTOCOL=full
HOLDOUT=none
RESTRICT=""

EFF_ROOT="data_R1/eff2/cells"
FS_BASE="data_R1/fullscale/_base"
LOG=data_R1/eff2/_dims.log
mkdir -p "${EFF_ROOT}" data_R1/eff2
: > "$LOG"

case "$(realpath -m "${EFF_ROOT}")" in
  "$(realpath -m "${REPO_ROOT}/data/processed")"*)
    echo "ERROR: refusing to write into the frozen R0 directory." >&2; exit 2 ;;
esac

PY=python

for DS in hpo do; do
  for DIM in 64 128; do
    for GEOM in lorentz euclidean; do
      CFG_DIR="${EFF_ROOT}/${DS}_${GEOM}_${PROTOCOL}_d${DIM}_s${SEED}"
      if [ -f "${CFG_DIR}/timing.json" ]; then
        echo "### skip (done) ${CFG_DIR}" | tee -a "$LOG"; continue
      fi
      echo "### $(date +%H:%M:%S) ${DS} ${GEOM} d${DIM}" | tee -a "$LOG"

      SUB="${SUBSET}_seed${SEED}"
      BASE_RUN="${FS_BASE}/${DS}/${SUB}"
      CFG_RUN="${CFG_DIR}/${DS}/${SUB}"
      if [ ! -f "${BASE_RUN}/emb_nodes.npy" ]; then
        echo "!!! missing T2.15 base ${BASE_RUN}" | tee -a "$LOG"; continue
      fi
      mkdir -p "${CFG_RUN}"
      for f in "${BASE_RUN}"/*; do
        b="$(basename "$f")"
        [ -d "$f" ] && continue
        ln -f "$f" "${CFG_RUN}/${b}"
      done

      TSV="${CFG_DIR}/.timing.tsv"; : > "$TSV"
      run_step () {
        local name="$1"; shift
        local t0 t1 dt
        t0=$(date +%s.%N); "$@" >>"$LOG" 2>&1 || return 1; t1=$(date +%s.%N)
        dt=$(echo "$t1 - $t0" | bc -l)
        printf '%s\t%.3f\n' "$name" "$dt" >> "$TSV"
      }

      run_step "04_train_embeddings" $PY scripts/04_train_embeddings.py \
        --dataset "$DS" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
        --epochs 10 --dim "$DIM" --radius_budget 3.0 --lambda_text 0.0 \
        --geometry "$GEOM" --edge_holdout "$HOLDOUT" --device "$DEVICE" || \
        { echo "!!! FAILED 04 ${CFG_DIR}" | tee -a "$LOG"; continue; }

      run_step "05_train_adapters" $PY scripts/05_train_adapters.py \
        --dataset "$DS" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
        --epochs 5 --adapter_type linear --geometry "$GEOM" --device "$DEVICE" || \
        { echo "!!! FAILED 05 ${CFG_DIR}" | tee -a "$LOG"; continue; }

      run_step "06_train_gate" $PY scripts/06_train_gate.py \
        --dataset "$DS" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
        --epochs 5 --device "$DEVICE" || \
        { echo "!!! FAILED 06 ${CFG_DIR}" | tee -a "$LOG"; continue; }

      run_step "07_build_indexes" $PY scripts/07_build_indexes.py \
        --dataset "$DS" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" $RESTRICT || \
        { echo "!!! FAILED 07 ${CFG_DIR}" | tee -a "$LOG"; continue; }

      run_step "12_rescore" $PY scripts/12_rescore_R1.py \
        --dataset "$DS" --subset_size "$SUBSET" --seed "$SEED" --data_dir "$CFG_DIR" \
        --out_dir "$CFG_DIR" --device "$DEVICE" --skip_cache || \
        { echo "!!! FAILED 12 ${CFG_DIR}" | tee -a "$LOG"; continue; }

      $PY - "$CFG_DIR" "$DS" "$SUBSET" "$SEED" "$DEVICE" "$DIM" "$GEOM" "$PROTOCOL" "$HOLDOUT" <<'PYEOF'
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
       "provenance": "T2.20 run_eff2_dims_R1.sh; stage list identical to exp_basic/run_fullscale_R1.sh"}
pathlib.Path(cfg_dir, "timing.json").write_text(json.dumps(out, indent=2))
PYEOF
      rm -f "$TSV"
      echo "    done: ${CFG_RUN}" | tee -a "$LOG"
    done
  done
done
echo "### ALL DONE $(date)" | tee -a "$LOG"
