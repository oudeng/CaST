#!/usr/bin/env bash
# =============================================================================
# run_seeds5_matrix.sh -- drivers for T2.5.4 (seed top-up) and T2.5.5 (GO caps)
# =============================================================================
# Usage:  bash exp_basic/run_seeds5_matrix.sh <t254|t255> [workers] [threads]
#
# WHY EVERY CELL RUNS ON THE CPU
# ------------------------------
# This RTX A6000 is shared with three other agents, so at the time these runs
# were launched four other CUDA contexts were resident on it. Measured on the
# card in that state:
#     1000 async kernel launches   0.175 s   (175 us each, ~20x normal)
#     1000 launches each synced   19.8   s   (~20 ms per synchronize)
# Every training step of scripts/04-06 host-syncs at least once (loss.item()),
# so a cell that takes 142 s on an idle GPU did not finish 04 in 15 minutes.
# The same HPO cell on 8 CPU threads takes 93 s end to end -- FASTER than the
# uncontended GPU number, because 12_rescore is HNSW-bound anyway.
#
# So: 01-03 (S-BioBERT, large batches, almost no host syncs) stay on the GPU
# via run_seeds5_bases.sh; 04-07 and 12 run on the CPU. The device is held
# CONSTANT across every cell of a comparison -- which is why the seed
# configurations that already exist on the GPU under data_R1/fullscale and
# data_R1/go (s0t0, s1t1, s2t2) are RE-RUN here rather than reused. Reusing
# them would confound "new seed" with "new device". The GPU originals are kept
# and compared against the CPU re-runs as a device-reproducibility check.
#
# THE SEED DESIGN (T2.5.4)
# ------------------------
#   diagonal   (s,s) for s in 0..4   -- the 5 seeds of the headline. Both seed
#                                       sources move together, the conservative
#                                       reading, and the one that extends the
#                                       existing 3-seed evidence. Both protocols.
#   subset arm (s,0) for s in 0..4   -- subset_seed moves, train_seed pinned.
#   train arm  (0,t) for t in 0..4   -- train_seed moves, subset_seed pinned.
# (0,0) is shared by all three. The arms are run under the primary protocol
# (inductive) only; `full` is covered at 5 seeds by the diagonal. This is the
# T2.14 design, so the variance components are directly comparable with Phase 2's
# (HPO train-seed dominated 77%, DO subset-seed dominated 94%).
#
# THE d-SWEEP (T2.5.5)
# --------------------
#   GO x full scale x d in {32,64,128,256} x inductive x 3 seeds x 2 geometries
#   {hpo,do,go} x 5k x same grid
# d in {64,128} is what T2.5.5 asks for; d in {32,256} is re-run so the whole
# d-sweep that the "minimum d that clears the text baseline" is read off comes
# from one device and one code path.
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

TASK=${1:?task (t254|t255)}
WORKERS=${2:-3}
THREADS=${3:-6}
DEVICE=${4:-cpu}
MIN_FREE_GB=${MIN_FREE_GB:-12}

case "$TASK" in
  t254) ROOT=data_R1/seeds5 ;;
  t255) ROOT=data_R1/gocap ;;
  *) echo "ERROR: task must be t254 or t255" >&2; exit 2 ;;
esac
mkdir -p "$ROOT"
JOBS="${ROOT}/_jobs_${TASK}.txt"
LOG="${ROOT}/_matrix_${TASK}.log"
: > "$JOBS"

# --- job list: "<dataset> <geometry> <protocol> <dim> <sseed> <tseed> <subset>"
emit () { echo "$*" >> "$JOBS"; }

if [ "$TASK" = t254 ]; then
  DIM=256
  for S in 0 1 2 3 4; do                       # diagonal, both protocols
    for DS in do hpo go; do
      SUBSET=$([ "$DS" = go ] && echo 60000 || echo 20000)
      for PROTO in inductive full; do
        for GEOM in lorentz euclidean; do
          emit "$DS $GEOM $PROTO $DIM $S $S $SUBSET"
        done
      done
    done
  done
  for S in 1 2 3 4; do                         # subset arm (s,0), inductive
    for DS in do hpo go; do
      SUBSET=$([ "$DS" = go ] && echo 60000 || echo 20000)
      for GEOM in lorentz euclidean; do emit "$DS $GEOM inductive $DIM $S 0 $SUBSET"; done
    done
  done
  for T in 1 2 3 4; do                         # train arm (0,t), inductive
    for DS in do hpo go; do
      SUBSET=$([ "$DS" = go ] && echo 60000 || echo 20000)
      for GEOM in lorentz euclidean; do emit "$DS $GEOM inductive $DIM 0 $T $SUBSET"; done
    done
  done
else
  # The six-point relation needs the WHOLE d grid for all three ontologies at
  # both scales, from one device and one code path. (full scale, d=256) is
  # skipped here because T2.5.4 already produces exactly those cells under
  # data_R1/seeds5 with identical naming; t255_go_capacity.py reads both trees.
  for S in 0 1 2; do
    for D in 32 64 128 256; do
      for GEOM in lorentz euclidean; do
        for DS in do hpo go; do
          FULL=$([ "$DS" = go ] && echo 60000 || echo 20000)
          [ "$D" = 256 ] || emit "$DS $GEOM inductive $D $S $S $FULL"
          emit "$DS $GEOM inductive $D $S $S 5000"
        done
      done
    done
  done
fi

# Subset seeds 3 and 4 need a base that run_seeds5_bases.sh is still building
# (S-BioBERT over ~88k texts per base, on CPU, because the GPU is unusable --
# see the header). A worker that picks such a job blocks on the base flock and
# wastes its slot, so those jobs are pushed to the end of the queue.
awk '{print ($5 >= 3 ? 1 : 0) "\t" $0}' "$JOBS" | sort -s -k1,1n | cut -f2- > "${JOBS}.tmp"
mv "${JOBS}.tmp" "$JOBS"

N=$(wc -l < "$JOBS")
echo "### $(date) task=$TASK jobs=$N workers=$WORKERS threads=$THREADS device=$DEVICE" | tee -a "$LOG"

run_one () {
  local ds geom proto dim sseed tseed subset
  read -r ds geom proto dim sseed tseed subset <<< "$1"
  local cfg="${ROOT}/${ds}_n${subset}_${geom}_${proto}_d${dim}_s${sseed}t${tseed}"
  local tag="${ds}_n${subset}_${geom}_${proto}_d${dim}_s${sseed}t${tseed}"
  if [ -f "${cfg}/timing.json" ]; then
    echo "### skip (done) ${cfg}" >> "$LOG"; return 0
  fi
  local free_gb
  free_gb=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
  if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    echo "!!! ABORT ${cfg}: only ${free_gb}G free (< ${MIN_FREE_GB}G)" | tee -a "$LOG"; return 1
  fi
  echo "### $(date +%H:%M:%S) start ${cfg}" >> "$LOG"
  if OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS \
     bash exp_basic/run_seeds5_R1.sh "$ds" "$geom" "$proto" "$dim" "$sseed" "$tseed" \
          "$DEVICE" "$subset" "$ROOT" >> "${ROOT}/_cell_${tag}.log" 2>&1
  then
    echo "### $(date +%H:%M:%S) ok   ${cfg}" >> "$LOG"
    rm -f "${ROOT}/_cell_${tag}.log"
  else
    echo "!!! $(date +%H:%M:%S) FAILED ${cfg} (log kept)" | tee -a "$LOG"
  fi
}
export -f run_one
export ROOT LOG THREADS DEVICE MIN_FREE_GB REPO_ROOT

# xargs is the whole worker pool: -P workers, one job line each, order preserved
# enough that a tail of the log reads as progress.
xargs -a "$JOBS" -d '\n' -I{} -P "$WORKERS" bash -c 'run_one "$@"' _ {}

DONE=$(grep -c '^### .* ok   ' "$LOG" || true)
FAIL=$(grep -c '^!!!' "$LOG" || true)
echo "### ALL DONE $(date)  ok=${DONE} failed=${FAIL} of ${N}" | tee -a "$LOG"
