#!/usr/bin/env bash
# HyEm R1 environment. Usage:  source env.sh
#
# Fixes the broken editable install: the .pth shipped in the `hyem` conda env
# pointed at a stale path from an earlier checkout, so a
# bare `import hyem` fails. Setting PYTHONPATH resolves it to this checkout.

HYEM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HYEM_ROOT

# conda env `hyem`: python 3.10.19, torch 2.9.1+cu128, hnswlib 0.8.0,
# sentence-transformers 5.2.0. The base env (python 3.11.7) has no torch.
if [ -z "${CONDA_DEFAULT_ENV:-}" ] || [ "${CONDA_DEFAULT_ENV}" != "hyem" ]; then
  # shellcheck disable=SC1091
  source ${CONDA_PREFIX_ROOT:-$HOME/anaconda3}/etc/profile.d/conda.sh
  conda activate hyem
fi

export PYTHONPATH="${HYEM_ROOT}/src:${PYTHONPATH:-}"

# Must be exported before interpreter start to have any effect; utils.py sets it
# too late (it assigns os.environ at import time, which python ignores).
export PYTHONHASHSEED=0

# Text encoder for all R1 experiments (decision D3). Cached locally.
export HYEM_ENCODER="pritamdeka/S-BioBERT-snli-multinli-stsb"

# R0 artifacts are frozen; never let a default --data_dir write there.
export HYEM_R1_DATA="${HYEM_ROOT}/data_R1"

echo "[env] python      : $(which python)"
echo "[env] PYTHONPATH  : ${HYEM_ROOT}/src"
echo "[env] encoder     : ${HYEM_ENCODER}"
echo "[env] R1 data dir : ${HYEM_R1_DATA}"
echo "[env] reminder    : data/processed is READ-ONLY (see README_R1.md)"
