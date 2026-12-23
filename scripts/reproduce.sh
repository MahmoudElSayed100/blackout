#!/usr/bin/env bash
# From RTE's website to the published numbers. About an hour on 4 cores, most of it training.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
pip install -e ".[data,train,dev]"
python -m blackout.data download
python -m blackout.data build
pids=()
for seed in 0 1 2 3; do python -m blackout.train --seed "$seed" > "runs/seed$seed.txt" & pids+=($!); done
for pid in "${pids[@]}"; do wait "$pid"; done
python -m blackout.evaluate
python scripts/export_grid.py
python scripts/export_parity.py
python scripts/readme.py
