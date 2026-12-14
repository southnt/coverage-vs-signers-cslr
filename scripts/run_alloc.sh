#!/bin/bash
# Write the configs of a set of CoSign runs (make_alloc_configs.py) and train and evaluate them with run_queue.sh.
#   main      the 35 runs of the main grid
#   long      the four longer-schedule runs
#   controls  the six control runs; SEED 123 (default) or 7
#   reassign  the six runs of the second signer assignment
# usage: GPUS="0 1" bash scripts/run_alloc.sh SET [SEED] > work_dir/alloc/run_SET.log 2>&1
cd "$(dirname "$0")/.."
export PY=${PY:-python}
set=$1; seed=${2:-123}
CFG=($($PY scripts/make_alloc_configs.py $set --seed $seed)) || exit 1
bash scripts/run_queue.sh "${CFG[@]}"
