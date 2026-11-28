#!/bin/bash
# Train and evaluate configs with train_test_avg.sh, one run at a time per GPU listed in GPUS (default: 0). Runs whose
# RESULT.txt already ends with "done" are skipped. Exits non-zero if any run failed.
# usage: GPUS="0 1 2" bash scripts/run_queue.sh configs/alloc/a.yaml configs/alloc/b.yaml ...
cd "$(dirname "$0")/.."
read -r -a gpus <<< "${GPUS:-0}"
finished() {
  local W=$(grep -m1 "^work_dir:" $1 | awk '{print $2}')
  tail -1 ${W%/}/RESULT.txt 2>/dev/null | grep -q "\] done$"
}
queue=()
for cfg in "$@"; do
  [ -f $cfg ] || { echo "missing $cfg"; exit 1; }
  finished $cfg && echo "skip finished $cfg" || queue+=($cfg)
done
echo "[$(date '+%F %T')] ${#queue[@]} of $# runs to train on GPUs ${gpus[*]}"
lane() {
  local gpu=$1; shift
  for cfg in "$@"; do
    echo "[$(date '+%F %T')] $cfg -> GPU $gpu"
    bash scripts/train_test_avg.sh $cfg $gpu
    echo "[$(date '+%F %T')] $cfg: $(W=$(grep -m1 "^work_dir:" $cfg | awk '{print $2}'); tail -1 ${W%/}/RESULT.txt)"
  done
}
n=${#gpus[@]}
for k in $(seq 0 $((n - 1))); do
  mine=(); for i in $(seq $k $n $((${#queue[@]} - 1))); do mine+=(${queue[$i]}); done
  [ ${#mine[@]} -gt 0 ] && lane ${gpus[$k]} "${mine[@]}" &
done
wait
failed=0
for cfg in "${queue[@]}"; do
  finished $cfg || { echo "FAILED $cfg"; failed=$((failed + 1)); }
done
echo "[$(date '+%F %T')] QUEUE DONE ($failed failed of ${#queue[@]})"
[ $failed -eq 0 ]
