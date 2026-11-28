#!/bin/bash
# Train one config, then evaluate the best-development checkpoint and, if the config sets weight_average_start, the
# averaged weights on the development and test sets (sclite).
# Results go to <work_dir>/RESULT.txt, whose last line is "done" only if training and every evaluation succeeded.
# A work_dir that already holds checkpoints from an unfinished attempt is moved to <parent>/stale/<name>_<time> first.
# usage: bash scripts/train_test_avg.sh configs/alloc/<config>.yaml GPU
cd "$(dirname "$0")/.."
PY=${PY:-python}
cfg=$1; gpu=$2
W=$(grep -m1 "^work_dir:" $cfg | awk '{print $2}'); W=${W%/}
log() { echo "[$(date '+%F %T')] $*" >> $W/RESULT.txt; }
fail() { log "FAILED: $*"; exit 1; }
if ls $W/*.pt > /dev/null 2>&1; then
  mkdir -p $(dirname $W)/stale && mv $W $(dirname $W)/stale/$(basename $W)_$(date +%Y%m%d_%H%M%S)
fi
mkdir -p $W
log "train $cfg on GPU $gpu"
$PY main.py --config $cfg --device $gpu > $W/train.log 2>&1 || fail "training exited with $? (see $W/train.log)"
best=$(ls $W/best_dev_*.pt 2>/dev/null)
avg=$(ls $W/avg_epoch*.pt 2>/dev/null)
[ $(echo "$best" | grep -c .) -eq 1 ] || fail "expected one best_dev checkpoint, found: $best"
if grep -q "^weight_average_start: *[0-9]" $cfg; then
  [ $(echo "$avg" | grep -c .) -eq 1 ] || fail "expected one averaged checkpoint, found: $avg"
fi
for ckpt in $best $avg; do
  name=$(basename $ckpt .pt)
  $PY main.py --config $cfg --phase test --device $gpu --load-weights $ckpt --work-dir $W/test_$name/ > $W/test_$name.log 2>&1 \
    || fail "evaluation of $name exited with $? (see $W/test_$name.log)"
  grep -q "test Conv1D WER" $W/test_$name.log || fail "no test WER in $W/test_$name.log"
  { echo "$name:"; grep -h "Conv1D WER" $W/test_$name.log; } >> $W/RESULT.txt
done
log "done"
