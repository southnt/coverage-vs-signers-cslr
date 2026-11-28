#!/bin/bash
# Seed-7 runs of p0 N1600_M2 and N1600_M4 of the second recognizer: the two development-only pilots of the selected
# setting are evaluated on the development and test sets without retraining. The pilot's checkpoints are linked into
# the run's work_dir and evaluated as in train_test_avg.sh (best-development and averaged checkpoints, sclite), so that
# run_pool_eval.sh and the analysis scripts treat the run like any other. The config must equal the pilot's config up to
# its work_dir line. RESULT.txt ends with "done" only if every evaluation succeeded.
# usage: bash scripts/eval_conformer_pilot.sh configs/alloc_conformer/p0_N1600_M2_s7.yaml GPU PILOT_CONFIG
cd "$(dirname "$0")/.."
PY=${PY:-python}
cfg=$1; gpu=$2; pcfg=$3
W=$(grep -m1 "^work_dir:" $cfg | awk '{print $2}'); W=${W%/}
P=$(grep -m1 "^work_dir:" $pcfg | awk '{print $2}'); P=${P%/}
# check the pilot before touching the run's work_dir
die() { echo "FAILED: $*"; exit 1; }
diff <(grep -v "^work_dir:" $cfg) <(grep -v "^work_dir:" $pcfg) > /dev/null || die "$cfg and $pcfg differ beyond work_dir"
tail -1 $P/log.txt 2>/dev/null | grep -q "Weight average of epochs" || die "pilot $P is not finished"
best=$(ls $P/best_dev_*.pt 2>/dev/null)
avg=$(ls $P/avg_epoch*.pt 2>/dev/null)
[ $(echo "$best" | grep -c .) -eq 1 ] || die "expected one best_dev checkpoint in $P, found: $best"
[ $(echo "$avg" | grep -c .) -eq 1 ] || die "expected one averaged checkpoint in $P, found: $avg"
if [ -e $W ]; then mkdir -p $(dirname $W)/stale && mv $W $(dirname $W)/stale/$(basename $W)_$(date +%Y%m%d_%H%M%S); fi
mkdir -p $W
log() { echo "[$(date '+%F %T')] $*" >> $W/RESULT.txt; }
fail() { log "FAILED: $*"; exit 1; }
log "evaluate the pilot $P ($pcfg) as the run of $cfg on GPU $gpu; no training"
for f in $best $avg; do ln -s $(realpath $f) $W/$(basename $f) || fail "cannot link $f"; done
cp $P/log.txt $W/log.txt; cp $P/train.log $W/train.log 2>/dev/null
for ckpt in $W/$(basename $best) $W/$(basename $avg); do
  name=$(basename $ckpt .pt)
  $PY main.py --config $cfg --phase test --device $gpu --load-weights $ckpt --work-dir $W/test_$name/ > $W/test_$name.log 2>&1 \
    || fail "evaluation of $name exited with $? (see $W/test_$name.log)"
  grep -q "test Conv1D WER" $W/test_$name.log || fail "no test WER in $W/test_$name.log"
  { echo "$name:"; grep -h "Conv1D WER" $W/test_$name.log; } >> $W/RESULT.txt
done
log "done"
