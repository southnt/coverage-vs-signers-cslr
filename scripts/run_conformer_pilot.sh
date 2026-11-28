#!/bin/bash
# Development-only pilots of the second recognizer: the eight configs of make_conformer_configs.py --pilot, trained
# with main.py (which evaluates the development set only), one run at a time per GPU listed in GPUS (default: 0), then
# select_conformer_config.py. Finished pilots (log ending with the weight-average evaluation) are skipped.
# usage: GPUS="0 1" bash scripts/run_conformer_pilot.sh > work_dir/alloc_conformer/pilot.log 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-python}
read -r -a gpus <<< "${GPUS:-0}"
CFG=($($PY scripts/make_conformer_configs.py --pilot)) || exit 1
[ ${#CFG[@]} -eq 8 ] || { echo "expected 8 configs, got ${#CFG[@]}"; exit 1; }
done_run() { tail -1 $1/log.txt 2>/dev/null | grep -q "Weight average of epochs"; }
lane() {
  local gpu=$1; shift
  for cfg in "$@"; do
    local W=$(grep -m1 "^work_dir:" $cfg | awk '{print $2}'); W=${W%/}
    done_run $W && { echo "skip finished $cfg"; continue; }
    [ -e $W ] && { mkdir -p $(dirname $W)/stale && mv $W $(dirname $W)/stale/$(basename $W)_$(date +%Y%m%d_%H%M%S); }
    mkdir -p $W
    echo "[$(date '+%F %T')] $cfg -> GPU $gpu"
    $PY main.py --config $cfg --device $gpu > $W/train.log 2>&1
    if done_run $W; then echo "[$(date '+%F %T')] $cfg: $(tail -1 $W/log.txt | sed 's/.*Dev WER/Dev WER/')"
    else echo "[$(date '+%F %T')] FAILED $cfg (see $W/train.log)"; fi
  done
}
n=${#gpus[@]}
for k in $(seq 0 $((n - 1))); do
  mine=(); for i in $(seq $k $n 7); do mine+=(${CFG[$i]}); done
  lane ${gpus[$k]} "${mine[@]}" &
done
wait
$PY scripts/select_conformer_config.py
