#!/bin/bash
# Main runs of the second recognizer: the nine configs of make_conformer_configs.py --main SETTING (N1600_M2, N1600_M4
# and N1600_M4_nest in p0-p2), trained and evaluated with run_queue.sh, then evaluated on the pool test set
# (run_pool_eval.sh on the first GPU). SETTING must be the one that select_conformer_config.py selected.
# With SEED=7, the seed-7 configs are used instead, and the p0 N1600_M2 and N1600_M4 runs are the two pilots of the
# selected setting, evaluated by eval_conformer_pilot.sh without retraining.
# usage: GPUS="0 1" bash scripts/run_conformer_main.sh SETTING > work_dir/alloc_conformer/main.log 2>&1
#        SEED=7 GPUS="0 1" bash scripts/run_conformer_main.sh SETTING > work_dir/alloc_conformer/main_s7.log 2>&1
cd "$(dirname "$0")/.."
export PY=${PY:-python}
SEED=${SEED:-123}
read -r -a gpus <<< "${GPUS:-0}"
setting=$1
grep -q "^$setting,.*,True,True$" work_dir/alloc_conformer/pilot/selection.csv \
  || { echo "$setting is not a selected setting that passed the development criterion (selection.csv)"; exit 1; }
CFG=($($PY scripts/make_conformer_configs.py --main $setting --seed $SEED)) || exit 1
[ ${#CFG[@]} -eq 9 ] || { echo "expected 9 configs, got ${#CFG[@]}"; exit 1; }
wdir() { local W=$(grep -m1 "^work_dir:" $1 | awk '{print $2}'); echo ${W%/}; }
finished() { tail -1 $1/RESULT.txt 2>/dev/null | grep -q "\] done$"; }
train=()
for cfg in "${CFG[@]}"; do
  name=$(basename $cfg .yaml)
  if [ $SEED -eq 7 ] && [[ $name == p0_N1600_M2_s7 || $name == p0_N1600_M4_s7 ]]; then
    finished $(wdir $cfg) && echo "skip finished $cfg" \
      || bash scripts/eval_conformer_pilot.sh $cfg ${gpus[0]} configs/alloc_conformer/pilot/${name}_$setting.yaml
  else
    train+=($cfg)
  fi
done
bash scripts/run_queue.sh "${train[@]}"
failed=0; runs=()
for cfg in "${CFG[@]}"; do
  W=$(wdir $cfg)
  if finished $W; then runs+=($W); else echo "FAILED $cfg"; failed=$((failed + 1)); fi
done
[ ${#runs[@]} -eq 0 ] || CFG_DIR=configs/alloc_conformer bash scripts/run_pool_eval.sh ${gpus[0]} "${runs[@]}" || failed=$((failed + 1))
echo "[$(date '+%F %T')] MAIN DONE seed $SEED ($failed failed)"
[ $failed -eq 0 ]
