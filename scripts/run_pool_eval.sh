#!/bin/bash
# Evaluate the averaged checkpoint of finished runs on the pool test set of their partition (make_pool_eval.py).
# Inference only, original decoding: the run's config with the dataset and manifests of the pool test set is written to
# <run>/poolsu.yaml, and the evaluation goes to <run>/test_poolsu_<checkpoint>/ (log next to it), which score_pool.py
# reads. A run fails if its development WER differs from the original evaluation of the same checkpoint or if a test
# recording was skipped. An existing evaluation is kept only if it passes the same checks.
# usage: bash scripts/run_pool_eval.sh GPU [work_dir/alloc/p0_N1600_M2_s123 ...]   (default: the 18 runs of 800x2, 400x4 and 229x7)
#        CFG_DIR=configs/alloc_conformer bash scripts/run_pool_eval.sh GPU work_dir/alloc_conformer/...
#        (CFG_DIR: the directory of the runs' training configs, default configs/alloc)
cd "$(dirname "$0")/.."
PY=${PY:-python}
CFG_DIR=${CFG_DIR:-configs/alloc}
gpu=$1; shift
runs=("$@"); [ ${#runs[@]} -eq 0 ] && runs=(work_dir/alloc/p[0-9]_N1600_M[247]_s123 work_dir/alloc/p[0-9]_N1600_M[247]_s7)
# an evaluation log must have a test WER, no skipped recording (the feeder prints manifest entries without poses) and
# the development WER of the original evaluation; prints why it fails
check() {
  grep -q "test Conv1D WER" $1 2>/dev/null || { echo "no test WER in $1"; return 1; }
  grep -q "'video_id'" $1 && { echo "recordings skipped, see $1"; return 1; }
  local dev_new=$(grep -h "dev Conv1D WER" $1 | tail -1 | sed 's/.*dev //')
  local dev_old=$(grep -h "dev Conv1D WER" $2 | tail -1 | sed 's/.*dev //')
  [ -n "$dev_new" ] && [ "$dev_new" == "$dev_old" ] || { echo "dev '$dev_new' differs from '$dev_old'"; return 1; }
}
failed=0
for W in "${runs[@]}"; do
  W=${W%/}; name=$(basename $W); part=${name%%_*}
  avg=$(ls $W/avg_epoch*.pt 2>/dev/null)
  [ $(echo "$avg" | grep -c .) -eq 1 ] || { echo "FAILED $name: expected one averaged checkpoint, found: $avg"; failed=$((failed + 1)); continue; }
  ck=$(basename $avg .pt); out=$W/test_poolsu_$ck
  if [ -e $out.log ]; then
    why=$(check $out.log $W/test_$ck.log) && { echo "skip $name: already evaluated and checked"; continue; }
    echo "re-evaluating $name: $why"
  fi
  sed -e "s#^dataset: isharah_alloc_$part\$#dataset: isharah_alloc_${part}_poolsu#" \
      -e "s#info_template: ./data/alloc[a-z_]*/$part/[^/]*/#info_template: ./data/alloc/$part/pool_su/#" \
      $CFG_DIR/$name.yaml > $W/poolsu.yaml
  grep -q "^dataset: isharah_alloc_${part}_poolsu$" $W/poolsu.yaml && grep -q "pool_su/{mode}_info.json" $W/poolsu.yaml \
    || { echo "FAILED $name: could not rewrite $W/poolsu.yaml"; failed=$((failed + 1)); continue; }
  echo "[$(date '+%F %T')] $name ($ck) on GPU $gpu"
  $PY main.py --config $W/poolsu.yaml --phase test --device $gpu --load-weights $avg --work-dir $out/ > $out.log 2>&1 \
    || { echo "FAILED $name: evaluation exited with an error, see $out.log"; failed=$((failed + 1)); continue; }
  why=$(check $out.log $W/test_$ck.log) || { echo "FAILED $name: $why"; failed=$((failed + 1)); continue; }
  grep -h "test Conv1D WER" $out.log | tail -1
done
echo "[$(date '+%F %T')] POOL EVAL DONE ($failed failed)"
[ $failed -eq 0 ]
