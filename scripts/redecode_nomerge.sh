#!/bin/bash
# Re-decode the averaged checkpoint of finished runs without merging adjacent repeated glosses after beam search
# (model_args.decode_merge_repeats: False). Inference only: the run's config with that line added is written to
# <run>/nomerge.yaml, and the evaluation goes to <run>/test_nomerge_<checkpoint>/ (log next to it), which
# score_alloc.py reads with --ckpt avg_nomerge. Runs that were already re-decoded are skipped; an unfinished run is an
# error.
# usage: bash scripts/redecode_nomerge.sh GPU [work_dir/alloc/p0_N1600_M2_s123 ...]
#        (default: the 35 main-grid and four longer-schedule runs)
cd "$(dirname "$0")/.."
PY=${PY:-python}
gpu=$1; shift
runs=("$@")
if [ ${#runs[@]} -eq 0 ]; then
  for cfg in $($PY scripts/make_alloc_configs.py main) $($PY scripts/make_alloc_configs.py long); do
    runs+=(work_dir/alloc/$(basename $cfg .yaml))
  done
fi
failed=0
for W in "${runs[@]}"; do
  W=${W%/}; name=$(basename $W)
  tail -1 $W/RESULT.txt 2>/dev/null | grep -q "\] done$" || { echo "FAILED $name: not finished"; failed=$((failed + 1)); continue; }
  avg=$(ls $W/avg_epoch*.pt 2>/dev/null)
  [ $(echo "$avg" | grep -c .) -eq 1 ] || { echo "FAILED $name: expected one averaged checkpoint, found: $avg"; failed=$((failed + 1)); continue; }
  ck=$(basename $avg .pt); out=$W/test_nomerge_$ck
  if grep -q "test Conv1D WER" $out.log 2>/dev/null; then echo "skip $name: already re-decoded"; continue; fi
  cfg=configs/alloc/$name.yaml
  grep -q "decode_merge_repeats" $cfg && { echo "FAILED $name: $cfg already sets decode_merge_repeats"; failed=$((failed + 1)); continue; }
  sed '/^model_args:/a\  decode_merge_repeats: False' $cfg > $W/nomerge.yaml
  echo "[$(date '+%F %T')] $name ($ck) on GPU $gpu"
  $PY main.py --config $W/nomerge.yaml --phase test --device $gpu --load-weights $avg --work-dir $out/ > $out.log 2>&1 \
    && grep -q "test Conv1D WER" $out.log || { echo "FAILED $name: see $out.log"; failed=$((failed + 1)); continue; }
  grep -h "test Conv1D WER" $out.log | tail -1
done
echo "[$(date '+%F %T')] REDECODE DONE ($failed failed)"
[ $failed -eq 0 ]
