"""Training configs of the CoSign runs, configs/alloc/<part>_<alloc>_s<seed>.yaml.

Every config uses the signer-independent CoSign configuration of the original repository (Double_Cosign_si.yaml) with
the allocation's manifests. Runs at N = 1600 train for 100 epochs (learning-rate steps at 60 and 85, weights averaged
over epochs 86-99); the full-pool reference trains for 40 epochs (steps at 20 and 35, averaged over 25-39).

Variants, written as a suffix of the allocation name:
  -local  only the Conv1D CTC and consistency losses (CR_ConvCTC_*, CR_Conv_*); the best development checkpoint is
          selected on the Conv1D read-out. The BiLSTM read-out of such a run is untrained.
  -long   150 epochs (steps at 90 and 128, weights averaged over epochs 129-149), from scratch with the same seed.

Sets of runs:
  main      the 35 runs of the main grid: two -local diagnostics in p0, then per partition 800x2, 400x4, 229x7 and the
            two vocabulary-matched allocations with seeds 123 and 7, and the full-pool reference with seed 123
  long      the longer-schedule runs of the p0 vocabulary-matched pair, both seeds
  controls  the nested-signer control (N1600_M4_nest) and the random draw (N1600_rand) in p0-p2; --seed 123 or 7
  reassign  the second signer assignment of 800x2 and 400x4 (N1600_M2_ra, N1600_M4_ra) in p0-p2, seed 123

Writes the missing configs of the set, stops if an existing config differs from its rendering, and prints the paths
in run order. --check renders every config of every set and compares the result with configs/alloc/: missing,
unexpected and differing files are errors.

usage: python scripts/make_alloc_configs.py (main | long | controls [--seed 7] | reassign)
       python scripts/make_alloc_configs.py --check
"""
import argparse
import glob
import os
import re

SEEDS = (123, 7)
PARTS = ('p0', 'p1', 'p2')

BASE = """# allocation study: partition {part}, allocation {data_alloc}, seed {seed}; model: {model}
work_dir: ./work_dir/alloc/{part}_{alloc}_s{seed}/
device: 0
phase: train
save_interval: 1
random_seed: {seed}
eval_interval: 1
log_interval: 100
evaluate_tool: sclite

# feeder args

feeder: SkeletonFeeder
dataset: isharah_alloc_{part}
num_worker: 10
feeder_args:
  setting: alloc
  pose_path: ./data/alloc/pose_isharah1000.pkl
  info_template: ./data/alloc/{part}/{data_alloc}/{{mode}}_info.json
  labeled_test: True
  datatype: skeleton
  split: &split [25, 46, 67, 86]
  norm_point: [0, 25, 46, 67]
  used_part: &used_part ['body', 'hand21', 'mouth_8']

# model args

model: TwoStream_Cosign
model_args:
  visual_args:
    in_channels: 2
    split: *split
    temporal_kernel: 5
    hidden_size: 1024
    modes: *used_part
    level: '1'
    adaptive: True
    CR_args:
      clip_length: 25
      ratio: 0.2
  conv_type: K3-P2-K3-P2
  loss_weights:
    CR_ConvCTC_static: 1.0
    CR_SeqCTC_static: 1.0
    CR_Conv_static: 2.0
    CR_Seq_static: 2.0
    CR_ConvCTC_motion: 1.0
    CR_SeqCTC_motion: 1.0
    CR_Conv_motion: 2.0
    CR_Seq_motion: 2.0
    CR_ConvCTC_fusion: 1.0
    CR_SeqCTC_fusion: 1.0
    CR_Conv_fusion: 2.0
    CR_Seq_fusion: 2.0
  norm_scale: 32

# optim args

batch_size: 4
test_batch_size: 4
optimizer_args:
  base_lr: 0.0002
  learning_ratio: 1
  nesterov: false
  optimizer: AdamW
  start_epoch: 0
  step:
  - 60
  - 85
  weight_decay: 0.0001
num_epoch: 100
weight_average_start: 86
"""


def runs(name, seed=123):
    """(part, alloc, seed) of a set of runs, in run order."""
    if name == 'main':
        out = [('p0', 'N1600_M2-local', 123), ('p0', 'N1600_M7-local', 123)]
        for p in PARTS:
            out += [(p, a, s) for a in ('N1600_M2', 'N1600_M4', 'N1600_M7', 'N1600_M2_vm', 'N1600_M4_vm') for s in SEEDS]
            out.append((p, 'full', 123))
        return out
    if name == 'long':
        return [('p0', f'{a}-long', s) for a in ('N1600_M2_vm', 'N1600_M4_vm') for s in SEEDS]
    if name == 'controls':
        return [(p, a, seed) for a in ('N1600_M4_nest', 'N1600_rand') for p in PARTS]
    if name == 'reassign':
        return [(p, a, 123) for p in PARTS for a in ('N1600_M2_ra', 'N1600_M4_ra')]
    raise ValueError(name)


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def render(part, alloc, seed):
    data_alloc, _, variant = alloc.partition('-')
    model = 'CoSign'
    text = BASE
    if data_alloc == 'full':
        model += ', 40-epoch schedule'
        for old, new in [('  - 60\n  - 85\n', '  - 20\n  - 35\n'), ('num_epoch: 100\n', 'num_epoch: 40\n'),
                         ('weight_average_start: 86\n', 'weight_average_start: 25\n')]:
            text = replace(text, old, new)
    if variant == 'local':
        model += ', Conv1D losses only'
        text = ''.join(l for l in text.splitlines(True) if not re.match(r'\s+CR_Seq(CTC)?_', l))
        text = replace(text, 'evaluate_tool: sclite\n', 'evaluate_tool: sclite\ndev_select: conv\n')
    elif variant == 'long':
        model += ', 150-epoch schedule'
        for old, new in [('  - 60\n  - 85\n', '  - 90\n  - 128\n'), ('num_epoch: 100\n', 'num_epoch: 150\n'),
                         ('weight_average_start: 86\n', 'weight_average_start: 129\n')]:
            text = replace(text, old, new)
    else:
        assert variant == '', alloc
    return text.format(part=part, alloc=alloc, data_alloc=data_alloc, seed=seed, model=model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('set', nargs='?', choices=['main', 'long', 'controls', 'reassign'])
    ap.add_argument('--seed', type=int, choices=SEEDS, default=123, help='seed of the control runs')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    if args.check:
        want = {f'configs/alloc/{p}_{a}_s{s}.yaml': render(p, a, s)
                for name, seed in [('main', 123), ('long', 123), ('controls', 123), ('controls', 7), ('reassign', 123)]
                for p, a, s in runs(name, seed)}
        have = set(glob.glob('configs/alloc/*.yaml'))
        missing, unexpected = sorted(set(want) - have), sorted(have - set(want))
        differ = sorted(p for p in set(want) & have if open(p).read() != want[p])
        assert not (missing or unexpected or differ), dict(missing=missing, unexpected=unexpected, differ=differ)
        print(f'{len(want)} configs reproduced')
        return
    assert args.set, 'give a set of runs or --check'
    assert args.set == 'controls' or args.seed == 123, '--seed only applies to the control runs'
    for part, alloc, seed in runs(args.set, args.seed):
        assert os.path.exists(f'data/alloc/{part}/{alloc.partition("-")[0]}/train_info.json'), (part, alloc)
        assert os.path.exists(f'configs/dataset_configs/isharah_alloc_{part}.yaml'), part
        path = f'configs/alloc/{part}_{alloc}_s{seed}.yaml'
        text = render(part, alloc, seed)
        if os.path.exists(path):
            assert open(path).read() == text, f'{path} differs from its rendering'
        else:
            with open(path, 'w') as f:
                f.write(text)
        print(path)


if __name__ == '__main__':
    main()
