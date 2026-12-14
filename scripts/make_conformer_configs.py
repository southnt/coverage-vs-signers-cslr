"""Configs of the second recognizer (slr_network.PoseConformer_CTC, adapted from the Signer-Invariant Conformer of Haque
et al.). Data, feeder, augmentation, batch size, 100-epoch schedule (learning-rate steps at 60 and 85) and weight
averaging over epochs 86-99 are those of the CoSign configs of make_alloc_configs.py; only the model block and the
optimizer values of the setting change.

  --pilot         development-only selection: p0 N1600_M2 and N1600_M4, seed 7, every setting of SETTINGS ->
                  configs/alloc_conformer/pilot/p0_<alloc>_s7_<setting>.yaml; trained with main.py, which evaluates
                  the development set only, and scored with score_dev_cells.py
  --main SETTING  N1600_M2, N1600_M4 and N1600_M4_nest in p0-p2, seed 123 -> configs/alloc_conformer/<part>_<alloc>_s123.yaml
  --seed 7        with --main: the same configs with seed 7; the p0 N1600_M2 and N1600_M4 runs of seed 7 are the two
                  pilots of the selected setting (eval_conformer_pilot.sh)

Writes the missing configs, stops if an existing config differs from its rendering, and prints the paths. --check
renders the eight pilots and the main configs of the selected setting (SELECTED) for both seeds and compares them
with configs/alloc_conformer/: missing, unexpected and differing files are errors.
usage: python scripts/make_conformer_configs.py (--pilot | --main SETTING [--seed 7] | --check)
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_alloc_configs import PARTS, render  # noqa: E402

# fixed for every setting: the published architecture (strides adapted to the feeder's temporal stride 2), x/y input
ARCH = """model: PoseConformer_CTC
model_args:
  channels: [0, 1]
  encoder_args:
    enc_channels: [512, 512, 768, 1024]
    enc_strides: [1, 2, 2, 1]
    d_model: 512
    n_layers: 6
    n_heads: 8
    ff_mult: 4
    dropout: {dropout}
    conv_kernel: 3
  loss_weights:
    CTC_contextual: 1.0
    CTC_local: 1.0
"""
FIXED = dict(betas=[0.9, 0.98], weight_decay=0.01, warmup_epochs=2, clip_grad_norm=5.0)
SETTINGS = {'lr1e-4_drop0.1': dict(lr=1e-4, dropout=0.1), 'lr1e-4_drop0.3': dict(lr=1e-4, dropout=0.3),
            'lr3e-4_drop0.1': dict(lr=3e-4, dropout=0.1), 'lr3e-4_drop0.3': dict(lr=3e-4, dropout=0.3)}
SELECTED = 'lr1e-4_drop0.3'  # the setting selected on the development pilots (select_conformer_config.py)


def render_conformer(part, alloc, seed, setting, work_dir):
    text = render(part, alloc, seed)
    r = SETTINGS[setting]
    start, end = text.index('model: TwoStream_Cosign\n'), text.index('# optim args')
    text = text[:start] + ARCH.format(dropout=r['dropout']) + '\n' + text[end:]
    subs = [
        ('model: CoSign', f'model: PoseConformer_CTC, setting {setting}'),
        (f'work_dir: ./work_dir/alloc/{part}_{alloc}_s{seed}/', f'work_dir: {work_dir}'),
        ('  base_lr: 0.0002\n', f"  base_lr: {r['lr']}\n  betas: {FIXED['betas']}\n"
                                 f"  warmup_epochs: {FIXED['warmup_epochs']}\n  clip_grad_norm: {FIXED['clip_grad_norm']}\n"),
        ('  weight_decay: 0.0001\n', f"  weight_decay: {FIXED['weight_decay']}\n"),
        ('evaluate_tool: sclite\n', 'evaluate_tool: sclite\ntrain_args:\n  fail_on_nonfinite: true\n'),
    ]
    for old, new in subs:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def pilot_configs():
    out = {}
    for setting in SETTINGS:
        for alloc in ('N1600_M2', 'N1600_M4'):
            name = f'p0_{alloc}_s7_{setting}'
            out[f'configs/alloc_conformer/pilot/{name}.yaml'] = render_conformer(
                'p0', alloc, 7, setting, f'./work_dir/alloc_conformer/pilot/{name}/')
    return out


def main_configs(setting, seed):
    out = {}
    for part in PARTS:
        for alloc in ('N1600_M2', 'N1600_M4', 'N1600_M4_nest'):
            name = f'{part}_{alloc}_s{seed}'
            out[f'configs/alloc_conformer/{name}.yaml'] = render_conformer(
                part, alloc, seed, setting, f'./work_dir/alloc_conformer/{name}/')
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--pilot', action='store_true')
    g.add_argument('--main', choices=sorted(SETTINGS))
    g.add_argument('--check', action='store_true')
    ap.add_argument('--seed', type=int, choices=[123, 7], default=123)
    args = ap.parse_args()
    assert args.main or args.seed == 123, '--seed only applies to --main'
    if args.check:
        want = {**pilot_configs(), **main_configs(SELECTED, 123), **main_configs(SELECTED, 7)}
        have = set(glob.glob('configs/alloc_conformer/**/*.yaml', recursive=True))
        missing, unexpected = sorted(set(want) - have), sorted(have - set(want))
        differ = sorted(p for p in set(want) & have if open(p).read() != want[p])
        assert not (missing or unexpected or differ), dict(missing=missing, unexpected=unexpected, differ=differ)
        print(f'{len(want)} configs reproduced')
        return
    configs = pilot_configs() if args.pilot else main_configs(args.main, args.seed)
    for path, text in configs.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            assert open(path).read() == text, f'{path} differs from its rendering'
        else:
            with open(path, 'w') as f:
                f.write(text)
        print(path)


if __name__ == '__main__':
    main()
