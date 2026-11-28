"""Setting selection and development criterion of the second recognizer, as recorded before the first pilot
(Supplementary Information, 'Recorded predictions'): contextual read-out of the averaged checkpoints of the
development-only pilots (p0, N1600_M2 and N1600_M4, seed 7). The score of a setting is the equal-weight mean of the
four development WERs (M2, M4) x (dev_seenT, dev_unseenT); the lowest score wins, ties (< 0.05 points) go to the
smaller learning rate, then to the larger dropout; a setting with a missing or stopped run is excluded. Development
criterion (K5): score <= CoSign reference + 10, the reference being the same mean for the seed-7 CoSign runs of p0.
selection.csv marks the selected setting (chosen) and whether it passed K5 (k5_passed); run_conformer_main.sh accepts
only a setting with both.

usage: python scripts/select_conformer_config.py [--out work_dir/alloc_conformer/pilot/selection.csv]
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_conformer_configs import SETTINGS  # noqa: E402
from score_dev_cells import score  # noqa: E402

ALLOCS = ('N1600_M2', 'N1600_M4')
PILOT = 'work_dir/alloc_conformer/pilot/p0_{alloc}_s7_{setting}'
COSIGN = 'work_dir/alloc/p0_{alloc}_s7'


def setting_score(runs, avg_dir=False):
    cells = []
    for run in runs:
        w = score(run, avg_dir)['contextual']
        cells += [w['dev_seenT'], w['dev_unseenT']]
    return sum(cells) / len(cells), cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='work_dir/alloc_conformer/pilot/selection.csv')
    args = ap.parse_args()
    ref, ref_cells = setting_score([COSIGN.format(alloc=a) for a in ALLOCS], avg_dir=True)
    rows = []
    for name, r in SETTINGS.items():
        runs = [PILOT.format(alloc=a, setting=name) for a in ALLOCS]
        try:
            s, cells = setting_score(runs)
        except (AssertionError, FileNotFoundError) as e:  # missing, unfinished or stopped run
            rows.append(dict(setting=name, **r, score=None, excluded=str(e)))
            continue
        rows.append(dict(setting=name, **r, M2_seenT=cells[0], M2_unseenT=cells[1], M4_seenT=cells[2],
                         M4_unseenT=cells[3], score=s, excluded=''))
    t = pd.DataFrame(rows)
    ok = t[t.score.notna()].copy()
    if ok.empty:
        if os.path.exists(args.out):
            os.remove(args.out)
        sys.exit(f'no setting has two finished pilots:\n{t.to_string(index=False)}')
    best = ok.score.min()
    tied = ok[ok.score < best + 0.05].sort_values(['lr', 'dropout'], ascending=[True, False])
    chosen = tied.iloc[0]
    passed = bool(chosen.score <= ref + 10)
    t['chosen'] = t.setting == chosen.setting
    t['k5_passed'] = t.chosen & passed
    t.assign(lr=t.lr.map('{:.0e}'.format)).to_csv(args.out, index=False, float_format='%.2f')
    pd.set_option('display.width', 200)
    print(t.round(2).to_string(index=False))
    print(f'\nCoSign reference (seed 7, p0, contextual): cells {[round(c, 2) for c in ref_cells]} -> {ref:.2f}; '
          f'limit {ref + 10:.2f}')
    print(f'chosen {chosen.setting} (score {chosen.score:.2f}); development criterion K5 '
          f'{"PASSED" if passed else "FAILED"}')


if __name__ == '__main__':
    main()
