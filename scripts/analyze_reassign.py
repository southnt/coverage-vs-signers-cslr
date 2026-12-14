"""Second signer assignment of 800x2 and 400x4 (make_alloc_reassign.py; run_alloc.sh reassign), seed 123 in p0-p2,
against the seed-123 runs of the original N1600_M2 and N1600_M4, CPU only. Evaluates prediction A1, recorded before
these runs (Supplementary Information, 'Recorded predictions'); everything else is descriptive.

  reassign_cells.csv    per run, read-out and cell (and 'all'): edits, reference tokens and the unrounded WER
                        (analyze_controls.cell_errors)
  reassign_checks.csv   A1 (BiLSTM, M4_ra - M2_ra < 0 in S_U T_E and > 0 in S_U T_U, in every partition; the
                        'all partitions' row holds only if every partition holds; predicted = True), and the same
                        contrast for Conv1D and the seen-signer cells and 'all' (predicted = False, descriptive)
  reassign_compare.csv  per read-out, cell and partition (and the mean of the partitions): WER of M2, M4, M2_ra and
                        M4_ra, the contrasts M4 - M2 and M4_ra - M2_ra, the assignment changes M2_ra - M2 and
                        M4_ra - M4, and their difference (M4_ra - M2_ra) - (M4 - M2)
  reassign_signers.csv  per run, read-out, unseen-signer cell and unseen signer: tokens, edits, WER
  reassign_pool.csv     unseen-signer WER per template group (T_E, pool positions of score_pool.py, T_U) of the test
                        cells and the pool test set of make_pool_eval.py, per read-out, partition ('all' = mean of the
                        three run WERs) and allocation (analyze_controls.recordings and pool_tables); written only when
                        all twelve pool evaluations pass the checks of run_pool_eval.sh

usage: python scripts/analyze_reassign.py [--out work_dir/alloc/analysis_reassign]
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_controls import cell_errors, pool_ok, pool_tables, recordings, run_dir  # noqa: E402
from score_alloc import HEADS, find_test_dir  # noqa: E402
from signer_effects import signer_rows  # noqa: E402

PARTS = ['p0', 'p1', 'p2']
ORIG = ['N1600_M2', 'N1600_M4']
NEW = ['N1600_M2_ra', 'N1600_M4_ra']
CELLS = ['seenS_seenT', 'seenS_unseenT', 'unseenS_seenT', 'unseenS_unseenT', 'all']
UNSEEN_S = ['unseenS_seenT', 'unseenS_unseenT']
GROUPS = ['T_E', '1-129', '130-300', '301-700', '701-750', 'T_U']


def checks(ce):
    """A1 and its descriptive companions: M4_ra - M2_ra per partition (unrounded)."""
    w = ce.set_index(['head', 'part', 'alloc', 'cell']).WER
    rows = []
    for head in HEADS:
        for cell in CELLS:
            sign = {'unseenS_seenT': -1, 'unseenS_unseenT': 1, 'seenS_seenT': -1, 'seenS_unseenT': 1}.get(cell)
            ok = []
            for p in PARTS:
                wa, wb = w[head, p, 'N1600_M2_ra', cell], w[head, p, 'N1600_M4_ra', cell]
                hold = None if sign is None else bool((wb - wa) * sign > 0)
                ok.append(hold)
                rows.append(dict(prediction='A1', head=head, cell=cell, A='N1600_M2_ra', B='N1600_M4_ra', part=p,
                                 WER_A=wa, WER_B=wb, change=wb - wa,
                                 condition='' if sign is None else f'B - A {"<" if sign < 0 else ">"} 0', holds=hold))
            wa, wb = (sum(w[head, p, x, cell] for p in PARTS) / 3 for x in ('N1600_M2_ra', 'N1600_M4_ra'))
            rows.append(dict(prediction='A1', head=head, cell=cell, A='N1600_M2_ra', B='N1600_M4_ra',
                             part='all partitions', WER_A=wa, WER_B=wb, change=wb - wa,
                             condition=rows[-1]['condition'], holds=None if sign is None else all(ok)))
    d = pd.DataFrame(rows)
    d['predicted'] = (d['head'] == 'BiLSTM') & d.cell.isin(UNSEEN_S)
    return d


def compare(ce):
    t = ce.pivot_table(index=['head', 'cell', 'part'], columns='alloc', values='WER')
    mean = t.groupby(['head', 'cell']).mean()
    mean['part'] = 'mean'
    t = pd.concat([t.reset_index(), mean.reset_index()], ignore_index=True)
    t['M4-M2'] = t['N1600_M4'] - t['N1600_M2']
    t['M4_ra-M2_ra'] = t['N1600_M4_ra'] - t['N1600_M2_ra']
    t['M2_ra-M2'] = t['N1600_M2_ra'] - t['N1600_M2']
    t['M4_ra-M4'] = t['N1600_M4_ra'] - t['N1600_M4']
    t['contrast_diff'] = t['M4_ra-M2_ra'] - t['M4-M2']
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='work_dir/alloc/analysis_reassign')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = [run_dir(p, a) for p in PARTS for a in ORIG + NEW]
    missing = [r for r in runs if find_test_dir(r, 'avg') is None]
    assert not missing, f'not finished: {missing}'
    ce = pd.DataFrame([x for r in runs for x in cell_errors(r)])
    ce.to_csv(f'{args.out}/reassign_cells.csv', index=False)
    ref = pd.read_csv('work_dir/alloc/analysis_controls/controls_cells.csv')
    ref = ref[ref.alloc.isin(ORIG)].set_index(['head', 'part', 'alloc', 'cell']).sort_index()
    mine = ce[ce.alloc.isin(ORIG)].set_index(['head', 'part', 'alloc', 'cell']).sort_index()
    assert len(ref) == len(mine) and ((ref.WER - mine.WER).abs() < 1e-9).all(), 'original runs differ from analyze_controls'
    ck = checks(ce)
    ck.to_csv(f'{args.out}/reassign_checks.csv', index=False, float_format='%.4f')
    cmp_ = compare(ce)
    cmp_.to_csv(f'{args.out}/reassign_compare.csv', index=False, float_format='%.4f')
    sg = pd.DataFrame([x for r in runs for x in signer_rows(r, 'avg')],
                      columns=['part', 'alloc', 'seed', 'head', 'cell', 'signer', 'n', 'err', 'WER'])
    sg.to_csv(f'{args.out}/reassign_signers.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    pd.set_option('display.max_rows', 500)
    print('== test WER per cell (seed 123; mean = mean of the three partitions)')
    t = ce.pivot_table(index=['head', 'alloc'], columns=['cell', 'part'], values='WER')
    for head in HEADS:
        print(f'-- {head}')
        print(pd.concat({c: t.loc[head][c].assign(mean=t.loc[head][c].mean(axis=1)) for c in CELLS}, axis=1)
              .reindex(ORIG + NEW).round(1).to_string())
    print('\n== A1: only rows with predicted = True are the prediction')
    print(ck.round(2).to_string(index=False))
    a1 = ck[ck.predicted & (ck.part == 'all partitions')]
    print(f'\nA1 holds: {bool(a1.holds.all())} ({", ".join(f"{c}: {h}" for c, h in zip(a1.cell, a1.holds))})')
    print('\n== old and new assignment (points; contrast_diff = (M4_ra - M2_ra) - (M4 - M2))')
    cols = ['head', 'cell', 'part', 'M4-M2', 'M4_ra-M2_ra', 'M2_ra-M2', 'M4_ra-M4', 'contrast_diff']
    print(cmp_[cols].round(2).to_string(index=False))
    m = sg.pivot_table(index=['head', 'cell', 'part', 'signer'], columns='alloc', values='WER')
    print('\n== per unseen signer: change from A to B (points); signers with the sign of the mean, of 9')
    for a, b in [('N1600_M2', 'N1600_M4'), ('N1600_M2_ra', 'N1600_M4_ra'), ('N1600_M2', 'N1600_M2_ra'),
                 ('N1600_M4', 'N1600_M4_ra')]:
        d = (m[b] - m[a]).groupby(['head', 'cell'])
        same = d.apply(lambda x: f'{(x * (1 if x.mean() > 0 else -1) > 0).sum()}/{len(x)}')
        print(f'{a} -> {b}')
        print(pd.concat({'mean': d.mean().round(1), 'same_sign': same, 'min': d.min().round(1),
                         'max': d.max().round(1)}, axis=1).to_string())
    bad = [r for r in runs if not pool_ok(r)]
    if bad:
        print(f'\n(pool test set not evaluated and checked for {bad}: no pool table)')
        return
    rec = pd.concat([recordings(p, ORIG + NEW) for p in PARTS], ignore_index=True)  # asserts pool_ok per run
    pool = pool_tables(rec)
    pool = pool[pool.grouping == 'group'].drop(columns='grouping')
    pool.to_csv(f'{args.out}/reassign_pool.csv', index=False, float_format='%.4f')
    print('\n== unseen-signer WER by template group (mean of the three seed-123 runs)')
    print(pool[pool.part == 'all'].pivot_table(index=['head', 'group'], columns='alloc', values='WER')
          .reindex(GROUPS, level='group')[ORIG + NEW].round(1).to_string())


if __name__ == '__main__':
    main()
