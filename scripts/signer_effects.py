"""Allocation effects per held-out signer and per partition: WER of every unseen signer in the two
unseen-signer cells, per run and read-out, from the test hypotheses of the finished runs, and the paired changes
between allocations with the seeds averaged. Six partition x seed pairs are not independent replications, so this
table shows how many of the nine unseen signers follow each pooled effect.

  signers.csv          part, alloc, seed, head, cell, signer, n (reference tokens), err (edits), WER
  signer_effects.csv   head, cell, pair A->B, part, signer, WER A, WER B, change B - A (seeds averaged)

Prints, per read-out, cell and allocation pair, the mean change and how many of the nine signers change in the
pooled direction.

usage: python scripts/signer_effects.py [--ckpt avg] [--out work_dir/alloc/analysis]   (the analyze_alloc.py output folder)
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_alloc import HEADS, TEST_PREFIX, align, find_test_dir, read_ctm  # noqa: E402

UNSEEN_S = ['unseenS_seenT', 'unseenS_unseenT']
ALLOCS = ['N1600_M2', 'N1600_M4', 'N1600_M7', 'N1600_M2_vm', 'N1600_M4_vm']
PAIRS = [('N1600_M2', 'N1600_M4'), ('N1600_M4', 'N1600_M7'), ('N1600_M2', 'N1600_M7'),
         ('N1600_M2_vm', 'N1600_M4_vm')]


def signer_rows(run, ckpt):
    part, alloc, seed = re.match(r'(p\d+)_(.+)_s(\d+)$', os.path.basename(run.rstrip('/'))).groups()
    tdir = find_test_dir(run, ckpt)
    if tdir is None:
        raise RuntimeError(f'{run}: no {ckpt} evaluation')
    ref = {x['video_id']: x['gloss_sequence'].split()
           for x in json.load(open(f'data/alloc/{part}/{alloc}/test_info.json', encoding='utf-8'))}
    cells = dict(csv.reader(open(f'data/alloc/{part}/test_cells.csv')))
    rows = []
    for head, ctm in HEADS.items():
        hyp = read_ctm(tdir + ctm)
        agg = collections.defaultdict(lambda: [0, 0])
        for v, r in ref.items():
            if cells[v] in UNSEEN_S:
                e, _, _ = align(r, hyp.get(v, []))
                a = agg[cells[v], v.split('_')[0]]
                a[0] += len(r)
                a[1] += e
        rows += [(part, alloc, int(seed), head, c, s, n, e, 100 * e / n) for (c, s), (n, e) in agg.items()]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', choices=list(TEST_PREFIX), default='avg')
    ap.add_argument('--out', default='work_dir/alloc/analysis')
    args = ap.parse_args()
    runs = sorted(r for a in ALLOCS for r in glob.glob(f'work_dir/alloc/p[0-9]_{a}_s*'))
    assert len(runs) == 30, f'expected the 30 main-grid N=1600 runs, found {len(runs)}'
    d = pd.DataFrame([x for run in runs for x in signer_rows(run, args.ckpt)],
                     columns=['part', 'alloc', 'seed', 'head', 'cell', 'signer', 'n', 'err', 'WER'])
    d.to_csv(f'{args.out}/signers.csv', index=False)
    m = d.groupby(['head', 'cell', 'part', 'signer', 'alloc']).WER.mean().unstack('alloc')
    eff = []
    for a, b in PAIRS:
        e = m[[a, b]].rename(columns={a: 'WER_A', b: 'WER_B'}).assign(pair=f'{a}->{b}')
        e['change'] = e.WER_B - e.WER_A
        eff.append(e.reset_index())
    eff = pd.concat(eff)[['head', 'cell', 'pair', 'part', 'signer', 'WER_A', 'WER_B', 'change']]
    eff.to_csv(f'{args.out}/signer_effects.csv', index=False, float_format='%.4f')  # summary below: unrounded
    for (head, cell, pair), g in eff.groupby(['head', 'cell', 'pair'], sort=False):
        sign = 1 if g.change.mean() > 0 else -1
        part_mean = g.groupby('part').change.mean().round(1).to_dict()
        print(f'{head:6s} {cell:15s} {pair:26s} mean {g.change.mean():+6.1f}  same sign {(g.change * sign > 0).sum()}/9'
              f'  range [{g.change.min():+.1f}, {g.change.max():+.1f}]  by partition {part_mean}')


if __name__ == '__main__':
    main()
