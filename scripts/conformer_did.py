"""Read-out comparison on identical tokens for the second recognizer (post hoc, CPU only).

The Conformer runs write their test hypotheses with the same file names as CoSign (local read-out:
output-hypothesis-conv-fusion-test.ctm, read as 'Conv1D'; contextual read-out: output-hypothesis-fusion-test.ctm, read
as 'BiLSTM'), so the token table, the identical-token pairs and the template-cluster bootstrap of analyze_alloc.py are
reused unchanged. Pairs: 800x2 -> 400x4 and 800x2 -> nested-signer control, both seeds, averaged checkpoints.

  conformer_pairs.csv   as pairs.csv of analyze_alloc.py: per pair, subset ('common', 'freq_matched'), partition and
                        seed and pooled ('all'): token predictions, accuracy per read-out and allocation and the
                        difference in differences DiD = (A - B)_contextual - (A - B)_local, with a template-cluster
                        bootstrap interval for the pooled rows

usage: python scripts/conformer_did.py [--runs work_dir/alloc_conformer] [--out work_dir/alloc_conformer/analysis_did]
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_alloc  # noqa: E402

PAIRS = [('N1600_M2', 'N1600_M4'), ('N1600_M2', 'N1600_M4_nest')]
EXPECTED = {f'{p}_{a}_s{s}' for p in ('p0', 'p1', 'p2') for a in ('N1600_M2', 'N1600_M4', 'N1600_M4_nest')
            for s in (123, 7)}  # 18 runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='work_dir/alloc_conformer')
    ap.add_argument('--out', default='work_dir/alloc_conformer/analysis_did')
    args = ap.parse_args()
    runs = sorted(glob.glob(f'{args.runs}/p*_N1600_*_s*'))
    tok = analyze_alloc.token_table(runs, 'avg')
    got = set(tok.run.unique())
    assert got == EXPECTED, f'scored runs differ from the expected 18: missing {sorted(EXPECTED - got)}, extra {sorted(got - EXPECTED)}'
    analyze_alloc.PAIRS = PAIRS
    pairs = analyze_alloc.pair_tables(tok, np.random.default_rng(0))
    os.makedirs(args.out, exist_ok=True)
    pairs.to_csv(f'{args.out}/conformer_pairs.csv', index=False)
    cols = ['a', 'b', 'subset', 'part', 'seed', 'predictions', 'Conv1D_a', 'Conv1D_b', 'BiLSTM_a', 'BiLSTM_b', 'DiD',
            'DiD_lo', 'DiD_hi']
    print('Conformer read-outs: Conv1D = local, BiLSTM = contextual')
    print(pairs[cols].to_string(index=False))


if __name__ == '__main__':
    main()
