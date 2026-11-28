"""Second recognizer of the allocation study (slr_network.PoseConformer_CTC): the seed-123 runs of N1600_M2,
N1600_M4 and N1600_M4_nest in p0-p2 (run_conformer_main.sh), CPU only. Its two read-outs are written as the CTMs that
CoSign uses for Conv1D and BiLSTM; here they are called local and contextual. Evaluates the recorded predictions K1-K4
and K6 (Supplementary Information, 'Recorded predictions'; contextual read-out; the local one is reported) and puts
the cell WERs next to those of the CoSign seed-123 runs (work_dir/alloc/analysis_controls/controls_cells.csv).

  conformer_cells.csv    per run, read-out and cell (and 'all'): edits, reference tokens, unrounded WER
  conformer_signers.csv  per run, read-out, unseen-signer cell and unseen signer: tokens, edits, WER
  conformer_checks.csv   one row per prediction, read-out, cell and partition ('mean' = mean over the partitions)
  conformer_pool.csv     unseen-signer WER per template group (T_E, pool positions, T_U), read-out, partition
                         ('all' = mean of the three run WERs) and allocation
  conformer_vs_cosign.csv  partition-mean cell WERs of both recognizers

--seed 7 analyses the seed-7 runs instead (the p0 N1600_M2 / N1600_M4 ones are the evaluated development pilots)
into work_dir/alloc_conformer/analysis_s7. K1-K4 and K6 were predicted for seed 123 only, so the seed-7 rows are
reported with predicted = False; the CoSign comparison then uses the seed-7 CoSign runs of N1600_M2 and N1600_M4
(there is no seed-7 CoSign N1600_M4_nest run).

usage: python scripts/analyze_conformer.py [--seed 123|7] [--out DIR]
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_controls import POOL_DIR, cell_errors, info, pool_ok  # noqa: E402
from score_alloc import HEADS, align, find_test_dir, read_ctm  # noqa: E402
from score_pool import pool_group  # noqa: E402
from signer_effects import signer_rows  # noqa: E402

PARTS = ['p0', 'p1', 'p2']
ALLOCS = ['N1600_M2', 'N1600_M4', 'N1600_M4_nest']
READOUT = {'Conv1D': 'local', 'BiLSTM': 'contextual'}
GROUPS = ['T_E', '1-129', '130-300', '301-700', '701-750', 'T_U']


def run_dir(part, alloc, seed):
    return f'work_dir/alloc_conformer/{part}_{alloc}_s{seed}'


def checks(ce, pool, seed):
    """K1-K4 and K6 for both read-outs; only the contextual rows are predictions."""
    w = ce.set_index(['readout', 'part', 'alloc', 'cell']).WER
    pw = pool[pool.part != 'all'].set_index(['readout', 'part', 'alloc', 'group']).WER
    rows = []

    def add(pred, ro, cell, a, b, part, wa, wb, cond, holds):
        rows.append(dict(prediction=pred, readout=ro, predicted=ro == 'contextual' and seed == 123, cell=cell, A=a, B=b,
                         part=part,
                         WER_A=wa, WER_B=wb, change=wb - wa, condition=cond, holds=bool(holds)))

    for ro in READOUT.values():
        for pred, b, cell, cond, test in [
                ('K1', 'N1600_M4', 'unseenS_seenT', 'B - A < 0', lambda d: d < 0),
                ('K1', 'N1600_M4', 'unseenS_unseenT', 'B - A > 0', lambda d: d > 0),
                ('K3', 'N1600_M4_nest', 'unseenS_seenT', 'B - A < 0', lambda d: d < 0),
                ('K3', 'N1600_M4_nest', 'unseenS_unseenT', 'B - A > 0', lambda d: d > 0)]:
            ok = []
            for p in PARTS:
                wa, wb = w[ro, p, 'N1600_M2', cell], w[ro, p, b, cell]
                ok.append(test(wb - wa))
                add(pred, ro, cell, 'N1600_M2', b, p, wa, wb, cond, ok[-1])
            wa, wb = (sum(w[ro, p, x, cell] for p in PARTS) / 3 for x in ('N1600_M2', b))
            add(pred, ro, cell, 'N1600_M2', b, 'all partitions', wa, wb, cond, all(ok))
        for pred, cell, cond, test in [('K2', 'unseenS_seenT', 'mean(B - A) <= -5', lambda d: d <= -5),
                                       ('K2', 'unseenS_unseenT', 'mean(B - A) >= +2', lambda d: d >= 2),
                                       ('K6', 'seenS_seenT', 'mean(B - A) < 0', lambda d: d < 0),
                                       ('K6', 'seenS_unseenT', 'mean(B - A) > 0', lambda d: d > 0)]:
            wa, wb = (sum(w[ro, p, x, cell] for p in PARTS) / 3 for x in ('N1600_M2', 'N1600_M4'))
            add(pred, ro, cell, 'N1600_M2', 'N1600_M4', 'mean', wa, wb, cond, test(wb - wa))
        ok = []
        for p in PARTS:  # K4: unseen signers on the 400 pool templates that only M2 trains on
            wa, wb = pw[ro, p, 'N1600_M2', '301-700'], pw[ro, p, 'N1600_M4', '301-700']
            ok.append(wb - wa > 0)
            add('K4', ro, 'pool 301-700', 'N1600_M2', 'N1600_M4', p, wa, wb, 'B - A > 0', ok[-1])
        wa, wb = (sum(pw[ro, p, x, '301-700'] for p in PARTS) / 3 for x in ('N1600_M2', 'N1600_M4'))
        add('K4', ro, 'pool 301-700', 'N1600_M2', 'N1600_M4', 'all partitions', wa, wb, 'B - A > 0', all(ok))
    return pd.DataFrame(rows)


def pool_table(part, seed):
    """Unseen-signer WER per template group of the averaged checkpoints (test cells + pool test set)."""
    split = json.load(open(f'data/alloc/{part}/split.json'))
    S_U, T_E, T_U = set(split['unseen_signers']), set(split['eval_seen_templates']), set(split['test_unseen_templates'])
    pos = {t: i + 1 for i, t in enumerate(split['pool_order'])}
    test = [x for x in info(part, 'N1600_M2', 'test') if x['signer'] in S_U] + info(part, 'pool_su', 'test')
    assert len(test) == 3 * (100 + 750 + 100)
    rows = []
    for a in ALLOCS:
        run = run_dir(part, a, seed)
        tdir = find_test_dir(run, 'avg')
        assert tdir is not None and pool_ok(run), f'{run}: evaluation missing or not checked'
        for head, ctm in HEADS.items():
            hyp = {**read_ctm(tdir + ctm), **read_ctm(f'{run}/{POOL_DIR}{ctm}')}
            agg = {g: [0, 0] for g in GROUPS}
            for x in test:
                t, r = int(x['sentence_id']), x['gloss_sequence'].split()
                g = 'T_E' if t in T_E else 'T_U' if t in T_U else pool_group(pos[t])
                agg[g][0] += align(r, hyp.get(x['video_id'], []))[0]
                agg[g][1] += len(r)
            rows += [dict(readout=READOUT[head], part=part, alloc=a, group=g, err=e, tokens=n, WER=100 * e / n)
                     for g, (e, n) in agg.items()]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, choices=[123, 7], default=123)
    ap.add_argument('--out')
    args = ap.parse_args()
    args.out = args.out or 'work_dir/alloc_conformer/analysis' + ('' if args.seed == 123 else f'_s{args.seed}')
    os.makedirs(args.out, exist_ok=True)
    runs = [run_dir(p, a, args.seed) for p in PARTS for a in ALLOCS]
    missing = [r for r in runs if find_test_dir(r, 'avg') is None]
    assert not missing, f'not finished: {missing}'
    ce = pd.DataFrame([x for r in runs for x in cell_errors(r)])
    ce['readout'] = ce.pop('head').map(READOUT)
    ce.to_csv(f'{args.out}/conformer_cells.csv', index=False)
    sg = pd.DataFrame([x for r in runs for x in signer_rows(r, 'avg')],
                      columns=['part', 'alloc', 'seed', 'head', 'cell', 'signer', 'n', 'err', 'WER'])
    sg['readout'] = sg.pop('head').map(READOUT)
    sg.to_csv(f'{args.out}/conformer_signers.csv', index=False)
    pool = pd.DataFrame([x for p in PARTS for x in pool_table(p, args.seed)])
    mean = pool.groupby(['readout', 'alloc', 'group']).agg(err=('err', 'sum'), tokens=('tokens', 'sum'),
                                                          WER=('WER', 'mean')).reset_index()
    pool = pd.concat([pool, mean.assign(part='all')], ignore_index=True)
    pool.to_csv(f'{args.out}/conformer_pool.csv', index=False, float_format='%.4f')
    ck = checks(ce, pool, args.seed)
    ck.to_csv(f'{args.out}/conformer_checks.csv', index=False, float_format='%.2f')

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    pd.set_option('display.max_rows', 500)
    cells = ['seenS_seenT', 'seenS_unseenT', 'unseenS_seenT', 'unseenS_unseenT', 'all']
    t = ce.pivot_table(index=['readout', 'alloc'], columns=['cell', 'part'], values='WER')
    print(f'== Conformer test WER per cell (seed {args.seed}; mean = mean of the three partitions)')
    for ro in ['contextual', 'local']:
        print(f'-- {ro}')
        print(pd.concat({c: t.loc[ro][c].assign(mean=t.loc[ro][c].mean(axis=1)) for c in cells}, axis=1)
              .reindex(ALLOCS).round(1).to_string())
    print(f'\n== predictions (predicted = contextual read-out of seed 123; this is seed {args.seed})')
    print(ck.round(2).to_string(index=False))
    m = sg.pivot_table(index=['readout', 'cell', 'part', 'signer'], columns='alloc', values='WER')
    print('\n== per unseen signer: change from A to B (points); signers with the sign of the mean, of 9')
    for a, b in [('N1600_M2', 'N1600_M4'), ('N1600_M2', 'N1600_M4_nest'), ('N1600_M4', 'N1600_M4_nest')]:
        d = (m[b] - m[a]).groupby(['readout', 'cell'])
        same = d.apply(lambda x: f'{(x * (1 if x.mean() > 0 else -1) > 0).sum()}/{len(x)}')
        print(f'{a} -> {b}')
        print(pd.concat({'mean': d.mean().round(1), 'same_sign': same, 'min': d.min().round(1),
                         'max': d.max().round(1)}, axis=1).to_string())
    print('\n== unseen-signer WER by template group (mean of the three runs)')
    print(pool[pool.part == 'all'].pivot_table(index=['readout', 'group'], columns='alloc', values='WER')
          .reindex(GROUPS, level='group').round(1).to_string())
    if args.seed == 123:
        cos = pd.read_csv('work_dir/alloc/analysis_controls/controls_cells.csv')
    else:
        cos = pd.DataFrame([x for p in PARTS for a in ALLOCS[:2]
                            for x in cell_errors(f'work_dir/alloc/{p}_{a}_s{args.seed}')])
    cos = cos[cos.alloc.isin(ALLOCS)].assign(recognizer='CoSign')
    cos['readout'] = cos.pop('head').map(READOUT)
    both = pd.concat([cos, ce.assign(recognizer='Conformer')])
    comp = both.groupby(['recognizer', 'readout', 'alloc', 'cell']).WER.mean().unstack('cell')[cells]
    comp.to_csv(f'{args.out}/conformer_vs_cosign.csv', float_format='%.2f')
    print(f'\n== partition means, both recognizers (seed {args.seed})')
    print(comp.round(1).to_string())


if __name__ == '__main__':
    main()
