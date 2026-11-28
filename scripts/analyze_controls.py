"""Control runs of the allocation study (make_alloc_controls.py; run_alloc.sh controls): the nested-signer control
(N1600_M4_nest) and the constrained random draw (N1600_rand), seed 123 in p0-p2, against the seed-123 runs of N1600_M2,
N1600_M4 and N1600_M7 of the same partition, CPU only. Evaluates the predictions recorded before these runs
(Supplementary Information, 'Recorded predictions').

  controls_runs.csv     per run, read-out and cell (and 'all'): WER, OOV share, in-vocabulary accuracy (score_alloc.py,
                        rounded for display)
  controls_cells.csv    per run, read-out and cell (and 'all'): edits, reference tokens and the unrounded WER from which
                        the predictions are decided
  controls_signers.csv  per run, read-out, unseen-signer cell and unseen signer: reference tokens, edits, WER
  controls_checks.csv   one row per prediction, read-out, cell and partition ('mean' = mean over the partitions): the
                        compared WERs, their difference and whether the stated condition holds
  controls_pool.csv     unseen-signer WER per template group (test cells and the pool test set of make_pool_eval.py),
                        per read-out, partition ('all' = mean of the three run WERs) and allocation: the groups of
                        score_pool.py by pool position (the nested-signer control shares the templates of
                        N1600_M4), and for N1600_rand the four membership groups against N1600_M2 (trained by
                        both, by M2 only, by rand only, by neither)
  controls_dose.csv     N1600_rand: unseen-signer WER by the number m of training recordings of the template, for
                        the pool templates (m = 0, 1, 2, 3, 4+; random by design) and separately for T_E (m >= 1 by
                        construction) and T_U (m = 0), per read-out and partition and pooled ('all', token-pooled), with
                        templates, recordings, tokens and mean reference length; subset 'no_xmatch' leaves out the
                        recordings whose label equals the training label of another template of N1600_rand

--seed 7 analyses the seed-7 control runs (predictions recorded before they started) against the seed-7 runs of the
references, into work_dir/alloc/analysis_controls_s7/. Only C1a and C4 are predictions for seed 7 (column predicted);
the other rows are computed the same way and are descriptive. That run also writes controls_seeds.csv: per control run,
read-out and cell, the WER of both seeds and their difference (seed 7 - seed 123), read from the seed-123 analysis.

usage: python scripts/analyze_controls.py [--seed 123 | --seed 7] [--out DIR]
"""
import argparse
import collections
import csv
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_alloc import HEADS, align, find_test_dir, read_ctm, score_run  # noqa: E402
from score_pool import pool_group  # noqa: E402
from signer_effects import signer_rows  # noqa: E402

PARTS = ['p0', 'p1', 'p2']
REFS = ['N1600_M2', 'N1600_M4', 'N1600_M7']
CONTROLS = ['N1600_M4_nest', 'N1600_rand']
POOL_DIR = 'test_poolsu_avg_epoch86-99_model/'
UNSEEN_S = ['unseenS_seenT', 'unseenS_unseenT']
DOSE_ORDER = ['T_U (m=0)', 'pool m=0', 'pool m=1', 'pool m=2', 'pool m=3', 'pool m=4+', 'T_E m=1', 'T_E m=2',
              'T_E m=3', 'T_E m=4+']


def run_dir(part, alloc, seed=123):
    return f'work_dir/alloc/{part}_{alloc}_s{seed}'


def info(part, alloc, split):
    return json.load(open(f'data/alloc/{part}/{alloc}/{split}_info.json', encoding='utf-8'))


def cell_errors(run):
    """Edits and reference tokens per read-out and cell (and 'all') of a run's averaged checkpoint; unrounded WER."""
    part, alloc = re.match(r'(p\d+)_(.+)_s\d+$', os.path.basename(run)).groups()
    tdir = find_test_dir(run, 'avg')
    cells = dict(csv.reader(open(f'data/alloc/{part}/test_cells.csv')))
    rows = []
    for head, ctm in HEADS.items():
        hyp = read_ctm(tdir + ctm)
        agg = collections.defaultdict(lambda: [0, 0])
        for x in info(part, alloc, 'test'):
            r = x['gloss_sequence'].split()
            e, _, _ = align(r, hyp.get(x['video_id'], []))
            for c in (cells[x['video_id']], 'all'):
                agg[c][0] += e
                agg[c][1] += len(r)
        rows += [dict(head=head, part=part, alloc=alloc, cell=c, err=e, tokens=n, WER=100 * e / n)
                 for c, (e, n) in agg.items()]
    return rows


def pool_ok(run):
    """The checks of run_pool_eval.sh on a run's pool evaluation: a test WER, no skipped recording and the development
    WER of the original evaluation of the same checkpoint."""
    log, orig = f'{run}/{POOL_DIR.rstrip("/")}.log', f'{run}/test_avg_epoch86-99_model.log'
    if not os.path.exists(log):
        return False
    text = open(log).read()
    dev = lambda t: [line.split('dev ')[-1] for line in t.splitlines() if 'dev Conv1D WER' in line][-1:]
    return 'test Conv1D WER' in text and "'video_id'" not in text and dev(text) != [] and dev(text) == dev(open(orig).read())


def checks(runs, seed=123):
    """Predictions C1a-C5 (BiLSTM, references of the same seed, unrounded WERs); for seed 7 only C1a and C4 are
    predictions, the other conditions are evaluated the same way but are descriptive."""
    w = runs.set_index(['head', 'part', 'alloc', 'cell']).WER
    rows = []

    def row(pred, cell, a, b, part, wa, wb, cond, holds):
        rows.append(dict(prediction=pred, head='BiLSTM', cell=cell, A=a, B=b, part=part, WER_A=wa, WER_B=wb,
                         change=wb - wa, condition=cond, holds=bool(holds)))

    def per_part(pred, cell, a, b, cond, test):
        """the condition in every partition; the mean row is informative and holds only if all partitions hold"""
        ok = []
        for p in PARTS:
            wa, wb = w['BiLSTM', p, a, cell], w['BiLSTM', p, b, cell]
            ok.append(test(wb - wa))
            row(pred, cell, a, b, p, wa, wb, cond, ok[-1])
        wa, wb = (sum(w['BiLSTM', p, x, cell] for p in PARTS) / 3 for x in (a, b))
        row(pred, cell, a, b, 'all partitions', wa, wb, cond, all(ok))

    def mean_signed(pred, cell, a, b, cond, test):
        wa, wb = (sum(w['BiLSTM', p, x, cell] for p in PARTS) / 3 for x in (a, b))
        row(pred, cell, a, b, 'mean', wa, wb, cond, test(wb - wa))

    per_part('C1a', 'unseenS_seenT', 'N1600_M2', 'N1600_M4_nest', 'B - A < 0', lambda d: d < 0)
    per_part('C1a', 'unseenS_unseenT', 'N1600_M2', 'N1600_M4_nest', 'B - A > 0', lambda d: d > 0)
    per_part('C1b', 'unseenS_seenT', 'N1600_M2', 'N1600_M4_nest', 'B - A <= -5', lambda d: d <= -5)
    per_part('C1b', 'unseenS_unseenT', 'N1600_M2', 'N1600_M4_nest', 'B - A >= +3', lambda d: d >= 3)
    mean_signed('C2', 'seenS_seenT', 'N1600_M2', 'N1600_M4_nest', 'mean(B - A) < 0', lambda d: d < 0)
    mean_signed('C2', 'seenS_unseenT', 'N1600_M2', 'N1600_M4_nest', 'mean(B - A) > 0', lambda d: d > 0)
    for cell in UNSEEN_S:  # C3: assignment change against allocation change; partitions reported, decided on means
        d_assign = [w['BiLSTM', p, 'N1600_M4_nest', cell] - w['BiLSTM', p, 'N1600_M4', cell] for p in PARTS]
        d_alloc = [w['BiLSTM', p, 'N1600_M4', cell] - w['BiLSTM', p, 'N1600_M2', cell] for p in PARTS]
        for p, x, y in zip(PARTS, d_assign, d_alloc):
            rows.append(dict(prediction='C3', head='BiLSTM', cell=cell, A='M4_nest - M4', B='M4 - M2', part=p,
                             WER_A=x, WER_B=y, change=abs(x) - abs(y), condition='reported', holds=None))
        a, b = sum(map(abs, d_assign)) / 3, sum(map(abs, d_alloc)) / 3
        rows.append(dict(prediction='C3', head='BiLSTM', cell=cell, A='mean |M4_nest - M4|', B='mean |M4 - M2|',
                         part='mean', WER_A=a, WER_B=b, change=a - b, condition='A < B', holds=bool(a < b)))
    per_part('C4', 'unseenS_unseenT', 'N1600_M4', 'N1600_rand', 'B - A < 0', lambda d: d < 0)
    per_part('C4', 'unseenS_seenT', 'N1600_M4', 'N1600_rand', 'B - A > 0', lambda d: d > 0)
    for cell in UNSEEN_S:  # C5: mean absolute distance, a practical-distance prediction
        d = [w['BiLSTM', p, 'N1600_rand', cell] - w['BiLSTM', p, 'N1600_M2', cell] for p in PARTS]
        for p, x in zip(PARTS, d):
            row('C5', cell, 'N1600_M2', 'N1600_rand', p, w['BiLSTM', p, 'N1600_M2', cell],
                w['BiLSTM', p, 'N1600_rand', cell], 'reported', None)
            rows[-1]['holds'] = None
        m = sum(map(abs, d)) / 3
        rows.append(dict(prediction='C5', head='BiLSTM', cell=cell, A='N1600_M2', B='N1600_rand', part='mean |B - A|',
                         WER_A=None, WER_B=None, change=m, condition='mean |B - A| <= 5', holds=bool(m <= 5)))
    d = pd.DataFrame(rows)
    d['predicted'] = d.holds.notna() & (seed == 123 or d.prediction.isin(['C1a', 'C4']))
    return d


def recordings(part, allocs, seed=123):
    """Unseen-signer recordings of the test cells and of the pool test set, scored for each allocation's run."""
    split = json.load(open(f'data/alloc/{part}/split.json'))
    S_U, T_E, T_U = set(split['unseen_signers']), set(split['eval_seen_templates']), set(split['test_unseen_templates'])
    pos = {t: i + 1 for i, t in enumerate(split['pool_order'])}
    test = [x for x in info(part, 'N1600_M2', 'test') if x['signer'] in S_U] + info(part, 'pool_su', 'test')
    assert len(test) == 3 * (100 + 750 + 100)
    m2 = {int(x['sentence_id']) for x in info(part, 'N1600_M2', 'train')}
    rand_train = info(part, 'N1600_rand', 'train')
    m_rand = collections.Counter(int(x['sentence_id']) for x in rand_train)
    owners = collections.defaultdict(set)  # training label -> templates of N1600_rand that carry it
    for x in rand_train:
        owners[x['gloss_sequence']].add(int(x['sentence_id']))
    rows = []
    for a in allocs:
        run = run_dir(part, a, seed)
        tdir = find_test_dir(run, 'avg')
        assert tdir is not None and pool_ok(run), f'{run}: evaluation missing or not checked'
        for head, ctm in HEADS.items():
            hyp = {**read_ctm(tdir + ctm), **read_ctm(f'{run}/{POOL_DIR}{ctm}')}
            for x in test:
                t, r = int(x['sentence_id']), x['gloss_sequence'].split()
                e, _, _ = align(r, hyp.get(x['video_id'], []))
                k = m_rand[t]
                kind = 'T_E' if t in T_E else 'T_U' if t in T_U else 'pool'
                rows.append(dict(head=head, part=part, alloc=a, template=t, signer=x['signer'], n=len(r), err=e,
                                 group=kind if kind != 'pool' else pool_group(pos[t]),
                                 membership=('both' if t in m2 else 'rand only') if k else
                                 ('M2 only' if t in m2 else 'neither'),
                                 dose=f'T_U (m=0)' if kind == 'T_U' else f'{kind} m={k if k < 4 else "4+"}',
                                 xmatch=bool(owners[x['gloss_sequence']] - {t})))
    return pd.DataFrame(rows)


def pool_tables(rec):
    out = []
    for by in ['group', 'membership']:
        r = rec if by == 'group' else rec[rec.alloc.isin(['N1600_M2', 'N1600_rand'])]
        e = r.groupby(['head', 'part', 'alloc', by]).agg(templates=('template', 'nunique'), tokens=('n', 'sum'),
                                                         err=('err', 'sum'))
        e['WER'] = 100 * e.err / e.tokens
        e = e.reset_index()
        mean = e.groupby(['head', 'alloc', by]).agg(templates=('templates', 'sum'), tokens=('tokens', 'sum'),
                                                    err=('err', 'sum'), WER=('WER', 'mean')).reset_index()
        out.append(pd.concat([e, mean.assign(part='all')]).rename(columns={by: 'group'}).assign(grouping=by))
    return pd.concat(out, ignore_index=True)


def dose_table(rec):
    r = rec[rec.alloc == 'N1600_rand']
    out = []
    for sub, s in [('all', r), ('no_xmatch', r[~r.xmatch])]:
        for part, g in list(s.groupby('part')) + [('all', s)]:
            t = g.groupby(['head', 'dose']).agg(recordings=('n', 'size'), tokens=('n', 'sum'), err=('err', 'sum'),
                                                ref_len=('n', 'mean'))
            t['templates'] = g[['head', 'dose', 'part', 'template']].drop_duplicates().groupby(['head', 'dose']).size()
            t['WER'] = 100 * t.err / t.tokens
            out.append(t.reset_index().assign(part=part, subset=sub))
    t = pd.concat(out, ignore_index=True)
    t['order'] = t.dose.map({d: i for i, d in enumerate(DOSE_ORDER)})
    return t.sort_values(['subset', 'head', 'part', 'order']).drop(columns='order')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=123, choices=[123, 7])
    ap.add_argument('--out', default=None, help='default work_dir/alloc/analysis_controls[_s7]')
    args = ap.parse_args()
    args.out = args.out or 'work_dir/alloc/analysis_controls' + ('' if args.seed == 123 else f'_s{args.seed}')
    os.makedirs(args.out, exist_ok=True)
    runs = [run_dir(p, a, args.seed) for p in PARTS for a in REFS + CONTROLS]
    missing = [r for r in runs if find_test_dir(r, 'avg') is None]
    assert not missing, f'not finished: {missing}'
    sc = pd.DataFrame([x for r in runs for x in score_run(r, 'avg')])
    sc.to_csv(f'{args.out}/controls_runs.csv', index=False)
    ce = pd.DataFrame([x for r in runs for x in cell_errors(r)])
    ce.to_csv(f'{args.out}/controls_cells.csv', index=False)
    assert (abs(ce.set_index(['head', 'part', 'alloc', 'cell']).WER
                - sc.set_index(['head', 'part', 'alloc', 'cell']).WER) < 0.006).all(), 'unrounded and rounded WER disagree'
    sg = pd.DataFrame([x for r in runs for x in signer_rows(r, 'avg')],
                      columns=['part', 'alloc', 'seed', 'head', 'cell', 'signer', 'n', 'err', 'WER'])
    sg.to_csv(f'{args.out}/controls_signers.csv', index=False)
    ck = checks(ce, args.seed)
    ck.to_csv(f'{args.out}/controls_checks.csv', index=False, float_format='%.2f')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    pd.set_option('display.max_rows', 500)
    print(f'== test WER per cell (seed {args.seed}; mean = mean of the three partitions)')
    cells = ['seenS_seenT', 'seenS_unseenT', 'unseenS_seenT', 'unseenS_unseenT', 'all']
    t = ce.pivot_table(index=['head', 'alloc'], columns=['cell', 'part'], values='WER')
    for head in HEADS:
        print(f'-- {head}')
        print(pd.concat({c: t.loc[head][c].assign(mean=t.loc[head][c].mean(axis=1)) for c in cells}, axis=1)
              .reindex(REFS + CONTROLS).round(1).to_string())
    print(f'\n== predictions{"" if args.seed == 123 else " (only rows with predicted = True)"}')
    print(ck.round(2).to_string(index=False))
    if args.seed != 123:
        s123 = pd.read_csv('work_dir/alloc/analysis_controls/controls_cells.csv')
        both = ce.merge(s123, on=['head', 'part', 'alloc', 'cell'], suffixes=(f'_s{args.seed}', '_s123'))
        assert len(both) == len(ce) == len(s123), 'seed-123 analysis does not match'
        both['diff'] = both[f'WER_s{args.seed}'] - both['WER_s123']
        both['mean2'] = (both[f'WER_s{args.seed}'] + both['WER_s123']) / 2
        both.to_csv(f'{args.out}/controls_seeds.csv', index=False, float_format='%.4f')
        print(f'\n== seed {args.seed} - seed 123 per run and cell (points)')
        print(both.pivot_table(index=['head', 'alloc', 'part'], columns='cell', values='diff').round(1).to_string())
        print('\n== mean of the two seeds, mean of the three partitions')
        print(both.pivot_table(index=['head', 'alloc'], columns='cell', values='mean2').reindex(REFS + CONTROLS, level=1)
              .round(1).to_string())
        print('\n== |seed 7 - seed 123| over the 6 control runs, BiLSTM, unseen-signer cells: median, max')
        x = both[(both['head'] == 'BiLSTM') & both.alloc.isin(CONTROLS) & both.cell.isin(UNSEEN_S)]['diff'].abs()
        print(f'{x.median():.2f} {x.max():.2f}')
    m = sg.pivot_table(index=['head', 'cell', 'part', 'signer'], columns='alloc', values='WER')
    print('\n== per unseen signer: change from A to B (points); signers with the sign of the mean, of 9')
    for a, b in [('N1600_M2', 'N1600_M4'), ('N1600_M2', 'N1600_M4_nest'), ('N1600_M4', 'N1600_M4_nest'),
                 ('N1600_M2', 'N1600_rand'), ('N1600_M4', 'N1600_rand')]:
        d = (m[b] - m[a]).groupby(['head', 'cell'])
        same = d.apply(lambda x: f'{(x * (1 if x.mean() > 0 else -1) > 0).sum()}/{len(x)}')
        print(f'{a} -> {b}')
        print(pd.concat({'mean': d.mean().round(1), 'same_sign': same, 'min': d.min().round(1),
                         'max': d.max().round(1)}, axis=1).to_string())
    bad = [r for r in runs if not pool_ok(r)]
    if bad:
        print(f'\n(pool test set not evaluated and checked for {bad}: no pool or dose tables)')
        return
    rec = pd.concat([recordings(p, REFS + CONTROLS, args.seed) for p in PARTS], ignore_index=True)
    pool = pool_tables(rec)
    pool.to_csv(f'{args.out}/controls_pool.csv', index=False, float_format='%.4f')
    a = pool[pool.part == 'all']
    print(f'\n== unseen-signer WER by template group (mean of the three seed-{args.seed} runs)')
    print(a[a.grouping == 'group'].pivot_table(index=['head', 'group'], columns='alloc', values='WER').round(1)
          .reindex(['T_E', '1-129', '130-300', '301-700', '701-750', 'T_U'], level='group').to_string())
    print('\n== N1600_rand against N1600_M2: membership groups (templates summed over partitions)')
    print(a[a.grouping == 'membership'].pivot_table(index=['head', 'group'], columns='alloc',
                                                     values=['WER', 'templates']).round(1).to_string())
    dose = dose_table(rec)
    dose.to_csv(f'{args.out}/controls_dose.csv', index=False, float_format='%.4f')
    print('\n== N1600_rand: unseen-signer WER by training recordings m of the template (token-pooled)')
    print(dose[dose.part == 'all'].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
