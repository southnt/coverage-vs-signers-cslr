"""Further checks of the allocation comparison on the 30 main-grid N=1600 runs, CPU only:

  pair_overlap.csv   per partition and allocation pair A->B: the training (signer, template) pairs of A on the
                     templates that A and B share, and how many of them B also trains on (seen-evaluation templates
                     and pool templates separately). Signers are assigned independently per allocation.
  exposure.csv       training videos and gloss tokens per training signer, partition and allocation; role = 'S_E'
                     for the two seen-evaluation signers (they cannot record the seen-evaluation templates)
  errors.csv         per read-out, cell and allocation, pooled over partitions and seeds: reference tokens,
                     substitutions, deletions and insertions (% of reference tokens, alignment of score_alloc.py),
                     and the share of test recordings whose hypothesis is exactly a training gloss sequence of the
                     allocation ('verbatim') or exactly the reference ('exact')
  unseen_tokens.csv  unseen-template reference tokens per read-out, cell and allocation: OOV share, error of the
                     in-vocabulary tokens, share of them with a novel bigram, and their error with a seen / novel bigram
                     (from tokens.csv.gz of analyze_alloc.py; error = substituted or deleted)
  ref_bins.csv       accuracy of unseen-template tokens in bins of the gloss's count in the full pool of its partition
                     (one fixed reference for all allocations; OOV tokens count as errors)
  breakeven.csv      for allocation pairs A->B, read-out and signer group (unseen or seen signers): the share p* of
                     reference tokens from seen templates above which B has the lower expected WER, p*WER_seenT +
                     (1-p)*WER_unseenT, from the cell WERs of the runs (unrounded error counts; pooled = mean over
                     the six runs, as in the paper's cell table), pooled and per partition and seed;
                     'never' / 'always' when B is worse / better in both cells
  variants.csv       cell WER over all test recordings and without the templates whose labels differ among the
                     recordings the partition uses (signer-specific label variants)
  dev_gap.csv        per run: mean development WER of both read-outs from the per-epoch evaluations at epochs
                     86-99 (excluding the averaged model) and whether the run meets the test-based criterion
                     (Conv1D WER > 45% in S_E x T_E)
  random_baseline.csv  expected coverage of a random 1,600-video baseline (not trained): k eligible recordings of
                     every seen-evaluation template are kept, the rest is drawn uniformly from the remaining eligible
                     recordings of the full pool; exact hypergeometric expectations of the templates covered and of
                     those with a single signer, per partition and k = 0, 1, 2

usage: python scripts/allocation_checks.py [--ckpt avg] [--out work_dir/alloc/analysis]   (the analyze_alloc.py output folder)
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import hypergeom  # noqa: E402
from score_alloc import CELLS, HEADS, TEST_PREFIX, align, find_test_dir, read_ctm  # noqa: E402

ALLOCS = ['N1600_M2', 'N1600_M4', 'N1600_M7', 'N1600_M2_vm', 'N1600_M4_vm']
PAIRS = [('N1600_M2', 'N1600_M4'), ('N1600_M4', 'N1600_M7'), ('N1600_M2', 'N1600_M7'),
         ('N1600_M2_vm', 'N1600_M4_vm')]
PARTS, SEEDS = ['p0', 'p1', 'p2'], ['123', '7']
REF_EDGES, REF_LABELS = [0, 1, 10, 50, 200, np.inf], ['0', '1-9', '10-49', '50-199', '200+']
DEV_LINE = re.compile(r'Epoch (\d+), dev Conv1D WER:\s*([\d.]+)%, BiLSTM WER:\s*([\d.]+)%')
AVG_EPOCHS = range(86, 100)


def info(part, alloc, split):
    return json.load(open(f'data/alloc/{part}/{alloc}/{split}_info.json', encoding='utf-8'))


def pair_overlap():
    rows = []
    for p in PARTS:
        T_E = set(json.load(open(f'data/alloc/{p}/split.json'))['eval_seen_templates'])
        D = {a: {(x['signer'], int(x['sentence_id'])) for x in info(p, a, 'train')} for a in ALLOCS}
        for a, b in PAIRS:
            common = {t for _, t in D[a]} & {t for _, t in D[b]}
            for group, keep in [('all', lambda t: True), ('T_E', lambda t: t in T_E), ('pool', lambda t: t not in T_E)]:
                da = {x for x in D[a] if x[1] in common and keep(x[1])}
                rows.append(dict(part=p, pair=f'{a}->{b}', templates=group, common_templates=len({t for _, t in da}),
                                 pairs_a=len(da), kept_in_b=len(da & D[b]), kept_pct=100 * len(da & D[b]) / len(da)))
    return pd.DataFrame(rows)


def exposure():
    rows = []
    for p in PARTS:
        S_E = set(json.load(open(f'data/alloc/{p}/split.json'))['eval_seen_signers'])
        for a in ALLOCS:
            vid, tok = collections.Counter(), collections.Counter()
            for x in info(p, a, 'train'):
                vid[x['signer']] += 1
                tok[x['signer']] += len(x['gloss_sequence'].split())
            rows += [dict(part=p, alloc=a, signer=s, role='S_E' if s in S_E else 'other', videos=vid[s], tokens=tok[s])
                     for s in sorted(vid)]
    return pd.DataFrame(rows)


def variant_templates(p):
    """Templates whose labels differ among the recordings partition p uses (training pool, test and development)."""
    by = collections.defaultdict(set)
    for split, a in [('train', 'full'), ('test', 'N1600_M2'), ('dev', 'N1600_M2')]:
        for x in info(p, a, split):
            by[x['sentence_id']].add(x['gloss_sequence'])
    return {t for t, g in by.items() if len(g) > 1}


def recordings(ckpt):
    """One row per run, read-out and test recording: cell, errors (S, D, I), verbatim / exact hypothesis, variant."""
    rows = []
    for p in PARTS:
        cells = dict(csv.reader(open(f'data/alloc/{p}/test_cells.csv')))
        var = variant_templates(p)
        for a in ALLOCS:
            sents = {x['gloss_sequence'] for x in info(p, a, 'train')}
            test = info(p, a, 'test')
            for s in SEEDS:
                tdir = find_test_dir(f'work_dir/alloc/{p}_{a}_s{s}', ckpt)
                if tdir is None:
                    raise RuntimeError(f'{p}_{a}_s{s}: no {ckpt} evaluation')
                for head, ctm in HEADS.items():
                    hyp = read_ctm(tdir + ctm)
                    for x in test:
                        r, h = x['gloss_sequence'].split(), hyp.get(x['video_id'], [])
                        e, op, ins = align(r, h)
                        rows.append(dict(part=p, alloc=a, seed=s, head=head, cell=cells[x['video_id']],
                                         variant=x['sentence_id'] in var, n=len(r), err=e, S=op.count('S'),
                                         D=op.count('D'), I=ins, verbatim=' '.join(h) in sents, exact=h == r))
    return pd.DataFrame(rows)


def errors(rec):
    g = rec.groupby(['head', 'cell', 'alloc'])
    out = g[['n', 'S', 'D', 'I', 'err']].sum()
    for c in ['S', 'D', 'I']:
        out[f'{c}_pct'] = 100 * out[c] / out.n
    out['WER'] = 100 * out.err / out.n
    out['verbatim_pct'] = 100 * g.verbatim.mean()
    out['exact_pct'] = 100 * g.exact.mean()
    return out.drop(columns=['S', 'D', 'I', 'err']).rename(columns={'n': 'tokens'}).reset_index()


def variants(rec):
    wer = lambda g: 100 * g.err.sum() / g.n.sum()
    return pd.concat({'WER_all': rec.groupby(['head', 'cell', 'alloc']).apply(wer),
                      'WER_no_variant': rec[~rec.variant].groupby(['head', 'cell', 'alloc']).apply(wer)},
                     axis=1).reset_index()


def unseen_tokens(tok):
    rows = []
    for (head, cell, alloc), g in tok[tok.cell.str.endswith('unseenT')].groupby(['head', 'cell', 'alloc']):
        iv = g[g.freq > 0]
        rows.append(dict(head=head, cell=cell, alloc=alloc, tokens=len(g), oov_pct=100 * (g.freq == 0).mean(),
                         err_pct=100 * (1 - g.correct.mean()), iv_err_pct=100 * (1 - iv.correct.mean()),
                         iv_novel_bigram_pct=100 * (1 - iv.bigram_seen.mean()),
                         iv_err_seen_bigram=100 * (1 - iv[iv.bigram_seen].correct.mean()),
                         iv_err_novel_bigram=100 * (1 - iv[~iv.bigram_seen].correct.mean())))
    return pd.DataFrame(rows)


def ref_bins(tok):
    ref = {p: collections.Counter(w for x in info(p, 'full', 'train') for w in x['gloss_sequence'].split())
           for p in PARTS}
    u = tok[tok.cell.str.endswith('unseenT')].copy()
    u['ref_count'] = [ref[p][g] for p, g in zip(u.part, u.gloss)]
    u['bin'] = pd.cut(u.ref_count, REF_EDGES, right=False, labels=REF_LABELS).astype(str)
    out = u.groupby(['head', 'bin', 'alloc']).agg(tokens=('correct', 'size'), acc=('correct', 'mean'),
                                                  oov=('freq', lambda f: (f == 0).mean()))
    out[['acc', 'oov']] *= 100
    return out.rename(columns={'acc': 'acc_pct', 'oov': 'oov_pct'}).reset_index()


def breakeven(rec):
    w = rec.groupby(['head', 'part', 'seed', 'alloc', 'cell'])[['err', 'n']].sum()
    w = (100 * w.err / w.n).unstack('cell')
    rows = []
    for head in HEADS:
        mean = w.loc[head].groupby('alloc').mean()
        for a, b in PAIRS:
            for group, s, u in [('unseen signers', 'unseenS_seenT', 'unseenS_unseenT'),
                                ('seen signers', 'seenS_seenT', 'seenS_unseenT')]:
                units = [('all', 'all', mean.loc[a], mean.loc[b])]
                units += [(p, sd, w.loc[(head, p, sd, a)], w.loc[(head, p, sd, b)]) for p in PARTS for sd in SEEDS]
                for p, sd, wa, wb in units:
                    gain, loss = wa[s] - wb[s], wb[u] - wa[u]  # B better on seen templates by gain, worse on unseen by loss
                    if gain <= 0 and loss >= 0:
                        pstar = 'never'
                    elif gain >= 0 and loss <= 0:
                        pstar = 'always'
                    else:
                        pstar = f'{loss / (loss + gain):.3f}'
                    rows.append(dict(head=head, pair=f'{a}->{b}', signers=group, part=p, seed=sd,
                                     seenT_gain=gain, unseenT_loss=loss, p_star=pstar))
    return pd.DataFrame(rows)


def random_baseline(budget=1600):
    rows = []
    for p in PARTS:
        T_E = set(json.load(open(f'data/alloc/{p}/split.json'))['eval_seen_templates'])
        elig = collections.Counter(int(x['sentence_id']) for x in info(p, 'full', 'train'))
        for k in [0, 1, 2]:
            rest, n = sum(elig.values()) - k * len(T_E), budget - k * len(T_E)
            covered = single = 0.0
            for t, e in elig.items():
                kt = k if t in T_E else 0  # recordings of t kept for sure
                X = hypergeom(rest, e - kt, n)  # further recordings of t in the random draw
                covered += 1.0 if kt else 1 - X.pmf(0)
                single += X.pmf(1 - kt) if kt <= 1 else 0.0
            rows.append(dict(part=p, k=k, templates=covered, single_signer=single, signers_per_template=budget / covered))
    return pd.DataFrame(rows)


def dev_gap(runs):
    flag = runs[(runs['head'] == 'Conv1D') & (runs.cell == 'seenS_seenT')].set_index(['part', 'alloc', 'seed']).WER > 45
    rows = []
    for p in PARTS:
        for a in ALLOCS:
            for s in SEEDS:
                d = {}
                for line in open(f'work_dir/alloc/{p}_{a}_s{s}/dev.txt'):
                    m = DEV_LINE.search(line)
                    if m:
                        # The second entry for epoch 99 evaluates the averaged model.
                        d.setdefault(int(m[1]), (float(m[2]), float(m[3])))
                last = np.array([d[e] for e in AVG_EPOCHS])
                rows.append(dict(run=f'{p}_{a}_s{s}', dev_Conv1D=last[:, 0].mean(), dev_BiLSTM=last[:, 1].mean(),
                                 dev_gap=(last[:, 0] - last[:, 1]).mean(), flagged=bool(flag[(p, a, s)])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', choices=list(TEST_PREFIX), default='avg')
    ap.add_argument('--out', default='work_dir/alloc/analysis')
    args = ap.parse_args()
    runs = pd.read_csv(f'{args.out}/runs.csv', dtype={'seed': str})
    runs = runs[runs.variant.isna() & runs.alloc.isin(ALLOCS) & runs.seed.isin(SEEDS)]
    assert len(runs.groupby(['part', 'alloc', 'seed'])) == 30, 'expected the 30 main-grid N=1600 runs in runs.csv'
    tok = pd.read_csv(f'{args.out}/tokens.csv.gz', dtype={'seed': str, 'template': str, 'signer': str},
                      low_memory=False)
    tok = tok[tok.variant.isna() & tok.alloc.isin(ALLOCS) & tok.seed.isin(SEEDS)]
    rec = recordings(args.ckpt)
    tables = {'pair_overlap': pair_overlap(), 'exposure': exposure(), 'errors': errors(rec),
              'unseen_tokens': unseen_tokens(tok), 'ref_bins': ref_bins(tok), 'breakeven': breakeven(rec),
              'variants': variants(rec), 'dev_gap': dev_gap(runs), 'random_baseline': random_baseline()}
    for name, t in tables.items():
        t.to_csv(f'{args.out}/{name}.csv', index=False, float_format='%.4f')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print('== pair overlap (% of A pairs on shared templates that B also trains on), range over partitions')
    print(tables['pair_overlap'].groupby(['pair', 'templates']).kept_pct.agg(['min', 'max']).round(1))
    e = tables['exposure']
    print('\n== training videos per signer (min-max) by role')
    print(e.groupby(['alloc', 'role']).videos.agg(['min', 'max']).unstack('role'))
    print('\n== S / D / I (% of reference tokens), verbatim training sentences and exact matches (% of recordings)')
    print(tables['errors'].set_index(['head', 'cell', 'alloc']).round(1))
    print('\n== unseen-template tokens')
    print(tables['unseen_tokens'].set_index(['head', 'cell', 'alloc']).round(1))
    print('\n== unseen-template token accuracy by full-pool count')
    print(tables['ref_bins'].pivot_table(index=['head', 'bin'], columns='alloc', values='acc_pct').loc[
        pd.IndexSlice[:, REF_LABELS], :].round(1))
    b = tables['breakeven']
    print('\n== break-even share of seen-template tokens p* (pooled; range over partition-seed pairs)')
    for (head, pair, sig), g in b.groupby(['head', 'pair', 'signers'], sort=False):
        per = g[g.part != 'all'].p_star.tolist()
        print(f'{head:6s} {pair:26s} {sig:15s} p* {g[g.part == "all"].p_star.iloc[0]:>6s}   per pair {per}')
    print('\n== cell WER without label-variant templates')
    print(tables['variants'].set_index(['head', 'cell', 'alloc']).round(1).unstack('alloc'))
    d = tables['dev_gap']
    print('\n== development Conv1D - BiLSTM gap (epochs 86-99): flagged runs vs others')
    print(d.groupby('flagged').dev_gap.agg(['min', 'max', 'count']).round(1))
    print('\n== random 1,600-video baseline (expected coverage; k recordings kept per seen-evaluation template)')
    print(tables['random_baseline'].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
