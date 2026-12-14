"""Scores of the exploratory pool test set (make_pool_eval.py, run_pool_eval.sh) for the 18 main N=1600 runs, CPU
only. The recordings of the unseen signers S_U are
grouped by template: the seen-evaluation templates T_E and the unseen test templates T_U (original test set) and the
pool templates by their position in the pool order (new test set), 1-129 (trained by M2, M4 and M7), 130-300 (M2 and
M4), 301-700 (M2 only) and 701-750 (none).

  pool_groups.csv    per read-out, partition, seed, allocation and group: recordings, templates, reference tokens,
                     errors, S / D / I and OOV tokens (not in the run's training labels), WER; part 'all' sums tokens
                     and errors of the six runs (WER = token-pooled, WER_runmean = mean of the run WERs; recordings and
                     templates are those of one run per partition). subset 'no_xmatch' leaves out the
                     recordings whose label equals a training label of another template in any main allocation of the
                     partition (the same recordings for every allocation)
  pool_mixtures.csv  per read-out, allocation pair A->B, subset and partition-seed pair ('all' = mean of the six run
                     WERs): WER of A and B on the templates both trained on, on those only A trained on and on those
                     neither trained on; q_O* = the share of only-A tokens above which A has the lower expected WER
                     when no token comes from templates neither trained on; and the WER over two fixed template sets,
                     S800 (the 800 templates M2 trains on) and S950 (every template except the 50 unseen development
                     templates)
  pool_signers.csv   per read-out, unseen signer, allocation and group: WER, mean of the two seeds' run WERs

usage: python scripts/score_pool.py [--out work_dir/alloc/analysis]   (the analyze_alloc.py output folder)
"""
import argparse
import collections
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_alloc import HEADS, align, find_test_dir, read_ctm  # noqa: E402

ALLOCS = {'N1600_M2': 700, 'N1600_M4': 300, 'N1600_M7': 129}  # allocation: pool prefix it trains on
PARTS, SEEDS = ['p0', 'p1', 'p2'], ['123', '7']
GROUPS = ['T_E', '1-129', '130-300', '301-700', '701-750', 'T_U']
# templates both allocations / only the first / neither trained on, for each pair
PAIRS = {('N1600_M2', 'N1600_M4'): (['T_E', '1-129', '130-300'], ['301-700'], ['701-750', 'T_U']),
         ('N1600_M4', 'N1600_M7'): (['T_E', '1-129'], ['130-300'], ['301-700', '701-750', 'T_U'])}
SCENARIOS = {'S800': ['T_E', '1-129', '130-300', '301-700'], 'S950': GROUPS}
POOL_DIR = 'test_poolsu_avg_epoch86-99_model/'


def info(part, alloc, split):
    return json.load(open(f'data/alloc/{part}/{alloc}/{split}_info.json', encoding='utf-8'))


def pool_group(pos):
    return '1-129' if pos <= 129 else '130-300' if pos <= 300 else '301-700' if pos <= 700 else '701-750'


def variant_count(parts):
    """Templates whose labels differ among the recordings used, over all partitions, without and with pool_su."""
    by, by_pool = collections.defaultdict(set), collections.defaultdict(set)
    for p in parts:
        for split, a in [('train', 'full'), ('test', 'N1600_M2'), ('dev', 'N1600_M2'), ('test', 'pool_su')]:
            for x in info(p, a, split):
                by_pool[x['sentence_id']].add(x['gloss_sequence'])
                if a != 'pool_su':
                    by[x['sentence_id']].add(x['gloss_sequence'])
    many = lambda d: {t for t, g in d.items() if len(g) > 1}
    return len(many(by)), len(many(by_pool)), sorted(many(by_pool) - many(by))


def recordings():
    rows = []
    for p in PARTS:
        split = json.load(open(f'data/alloc/{p}/split.json'))
        S_U, T_E, T_U = set(split['unseen_signers']), set(split['eval_seen_templates']), set(split['test_unseen_templates'])
        group = {t: pool_group(i + 1) for i, t in enumerate(split['pool_order'])}
        group.update({t: 'T_E' for t in T_E})
        group.update({t: 'T_U' for t in T_U})
        test = [x for x in info(p, 'N1600_M2', 'test') if x['signer'] in S_U] + info(p, 'pool_su', 'test')
        assert len(test) == 3 * (100 + 750 + 100)
        train = {a: info(p, a, 'train') for a in ALLOCS}
        for a, k in ALLOCS.items():  # the groups follow from the manifests
            assert {int(x['sentence_id']) for x in train[a]} == T_E | set(split['pool_order'][:k]), (p, a)
        # labels of training recordings per template, over the three allocations
        other = collections.defaultdict(set)
        for a in ALLOCS:
            for x in train[a]:
                other[x['gloss_sequence']].add(int(x['sentence_id']))
        for a in ALLOCS:
            vocab = {w for x in train[a] for w in x['gloss_sequence'].split()}
            for s in SEEDS:
                run = f'work_dir/alloc/{p}_{a}_s{s}'
                tdir = find_test_dir(run, 'avg')
                assert tdir is not None and os.path.isdir(f'{run}/{POOL_DIR}'), f'{run}: evaluation missing'
                for head, ctm in HEADS.items():
                    hyp = {**read_ctm(tdir + ctm), **read_ctm(f'{run}/{POOL_DIR}{ctm}')}
                    for x in test:
                        t, r = int(x['sentence_id']), x['gloss_sequence'].split()
                        e, op, ins = align(r, hyp.get(x['video_id'], []))
                        rows.append(dict(head=head, part=p, seed=s, alloc=a, group=group[t], template=t,
                                         signer=x['signer'], n=len(r),
                                         err=e, S=op.count('S'), D=op.count('D'), I=ins,
                                         oov=sum(w not in vocab for w in r),
                                         xmatch=bool(other[x['gloss_sequence']] - {t})))
    return pd.DataFrame(rows)


def subsets(rec):
    return [('all', rec), ('no_xmatch', rec[~rec.xmatch])]


def groups(rec):
    out, keys = [], ['head', 'alloc', 'group']
    for sub, r in subsets(rec):
        g = r.groupby(['head', 'part', 'seed', 'alloc', 'group'])
        t = g[['n', 'err', 'S', 'D', 'I', 'oov']].sum()
        t['recordings'], t['templates'] = g.size(), g.template.nunique()
        t = t.reset_index()
        t['WER_runmean'] = 100 * t.err / t.n
        s = t.groupby(keys)
        a = s[['n', 'err', 'S', 'D', 'I', 'oov']].sum()  # pooled over the six runs
        a['WER_runmean'] = s.WER_runmean.mean()
        one = t[t.seed == SEEDS[0]].groupby(keys)  # recordings and templates of one run per partition
        a['recordings'], a['templates'] = one.recordings.sum(), one.templates.sum()
        t = pd.concat([t, a.reset_index().assign(part='all', seed='')], ignore_index=True)
        for c in ['err', 'S', 'D', 'I', 'oov']:
            t[f'{c}_pct'] = 100 * t[c] / t.n
        out.append(t.rename(columns={'err_pct': 'WER', 'n': 'tokens'}).assign(subset=sub))
    return pd.concat(out, ignore_index=True)


def mixtures(rec):
    rows = []
    for sub, r in subsets(rec):
        e = r.groupby(['head', 'part', 'seed', 'alloc', 'group'])[['err', 'n']].sum()

        def wer(sets):  # per run WER over a set of groups; 'all' = mean of the six run WERs
            x = e[e.index.get_level_values('group').isin(sets)].groupby(['head', 'part', 'seed', 'alloc']).sum()
            w = (100 * x.err / x.n).unstack('alloc')
            m = w.groupby('head').mean()
            m.index = pd.MultiIndex.from_tuples([(h, 'all', '') for h in m.index], names=w.index.names)
            return pd.concat([w, m])
        for (a, b), (both, only_a, neither) in PAIRS.items():
            WB, WO, WN = wer(both), wer(only_a), wer(neither)
            S = {name: wer(sets) for name, sets in SCENARIOS.items()}
            for key in WB.index:
                gain, loss = WB.loc[key, a] - WB.loc[key, b], WO.loc[key, b] - WO.loc[key, a]
                q = 'never' if gain <= 0 and loss >= 0 else 'always' if gain >= 0 and loss <= 0 else \
                    f'{gain / (gain + loss):.3f}'
                row = dict(head=key[0], pair=f'{a}->{b}', subset=sub, part=key[1], seed=key[2],
                           both_A=WB.loc[key, a], both_B=WB.loc[key, b], onlyA_A=WO.loc[key, a],
                           onlyA_B=WO.loc[key, b], neither_A=WN.loc[key, a], neither_B=WN.loc[key, b], q_O_star=q)
                for name, w in S.items():
                    row[f'{name}_A'], row[f'{name}_B'] = w.loc[key, a], w.loc[key, b]
                rows.append(row)
    return pd.DataFrame(rows)


def signers(rec):
    e = rec.groupby(['head', 'part', 'signer', 'seed', 'alloc', 'group'])[['err', 'n']].sum()
    w = (100 * e.err / e.n).groupby(['head', 'part', 'signer', 'alloc', 'group']).mean()
    return w.rename('WER').reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='work_dir/alloc/analysis')
    args = ap.parse_args()
    rec = recordings()
    g, m, sg = groups(rec), mixtures(rec), signers(rec)
    sg.to_csv(f'{args.out}/pool_signers.csv', index=False, float_format='%.4f')
    g.to_csv(f'{args.out}/pool_groups.csv', index=False, float_format='%.4f')
    m.to_csv(f'{args.out}/pool_mixtures.csv', index=False, float_format='%.4f')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    old, new, added = variant_count(PARTS)
    print(f'label-variant templates over all recordings used: {old} without, {new} with the pool test set {added}')
    print('cross-template label matches (recordings, per partition and group):')
    print(rec[(rec['head'] == 'BiLSTM') & (rec.alloc == 'N1600_M2') & (rec.seed == '123') & rec.xmatch]
          .groupby(['part', 'group']).size())
    a = g[(g.part == 'all')].set_index(['subset', 'head', 'group', 'alloc'])
    print('\n== WER per group (token-pooled / mean of run WERs), OOV %, S / D / I %')
    print(a[['recordings', 'templates', 'tokens', 'WER', 'WER_runmean', 'oov_pct', 'S_pct', 'D_pct', 'I_pct']]
          .round(2).unstack('alloc').loc[:, ['WER', 'WER_runmean', 'oov_pct']].reindex(GROUPS, level='group'))
    print(a.loc['all'][['S_pct', 'D_pct', 'I_pct']].round(1).unstack('alloc').reindex(GROUPS, level='group'))
    w = sg.pivot_table(index=['head', 'part', 'signer', 'group'], columns='alloc', values='WER')
    print('\n== unseen signers (of 9) for whom B is worse than A, per group; range of the change B - A')
    for a, b in PAIRS:
        d = (w[b] - w[a]).groupby(['head', 'group'])
        print(f'{a} -> {b}')
        print(pd.concat({'worse': d.apply(lambda x: f'{(x > 0).sum()}/{len(x)}'), 'min': d.min().round(1),
                         'max': d.max().round(1)}, axis=1).reindex(GROUPS, level='group'))
    print('\n== mixtures (A -> B): WER of A / B on templates both / only A / neither trained, q_O*, scenarios')
    cols = ['both_A', 'both_B', 'onlyA_A', 'onlyA_B', 'neither_A', 'neither_B', 'q_O_star', 'S800_A', 'S800_B',
            'S950_A', 'S950_B']
    print(m.set_index(['subset', 'head', 'pair', 'part', 'seed'])[cols].round(2).to_string())


if __name__ == '__main__':
    main()
