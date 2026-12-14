"""Apply the interpretation rules of the pool-order check, recorded before its runs were trained, to its results.

Reads the outputs of paired_analysis.py --redraw (pairs.csv, summary.csv, breakeven.csv) and writes a Markdown report
(default work_dir/alloc_redraw/analysis/rules.md). Directions are those of the paper's CoSign grid (family cosign, six
pairs on the original pool order); a difference of exactly zero is a tie, counted separately from reversals. Rules use
the unrounded differences.

Rules:
  R1 all six new pairs reproduce both primary directions (BiLSTM S_U T_E < 0, S_U T_U > 0)
  R2 a single new pair reverses on an endpoint
  R3 a partition's mean over its new orders reverses
  R4 the mean over the six new pairs loses either direction
  R5 cell directions hold but the 550/950 ranking changes in some pair (su550 < 0 and su950 > 0 in the paper)
  R6 break-even shares: ranges over the new pairs next to the paper's ranges

usage: python scripts/apply_redraw_rules.py [--dir work_dir/alloc_redraw/analysis]
"""
import argparse
import sys

import numpy as np
import pandas as pd

PRIMARY = ['SUTE', 'SUTU']
SECONDARY = ['SETE', 'SETU', 'pooled', 'shared', 'omitted', 'neither', 'su550', 'su800', 'su950',
             'shared_noxm', 'omitted_noxm', 'neither_noxm', 'su550_noxm', 'su950_noxm']
PARTS = ['p0', 'p1', 'p2']


def sign(x):
    return 'tie' if x == 0 else ('-' if x < 0 else '+')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='work_dir/alloc_redraw/analysis')
    args = ap.parse_args()
    pairs = pd.read_csv(f'{args.dir}/pairs.csv')
    summ = pd.read_csv(f'{args.dir}/summary.csv')
    be = pd.read_csv(f'{args.dir}/breakeven.csv')
    fams = set(summ.family)
    if not {'cosign', 'redraw', 'redraw_new'} <= fams:
        sys.exit(f'need complete families cosign, redraw and redraw_new in summary.csv, found {sorted(fams)}')
    ref = summ[summ.family == 'cosign'].set_index(['head', 'endpoint']).delta  # paper directions
    new = pairs[(pairs.model == 'CoSign') & (pairs.seed == 123) & (pairs.order > 0)]
    if len(new.groupby(['part', 'order'])) != 6:
        sys.exit('pairs.csv does not hold the six new pairs')
    out = ['# Pool-order results against the interpretation rules', '',
           f'Source: {args.dir} (paired_analysis.py --redraw). Directions: paper CoSign grid (6 pairs). '
           'Δ = 400×4 − 800×2, WER points, unrounded for the rules.', '']

    # table: per endpoint and output, paper mean, order-0 seed-123 pairs, the six new pairs, their mean
    rows, flags = [], []
    for head in ['BiLSTM', 'Conv1D']:
        for e in PRIMARY + SECONDARY:
            want = np.sign(ref[(head, e)])
            x = new[(new['head'] == head) & (new.endpoint == e)].set_index(['part', 'order']).delta
            part_means = {p: x[p].mean() for p in PARTS}
            rev = [f'{p}/d{o}' for (p, o), d in x.items() if np.sign(d) == -want]
            ties = [f'{p}/d{o}' for (p, o), d in x.items() if d == 0]
            prev = [p for p, m in part_means.items() if np.sign(m) == -want]
            r = summ[(summ.family == 'redraw_new') & (summ['head'] == head) & (summ.endpoint == e)].iloc[0]
            rows.append(dict(head=head, endpoint=e, paper=ref[(head, e)], new_mean=x.mean(), new_min=x.min(),
                             new_max=x.max(), ci=f'[{r.ci_lo:.2f}, {r.ci_hi:.2f}]',
                             crossed='' if np.isnan(r.crossed_lo) else f'[{r.crossed_lo:.2f}, {r.crossed_hi:.2f}]',
                             reversals=', '.join(rev) or '-', ties=', '.join(ties) or '-',
                             partition_means=' '.join(f'{p} {m:+.2f}' for p, m in part_means.items()),
                             partitions_reversed=', '.join(prev) or '-',
                             mean_lost=np.sign(x.mean()) != want))
    t = pd.DataFrame(rows)
    out += ['## Paired differences, six new pairs', '',
            '| output | endpoint | paper (6) | new mean | new range | template CI | crossed CI | reversed pairs | ties | '
            'partition means (new orders) |', '|' + '---|' * 10]
    for r in t.itertuples():
        out.append(f'| {r.head} | {r.endpoint} | {r.paper:+.2f} | {r.new_mean:+.2f} | [{r.new_min:+.2f}, '
                   f'{r.new_max:+.2f}] | {r.ci} | {r.crossed} | {r.reversals} | {r.ties} | {r.partition_means} |')

    # rules
    prim = t[(t['head'] == 'BiLSTM') & t.endpoint.isin(PRIMARY)]
    r1 = all(r == '-' for r in prim.reversals) and all(x == '-' for x in prim.ties)
    rev_any = t[t.reversals != '-']
    part_rev = t[t.partitions_reversed != '-']
    lost = t[t.mean_lost]
    rank = new[(new['head'] == 'BiLSTM') & new.endpoint.isin(['su550', 'su950'])].pivot_table(
        index=['part', 'order'], columns='endpoint', values='delta')
    rank_changed = rank[~((rank.su550 < 0) & (rank.su950 > 0))]
    out += ['', '## Rules', '',
            f'- R1 (all six new pairs reproduce both primary directions, BiLSTM): **{"yes" if r1 else "no"}**',
            f'- R2 (a single new pair reverses on an endpoint): '
            + ('none' if rev_any.empty else '; '.join(f'{r.head} {r.endpoint}: {r.reversals}'
                                                      for r in rev_any.itertuples())),
            f'- R3 (a partition mean over its new orders reverses): '
            + ('none' if part_rev.empty else '; '.join(f'{r.head} {r.endpoint}: {r.partitions_reversed}'
                                                       for r in part_rev.itertuples())),
            f'- R4 (the mean over the six new pairs loses a direction): '
            + ('none' if lost.empty else '; '.join(f'{r.head} {r.endpoint}' for r in lost.itertuples())),
            f'- R5 (550/950 ranking changes in a new pair, BiLSTM): '
            + ('none' if rank_changed.empty else ', '.join(f'{p}/d{o}' for p, o in rank_changed.index)),
            f'- Ties (Δ = 0): ' + ('none' if (t.ties == '-').all() else
                                   '; '.join(f'{r.head} {r.endpoint}: {r.ties}' for r in t[t.ties != '-'].itertuples()))]

    # R6 break-even ranges
    out += ['', '## Break-even shares (R6)', '',
            '| output | quantity | paper headline | paper pairs range | new pairs range | new headline (6 new pairs) | '
            'statuses (new pairs) |', '|' + '---|' * 7]
    for head in ['BiLSTM', 'Conv1D']:
        for q in ['p_star_unseen', 'p_star_seen', 'qO_star']:
            b = be[(be['head'] == head) & (be.quantity == q)]
            pap = b[(b.family == 'cosign')]
            nw = b[(b.family == 'redraw_new')]
            ph, pp = pap[pap.part == 'all'].iloc[0], pap[pap.part != 'all']
            nh, npr = nw[nw.part == 'all'].iloc[0], nw[nw.part != 'all']
            out.append(f'| {head} | {q} | {ph.value:.3f} | [{pp.value.min():.3f}, {pp.value.max():.3f}] | '
                       f'[{npr.value.min():.3f}, {npr.value.max():.3f}] | {nh.value:.3f} | '
                       f'{ {k: int(v) for k, v in npr.status.value_counts().items()} } |')
    text = '\n'.join(out) + '\n'
    open(f'{args.dir}/rules.md', 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
