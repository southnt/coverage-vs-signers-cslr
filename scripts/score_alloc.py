"""Score data-allocation runs per familiarity cell, for both decoding heads, from the raw test hypotheses.

For every run directory work_dir/alloc/<part>_<alloc>[-<variant>]_s<seed>/test_<ckpt>/ it reports, per cell (the
variant, e.g. 'local', is a training change on the same data allocation):
  WER        corpus WER on the full references
  oov%       share of reference tokens that never occur in that run's training labels (OOV for the allocation)
  iv_acc / iv_sub / iv_del   in-vocabulary reference tokens that are correct / substituted / deleted, from the
             Levenshtein alignment against the ORIGINAL reference (a vocabulary-controlled view that does not
             change the alignment, since smaller template sets also cover fewer glosses)
  ins        insertions per reference token
  acc_seenbg / acc_novelbg   accuracy of in-vocabulary reference tokens whose (previous, current) gloss bigram does /
             does not occur in that run's training labels

usage: python scripts/score_alloc.py work_dir/alloc/p0_* [--ckpt avg|best|avg_nomerge] [--csv out.csv]
"""
import argparse
import collections
import csv
import glob
import json
import os
import re

CELLS = ['seenS_seenT', 'seenS_unseenT', 'unseenS_seenT', 'unseenS_unseenT']
HEADS = {'Conv1D': 'output-hypothesis-conv-fusion-test.ctm', 'BiLSTM': 'output-hypothesis-fusion-test.ctm'}


def align(ref, hyp):
    """Levenshtein distance, per reference position 'C'orrect / 'S'ubstituted / 'D'eleted, and insertion count."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    op, ins, i, j = ['D'] * n, 0, n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            op[i - 1] = 'C' if ref[i - 1] == hyp[j - 1] else 'S'
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            ins += 1
            j -= 1
    return d[n][m], op, ins


def read_ctm(path):
    hyp = collections.defaultdict(list)
    with open(path, encoding='utf-8') as f:
        for line in f:
            p = line.split()
            if len(p) >= 5:
                hyp[p[0]].append(p[4])
    return hyp


# evaluation directory prefix per checkpoint type; avg_nomerge = averaged weights re-decoded without merging repeated
# glosses (redecode_nomerge.sh)
TEST_PREFIX = {'avg': 'avg_epoch', 'best': 'best_dev', 'avg_nomerge': 'nomerge_avg_epoch'}


def find_test_dir(run, ckpt):
    """The run's evaluation directory for the checkpoint type (TEST_PREFIX), or None while the run is not finished
    (RESULT.txt of train_test_avg.sh ends with 'done' only after every evaluation succeeded) or, for avg_nomerge,
    not yet re-decoded."""
    res = os.path.join(run, 'RESULT.txt')
    lines = open(res).read().strip().splitlines() if os.path.exists(res) else []
    if not lines or not re.search(r'\] done$', lines[-1]):
        return None
    tests = sorted(glob.glob(f'{run}/test_{TEST_PREFIX[ckpt]}*/'))
    if not tests and ckpt == 'avg_nomerge':
        return None
    if len(tests) != 1:
        raise RuntimeError(f'{run}: expected one {ckpt} evaluation directory, found {tests}')
    log = tests[0].rstrip('/') + '.log'
    if not os.path.exists(log) or 'test Conv1D WER' not in open(log).read():
        raise RuntimeError(f'{log}: missing or without a test WER')
    return tests[0]


def run_heads(variant):
    """Heads to score: the BiLSTM head of a local-only run is untrained."""
    return {h: c for h, c in HEADS.items() if not (variant == 'local' and h == 'BiLSTM')}


def score_run(run, ckpt):
    m = re.match(r'(p\d+)_(.+)_s(\d+)$', os.path.basename(run.rstrip('/')))
    if not os.path.isdir(run) or m is None:  # e.g. score CSVs next to the run directories
        return []
    part, alloc, seed = m.groups()
    data_alloc, _, variant = alloc.partition('-')
    tdir = find_test_dir(run, ckpt)
    if tdir is None:
        return []
    train = json.load(open(f'data/alloc/{part}/{data_alloc}/train_info.json', encoding='utf-8'))
    vocab, bigr = set(), set()
    for x in train:
        g = x['gloss_sequence'].split()
        vocab |= set(g)
        bigr |= set(zip(['<s>'] + g, g))
    ref = {x['video_id']: x['gloss_sequence'].split()
           for x in json.load(open(f'data/alloc/{part}/{data_alloc}/test_info.json', encoding='utf-8'))}
    cells = dict(csv.reader(open(f'data/alloc/{part}/test_cells.csv')))
    rows = []
    for head, ctm in run_heads(variant).items():
        hyp = read_ctm(tdir + ctm)
        agg = {c: collections.Counter() for c in CELLS + ['all']}
        for v, r in ref.items():
            h = hyp.get(v, [])
            e, op, ins = align(r, h)
            for c in (cells[v], 'all'):
                a = agg[c]
                a['n'] += 1
                a['err'] += e
                a['tok'] += len(r)
                a['ins'] += ins
                for i, w in enumerate(r):
                    if w not in vocab:
                        a['oov'] += 1
                        continue
                    a['iv'] += 1
                    a[f'iv_{op[i]}'] += 1
                    key = 'seenbg' if (('<s>' if i == 0 else r[i - 1]), w) in bigr else 'novelbg'
                    a[f'n_{key}'] += 1
                    a[f'ok_{key}'] += op[i] == 'C'
        for c, a in agg.items():
            rows.append({'part': part, 'alloc': data_alloc, 'variant': variant, 'seed': seed, 'ckpt': os.path.basename(tdir.rstrip('/'))[5:],
                         'head': head, 'cell': c, 'n': a['n'],
                         'WER': round(100 * a['err'] / a['tok'], 2),
                         'oov%': round(100 * a['oov'] / a['tok'], 2),
                         'iv_acc': round(100 * a['iv_C'] / max(a['iv'], 1), 1),
                         'iv_sub': round(100 * a['iv_S'] / max(a['iv'], 1), 1),
                         'iv_del': round(100 * a['iv_D'] / max(a['iv'], 1), 1),
                         'ins': round(100 * a['ins'] / a['tok'], 1),
                         'acc_seenbg': round(100 * a['ok_seenbg'] / max(a['n_seenbg'], 1), 1),
                         'acc_novelbg': round(100 * a['ok_novelbg'] / max(a['n_novelbg'], 1), 1),
                         'n_novelbg': a['n_novelbg']})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--ckpt', choices=list(TEST_PREFIX), default='avg')
    ap.add_argument('--csv')
    args = ap.parse_args()
    rows = [r for run in args.runs for r in score_run(run, args.ckpt)]
    if not rows:
        print('no finished runs')
        return
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for head in HEADS:
        print(f'\n== {head} head ({args.ckpt} checkpoint): WER / oov% / iv_acc / ins / acc seen-bigram / acc novel-bigram')
        print(f'{"run":22s}' + ''.join(f'{c:>40s}' for c in CELLS + ['all']))
        for key in sorted({(r['part'], r['alloc'] + ('-' + r['variant'] if r['variant'] else ''), r['seed'])
                           for r in rows}):
            cell = {r['cell']: r for r in rows if r['head'] == head and
                    (r['part'], r['alloc'] + ('-' + r['variant'] if r['variant'] else ''), r['seed']) == key}
            if not cell:
                continue
            print(f'{key[0] + " " + key[1] + " s" + key[2]:22s}' + ''.join(
                f'{c["WER"]:7.2f}{c["oov%"]:6.1f}{c["iv_acc"]:7.1f}{c["ins"]:6.1f}{c["acc_seenbg"]:7.1f}{c["acc_novelbg"]:7.1f}'
                for c in (cell[x] for x in CELLS + ['all'])))


if __name__ == '__main__':
    main()
