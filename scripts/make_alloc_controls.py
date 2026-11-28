"""Two control allocations of the allocation study, written next to the
allocations of make_alloc_splits.py with the same test and development sets:

  N1600_M4_nest  nested-signer control: the 400 templates of N1600_M4 (T_E and the first 300 pool templates), each with
                 the two signers that N1600_M2 assigned to it plus the two least-used eligible signers not yet on it.
                 Signer counts start from the retained N1600_M2 pairs; templates are visited in a random order and ties
                 are broken at random, as in make_alloc_splits.py. Against N1600_M2 it only adds signers to the shared
                 templates and drops the other 400; against N1600_M4 it changes only the signer assignment.
  N1600_rand     constrained random draw: one recording of every seen-evaluation template, drawn uniformly from its
                 eligible signers, then 1,500 recordings drawn uniformly from the other eligible recordings of the full
                 pool (the k = 1 random baseline of allocation_checks.py); signers per template vary.

Writes data/alloc/<part>/<alloc>/{train,dev,test}_info.json (development and test sets of N1600_M2) and
data/alloc/<part>/stats_controls.csv (the columns of stats.csv for both controls and the allocations they are compared
with, plus signers per template and, for N1600_M2 pairs on the shared templates, the share each allocation keeps).

usage: python scripts/make_alloc_controls.py [--parts p0 p1 p2]
"""
import argparse
import collections
import csv
import json
import os
import pickle
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_alloc_splits import POSE, bigrams, load_labels, write_info  # noqa: E402

BUDGET = 1600


def read(part, alloc, split):
    with open(f'data/alloc/{part}/{alloc}/{split}_info.json', encoding='utf-8') as f:
        return json.load(f)


def pairs(part, alloc):
    return [(x['signer'], int(x['sentence_id'])) for x in read(part, alloc, 'train')]


def nested_signers(sp, m2, m4_templates, m=4):
    """Nested-signer control: keep the N1600_M2 pairs on the N1600_M4 templates and top every template up to m
    signers."""
    S_T, S_E, T_E = sp['train_signers'], set(sp['eval_seen_signers']), set(sp['eval_seen_templates'])
    temps = sp['eval_seen_templates'] + sp['pool_order'][:len(m4_templates) - len(T_E)]
    assert set(temps) == m4_templates, 'N1600_M4 templates are not T_E plus a pool prefix'
    kept = collections.defaultdict(list)
    for s, t in m2:
        if t in m4_templates:
            kept[t].append(s)
    assert all(len(kept[t]) == 2 for t in temps)
    used = collections.Counter({s: 0 for s in S_T})
    used.update(s for t in temps for s in kept[t])
    arng = random.Random(f"{sp['seed']}-{BUDGET}-{m}-nest")
    order_t = temps[:]
    arng.shuffle(order_t)
    out = [(s, t) for t in temps for s in kept[t]]
    for t in order_t:
        elig = [s for s in S_T if not (t in T_E and s in S_E) and s not in kept[t]]
        arng.shuffle(elig)
        for s in sorted(elig, key=lambda s: used[s])[:m - len(kept[t])]:
            used[s] += 1
            out.append((s, t))
    return out


def constrained_random(sp, full):
    """Random draw: one eligible recording of every T_E template, the rest uniform over the other eligible
    recordings."""
    S_T, S_E = sp['train_signers'], set(sp['eval_seen_signers'])
    arng = random.Random(f"{sp['seed']}-{BUDGET}-rand")
    first = [(arng.choice([s for s in S_T if s not in S_E]), t) for t in sp['eval_seen_templates']]
    rest = sorted(set(full) - set(first))
    return first + arng.sample(rest, BUDGET - len(first))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=['p0', 'p1', 'p2'])
    args = ap.parse_args()
    lab = load_labels()
    with open(POSE, 'rb') as f:
        pose = pickle.load(f)
    vid = lambda s, t: f'{s}_{t:04d}'
    for part in args.parts:
        P = f'data/alloc/{part}'
        with open(f'{P}/split.json') as f:
            sp = json.load(f)
        m2 = pairs(part, 'N1600_M2')
        m4_templates = {t for _, t in pairs(part, 'N1600_M4')}
        controls = {'N1600_M4_nest': nested_signers(sp, m2, m4_templates), 'N1600_rand': constrained_random(sp, pairs(part, 'full'))}
        dev, test = read(part, 'N1600_M2', 'dev'), read(part, 'N1600_M2', 'test')
        held = {x['video_id'] for x in dev + test}
        for name, prs in controls.items():
            ids = [vid(s, t) for s, t in prs]
            assert len(ids) == len(set(ids)) == BUDGET and not set(ids) & held, name
            write_info(f'{P}/{name}/train_info.json', ids, lab)
            for split, rows in [('dev', dev), ('test', test)]:
                write_info(f'{P}/{name}/{split}_info.json', [x['video_id'] for x in rows], lab)
        test_unseen = [x['video_id'] for x in test if int(x['sentence_id']) not in set(sp['eval_seen_templates'])]
        m2_shared = {(s, t) for s, t in m2 if t in m4_templates}
        stats = []
        for name in ['N1600_M2', 'N1600_M4', 'N1600_M4_nest', 'N1600_rand']:
            prs = pairs(part, name)
            ids = [vid(s, t) for s, t in prs]
            vocab = {w for v in ids for w in lab[v].split()}
            bg = set().union(*(bigrams(lab[v].split()) for v in ids))
            toks = [w for v in test_unseen for w in lab[v].split()]
            tb = [b for v in test_unseen for b in zip(['<s>'] + lab[v].split(), lab[v].split())]
            sig = collections.Counter(s for s, _ in prs)
            per_t = collections.Counter(t for _, t in prs)
            stats.append({'alloc': name, 'videos': len(ids), 'templates': len(per_t), 'signers': len(sig),
                          'per_signer_min': min(sig.values()), 'per_signer_max': max(sig.values()),
                          'frames': sum(len(pose[v]['keypoints']) for v in ids),
                          'tokens': sum(len(lab[v].split()) for v in ids), 'vocab': len(vocab), 'bigrams': len(bg),
                          'unseenT_test_oov_tok_pct': round(100 * sum(w not in vocab for w in toks) / len(toks), 2),
                          'unseenT_test_novel_bigram_pct': round(100 * sum(b not in bg for b in tb) / len(tb), 2),
                          'signers_per_template': dict(sorted(collections.Counter(per_t.values()).items())),
                          'm2_shared_pairs_kept_pct': round(100 * len(m2_shared & set(prs)) / len(m2_shared), 1)})
        with open(f'{P}/stats_controls.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(stats[0]))
            w.writeheader()
            w.writerows(stats)
        print(part)
        for r in stats:
            print(' ', r)


if __name__ == '__main__':
    main()
