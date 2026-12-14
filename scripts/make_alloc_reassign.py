"""Second signer assignment of the two main allocations, written next to the allocations of make_alloc_splits.py with
the same test and development sets:

  N1600_M2_ra, N1600_M4_ra  the templates of N1600_M2 and N1600_M4 (T_E plus the same pool prefix) with a new signer
                            assignment. The assignment procedure of make_alloc_splits.py is unchanged (templates in a
                            random order; on each, the least-used eligible training signers, ties broken at random;
                            exact budget), only its random stream differs: the tag '<partition seed>-1600-<m>-reassign'
                            instead of '<partition seed>-1600-<m>'. Signer roles, template sets, eligibility (no
                            seen-evaluation pair), test, development and pool recordings and the per-recording labels
                            are those of the original allocations.

The script first reproduces the original N1600_M2 and N1600_M4 training sets with the original tags and stops if they
differ from the files on disk, so the new sets differ from the originals only by the random stream.

Writes data/alloc/<part>/N1600_M{2,4}_ra/{train,dev,test}_info.json (development and test sets of N1600_M2) and
data/alloc/<part>/stats_reassign.csv: the columns of stats.csv for the original and reassigned allocations, plus signers
per template and the share of (signer, template) pairs that the reassigned allocation shares with the original one of
the same M (pairs_kept_pct; for the originals 100).

usage: python scripts/make_alloc_reassign.py [--parts p0 p1 p2]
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
MS = (2, 4)


def read(part, alloc, split):
    with open(f'data/alloc/{part}/{alloc}/{split}_info.json', encoding='utf-8') as f:
        return json.load(f)


def assign(sp, m, tag):
    """make_alloc_splits.py allocate(BUDGET, m) with the random stream `tag`: the same templates and the same greedy
    least-used-signer assignment (copied unchanged; main() checks that the original tags reproduce the files)."""
    S_T, S_E, T_E, pool = sp['train_signers'], sp['eval_seen_signers'], sp['eval_seen_templates'], sp['pool_order']
    k = -(-BUDGET // m)
    assert len(T_E) <= k <= len(T_E) + len(pool), (BUDGET, m, k)  # the range check of make_alloc_splits.allocate
    temps = T_E + pool[:k - len(T_E)]
    n_short = k * m - BUDGET
    assert 0 <= n_short < k, (BUDGET, m, k)
    arng = random.Random(tag)
    order_t = temps[:]
    arng.shuffle(order_t)
    used = collections.Counter({s: 0 for s in S_T})
    out = []
    for i, t in enumerate(order_t):
        elig = [s for s in S_T if not (t in T_E and s in S_E)]
        want = m - 1 if i < n_short else m
        assert want <= len(elig), (t, want, len(elig))
        arng.shuffle(elig)
        for s in sorted(elig, key=lambda s: used[s])[:want]:
            used[s] += 1
            out.append((s, t))
    return out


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
        dev, test = read(part, 'N1600_M2', 'dev'), read(part, 'N1600_M2', 'test')
        held = {x['video_id'] for x in dev + test}
        orig, new = {}, {}
        for m in MS:
            orig[m] = assign(sp, m, f"{sp['seed']}-{BUDGET}-{m}")
            on_disk = sorted((x['signer'], int(x['sentence_id'])) for x in read(part, f'N1600_M{m}', 'train'))
            assert sorted(orig[m]) == on_disk, f'{part} N1600_M{m}: the original assignment is not reproduced'
            new[m] = assign(sp, m, f"{sp['seed']}-{BUDGET}-{m}-reassign")
            ids = [vid(s, t) for s, t in new[m]]
            assert len(ids) == len(set(ids)) == BUDGET and not set(ids) & held, (part, m)
            assert {t for _, t in new[m]} == {t for _, t in orig[m]}, (part, m)
            assert all(v in lab for v in ids), (part, m)
            name = f'N1600_M{m}_ra'
            write_info(f'{P}/{name}/train_info.json', ids, lab)
            for split, rows in [('dev', dev), ('test', test)]:
                write_info(f'{P}/{name}/{split}_info.json', [x['video_id'] for x in rows], lab)
        T_E = set(sp['eval_seen_templates'])
        test_unseen = [x['video_id'] for x in test if int(x['sentence_id']) not in T_E]
        toks = [w for v in test_unseen for w in lab[v].split()]
        tb = [b for v in test_unseen for b in zip(['<s>'] + lab[v].split(), lab[v].split())]
        stats = []
        for name, prs, ref in [(f'N1600_M{m}{suf}', p, orig[m]) for m in MS
                               for suf, p in [('', orig[m]), ('_ra', new[m])]]:
            ids = [vid(s, t) for s, t in prs]
            vocab = {w for v in ids for w in lab[v].split()}
            bg = set().union(*(bigrams(lab[v].split()) for v in ids))
            sig = collections.Counter(s for s, _ in prs)
            per_t = collections.Counter(t for _, t in prs)
            stats.append({'alloc': name, 'videos': len(ids), 'templates': len(per_t), 'signers': len(sig),
                          'per_signer_min': min(sig.values()), 'per_signer_max': max(sig.values()),
                          'frames': sum(len(pose[v]['keypoints']) for v in ids),
                          'tokens': sum(len(lab[v].split()) for v in ids), 'vocab': len(vocab), 'bigrams': len(bg),
                          'unseenT_test_oov_tok_pct': round(100 * sum(w not in vocab for w in toks) / len(toks), 2),
                          'unseenT_test_novel_bigram_pct': round(100 * sum(b not in bg for b in tb) / len(tb), 2),
                          'signers_per_template': dict(sorted(collections.Counter(per_t.values()).items())),
                          'pairs_kept_pct': round(100 * len(set(ref) & set(prs)) / len(ref), 1)})
        with open(f'{P}/stats_reassign.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(stats[0]))
            w.writeheader()
            w.writerows(stats)
        print(part)
        for r in stats:
            print(' ', r)


if __name__ == '__main__':
    main()
