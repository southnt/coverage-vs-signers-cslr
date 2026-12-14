"""New pool orders of the two main allocations (the pool-order check), written next to data/alloc:

  N1600_M2_d<d>, N1600_M4_d<d>   800x2 and 400x4 of every partition rebuilt on new random orders d = 1, 2 of the
                                 partition's 750 pool templates. Signer roles, T_E, T_U, the unseen development
                                 templates, the test, development and pool test recordings and the per-recording labels
                                 are those of data/alloc/<part>. The templates of order d are T_E plus a prefix of the new
                                 pool order (700 for 800x2, 300 for 400x4), so 400x4 is nested in 800x2 within an order.

The assignment is that of make_alloc_splits.py, unchanged, with the original random stream '<partition seed>-1600-<m>'.
Because T_E comes first, every eligible-signer list has the same length at the same position and the stream is consumed
identically: position i of the template list receives the same signers as in the original allocation. The training
pairs on T_E and the recordings per signer are therefore identical, and the signers of pool position i move from the
original pool template to the new one; template membership and signer-template pairing change together. The script
first reproduces the original N1600_M2 and N1600_M4 training sets and stops if they differ from the files on disk, and
checks all of the above.

New pool order d: sorted(pool), shuffled by random.Random('redraw-<part>-d<d>').

Writes (nothing under data/alloc or configs/alloc is changed):
  data/alloc_redraw/<part>/{split.json,test_cells.csv,dev_cells.csv,full}  symlinks to data/alloc/<part>, so that
      python scripts/validate_splits.py --root data/alloc_redraw   checks the new allocations
  data/alloc_redraw/<part>/redraw.json             the pool order of every new order and the random streams
  data/alloc_redraw/<part>/N1600_M{2,4}_d<d>/{train,dev,test}_info.json
  data/alloc_redraw/<part>/stats_redraw.csv        the columns of stats.csv for the original and new allocations, plus
                                                   the templates and (signer, template) pairs shared with the original
                                                   allocation of the same M
  configs/alloc_redraw/<part>_N1600_M{2,4}_d<d>_s<seed>.yaml   configs/alloc/<part>_N1600_M{2,4}_s<seed>.yaml with the
                                                   work_dir work_dir/alloc_redraw/... and the new manifests

usage: python scripts/make_alloc_redraw.py [--parts p0 p1 p2] [--orders 1 2] [--seed 123]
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
from make_alloc_reassign import BUDGET, MS, assign, read  # noqa: E402

SRC, DST = 'data/alloc', 'data/alloc_redraw'
PREFIX = {2: 700, 4: 300}  # pool templates after T_E: K - |T_E|


def draw_order(part, pool, d):
    order = sorted(pool)
    random.Random(f'redraw-{part}-d{d}').shuffle(order)
    return order


def positions(sp, m, tag):
    """Signers per position of the template list T_E + pool prefix, as assign() fills it."""
    temps = sp['eval_seen_templates'] + sp['pool_order'][:PREFIX[m]]
    pos = {t: i for i, t in enumerate(temps)}
    out = collections.defaultdict(set)
    for s, t in assign(sp, m, tag):
        out[pos[t]].add(s)
    return dict(out)


def link(src, dst):
    rel = os.path.relpath(src, os.path.dirname(dst))
    if os.path.islink(dst):
        assert os.readlink(dst) == rel, (dst, os.readlink(dst), rel)
    else:
        assert not os.path.exists(dst), f'{dst} exists and is not the expected symlink'
        os.symlink(rel, dst)


def write_config(part, m, d, seed):
    src = f'configs/alloc/{part}_N1600_M{m}_s{seed}.yaml'
    with open(src) as f:
        text = f.read()
    lines = text.split('\n')
    assert lines[0].startswith('#'), src
    lines[0] = f'# allocation study: partition {part}, allocation N1600_M{m}_d{d} (new pool order {d}); otherwise {src}'
    text = '\n'.join(lines)
    reps = [(f'work_dir: ./work_dir/alloc/{part}_N1600_M{m}_s{seed}/',
             f'work_dir: ./work_dir/alloc_redraw/{part}_N1600_M{m}_d{d}_s{seed}/'),
            (f'info_template: ./data/alloc/{part}/N1600_M{m}/{{mode}}_info.json',
             f'info_template: ./{DST}/{part}/N1600_M{m}_d{d}/{{mode}}_info.json')]
    for a, b in reps:
        assert text.count(a) == 1, (src, a)
        text = text.replace(a, b)
    os.makedirs('configs/alloc_redraw', exist_ok=True)
    out = f'configs/alloc_redraw/{part}_N1600_M{m}_d{d}_s{seed}.yaml'
    with open(out, 'w') as f:
        f.write(text)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=['p0', 'p1', 'p2'])
    ap.add_argument('--orders', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--seed', type=int, default=123, help='training seed of the configs')
    args = ap.parse_args()
    assert BUDGET == 1600 and tuple(MS) == (2, 4)
    lab = load_labels()
    with open(POSE, 'rb') as f:
        pose = pickle.load(f)
    vid = lambda s, t: f'{s}_{t:04d}'
    configs = []
    for part in args.parts:
        P, Q = f'{SRC}/{part}', f'{DST}/{part}'
        os.makedirs(Q, exist_ok=True)
        for name in ('split.json', 'test_cells.csv', 'dev_cells.csv', 'full'):
            link(f'{P}/{name}', f'{Q}/{name}')
        with open(f'{P}/split.json') as f:
            sp = json.load(f)
        T_E, pool = sp['eval_seen_templates'], sp['pool_order']
        assert len(T_E) == 100 and len(pool) == 750
        dev, test = read(part, 'N1600_M2', 'dev'), read(part, 'N1600_M2', 'test')
        held = {x['video_id'] for x in dev + test}
        with open(f'{P}/pool_su/test_info.json', encoding='utf-8') as f:
            pool_test = {x['video_id'] for x in json.load(f)}
        assert pool_test == {vid(s, t) for s in sp['unseen_signers'] for t in pool}, part
        unseen_t = set(sp['test_unseen_templates']) | set(sp['dev_unseen_templates'])
        unseen_seqs = {g for v, g in lab.items() if int(v.split('_')[1]) in unseen_t}
        orig, orig_pos = {}, {}
        for m in MS:
            tag = f"{sp['seed']}-{BUDGET}-{m}"
            orig[m] = assign(sp, m, tag)
            on_disk = sorted((x['signer'], int(x['sentence_id'])) for x in read(part, f'N1600_M{m}', 'train'))
            assert sorted(orig[m]) == on_disk, f'{part} N1600_M{m}: the original assignment is not reproduced'
            orig_pos[m] = positions(sp, m, tag)
        meta = {'source': P, 'assignment_tags': {f'M{m}': f"{sp['seed']}-{BUDGET}-{m}" for m in MS}, 'draws': {}}
        new = {}
        for d in args.orders:
            order = draw_order(part, pool, d)
            assert sorted(order) == sorted(pool) and order != pool
            sp_d = dict(sp, pool_order=order)
            meta['draws'][f'd{d}'] = {'shuffle_tag': f'redraw-{part}-d{d}', 'pool_order': order}
            for m in MS:
                tag = f"{sp['seed']}-{BUDGET}-{m}"
                prs = assign(sp_d, m, tag)
                ids = [vid(s, t) for s, t in prs]
                temps = {t for _, t in prs}
                assert len(ids) == len(set(ids)) == BUDGET, (part, d, m)
                assert temps == set(T_E) | set(order[:PREFIX[m]]), (part, d, m)
                assert all(v in lab for v in ids), (part, d, m)
                assert not set(ids) & (held | pool_test), (part, d, m)
                assert not temps & unseen_t and not {lab[v] for v in ids} & unseen_seqs, (part, d, m)
                # same signers at every position, identical pairs on T_E, identical videos per signer
                assert positions(sp_d, m, tag) == orig_pos[m], (part, d, m)
                assert {p for p in prs if p[1] in T_E} == {p for p in orig[m] if p[1] in T_E}, (part, d, m)
                assert collections.Counter(s for s, _ in prs) == collections.Counter(s for s, _ in orig[m])
                new[(d, m)] = prs
                name = f'N1600_M{m}_d{d}'
                write_info(f'{Q}/{name}/train_info.json', ids, lab)
                for split, rows in [('dev', dev), ('test', test)]:
                    write_info(f'{Q}/{name}/{split}_info.json', [x['video_id'] for x in rows], lab)
                configs.append(write_config(part, m, d, args.seed))
            assert {t for _, t in new[(d, 4)]} <= {t for _, t in new[(d, 2)]}, (part, d)
        with open(f'{Q}/redraw.json', 'w') as f:
            json.dump(meta, f, indent=1)

        test_unseen = [x['video_id'] for x in test if int(x['sentence_id']) not in set(T_E)]
        toks = [w for v in test_unseen for w in lab[v].split()]
        tb = [b for v in test_unseen for b in zip(['<s>'] + lab[v].split(), lab[v].split())]
        stats = []
        rows = [(f'N1600_M{m}', orig[m], orig[m]) for m in MS]
        rows += [(f'N1600_M{m}_d{d}', new[(d, m)], orig[m]) for d in args.orders for m in MS]
        for name, prs, ref in rows:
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
                          'templates_kept': len(set(per_t) & {t for _, t in ref}),
                          'pairs_kept': len(set(prs) & set(ref))})
        with open(f'{Q}/stats_redraw.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(stats[0]))
            w.writeheader()
            w.writerows(stats)
        print(f'{part}: unseen signers {sp["unseen_signers"]}, seen-evaluation {sp["eval_seen_signers"]}')
        for r in stats:
            print(' ', r)
    print('configs:')
    for c in configs:
        print(' ', c)


if __name__ == '__main__':
    main()
