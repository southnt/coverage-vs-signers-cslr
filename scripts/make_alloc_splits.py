"""Data-allocation partitions of Isharah-1000: at a fixed number N of training videos, trade the number of distinct
sentences (templates) K against the number of signers per template M (K x M = N), and evaluate every allocation on
the same real recordings in four familiarity cells:

    seen signer   x seen template     S_E x T_E   (these (signer, template) recordings are never trained on)
    seen signer   x unseen template   S_E x T_U
    unseen signer x seen template     S_U x T_E
    unseen signer x unseen template   S_U x T_U

Only the 12 signers who recorded all 1000 sentences are used for training and test; one of the six half-coverage
signers (00x: sentences 1-500 or 501-1000) is the dev signer. Labels are the per-recording glosses of the official
Isharah-1000 annotation files; poses are the organizers' MediaPipe poses (pose_data_isharah2000_hands_lips_body.pkl).

Inputs (repo-relative):
  data/isharah1000/Annotations/isharah1000/*/*.txt     annotation files of the Isharah-1000 release
  data/pose/pose_data_isharah2000_hands_lips_body.pkl  the organizers' MediaPipe pose file for Isharah-2000 (Isharah /
                                                       SignEval 2025 download page); only its Isharah-1000 ids are used

Every allocation contains all of T_E (so the "seen" cells stay seen) and its other templates are nested prefixes of
one random order of the remaining pool; signers are assigned greedily to the least-used eligible signer, so signer
exposure stays balanced.

Vocabulary-matched allocations (--vocab-matched, written as N<n>_M<m>_vm) put a greedy set cover first: the pool
templates (ties broken by the pool order) that, added to T_E, cover every gloss of T_E + pool that is in the label of
every eligible signer of some template ("robust" glosses: a few glosses occur only in some signers' recordings and
cannot be guaranteed for any signer assignment). The remaining templates follow the pool order, so the vm template
sets are nested too and all of them contain the cover.

Writes (repo-relative):
  data/alloc/pose_isharah1000.pkl                            shared pose subset (15k ids, organizers' format)
  datasets/isharah_alloc/gloss_dict.json                     shared gloss dict (all Isharah-1000 labels)
  data/alloc/<part>/{split.json,test_cells.csv,dev_cells.csv,stats.csv}
  data/alloc/<part>/<alloc>/{train,dev,test}_info.json
  evaluation/slr_eval/isharah_alloc_<part>-groundtruth-{dev,test}.stm
  configs/dataset_configs/isharah_alloc_<part>.yaml

usage (p0; p1 and p2 add --seed 1/2 --signer-seed 0 --signer-block 1/2, so that the unseen signers are disjoint):
  python scripts/make_alloc_splits.py --part p0 --seed 0 --budget 1600 --signers-per-template 2 4 7 \
           --vocab-matched 2 4 --full
"""
import argparse
import collections
import csv
import glob
import json
import os
import pickle
import random

ANN = 'data/isharah1000/Annotations/isharah1000'
POSE_ALL = 'data/pose/pose_data_isharah2000_hands_lips_body.pkl'
POSE = 'data/alloc/pose_isharah1000.pkl'
DICT = 'datasets/isharah_alloc/gloss_dict.json'


def load_labels():
    lab = {}
    for f in sorted(glob.glob(f'{ANN}/*/*.txt')):
        with open(f, encoding='utf-8-sig') as fi:
            for r in csv.reader(fi, delimiter='|'):
                if r and r[0] != 'id':
                    lab[r[0]] = ' '.join(r[1].split())
    return lab


def write_info(path, ids, lab):
    rows = [{'signer': v.split('_')[0], 'video_id': v, 'gloss_sequence': lab[v], 'sentence_id': v.split('_')[1],
             'original_info': f'{v}|{lab[v]}\n'} for v in sorted(ids)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


def write_stm(path, ids, lab):
    with open(path, 'w', encoding='utf-8') as f:
        for v in sorted(ids):
            f.write(f'{v} 1 {v.split("_")[0]} 0.0 1.79769e+308 {lab[v]}\n')


def bigrams(g):
    return set(zip(['<s>'] + g, g + ['</s>']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--budget', type=int, nargs='+', default=[1600])
    ap.add_argument('--signers-per-template', type=int, nargs='+', default=[2, 4, 7])
    ap.add_argument('--vocab-matched', type=int, nargs='*', default=[],
                    help='signers-per-template values that also get a vocabulary-matched allocation (N<n>_M<m>_vm)')
    ap.add_argument('--full', action='store_true', help='also write the allocation that uses the whole training pool')
    ap.add_argument('--n-unseen-signers', type=int, default=3)
    ap.add_argument('--signer-seed', type=int, default=None,
                    help='seed of a signer permutation shared by several partitions (default: the partition seed)')
    ap.add_argument('--signer-block', type=int, default=0,
                    help='unseen signers = block i (of --n-unseen-signers) of the signer permutation')
    ap.add_argument('--n-eval-seen-signers', type=int, default=2)
    ap.add_argument('--n-test-unseen-templates', type=int, default=100)
    ap.add_argument('--n-eval-seen-templates', type=int, default=100)
    ap.add_argument('--n-dev-unseen-templates', type=int, default=50)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    lab = load_labels()

    # shared resources
    if not os.path.exists(DICT):
        freq = collections.Counter(w for g in lab.values() for w in g.split())
        gd = {'id2gloss': {}, 'gloss2id': {}}
        for i, g in enumerate(sorted(freq), 1):
            gd['gloss2id'][g] = {'index': i, 'frequency': freq[g]}
            gd['id2gloss'][i] = {'gloss': g, 'frequency': freq[g]}
        os.makedirs(os.path.dirname(DICT), exist_ok=True)
        with open(DICT, 'w', encoding='utf-8') as f:
            json.dump(gd, f, ensure_ascii=False)
        print(f'gloss dict: {len(freq)} glosses -> {DICT}')
    if not os.path.exists(POSE):
        with open(POSE_ALL, 'rb') as f:
            allpose = pickle.load(f)
        sub = {v: allpose[v] for v in sorted(lab)}
        os.makedirs(os.path.dirname(POSE), exist_ok=True)
        with open(POSE + '.tmp', 'wb') as f:
            pickle.dump(sub, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(POSE + '.tmp', POSE)
        print(f'pose subset: {len(sub)} ids -> {POSE}')
        del allpose

    by_signer = collections.defaultdict(set)
    for v in lab:
        s, t = v.split('_')
        by_signer[s].add(int(t))
    full = sorted(s for s, ts in by_signer.items() if len(ts) == 1000)
    half = sorted(s for s, ts in by_signer.items() if len(ts) < 1000)

    # signers
    order = full[:]
    rng.shuffle(order)
    if args.signer_seed is not None:  # unseen signers = block i of one shared permutation: disjoint across partitions
        order = full[:]
        random.Random(args.signer_seed).shuffle(order)
    nu, b = args.n_unseen_signers, args.signer_block
    assert (b + 1) * nu <= len(order), (b, nu)
    S_U = sorted(order[b * nu:(b + 1) * nu])
    S_T = sorted(set(full) - set(S_U))
    S_E = sorted(rng.sample(S_T, args.n_eval_seen_signers))
    dev_signer = rng.choice(half)
    dev_range = sorted(by_signer[dev_signer])

    # templates
    templates = list(range(1, 1001))
    in_dev = [t for t in templates if t in by_signer[dev_signer]]
    T_Udev = sorted(rng.sample(in_dev, args.n_dev_unseen_templates))
    rest = [t for t in templates if t not in T_Udev]
    T_U = sorted(rng.sample(rest, args.n_test_unseen_templates))
    rest = [t for t in rest if t not in T_U]
    half_n = args.n_eval_seen_templates // 2  # half inside the dev signer's range, so dev also has seen templates
    T_E = sorted(rng.sample([t for t in rest if t in by_signer[dev_signer]], half_n)
                 + rng.sample([t for t in rest if t not in by_signer[dev_signer]], args.n_eval_seen_templates - half_n))
    pool = [t for t in rest if t not in T_E]
    rng.shuffle(pool)  # nested order of the non-eval training templates
    T_Edev = [t for t in T_E if t in by_signer[dev_signer]]

    vid = lambda s, t: f'{s}_{t:04d}'
    test_cells = {}
    for name, ss, ts in [('seenS_seenT', S_E, T_E), ('seenS_unseenT', S_E, T_U),
                         ('unseenS_seenT', S_U, T_E), ('unseenS_unseenT', S_U, T_U)]:
        for s in ss:
            for t in ts:
                test_cells[vid(s, t)] = name
    dev_cells = {vid(dev_signer, t): ('unseenS_seenT' if t in T_E else 'unseenS_unseenT') for t in T_Edev + T_Udev}
    assert all(v in lab for v in list(test_cells) + list(dev_cells))

    P = f'data/alloc/{args.part}'
    os.makedirs(P, exist_ok=True)
    meta = {'seed': args.seed, 'unseen_signers': S_U, 'train_signers': S_T, 'eval_seen_signers': S_E,
            'dev_signer': dev_signer, 'dev_unseen_templates': T_Udev, 'test_unseen_templates': T_U,
            'eval_seen_templates': T_E, 'pool_order': pool}
    if args.signer_seed is not None:
        meta.update(signer_seed=args.signer_seed, signer_block=args.signer_block)
    with open(f'{P}/split.json', 'w') as f:
        json.dump(meta, f, indent=1)
    for name, cells in [('test', test_cells), ('dev', dev_cells)]:
        with open(f'{P}/{name}_cells.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['video_id', 'cell'])
            w.writerows(sorted(cells.items()))
        write_stm(f'evaluation/slr_eval/isharah_alloc_{args.part}-groundtruth-{name}.stm', cells, lab)
    os.makedirs('configs/dataset_configs', exist_ok=True)
    with open(f'configs/dataset_configs/isharah_alloc_{args.part}.yaml', 'w') as f:
        f.write(f'dict_path: ./{DICT}\nevaluation_dir: ./evaluation/slr_eval\n'
                f'evaluation_prefix: isharah_alloc_{args.part}-groundtruth\n')

    def eligible(t):
        return [s for s in S_T if not (t in T_E and s in S_E)]

    def assign(temps, n_budget, m, tag):
        """n_budget training videos on the templates temps (m or m - 1 signers each), least-used signer first."""
        k = len(temps)
        n_short = k * m - n_budget  # these templates get m - 1 signers so that the total is exactly n_budget
        assert 0 <= n_short < k, (n_budget, m, k)
        arng = random.Random(tag)
        order_t = temps[:]
        arng.shuffle(order_t)
        used = collections.Counter({s: 0 for s in S_T})
        ids = []
        for i, t in enumerate(order_t):
            elig = eligible(t)
            want = m - 1 if i < n_short else m
            assert want <= len(elig), (t, want, len(elig))
            arng.shuffle(elig)
            for s in sorted(elig, key=lambda s: used[s])[:want]:
                used[s] += 1
                ids.append(vid(s, t))
        return ids

    def allocate(n_budget, m):
        k = -(-n_budget // m)  # ceil
        assert args.n_eval_seen_templates <= k <= len(T_E) + len(pool), (n_budget, m, k)
        return assign(T_E + pool[:k - len(T_E)], n_budget, m, f'{args.seed}-{n_budget}-{m}')

    # greedy set cover of the robust glosses, for the vocabulary-matched allocations
    robust = {t: set.intersection(*(set(lab[vid(s, t)].split()) for s in eligible(t))) for t in T_E + pool}
    covered = set().union(*(robust[t] for t in T_E))
    missing = set().union(*robust.values()) - covered
    cover, uncovered = [], pool[:]
    while missing:
        best = max(range(len(uncovered)), key=lambda i: (len(robust[uncovered[i]] & missing), -i))
        assert robust[uncovered[best]] & missing
        cover.append(uncovered.pop(best))
        missing -= robust[cover[-1]]

    def allocate_vm(n_budget, m):
        k = -(-n_budget // m)
        assert len(T_E) + len(cover) <= k <= len(T_E) + len(pool), (n_budget, m, k, len(cover))
        return assign(T_E + cover + uncovered[:k - len(T_E) - len(cover)], n_budget, m, f'{args.seed}-{n_budget}-{m}-vm')

    allocs = {f'N{n}_M{m}': allocate(n, m) for n in args.budget for m in args.signers_per_template}
    allocs.update({f'N{n}_M{m}_vm': allocate_vm(n, m) for n in args.budget for m in args.vocab_matched})
    if args.full:
        allocs['full'] = [vid(s, t) for t in T_E + pool for s in S_T if not (t in T_E and s in S_E)]
    if args.vocab_matched:
        with open(f'{P}/vm_cover.json', 'w') as f:
            json.dump({'robust_glosses': len(set().union(*robust.values())), 'cover': cover}, f, indent=1)

    with open(POSE, 'rb') as f:
        pose = pickle.load(f)
    test_unseen = [v for v, c in test_cells.items() if c.endswith('unseenT')]
    stats = []
    for name, ids in allocs.items():
        assert not set(ids) & (set(test_cells) | set(dev_cells)), name
        for split, sel in [('train', ids), ('dev', dev_cells), ('test', test_cells)]:
            write_info(f'{P}/{name}/{split}_info.json', sel, lab)
        vocab = {w for v in ids for w in lab[v].split()}
        bg = set().union(*(bigrams(lab[v].split()) for v in ids))
        toks = [w for v in test_unseen for w in lab[v].split()]
        tb = [b for v in test_unseen for b in zip(['<s>'] + lab[v].split(), lab[v].split())]
        sig = collections.Counter(v.split('_')[0] for v in ids)
        stats.append({'alloc': name, 'videos': len(ids), 'templates': len({v.split('_')[1] for v in ids}),
                      'signers': len(sig), 'per_signer_min': min(sig.values()), 'per_signer_max': max(sig.values()),
                      'frames': sum(len(pose[v]['keypoints']) for v in ids),
                      'tokens': sum(len(lab[v].split()) for v in ids), 'vocab': len(vocab), 'bigrams': len(bg),
                      'unseenT_test_oov_tok_pct': round(100 * sum(w not in vocab for w in toks) / len(toks), 2),
                      'unseenT_test_novel_bigram_pct': round(100 * sum(b not in bg for b in tb) / len(tb), 2)})
    with open(f'{P}/stats.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    print(f'{args.part}: unseen signers {S_U}, train signers {S_T} (eval-seen {S_E}), dev signer {dev_signer}')
    print(f'templates: unseen test {len(T_U)}, unseen dev {len(T_Udev)}, eval-seen {len(T_E)}, other pool {len(pool)}')
    print(f'test cells: {dict(collections.Counter(test_cells.values()))}, dev cells: {dict(collections.Counter(dev_cells.values()))}')
    for r in stats:
        print(r)
    vocabs = {name: {w for v in ids for w in lab[v].split()} for name, ids in allocs.items()}
    for n in args.budget:
        vm = [f'N{n}_M{m}_vm' for m in args.vocab_matched]
        for a, b in zip(vm, vm[1:]):
            print(f'{a} vs {b}: glosses only in {a}: {sorted(vocabs[a] - vocabs[b])}, only in {b}: {sorted(vocabs[b] - vocabs[a])}')
    if args.vocab_matched:
        print(f'vm cover: {len(cover)} pool templates on top of T_E')


if __name__ == '__main__':
    main()
