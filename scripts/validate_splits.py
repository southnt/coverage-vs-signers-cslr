"""Split validator of the allocation study: checks every partition and allocation written by make_alloc_splits.py
against the design (Supplementary Information, 'Manifests, split validation and reproduction commands') and prints
one line per check.
Exit status 1 if any check fails.

Per partition:
  - unseen, seen-evaluation, training and dev signers as declared in split.json; unseen signers of the partitions
    pairwise disjoint (checked across partitions)
  - test cells: sizes, and every test recording in the cell its signer and template imply
Per allocation (N1600_*, full; the pool test set pool_su of make_pool_eval.py is not an allocation):
  - training videos = N; the full pool = every (training signer, seen-evaluation or pool template) pair except the
    seen-evaluation pairs; no duplicate recording; only training signers; no test or dev recording in training;
    test and dev recordings disjoint, dev recordings only from the dev signer
  - exact-budget multiplicity: K = ceil(N / M) templates, of which K*M - N have M - 1 signers and the rest M
  - no unseen (test or dev) template in training, by template id and by gloss sequence: a training recording with
    the same gloss sequence as any recording of an unseen template counts as leakage even under another template id
  - seen-evaluation pairs (seen-evaluation signer x seen-evaluation template) never in training, while every
    seen-evaluation template is in training (by other signers)
  - signers per template (min / max), training videos per signer (min / max)
  - test and dev sets identical to those of the partition's other allocations (recording ids and labels)
  - nesting of template sets: M7 in M4 in M2, M4_vm in M2_vm, all in full
  - controls of make_alloc_controls.py: N1600_rand has N videos (signers per template vary); N1600_M4_nest has the
    templates of N1600_M4 and keeps every N1600_M2 pair on them
  - second signer assignment of make_alloc_reassign.py: N1600_M2_ra and N1600_M4_ra have the templates of N1600_M2
    and N1600_M4 (and the multiplicity, budget and signer checks above) but a different set of (signer, template)
    pairs; the share of shared pairs is printed

usage: python scripts/validate_splits.py [--root data/alloc] [--parts p0 p1 p2]
"""
import argparse
import collections
import json
import os
import re
import sys

N_TEST_CELLS = {'seenS_seenT': 200, 'seenS_unseenT': 200, 'unseenS_seenT': 300, 'unseenS_unseenT': 300}
NESTED = [('N1600_M7', 'N1600_M4'), ('N1600_M4', 'N1600_M2'), ('N1600_M4_vm', 'N1600_M2_vm'),
          ('N1600_M2', 'full'), ('N1600_M2_vm', 'full'), ('N1600_M4_nest', 'N1600_M2'), ('N1600_rand', 'full'),
          ('N1600_M4_ra', 'N1600_M2_ra'), ('N1600_M2_ra', 'full')]

failures = []


def check(ok, what):
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def load(path):
    with open(path) as f:
        return json.load(f)


def tid(rec):
    return int(rec['sentence_id'])


def validate_partition(root, part, sequences_by_template):
    split = load(os.path.join(root, part, 'split.json'))
    unseen_s, train_s = set(split['unseen_signers']), set(split['train_signers'])
    eval_s, dev_s = set(split['eval_seen_signers']), split['dev_signer']
    unseen_t = set(split['test_unseen_templates']) | set(split['dev_unseen_templates'])
    eval_t = set(split['eval_seen_templates'])
    check(not (unseen_s & train_s) and eval_s <= train_s and dev_s not in unseen_s | train_s,
          f'{part}: signer roles disjoint (unseen {sorted(unseen_s)}, seen-eval {sorted(eval_s)}, dev {dev_s})')
    check(not (unseen_t & eval_t), f'{part}: unseen and seen-evaluation templates disjoint')
    # gloss sequences of unseen templates, over every recording of the corpus that the study uses
    unseen_seqs = set().union(*(sequences_by_template[t] for t in unseen_t if t in sequences_by_template))

    cells = collections.Counter()
    with open(os.path.join(root, part, 'test_cells.csv')) as f:
        next(f)
        cell_of = dict(line.strip().split(',') for line in f if line.strip())
    allocs = sorted(d for d in os.listdir(os.path.join(root, part))
                    if d != 'pool_su' and os.path.isfile(os.path.join(root, part, d, 'train_info.json')))
    templates, eval_sets = {}, {}
    for alloc in allocs:
        d = os.path.join(root, part, alloc)
        train, test, dev = (load(os.path.join(d, f'{m}_info.json')) for m in ('train', 'test', 'dev'))
        tag = f'{part} {alloc}'
        pairs = [(r['signer'], tid(r)) for r in train]
        check(len(set(pairs)) == len(pairs) and len({r['video_id'] for r in train}) == len(train),
              f'{tag}: no duplicate training recording')
        m = re.match(r'N(\d+)_M(\d+)', alloc)
        rnd = re.match(r'N(\d+)_rand$', alloc)
        if m or rnd:
            n_budget = int((m or rnd).group(1))
            check(len(train) == n_budget, f'{tag}: {len(train)} training videos (budget {n_budget})')
            n_per = int(m.group(2)) if m else None
        else:
            pool_t = set(split['pool_order']) | eval_t
            expected = {(s, t) for s in train_s for t in pool_t} - {(s, t) for s in eval_s for t in eval_t}
            check(set(pairs) == expected, f'{tag}: {len(train)} training videos = whole pool ({len(expected)} '
                  'training-signer x template pairs without the seen-evaluation pairs)')
        check(not ({r['video_id'] for r in test} & {r['video_id'] for r in dev}), f'{tag}: test and dev disjoint')
        check({r['signer'] for r in dev} == {dev_s}, f'{tag}: dev recordings only from the dev signer')
        check({r['signer'] for r in train} <= train_s, f'{tag}: training signers are training signers only')
        held = {r['video_id'] for r in test} | {r['video_id'] for r in dev}
        check(not ({r['video_id'] for r in train} & held), f'{tag}: no test/dev recording in training')
        check(not ({tid(r) for r in train} & unseen_t), f'{tag}: no unseen template id in training')
        leak = [r['video_id'] for r in train if r['gloss_sequence'] in unseen_seqs]
        check(not leak, f'{tag}: no training recording shares a gloss sequence with an unseen template'
              + (f' ({len(leak)} do, e.g. {leak[:3]})' if leak else ''))
        check(not any(r['signer'] in eval_s and tid(r) in eval_t for r in train),
              f'{tag}: seen-evaluation pairs absent from training')
        check(eval_t <= {tid(r) for r in train}, f'{tag}: every seen-evaluation template in training')
        per_t = collections.Counter(tid(r) for r in train)
        per_s = collections.Counter(r['signer'] for r in train)
        if m:
            k = -(-n_budget // n_per)
            mult = collections.Counter(per_t.values())
            want = collections.Counter({n_per: k - (k * n_per - n_budget), n_per - 1: k * n_per - n_budget})
            check(mult == +want, f'{tag}: {k} templates, signers per template {dict(sorted(mult.items()))} '
                  f'(expected {dict(sorted((+want).items()))})')
        check(True, f'{tag}: {len(per_t)} templates, {min(per_t.values())}-{max(per_t.values())} signers per '
              f'template, {min(per_s.values())}-{max(per_s.values())} videos per signer')
        templates[alloc] = set(per_t)
        eval_sets[alloc] = (sorted((r['video_id'], r['gloss_sequence']) for r in test),
                            sorted((r['video_id'], r['gloss_sequence']) for r in dev))
        if alloc == allocs[0]:
            wrong = []
            for r in test:
                c = cell_of.get(r['video_id'])
                s_role = 'unseenS' if r['signer'] in unseen_s else 'seenS' if r['signer'] in eval_s else None
                t_role = 'unseenT' if tid(r) in unseen_t else 'seenT' if tid(r) in eval_t else None
                if c != f'{s_role}_{t_role}':
                    wrong.append(r['video_id'])
                cells[c] += 1
            check(not wrong, f'{part}: every test recording in the cell of its signer and template'
                  + (f' ({len(wrong)} not, e.g. {wrong[:3]})' if wrong else ''))
    check(dict(cells) == N_TEST_CELLS, f'{part}: test cell sizes {dict(cells)}')
    ref = eval_sets[allocs[0]]
    check(all(v == ref for v in eval_sets.values()), f'{part}: identical test and dev sets in {len(allocs)} allocations')
    for small, big in NESTED:
        if small in templates and big in templates:
            check(templates[small] <= templates[big], f'{part}: templates of {small} nested in {big}')
    if 'N1600_M4_nest' in templates:
        nest = {(r['signer'], tid(r)) for r in load(os.path.join(root, part, 'N1600_M4_nest', 'train_info.json'))}
        m2 = {(r['signer'], tid(r)) for r in load(os.path.join(root, part, 'N1600_M2', 'train_info.json'))}
        check(templates['N1600_M4_nest'] == templates['N1600_M4'] and {x for x in m2 if x[1] in templates['N1600_M4']} <= nest,
              f'{part}: N1600_M4_nest has the templates of N1600_M4 and keeps every N1600_M2 pair on them')
    for m in (2, 4):
        if f'N1600_M{m}_ra' in templates:
            check(templates[f'N1600_M{m}_ra'] == templates[f'N1600_M{m}'],
                  f'{part}: N1600_M{m}_ra has the templates of N1600_M{m}')
            new, old = ({(r['signer'], tid(r)) for r in load(os.path.join(root, part, a, 'train_info.json'))}
                        for a in (f'N1600_M{m}_ra', f'N1600_M{m}'))
            check(new != old, f'{part}: N1600_M{m}_ra assigns signers differently from N1600_M{m} '
                  f'({100 * len(new & old) / len(old):.1f}% of the pairs shared)')
    return unseen_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/alloc')
    ap.add_argument('--parts', nargs='+', default=['p0', 'p1', 'p2'])
    args = ap.parse_args()
    # gloss sequences per template over all recordings the partitions use (train pool, dev and test)
    sequences_by_template = collections.defaultdict(set)
    for part in args.parts:
        for m in ('train', 'dev', 'test'):
            for r in load(os.path.join(args.root, part, 'full', f'{m}_info.json')):
                sequences_by_template[tid(r)].add(r['gloss_sequence'])
    owners = collections.defaultdict(set)
    for t, seqs in sequences_by_template.items():
        for s in seqs:
            owners[s].add(t)
    shared = {s: ts for s, ts in owners.items() if len(ts) > 1}
    print(f'info {len(sequences_by_template)} templates; {sum(len(v) > 1 for v in sequences_by_template.values())} '
          f'with signer-specific label variants; {len(shared)} gloss sequences shared by >1 template id')
    unseen = [validate_partition(args.root, p, sequences_by_template) for p in args.parts]
    check(all(not (a & b) for i, a in enumerate(unseen) for b in unseen[i + 1:]),
          f'unseen signers pairwise disjoint across partitions ({len(set().union(*unseen))} distinct)')
    print(f'{len(failures)} failed check(s)')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
