"""Descriptive checks, CPU only, from the manifests and the scored runs:

  vm_composition.csv   per partition and allocation (800x2, 400x4 and their vocabulary-matched variants): templates,
                       pool templates, how many of these belong to the greedy cover of the matched variants
                       (vm_cover.json), mean training-sentence length in glosses, and the share of training tokens whose
                       gloss occurs fewer than 50 times in the partition's full pool
  template_overlap.csv for each ordered pair of partitions: shared unseen test templates, shared seen-evaluation
                       templates and templates that are unseen test templates in the first and seen-evaluation
                       templates in the second (template roles are drawn independently per partition)
  partition_cells.csv  BiLSTM and Conv1D test WER of 800x2, 400x4 and 229x7 per partition (mean of the two seeds' run
                       WERs) in the four cells, and the gap S_U T_E - S_E T_E (the same seen-evaluation templates read
                       by unseen and by seen signers)
  signer_cells.csv     per unseen signer: test WER on seen and unseen templates under 800x2 and 400x4, both seeds
                       pooled (error counts of signers.csv)
  pose_quality.csv     per signer of the pose file (all 15,000 Isharah-1000 recordings): videos, mean frames per video
                       and the share of frames in which the right / left hand landmarks are all zero (no hand detected;
                       the released MediaPipe landmarks carry no confidence scores), averaged over the signer's videos
  label_variants.csv   all 15,000 Isharah-1000 annotations: templates, recordings, templates with a recording whose
                       label differs from the template's most frequent label, such recordings, and templates with
                       exactly one of them
  rare_bin.csv         unseen-template test tokens whose gloss occurs 1-9 times in the partition's full pool (the
                       rarest bin of the frequency-bin table), main-grid runs only: tokens, accuracy, out-of-vocabulary
                       share and the mean / median training count of the gloss in the allocation, per allocation and
                       read-out (from tokens.csv.gz of analyze_alloc.py)

usage: python scripts/descriptive_checks.py [--analysis work_dir/alloc/analysis] [--out work_dir/alloc/analysis_checks]
       (--analysis: the analyze_alloc.py output folder)
"""
import argparse
import collections
import itertools
import json
import os

import pandas as pd

PARTS = ['p0', 'p1', 'p2']
ALLOCS = ['N1600_M2', 'N1600_M4', 'N1600_M2_vm', 'N1600_M4_vm']
RARE = 50


def norm(t):
    return str(int(t)) if str(t).isdigit() else str(t)


def vm_composition():
    rows = []
    for p in PARTS:
        split = json.load(open(f'data/alloc/{p}/split.json'))
        cover = set(map(norm, json.load(open(f'data/alloc/{p}/vm_cover.json'))['cover']))
        t_e = set(map(norm, split['eval_seen_templates']))
        ref = collections.Counter(w for x in json.load(open(f'data/alloc/{p}/full/train_info.json', encoding='utf-8'))
                                  for w in x['gloss_sequence'].split())
        for a in ALLOCS:
            tr = json.load(open(f'data/alloc/{p}/{a}/train_info.json', encoding='utf-8'))
            temps = {norm(x['sentence_id']) for x in tr}
            pool = temps - t_e
            toks = [w for x in tr for w in x['gloss_sequence'].split()]
            rows.append(dict(part=p, alloc=a, templates=len(temps), pool_templates=len(pool),
                             cover_in_pool=len(pool & cover), cover_share_pct=100 * len(pool & cover) / len(pool),
                             mean_len=len(toks) / len(tr), rare_token_pct=100 * sum(ref[w] < RARE for w in toks) / len(toks)))
    return pd.DataFrame(rows)


def template_overlap():
    s = {p: json.load(open(f'data/alloc/{p}/split.json')) for p in PARTS}
    get = lambda p, k: set(map(norm, s[p][k]))  # noqa: E731
    rows = []
    for a, b in itertools.permutations(PARTS, 2):
        rows.append(dict(a=a, b=b,
                         TU_TU=len(get(a, 'test_unseen_templates') & get(b, 'test_unseen_templates')),
                         TE_TE=len(get(a, 'eval_seen_templates') & get(b, 'eval_seen_templates')),
                         TU_a_TE_b=len(get(a, 'test_unseen_templates') & get(b, 'eval_seen_templates'))))
    return pd.DataFrame(rows)


def partition_cells(analysis):
    r = pd.read_csv(f'{analysis}/runs.csv')
    r = r[r.variant.isna() & r.ckpt.str.startswith('avg') & r.alloc.isin(['N1600_M2', 'N1600_M4', 'N1600_M7'])
          & (r.cell != 'all')]
    w = r.groupby(['head', 'alloc', 'part', 'cell']).WER.mean().unstack('cell')
    w['gap_SUTE_minus_SETE'] = w['unseenS_seenT'] - w['seenS_seenT']
    return w.reset_index()


def signer_cells(analysis):
    s = pd.read_csv(f'{analysis}/signers.csv', dtype={'signer': str})
    s = s[s.alloc.isin(['N1600_M2', 'N1600_M4'])]
    g = s.groupby(['head', 'alloc', 'cell', 'part', 'signer'])[['err', 'n']].sum()
    g['WER'] = 100 * g.err / g.n
    return g.reset_index()


def rare_bin(analysis):
    t = pd.read_csv(f'{analysis}/tokens.csv.gz', low_memory=False)
    t = t[t.variant.isna() & t.cell.str.endswith('unseenT')].copy()  # main grid: no local-only or longer-schedule runs
    ref = {p: collections.Counter(w for x in json.load(open(f'data/alloc/{p}/full/train_info.json', encoding='utf-8'))
                                  for w in x['gloss_sequence'].split()) for p in PARTS}
    t['ref_count'] = [ref[p][g] for p, g in zip(t.part, t.gloss)]
    b = t[(t.ref_count >= 1) & (t.ref_count < 10)]
    out = b.groupby(['alloc', 'head']).agg(tokens=('correct', 'size'), acc_pct=('correct', 'mean'),
                                           oov_pct=('freq', lambda f: (f == 0).mean()),
                                           train_count_mean=('freq', 'mean'), train_count_median=('freq', 'median'))
    out[['acc_pct', 'oov_pct']] *= 100
    return out.reset_index()


def pose_quality(pose='data/alloc/pose_isharah1000.pkl'):
    import pickle
    import numpy as np
    d = pickle.load(open(pose, 'rb'))
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for vid, v in d.items():
        a = np.nan_to_num(np.asarray(v['keypoints'], dtype=float))  # T x 86 x 2: rh 0-20, lh 21-41, lips, body
        q = acc[vid.split('_')[0]]
        q['frames'].append(len(a))
        q['rh_missing_pct'].append(100 * (np.abs(a[:, 0:21]).sum((1, 2)) == 0).mean())
        q['lh_missing_pct'].append(100 * (np.abs(a[:, 21:42]).sum((1, 2)) == 0).mean())
    return pd.DataFrame([dict(signer=s, videos=len(q['frames']), **{k: float(np.mean(x)) for k, x in q.items()})
                         for s, q in sorted(acc.items())])


def label_variants():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_alloc_splits import load_labels
    by_template = collections.defaultdict(list)
    for vid, label in load_labels().items():
        by_template[vid.split('_')[1]].append(label)
    n_var = {t: len(ls) - collections.Counter(ls).most_common(1)[0][1] for t, ls in by_template.items()}
    return pd.DataFrame([dict(templates=len(by_template), recordings=sum(map(len, by_template.values())),
                              templates_with_variants=sum(n > 0 for n in n_var.values()),
                              variant_recordings=sum(n_var.values()),
                              templates_with_one_variant=sum(n == 1 for n in n_var.values()))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis', default='work_dir/alloc/analysis')
    ap.add_argument('--out', default='work_dir/alloc/analysis_checks')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option('display.width', 200)
    for name, d in [('vm_composition', vm_composition()), ('template_overlap', template_overlap()),
                    ('partition_cells', partition_cells(args.analysis)), ('signer_cells', signer_cells(args.analysis)),
                    ('rare_bin', rare_bin(args.analysis)), ('pose_quality', pose_quality()),
                    ('label_variants', label_variants())]:
        d.to_csv(f'{args.out}/{name}.csv', index=False, float_format='%.4f')
        print(f'== {name}')
        if name == 'signer_cells':
            print(d[d['head'] == 'BiLSTM'].pivot_table(index=['alloc', 'cell'], columns=['part', 'signer'],
                                                       values='WER').round(1).to_string())
        else:
            print(d.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
