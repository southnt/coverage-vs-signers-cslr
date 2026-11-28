"""Development WER per epoch and cell of the main-grid runs (CPU only): was the unseen-template loss of
the concentrated allocations an artefact of the fixed 100-epoch schedule, i.e. would stopping early on development data
have removed it? The per-epoch development evaluations that main.py writes (sclite SGML in <run>/epoch_<e>_result/) are
split into the development signer's seen templates (dev_seenT, the evaluation templates that every allocation trains on)
and the 50 development templates that no allocation trains on (dev_unseenT). Errors are sclite's S + D + I per
recording, tokens its C + S + D; the decoding is that of the training-time evaluation (original merging of repeats).
The development set has one signer, so dev_unseenT holds about 50 recordings per partition: a noisy, descriptive view.
epoch_99_result/ holds the evaluation of the weight-averaged model, not of epoch 99: main.py evaluates the average after
the last epoch into the same directory. It is kept as epoch = 'avg' and left out of the per-epoch curves (epochs 0-98).

  dev_epoch_cells.csv      run, part, alloc, seed, head, epoch (0-98 or 'avg'), cell, err, tokens, WER
  dev_epoch_summary.csv    per run, head and cell: WER of the averaged model, mean of epochs 86-98, minimum over
                           epochs 0-98 (oracle early stopping on that cell, optimistic) and its epoch
  test_bestdev_cells_exact.csv  test cells of the best-dev checkpoints that train_test_avg.sh evaluated (selected by
                           main.py on the minimum of the two read-outs' overall development WER): edits, reference
                           tokens and unrounded WER per run, read-out and cell (and 'all'), for M2, M4 and M7

usage: python scripts/dev_epoch_cells.py [--out work_dir/alloc/analysis_devcurves]
"""
import argparse
import collections
import csv
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_controls import info  # noqa: E402
from score_alloc import HEADS as TEST_HEADS, align, find_test_dir, read_ctm  # noqa: E402

PARTS, SEEDS = ['p0', 'p1', 'p2'], [123, 7]
ALLOCS = ['N1600_M2', 'N1600_M4', 'N1600_M7', 'N1600_M2_vm', 'N1600_M4_vm']
HEADS = {'Conv1D': 'out.output-hypothesis-conv-fusion-dev.ctm.sgml', 'BiLSTM': 'out.output-hypothesis-fusion-dev.ctm.sgml'}
PATH = re.compile(r'<PATH id="[^"]*" word_cnt="\d+" file="([^"]+)"[^>]*>\n(.*?)\n?</PATH>', re.S)


def cells_of(part, alloc):
    split = json.load(open(f'data/alloc/{part}/split.json'))
    norm = lambda t: str(int(t)) if str(t).isdigit() else str(t)  # noqa: E731 ('0008' in the manifests, 8 in split)
    seen, unseen = set(map(norm, split['eval_seen_templates'])), set(map(norm, split['dev_unseen_templates']))
    out = {}
    for x in json.load(open(f'data/alloc/{part}/{alloc}/dev_info.json', encoding='utf-8')):
        t = norm(x['sentence_id'])
        assert t in seen or t in unseen, (part, alloc, t)
        out[x['video_id']] = 'dev_seenT' if t in seen else 'dev_unseenT'
    return out


def sgml_errors(path):
    """Per recording: (errors, reference tokens) from sclite's alignment codes."""
    res = {}
    for vid, body in PATH.findall(open(path, encoding='utf-8').read()):
        codes = [w.split(',', 1)[0] for w in body.strip().split(':') if w] if body.strip() else []
        res[vid] = (sum(c in 'SDI' for c in codes), sum(c in 'CSD' for c in codes))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='work_dir/alloc/analysis_devcurves')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for part in PARTS:
        for alloc in ALLOCS:
            cells = cells_of(part, alloc)
            for seed in SEEDS:
                run = f'work_dir/alloc/{part}_{alloc}_s{seed}'
                for e in range(100):
                    for head, f in HEADS.items():
                        errs = sgml_errors(f'{run}/epoch_{e}_result/{f}')
                        assert set(errs) == set(cells), (run, e, head, len(errs), len(cells))
                        for c in ('dev_seenT', 'dev_unseenT'):
                            err = sum(errs[v][0] for v in cells if cells[v] == c)
                            tok = sum(errs[v][1] for v in cells if cells[v] == c)
                            rows.append(dict(run=run, part=part, alloc=alloc, seed=seed, head=head,
                                             epoch='avg' if e == 99 else e, cell=c, err=err, tokens=tok,
                                             WER=100 * err / tok))
    d = pd.DataFrame(rows)
    d.to_csv(f'{args.out}/dev_epoch_cells.csv', index=False, float_format='%.3f')
    avg = d[d.epoch == 'avg'].set_index(['part', 'alloc', 'seed', 'head', 'cell']).WER
    d = d[d.epoch != 'avg'].astype({'epoch': int})
    g = d.groupby(['part', 'alloc', 'seed', 'head', 'cell'])
    summ = pd.DataFrame({
        'avg_model': avg,
        'mean86_98': g.WER.apply(lambda x: x[d.loc[x.index, 'epoch'] >= 86].mean()),
        'min_0_98': g.WER.min(),
        'argmin': g.WER.idxmin().map(d.epoch),
    }).reset_index()
    summ.to_csv(f'{args.out}/dev_epoch_summary.csv', index=False, float_format='%.2f')
    pd.set_option('display.width', 200)
    m = summ.groupby(['head', 'cell', 'alloc'])[['avg_model', 'mean86_98', 'min_0_98', 'argmin']].mean().round(1)
    print('== mean over the six partition-seed pairs')
    print(m.to_string())
    # the M2 -> M4 gap per epoch window, mean over the six pairs
    p = d.pivot_table(index=['head', 'cell', 'part', 'seed', 'epoch'], columns='alloc', values='WER').reset_index()
    p['gap_M4'] = p['N1600_M4'] - p['N1600_M2']
    p['win'] = pd.cut(p.epoch, [-1, 9, 19, 39, 59, 85, 98], labels=['0-9', '10-19', '20-39', '40-59', '60-85', '86-98'])
    print('\n== M4 - M2 per epoch window (mean over epochs and the six pairs; share of pair-epochs with gap > 0)')
    print(p.groupby(['head', 'cell', 'win'], observed=True).gap_M4.agg(['mean', lambda x: (x > 0).mean()]).round(2)
          .to_string())
    o = summ.pivot_table(index=['head', 'cell', 'part', 'seed'], columns='alloc', values='min_0_98')
    o['oracle_gap_M4'] = o['N1600_M4'] - o['N1600_M2']
    print('\n== oracle early stopping per cell (minimum over epochs): M4 - M2 per pair')
    print(o[['N1600_M2', 'N1600_M4', 'oracle_gap_M4']].round(1).to_string())


    best_dev_test(args.out)


def best_dev_test(out):
    """Test cells of the best-dev checkpoints of the 18 runs of M2, M4 and M7; mean of the six runs per cell."""
    rows = []
    for part in PARTS:
        cells = dict(csv.reader(open(f'data/alloc/{part}/test_cells.csv')))
        for alloc in ALLOCS[:3]:
            for seed in SEEDS:
                run = f'work_dir/alloc/{part}_{alloc}_s{seed}'
                tdir = find_test_dir(run, 'best')
                ep = int(re.search(r'epoch(\d+)', tdir).group(1))
                for head, ctm in TEST_HEADS.items():
                    hyp, agg = read_ctm(tdir + ctm), collections.defaultdict(lambda: [0, 0])
                    for x in info(part, alloc, 'test'):
                        r = x['gloss_sequence'].split()
                        e = align(r, hyp.get(x['video_id'], []))[0]
                        for c in (cells[x['video_id']], 'all'):
                            agg[c][0] += e
                            agg[c][1] += len(r)
                    rows += [dict(part=part, alloc=alloc, seed=seed, epoch=ep, head=head, cell=c, err=e, tokens=n,
                                  WER=100 * e / n) for c, (e, n) in agg.items()]
    d = pd.DataFrame(rows)
    d.to_csv(f'{out}/test_bestdev_cells_exact.csv', index=False, float_format='%.4f')
    print('\n== test WER of the best-dev checkpoints (mean of the six runs); epochs', sorted(set(d.epoch)))
    print(d.pivot_table(index=['head', 'alloc'], columns='cell', values='WER').round(2).to_string())
    w = d.set_index(['head', 'part', 'seed', 'alloc', 'cell']).WER
    for h in TEST_HEADS:
        for c in ['unseenS_seenT', 'unseenS_unseenT']:
            g = [w[h, p, sd, 'N1600_M4', c] - w[h, p, sd, 'N1600_M2', c] for p in PARTS for sd in SEEDS]
            print(f'{h} {c}: M4 - M2 from {min(g):.2f} to {max(g):.2f}, positive in {sum(x > 0 for x in g)}/6')


if __name__ == '__main__':
    main()
