"""Development-set WER per cell of training runs: the partition's development signer on the evaluation templates that
every allocation trains on (dev_seenT) and on the 50 development templates that none trains on (dev_unseenT), for
both read-outs, and the macro mean of the two cells. Used for the dev-only setting selection and the development
criterion of the second recognizer; no test set is read.

The hypotheses are those of the averaged checkpoint: by default the development CTMs that main.py writes into the run
directory when it evaluates the weight average after the last epoch (checked against the log), or, with --avg-dir,
those of the evaluation directory test_avg_epoch*/ that train_test_avg.sh writes (the CoSign references).

usage: python scripts/score_dev_cells.py [--avg-dir] RUN_DIR [RUN_DIR ...]
"""
import argparse
import glob
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_alloc import align, read_ctm  # noqa: E402

HEADS = {'local': 'output-hypothesis-conv-fusion-dev.ctm', 'contextual': 'output-hypothesis-fusion-dev.ctm'}


def hyp_dir(run, avg_dir):
    if avg_dir:
        dirs = sorted(glob.glob(f'{run}/test_avg_epoch*/'))
        assert len(dirs) == 1, f'{run}: expected one averaged evaluation, found {dirs}'
        return dirs[0]
    log = open(f'{run}/log.txt').read().splitlines()
    assert log and 'Weight average of epochs' in log[-1], f'{run}: the last evaluation is not the weight average'
    return run + '/'


def score(run, avg_dir=False):
    cfg = yaml.safe_load(open(f'{run}/config.yaml'))
    info_path = cfg['feeder_args']['info_template'].format(mode='dev')
    part = info_path.split('/')[-3]
    split = json.load(open(f'data/alloc/{part}/split.json'))
    seen, unseen = set(split['eval_seen_templates']), set(split['dev_unseen_templates'])
    d = hyp_dir(run, avg_dir)
    rows = {}
    for head, ctm in HEADS.items():
        hyp = read_ctm(d + ctm)
        agg = {'dev_seenT': [0, 0], 'dev_unseenT': [0, 0]}
        for x in json.load(open(info_path, encoding='utf-8')):
            t = x['sentence_id']
            t = int(t) if str(t).isdigit() else t
            cell = 'dev_seenT' if t in seen or str(t) in map(str, seen) else 'dev_unseenT'
            assert cell == 'dev_seenT' or t in unseen or str(t) in map(str, unseen), (run, t)
            r = x['gloss_sequence'].split()
            agg[cell][0] += align(r, hyp.get(x['video_id'], []))[0]
            agg[cell][1] += len(r)
        w = {c: 100 * e / n for c, (e, n) in agg.items()}
        rows[head] = dict(w, macro=(w['dev_seenT'] + w['dev_unseenT']) / 2, tokens=sum(n for _, n in agg.values()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--avg-dir', action='store_true')
    ap.add_argument('runs', nargs='+')
    args = ap.parse_args()
    print('run,head,dev_seenT,dev_unseenT,macro,tokens')
    for run in args.runs:
        for head, w in score(run.rstrip('/'), args.avg_dir).items():
            print(f"{run.rstrip('/')},{head},{w['dev_seenT']:.2f},{w['dev_unseenT']:.2f},{w['macro']:.2f},{w['tokens']}")


if __name__ == '__main__':
    main()
