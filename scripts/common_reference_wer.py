"""BiLSTM WER for unseen signers on unseen templates, using the averaged checkpoints.

Keep a recording only if every reference gloss occurs in both training vocabularies.
Score the complete references and hypotheses, then average the six run WERs per allocation.

usage: python scripts/common_reference_wer.py [--csv work_dir/alloc/analysis/common_reference_wer.csv]
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from score_alloc import HEADS, align, find_test_dir, read_ctm

ALLOCS = ('N1600_M2', 'N1600_M4')


def sequences(folder, split):
    with (folder / f'{split}_info.json').open(encoding='utf-8') as f:
        return {x['video_id']: x['gloss_sequence'].split() for x in json.load(f)}


def common_references(part):
    folder = Path('data/alloc') / part
    vocab = [{word for seq in sequences(folder / alloc, 'train').values() for word in seq}
             for alloc in ALLOCS]
    common = vocab[0] & vocab[1]
    m2, m4 = (sequences(folder / alloc, 'test') for alloc in ALLOCS)
    refs = {}
    with (folder / 'test_cells.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            if row['cell'] != 'unseenS_unseenT':
                continue
            video = row['video_id']
            if all(word in common for word in m2[video]):
                assert m2[video] == m4[video], f'{part}: references differ for {video}'
                refs[video] = m2[video]
    if not refs:
        raise ValueError(f'{part}: no complete references in the common vocabulary')
    return refs


def errors(part, alloc, seed, refs):
    run = f'work_dir/alloc/{part}_{alloc}_s{seed}'
    test = find_test_dir(run, 'avg')
    if test is None:
        raise RuntimeError(f'{run}: averaged checkpoint evaluation incomplete')
    hyp = read_ctm(Path(test) / HEADS['BiLSTM'])
    return sum(align(ref, hyp.get(video, []))[0] for video, ref in refs.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', type=Path, default='work_dir/alloc/analysis/common_reference_wer.csv')
    args = ap.parse_args()
    rows = []
    for part in ('p0', 'p1', 'p2'):
        refs = common_references(part)
        templates = len({video.split('_')[1] for video in refs})
        tokens = sum(map(len, refs.values()))
        for seed in (123, 7):
            e2, e4 = (errors(part, alloc, seed, refs) for alloc in ALLOCS)
            w2, w4 = 100 * e2 / tokens, 100 * e4 / tokens
            rows.append(dict(part=part, seed=seed, recordings=len(refs), templates=templates, tokens=tokens,
                             errors_M2=e2, errors_M4=e4, WER_M2=w2, WER_M4=w4, diff=w4 - w2))

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    diffs = [r['diff'] for r in rows]
    print(f"Mean WER_M2 {mean(r['WER_M2'] for r in rows):.2f}, WER_M4 {mean(r['WER_M4'] for r in rows):.2f}, "
          f"diff {mean(diffs):+.2f} (min {min(diffs):+.2f}, max {max(diffs):+.2f})")


if __name__ == '__main__':
    main()
