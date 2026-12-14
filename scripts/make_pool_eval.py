"""Pool test set of the allocation study (exploratory): the recordings of the unseen signers S_U on the 750 pool
templates, which no manifest of the partition uses.
Allocations trained on different prefixes of the pool order, so these templates are seen by some allocations and
unseen by others (positions 1-129 by M2, M4 and M7; 130-300 by M2 and M4; 301-700 by M2 only; 701-750 by none).

Writes per partition (repo-relative; the original manifests and ground truth are not touched):
  data/alloc/<part>/pool_su/test_info.json                   3 x 750 S_U recordings, each with its own label
  data/alloc/<part>/pool_su/{dev,train}_info.json            the partition's development set (a check: the dev WER of
                                                             a checkpoint must equal its original evaluation); main.py
                                                             loads a train set in the test phase too, never used
  evaluation/slr_eval/isharah_alloc_<part>_poolsu-groundtruth-{dev,test}.stm
  configs/dataset_configs/isharah_alloc_<part>_poolsu.yaml

usage: python scripts/make_pool_eval.py [--parts p0 p1 p2]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_alloc_splits import DICT, load_labels, write_info, write_stm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=['p0', 'p1', 'p2'])
    args = ap.parse_args()
    lab = load_labels()
    for part in args.parts:
        P = f'data/alloc/{part}'
        split = json.load(open(f'{P}/split.json'))
        test = [f'{s}_{t:04d}' for s in split['unseen_signers'] for t in split['pool_order']]
        used = set()
        for f in os.listdir(P):
            for mode in ['train', 'dev', 'test']:
                path = f'{P}/{f}/{mode}_info.json'
                if f != 'pool_su' and os.path.exists(path):
                    used |= {x['video_id'] for x in json.load(open(path, encoding='utf-8'))}
        assert not used & set(test), f'{part}: pool test recordings already in a manifest'
        dev = [x['video_id'] for x in json.load(open(f'{P}/N1600_M2/dev_info.json', encoding='utf-8'))]
        for mode, ids in [('test', test), ('dev', dev), ('train', dev)]:
            write_info(f'{P}/pool_su/{mode}_info.json', ids, lab)
        name = f'isharah_alloc_{part}_poolsu'
        write_stm(f'evaluation/slr_eval/{name}-groundtruth-test.stm', test, lab)
        write_stm(f'evaluation/slr_eval/{name}-groundtruth-dev.stm', dev, lab)
        with open(f'configs/dataset_configs/{name}.yaml', 'w') as f:
            f.write(f'dict_path: ./{DICT}\nevaluation_dir: ./evaluation/slr_eval\n'
                    f'evaluation_prefix: {name}-groundtruth\n')
        print(f'{part}: {len(test)} test, {len(dev)} dev recordings')


if __name__ == '__main__':
    main()
