# Sentence Coverage versus Signers per Sentence

Code for *Sentence Coverage versus Signers per Sentence: A Fixed-Budget Study of Generalization in Skeleton-Based Continuous Sign Language Recognition*.

With a fixed budget of 1,600 Isharah-1000 training videos, the study compares allocations that trade distinct sentences (templates) against signers per template: 800×2, 400×4 and 229×7. All allocations of a partition are tested on the same recordings, split by seen or unseen signer and seen or unseen template. The recognizers are CoSign, with its BiLSTM and Conv1D read-outs, and a pose Conformer. The training code builds on the [SignEval 2025 CoSign code](https://github.com/VIPL-SLP/MSLR_ICCV2025). The Conformer is adapted from the [Signer-Invariant Conformer](https://github.com/rezwanh001/MSLR-Pose86K-CSLR-Isharah).

## Setup

Python 3.9, PyTorch 2.6, CUDA 11.8:

```
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
mkdir -p software && ln -s /path/to/sctk/bin/sclite software/sclite
```

Scoring uses `sclite` from [SCTK](https://github.com/usnistgov/SCTK) and Perl. Leave [ctcdecode](https://github.com/parlance/ctcdecode) uninstalled. The reported runs used the built-in Python beam search (width 10, no language model).

## Data

Download from the [Isharah project page](https://snalyami.github.io/Isharah_CSLR/) and use under its terms:

- the Isharah-1000 annotations, as `data/isharah1000/Annotations/isharah1000/{SI,US}/{train,dev,test}.txt`;
- the organizers' MediaPipe landmarks, as `data/pose/pose_data_isharah2000_hands_lips_body.pkl` (SHA-256 `3b73f875eeb7139b33b08f9fd9f09d5aa054fe49f30e745927ff483d04f06b39`).

The repository contains no labels or landmarks. Step 1 writes the training, development and test lists from the annotations.

## Reproduction

Run every command from the repository root. In the shell scripts, `PY` selects the Python (default `python`) and `GPUS` the GPU IDs (default `0`). A CoSign run takes about 4.3 hours on an RTX A6000. Finished runs are skipped when a command is repeated.

**1. Splits**

```
for args in "p0 --seed 0" "p1 --seed 1 --signer-seed 0 --signer-block 1" "p2 --seed 2 --signer-seed 0 --signer-block 2"; do
  python scripts/make_alloc_splits.py --part $args --budget 1600 --signers-per-template 2 4 7 --vocab-matched 2 4 --full
done
python scripts/make_alloc_controls.py
python scripts/make_alloc_reassign.py
python scripts/make_pool_eval.py
python scripts/make_alloc_redraw.py
python scripts/validate_splits.py && python scripts/validate_splits.py --root data/alloc_redraw
sha256sum -c data/alloc/MANIFEST.sha256 data/alloc_redraw/MANIFEST.sha256   # same files as in the paper
```

**2. CoSign training**

```
GPUS="0 1 2" bash scripts/run_alloc.sh main                          # 30 main-grid runs, 3 full-pool, 2 diagnostics
GPUS="0 1 2" bash scripts/run_alloc.sh long                          # longer schedule, 4 runs
GPUS="0 1 2" bash scripts/run_alloc.sh controls                      # controls, 6 runs (seed 123)
GPUS="0 1 2" bash scripts/run_alloc.sh controls 7                    # controls, 6 runs (seed 7)
GPUS="0 1 2" bash scripts/run_alloc.sh reassign                      # second signer assignment, 6 runs
GPUS="0 1 2" bash scripts/run_queue.sh configs/alloc_redraw/*.yaml   # new pool orders, 12 runs
```

**3. Evaluations without retraining**

```
bash scripts/redecode_nomerge.sh 0
bash scripts/run_pool_eval.sh 0
bash scripts/run_pool_eval.sh 0 work_dir/alloc/p[0-2]_N1600_{M4_nest,rand}_s{123,7} work_dir/alloc/p[0-2]_N1600_{M2,M4}_ra_s123
CFG_DIR=configs/alloc_redraw bash scripts/run_pool_eval.sh 0 work_dir/alloc_redraw/p[0-2]_N1600_M[24]_d[12]_s123
```

**4. Conformer**

```
GPUS="0 1" bash scripts/run_conformer_pilot.sh                 # needs the seed-7 p0 800x2 and 400x4 CoSign runs
GPUS="0 1" bash scripts/run_conformer_main.sh lr1e-4_drop0.3
SEED=7 GPUS="0 1" bash scripts/run_conformer_main.sh lr1e-4_drop0.3
```

**5. Analyses** (CPU only, in this order)

```
python scripts/analyze_alloc.py work_dir/alloc/p* --expect-grid --out work_dir/alloc/analysis
python scripts/analyze_alloc.py work_dir/alloc/p* --expect-grid --ckpt avg_nomerge --out work_dir/alloc/analysis_nomerge
python scripts/common_reference_wer.py
python scripts/signer_effects.py
python scripts/score_pool.py
python scripts/allocation_checks.py
python scripts/paper_figures.py
python scripts/analyze_controls.py && python scripts/analyze_controls.py --seed 7
python scripts/analyze_reassign.py
python scripts/dev_epoch_cells.py
python scripts/descriptive_checks.py
python scripts/analyze_conformer.py && python scripts/analyze_conformer.py --seed 7
python scripts/conformer_did.py
python scripts/paired_analysis.py --redraw && python scripts/apply_redraw_rules.py
```

Each script lists its outputs at the top of the file.

## Naming

- Partitions `p0`, `p1`, `p2`. Cells `seenS_seenT`, `seenS_unseenT`, `unseenS_seenT`, `unseenS_unseenT`.
- Allocations: `N1600_M2` (800×2), `N1600_M4` (400×4), `N1600_M7` (229×7: 226 templates with seven signers, three with six), vocabulary-matched `N1600_M2_vm` and `N1600_M4_vm`, nested-signer control `N1600_M4_nest`, random draw `N1600_rand`, second signer assignment `N1600_M2_ra` and `N1600_M4_ra`, new pool orders `N1600_M{2,4}_d{1,2}` (in `data/alloc_redraw`), full training pool `full`.
- `BiLSTM` and `Conv1D` are the contextual and local read-outs. The Conformer tables call them `contextual` and `local`.
- Conformer settings `lr{1e-4,3e-4}_drop{0.1,0.3}`. `lr1e-4_drop0.3` was selected.
