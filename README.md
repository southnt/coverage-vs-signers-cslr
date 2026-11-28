# Sentence Coverage versus Signers per Sentence

Code and data manifests for *Sentence Coverage versus Signers per Sentence: A Fixed-Budget Study of Generalization in Skeleton-Based Continuous Sign Language Recognition*.

At a fixed budget of 1,600 training videos from Isharah-1000, the study compares allocations that trade the number of distinct sentences (templates) against the number of signers per template: 800×2, 400×4 and 229×7. All allocations of a partition are evaluated on the same test recordings, which are split into four familiarity cells: seen or unseen signer × seen or unseen template.

The recognizers are CoSign, with its BiLSTM (contextual) and Conv1D (local) read-outs, and a pose-based Conformer. The training code is based on the [SignEval 2025 CoSign code](https://github.com/VIPL-SLP/MSLR_ICCV2025) of Min et al. The Conformer is adapted from the [Signer-Invariant Conformer](https://github.com/rezwanh001/MSLR-Pose86K-CSLR-Isharah) of Haque et al.

## Contents

| Path | Contents |
|---|---|
| `main.py`, `slr_network.py`, `seq_scripts.py`, `modules/`, `utils/`, `datasets/` | Training and evaluation (CoSign and `PoseConformer_CTC`) |
| `configs/alloc/` | The 57 CoSign training configurations |
| `configs/alloc_conformer/` | The 18 Conformer configurations and the 8 development pilots (`pilot/`) |
| `data/alloc/p{0,1,2}/` | Manifests: the training, development and test lists of every partition and allocation, the signer and template roles (`split.json`), the test and development cells, and the training-set statistics |
| `evaluation/slr_eval/`, `configs/dataset_configs/`, `datasets/isharah_alloc/` | Reference STM files, dataset configurations and the gloss dictionary |
| `scripts/` | Split construction and validation, run scripts, scoring, analyses and figures |

The manifests contain video identifiers and the gloss labels of the Isharah-1000 annotation files. They do not contain any landmarks.

## Requirements

The runs used Python 3.9 with PyTorch 2.6 and CUDA 11.8. `requirements.txt` pins the versions used:

```
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

The code uses [ctcdecode](https://github.com/parlance/ctcdecode) if it is installed. Otherwise it falls back to a pure-Python prefix beam search with the same defaults. All reported runs used the pure-Python search (beam width 10, no language model), so leave ctcdecode uninstalled to reproduce the decoding exactly.

Scoring uses Perl and `sclite` from [SCTK](https://github.com/usnistgov/SCTK). Link the binary to `./software/sclite`:

```
mkdir -p software && ln -s /path/to/sctk/bin/sclite software/sclite
```

## Data

Download the following from the [Isharah project page](https://snalyami.github.io/Isharah_CSLR/):

- the Isharah-1000 annotation files, placed so that `data/isharah1000/Annotations/isharah1000/{SI,US}/{train,dev,test}.txt` exist;
- the organizers' MediaPipe landmark file for Isharah-2000 (`pose_data_isharah2000_hands_lips_body.pkl`, SHA-256 `3b73f875eeb7139b33b08f9fd9f09d5aa054fe49f30e745927ff483d04f06b39`), placed in `data/pose/`. Access to the files is granted by the dataset authors.

The first command in step 1 below extracts the 15,000 Isharah-1000 recordings into `data/alloc/pose_isharah1000.pkl`. Step 1 also rewrites the released manifests, and the regenerated files are byte-identical to them. Use the data under the terms of the Isharah release.

## Reproduction

Run every command from the repository root. Training and evaluation use the Python in `PY` (default: `python`) and the space-separated GPU IDs in `GPUS` (default: `0`, one run at a time per GPU). A CoSign run takes about 4.3 hours on an NVIDIA RTX A6000. A run is finished when the last line of `<work_dir>/RESULT.txt` is `done`, and finished runs are skipped when a command is repeated. An unfinished attempt is moved to `<parent>/stale/` before its run starts again.

**1. Manifests and validation**

```
for args in "p0 --seed 0" "p1 --seed 1 --signer-seed 0 --signer-block 1" "p2 --seed 2 --signer-seed 0 --signer-block 2"; do
  python scripts/make_alloc_splits.py --part $args --budget 1600 --signers-per-template 2 4 7 --vocab-matched 2 4 --full
done
python scripts/make_alloc_controls.py      # nested-signer control and random draw
python scripts/make_alloc_reassign.py      # second signer assignment of 800x2 and 400x4
python scripts/make_pool_eval.py           # pool test set
python scripts/validate_splits.py
sha256sum -c data/alloc/MANIFEST.sha256
```

`validate_splits.py` checks the following and exits with an error if any check fails:

- no test recording is in training;
- no unseen template is in training, checked by identifier and by gloss sequence;
- the test and development sets are the same for every allocation of a partition;
- the template sets are nested;
- every recording falls in the cell that its signer and template imply;
- the unseen signers differ across partitions.

**2. CoSign runs**

```
GPUS="0 1 2" bash scripts/run_alloc.sh main        # 35 runs of the main grid
GPUS="0 1 2" bash scripts/run_alloc.sh long        # 4 longer-schedule runs
GPUS="0 1 2" bash scripts/run_alloc.sh controls    # 6 control runs, seed 123
GPUS="0 1 2" bash scripts/run_alloc.sh controls 7  # 6 control runs, seed 7
GPUS="0 1 2" bash scripts/run_alloc.sh reassign    # 6 runs of the second signer assignment
```

These are 57 CoSign runs in total. Each run trains for the scheduled number of epochs. It then evaluates the best-development checkpoint and the weights averaged over the final epochs, which give the primary results. `python scripts/make_alloc_configs.py --check` and `python scripts/make_conformer_configs.py --check` confirm that the released configurations match the generators.

**3. Evaluations without retraining**

```
bash scripts/redecode_nomerge.sh 0      # the 39 main-grid and longer-schedule runs without merging repeated glosses
bash scripts/run_pool_eval.sh 0         # pool test set: the 18 runs of 800x2, 400x4 and 229x7
bash scripts/run_pool_eval.sh 0 work_dir/alloc/p[0-2]_N1600_{M4_nest,rand}_s{123,7} work_dir/alloc/p[0-2]_N1600_{M2,M4}_ra_s123
```

The pool test set evaluation of the control and reassignment runs is needed for their pool tables in step 5.

**4. Second recognizer**

```
GPUS="0 1" bash scripts/run_conformer_pilot.sh                 # 8 development-only pilots, then the selection
GPUS="0 1" bash scripts/run_conformer_main.sh lr1e-4_drop0.3   # 9 runs, seed 123
SEED=7 GPUS="0 1" bash scripts/run_conformer_main.sh lr1e-4_drop0.3
```

The pilots need the seed-7 CoSign runs of p0 800×2 and 400×4 from step 2, whose development WER is the reference of the development criterion. `select_conformer_config.py` applies the selection rule and the criterion and writes `work_dir/alloc_conformer/pilot/selection.csv`. `run_conformer_main.sh` accepts only a selected setting that passed the criterion, and it stops if an existing configuration differs from that setting. With seed 7, the p0 runs of 800×2 and 400×4 are the two pilots of the selected setting, which are evaluated without retraining. The Conformer therefore needs 24 trainings. `run_conformer_main.sh` also evaluates its nine runs on the pool test set.

**5. Analyses** (CPU only)

| Command | Output | Results |
|---|---|---|
| `python scripts/analyze_alloc.py work_dir/alloc/p* --expect-grid --out work_dir/alloc/analysis` | `work_dir/alloc/analysis/` | Cell WERs, token-level comparisons, differences in differences (`pairs.csv`; longer schedule: `pairs_long.csv`), regressions |
| the same with `--ckpt avg_nomerge --out work_dir/alloc/analysis_nomerge` | `analysis_nomerge/` | Decoding without merging |
| `python scripts/signer_effects.py` | `analysis/` | Effects per unseen signer |
| `python scripts/score_pool.py` | `analysis/` | Pool test set and mixtures |
| `python scripts/allocation_checks.py` | `analysis/` | Training-pair overlap, error composition, break-even shares and further checks |
| `python scripts/paper_figures.py` | `work_dir/alloc/figures/` | Figures |
| `python scripts/analyze_controls.py` and `--seed 7` | `analysis_controls/`, `analysis_controls_s7/` | Control allocations |
| `python scripts/analyze_reassign.py` | `analysis_reassign/` | Second signer assignment |
| `python scripts/dev_epoch_cells.py` | `analysis_devcurves/` | Development WER per epoch and cell, test results at development-selected checkpoints |
| `python scripts/descriptive_checks.py` | `analysis_checks/` | Matched-allocation composition, template-role overlap, partition and signer comparisons, hand-landmark audit, label variants in the full corpus |
| `python scripts/analyze_conformer.py` and `--seed 7` | `work_dir/alloc_conformer/analysis/`, `analysis_s7/` | Second recognizer |
| `python scripts/conformer_did.py` | `work_dir/alloc_conformer/analysis_did/` | Second recognizer, read-out comparison on identical tokens |

Run the commands in the order of the table. `analyze_alloc.py` comes first. `signer_effects.py` must precede `descriptive_checks.py`, and `score_pool.py` must precede `paper_figures.py`. The seed-123 `analyze_controls.py` writes a table that the seed-7 control analysis, `analyze_reassign.py` and `analyze_conformer.py` read. Output directories without a path are in `work_dir/alloc/`.

## Naming

- **Partitions:** `p0`, `p1`, `p2`.
- **Allocations:** `N1600_M2` (800×2), `N1600_M4` (400×4), `N1600_M7` (229×7: 226 templates with seven signers and three with six) and the vocabulary-matched `N1600_M2_vm` and `N1600_M4_vm`.
- **Controls:** the nested-signer control `N1600_M4_nest`, the random draw `N1600_rand` and the second signer assignment `N1600_M2_ra` and `N1600_M4_ra`. `full` is the full training pool.
- **Cells:** `seenS_seenT`, `seenS_unseenT`, `unseenS_seenT`, `unseenS_unseenT`.
- **Read-outs:** in the outputs, `BiLSTM` is the contextual read-out and `Conv1D` the local one. The Conformer's evaluation files use the same two names for its contextual and local read-outs, and its analysis tables use `contextual` and `local`.
- **Conformer settings:** `lr1e-4_drop0.1`, `lr1e-4_drop0.3`, `lr3e-4_drop0.1` and `lr3e-4_drop0.3` (learning rate and dropout). `lr1e-4_drop0.3` was selected.

## Citation

The citation will be added when the article is published. Please also cite CoSign and the SignEval 2025 code (Jiao et al., ICCV 2023; Min et al., ICCV Workshops 2025) and the Signer-Invariant Conformer (Haque et al., 2025).
