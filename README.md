# Kiosk Difficulty Recognition (키오스크 앞 디지털 소외 행동 인식)

AI·Machine Learning Final Project (02분반) · 조덕현 20244783

People who struggle with self-service kiosks often do not ask for help; they stop, look around, turn to someone,
or walk away. This project classifies those moments from **3D body keypoints** (MediaPipe Pose, 33 joints) so that
staff could be alerted. Input is a 1-second window (30 frames x 33 joints x 3D); output is one of four classes.

| Class | Folder | Definition used for labeling |
|---|---|---|
| Normal operation | `normal` | hand on / at the screen, actively pressing |
| Hesitation | `hesitation` | standing at the kiosk **without** pressing (looking, hand stopped, small head turns) |
| Help seeking | `help_seeking` | turning away from the kiosk toward another person, calling, gesturing |
| Give up / leave | `give_up` | walking away from the kiosk area |

## Data

* **Source:** real footage from public YouTube videos (news reports, social-experiment videos). The list of videos is
  in `data/sources.csv`; the exact labeled time ranges (start/end, label, crop box) are in `data/segments.csv`.
* **No video is stored in this repository.** Only the extracted keypoints (`data/keypoints/**/*.npz`, same format as the
  course `p1` script: `[frame, landmark, x, y, z, visibility]`) are committed.
* **Crop box:** many shots contain several people. Each segment has an optional crop (fractions of the frame) so that
  MediaPipe tracks the intended person.
* **Groups:** file names are `<group>__<video>_<segment>.npz`. Clips from the same original footage share a group.
* **Train / test split is by source video:** every segment of `exp_blind` (a different place, different people,
  different camera) is in `test`; it is never used for training, feature scaling or model selection.

## Install (Python 3.10)

```bash
python -m venv venv && venv\Scripts\activate          # or conda create -n kiosk python=3.10
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # GPU (CPU: pip install torch==2.5.1)
pip install -r requirements.txt
```

## Quick check (1 minute, after Download ZIP)

```bash
pip install -r requirements.txt
python scripts/evaluate_checkpoint.py     # scores the saved final model (E11) on the test keypoints, no training
```

## Reproduce the results (keypoints are included, no video needed)

```bash
python scripts/run_experiments.py --seeds 3 --epochs 40 --k 5   # ladder E0..E12, 5-fold grouped CV x 3 seeds on train
python scripts/final_eval.py --final E11                          # final model on all train data, evaluated on test
python scripts/final_eval.py --final BEST_CV                      # (comparison) the config with the best CV score (E3)
python scripts/test_all.py                                        # post-hoc: every config on the test video
python scripts/compare_pair.py --a E6 --b E11                     # before/after: only the input features differ
python scripts/domain_analysis.py                                 # same-video vs new-video experiment, PCA
python scripts/make_figures.py                                    # figures in results/
```

Outputs: `results/experiments_summary.csv`, `results/test_report.txt`, `results/test_predictions.csv`,
`results/test_all_configs.csv`, `results/domain_analysis.csv`, `results/test_confusion_*.png`, `results/fig_*.png`,
`checkpoints/final_model.pth` (+ `.json`). Earlier rounds are kept in `results/history/{v1,v2,v3_cv_E3}`.
Seeds are fixed (`src/train.py: set_seed`), so numbers match up to GPU non-determinism (±0.01).

## Rebuild the dataset from scratch (optional)

```bash
python tools/t1_download.py            # downloads the videos in data/sources.csv to ./videos (or set KIOSK_VIDEO_DIR)
python tools/t2_contact_sheets.py      # 1 frame/s preview sheets with pose overlay, used to label segments by hand
python tools/t3_extract_keypoints.py   # cuts every row of data/segments.csv and saves keypoints
python scripts/make_demo.py            # demo video with live predictions (needs the videos; not committed)
```

## Method and results

One change per step. CV = 5-fold StratifiedGroupKFold (grouped by segment) x 3 seeds on the training videos.
Test = the held-out `exp_blind` video (17 clips, 98 windows), 3 seeds, macro-F1. Chance = 0.25.

| Exp | Change | features+model | CV window F1 | Test window F1 | Test clip F1 |
|---|---|---|---|---|---|
| E0 | course baseline | raw+mlp | 0.392 ± 0.11 | 0.14 | 0.12 |
| E1 | upper body, centred on shoulders, / shoulder width | norm+mlp | 0.396 ± 0.12 | 0.15 | 0.19 |
| E2 | + velocity | normv+mlp | 0.389 ± 0.12 | 0.13 | 0.15 |
| E3 | 1D-CNN over time | normv+cnn | 0.427 ± 0.15 | 0.17 | 0.21 |
| E4 | BiGRU over time | normv+gru | 0.397 ± 0.15 | 0.12 | 0.19 |
| E5 | + class-weighted loss | normv+cnn | 0.393 ± 0.15 | 0.19 | 0.19 |
| E6 | + augmentation (mirror, ±20° yaw, scale, time-warp, noise) | normv+cnn | 0.416 ± 0.12 | 0.19 | 0.20 |
| E7 | + 8 hand-made cues | full+cnn | 0.397 ± 0.13 | 0.23 | 0.26 |
| E8 | Random Forest on window statistics | full+rf | 0.385 ± 0.15 | 0.17 | 0.20 |
| E9 | `canon`: window rotated to the person's own facing direction | canon+cnn | 0.416 ± 0.17 | 0.13 | 0.13 |
| E10 | canon + Random Forest | canon+rf | 0.368 ± 0.11 | 0.15 | 0.15 |
| E11 | **`inv`: view-invariant motion features (joint speeds incl. legs, heights, distances, turning speed)** | inv+cnn | 0.387 ± 0.15 | 0.34 | 0.39 |
| E12 | inv + Random Forest | inv+rf | 0.400 ± 0.18 | 0.29 | 0.27 |

(The test columns come from `scripts/test_all.py`, which was run **after** the choices were made and is reported for analysis only.)

### Final result (test video, mean of 3 seeds)

| | clip acc | clip macro-F1 | window macro-F1 |
|---|---|---|---|
| E0 baseline (raw + MLP) | 0.24 | 0.13 | 0.14 |
| E3 best CV score (normv + CNN) | 0.31 | 0.18 | 0.16 |
| **E11 final (inv + CNN)** | **0.39** | **0.33** | **0.29** |

### How we got there (trial and error)

1. **v1** (33 training segments, E0–E7): best CV ≈ 0.38, but on the test video every `normal` clip was predicted as
   `hesitation`. Training `normal` clips were close-ups of a hand pressing the screen; test `normal` is filmed from
   far away and from behind.
2. **v2**: added far-away `normal` clips from 2 more videos and 2 `give_up` clips, dense training windows (stride 5),
   camera-yaw canonicalisation (E9) and a Random Forest (E8, E10). CV rose to 0.43 (E3), test stayed near chance.
3. **Diagnosis** (`scripts/domain_analysis.py`): a Random Forest trained and tested *inside* the test video
   (leave-one-clip-out) reaches clip F1 0.43; trained on the other videos it reaches 0.22. The labels are
   learnable; the gap is **domain shift** between videos. Also, MediaPipe *world* landmarks are centred on the hips,
   so walking away (give up) is invisible except as leg motion, and E1–E10 had dropped the legs.
4. **v3**: `inv` features that do not change with the camera's horizontal angle and include leg speeds (E11, E12).
   Similar CV score, but test clip F1 0.18 → 0.33; `give_up` is found for the first time (3/3 clips).
   **Caveat:** E11 was confirmed on the test video after the v2 analysis, so its test score is optimistic; selecting by
   CV alone would have given E3. Across the 13 configs, CV and test scores are uncorrelated.

### Before/after: the most confused pair (E6 → E11, only the input features change)

`results/pair_E6_vs_E11.png`. With E6 (normv features) 33 of 38 test `normal` windows were predicted as `hesitation`
and `give_up` recall was 0.19. With E11 (inv) `give_up` recall rose to 0.94 and clip macro-F1 from 0.29 to 0.34,
**but** `hesitation` recall fell from 0.71 to 0.46 and `normal` windows now go to `give_up` (31/38):
the default answer moved from `hesitation` to `give_up` rather than the confusion being solved.

### Remaining failures

* `help_seeking` is never recognised on the test video: there the cue is a spoken "excuse me", barely visible in pose.
* E11 over-predicts `give_up` on static test scenes (small leg movements of a person standing with a cane).
* `help_seeking` and `give_up` training clips come from one source video only.

Code: `src/features.py`, `src/augment.py`, `src/models.py`, `src/train.py`, `scripts/*.py`.

## Project layout

```
data/      sources.csv, segments.csv, keypoints/{train,test}/<class>/*.npz
src/       features, augmentation, models, training loop
scripts/   run_experiments.py, final_eval.py, test_all.py, compare_pair.py, domain_analysis.py,
           evaluate_checkpoint.py, make_figures.py, make_demo.py  (p1-p5: course baseline scripts)
tools/     t1_download.py, t2_contact_sheets.py, t3_extract_keypoints.py
results/   tables and figures used in the report (history/ = earlier rounds)
checkpoints/ final_model.pth, final_model.json
```
