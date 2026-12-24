# 2026 Data4Good Analytics Competition: refined Kaggle candidate

## Team
- Registered team name: [TEAM NAME]
- Contact email: [REGISTERED EMAIL]
- Members: [NAME 1], [NAME 2], [NAME 3], [NAME 4]

## Matching Kaggle submission
- File in this ZIP: `submission.csv` (134,462 rows, header `PrimaryKey,Priority`)
- SHA-256: `04dbd162a16f1e19fa88141744f340f02ec78f96ab7c6305e9461cc6834aa355`
- Status: uploaded, scored and selected for final leaderboard scoring.
- Kaggle team: Against the gradient
- Submitted by Isaac Oliva-Moreno on Dec 23, 2026 at 6:05:52 PM Pacific (PST).
- Model and CSV commit: `c3b3090` on `refine`.
- Kaggle public score: **0.86514**.
- [Kaggle submissions](https://www.kaggle.com/competitions/2026-data-4-good-analytics-competition/submissions)

## Files and run order
| File | Purpose |
|---|---|
| `run.py` | The whole pipeline: reads the competition files, builds features, validates, trains the final model and writes the submission CSV |
| `requirements.txt` | Exact package versions and Python version |
| `submission.csv` | Exact CSV uploaded to Kaggle and selected for scoring |
| `validation_report.json` | Model settings, temporal validation scores, class recall, confusion matrices and prediction counts written by `run.py` |
| `verify_match.py` | Compares a rerun with `submission.csv` row by row |
| `README.md` | This file |

To reproduce:
```
pip install -r requirements.txt
python run.py --data data --out rerun.csv
python verify_match.py submission.csv rerun.csv
```
`run.py` trains and predicts in one command. `--skip-validation` skips the historical holdout checks and writes the final predictions. Running with the default `--out submission.csv` writes `validation_report.json`; a different output filename writes a corresponding `_report.json`.

## Environment
- Python 3.14.8 was used to reproduce the original baseline and run the refinement. The baseline was originally developed with Python 3.13.18. Packages are pinned in `requirements.txt`.
- CPU only. LightGBM uses `num_threads=1` and `deterministic=True`. CatBoost uses `thread_count=1`, CPU mode, and a fixed random seed. All dependencies, including the CatBoost dependencies, are pinned.

## Inputs
Place the competition files in a folder named `data/` next to `run.py`:
```
data/train.csv
data/test.csv
```
The competition data is not included in this ZIP. `sample_submission.csv` and the data dictionary are not used by the code.

## External data
None. Only `train.csv` and `test.csv` from the Kaggle competition are used.

## Model, settings and seeds

The final ensemble combines four LightGBM classifiers and one CatBoost classifier to predict Priority (1, 2, 3, 4, 5, 6 or 9). These models differ in their feature scope, class weighting, regularization and categorical training method.

| Member | Input features | Boosting rounds | Class-weight exponent | Ensemble weight |
|---|---|---:|---:|---:|
| LightGBM intake | `InitialCaseType`, `InitialCaseTypeTrans`, `InitialCaseTypeGroup`, `HowReceived`, `CallReceivedType`, `CallReceivedGroup`, `Type_x_How` | 50 | 1.0 | 1/6 |
| LightGBM intake and time | Intake features plus `OccurrenceHour`, `OccurrenceWeekday` | 100 | 0.5 | 1/6 |
| LightGBM intake, time and area | Intake and time features plus `CharacterArea` | 100 | 1.0 | 1/6 |
| Regularized LightGBM | Intake and time features | 25 | 0.5 | 0.15 |
| CatBoost intake | Intake features | 120 | 1.0 | 0.35 |

- Preparation strips padded category codes and groups categories seen fewer than 5 times in the training rows as `RARE`. `Type_x_How` combines the initial call type with how the call was received. Category mappings are fit within each training split.
- Each model uses class weights `(1 / (7 × training class frequency)) ^ exponent`. The two square-root-weighted members reduce the influence of sparse classes during training.
- The first three LightGBM members use learning rate 0.05, 15 leaves, minimum 500 rows per leaf, row and feature subsampling 0.8, L2 penalty 1.0, and categorical L2 penalty and smoothing of 50. The more strongly regularized member uses 12 leaves, minimum 100 rows per leaf, and categorical L2 penalty and smoothing of 100.
- CatBoost uses multiclass loss, depth 5, learning rate 0.075, L2 leaf regularization 5, one-hot maximum size 16 and categorical statistic maximum interaction complexity 1. CatBoost learns its categorical statistics from the training rows. Full parameters appear in `validation_report.json`.
- All models use seed 42. LightGBM uses fixed bagging, feature-sampling and data-sampling seeds; CatBoost uses `random_seed=42`. Python `random`, NumPy and `PYTHONHASHSEED` are set to 42.
- Final training uses all 386,456 labeled rows from 2022–2024. Inference uses the 134,462 unlabeled 2025 rows.

## Blending and score adjustment

For each model, divide predicted probabilities by the product of the training class weight and training class frequency, then normalize the scores within each row. Take the weighted mean using the ensemble weights above. Multiply by the following class-specific factors and predict the class with the highest score.

| Priority | 1 | 2 | 3 | 4 | 5 | 6 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Multiplier | 0.90 | 1.00 | 0.80 | 0.45 | 1.20 | 0.70 | 1.75 |

Model weights and multipliers were selected from coarse grids using the 2023 and 2024 temporal development splits, with a preference for reducing Priority 6 overprediction. The code applies the same inference procedure to validation and the 2025 test file. All predictions are generated by trained models and the fixed score adjustment.

## Validation and model selection

We evaluated chronological splits to estimate how the models generalize to future calls. The 2023 and 2024 development scores were used to select model and calibration settings. The earlier September–December 2022 check provides a further retrospective comparison with a shorter training period.

| Holdout | Original LightGBM | First refinement | Final ensemble | Call-type baseline |
|---|---:|---:|---:|---:|
| Sep–Dec 2022 (trained on Jan–Aug 2022) | — | 0.8397 | 0.8463 | 0.7992 |
| 2023 (trained on 2022) | 0.8501 | 0.8644 | 0.8663 | 0.8068 |
| 2024 (trained on 2022–2023) | 0.8581 | 0.8663 | **0.8702** | 0.8138 |

The final ensemble improves the primary 2024 balanced accuracy by 1.21 percentage points over the original model and 0.39 points over the first refinement. The additional round of experiments compared random forests, extremely randomized trees, CatBoost, one-vs-rest LightGBM, cross-fitted target encoding, recency weighting, L2-regularized logistic stacking, and tuning of tree size, rounds, categorical smoothing and sampling seeds. The selected blend uses only LightGBM and CatBoost and improved all three chronological comparisons against the first refinement.

### 2024 recall by class

| Priority | Actual calls | Original recall | First refinement | Final recall |
|---|---:|---:|---:|---:|
| 1 | 3,657 | 98.11% | 98.74% | 98.69% |
| 2 | 89,517 | 81.75% | 83.70% | 83.73% |
| 3 | 21,725 | 89.59% | 90.52% | 90.09% |
| 4 | 11,841 | 97.43% | 95.07% | 95.28% |
| 5 | 7,163 | 97.36% | 98.12% | 97.52% |
| 6 | 309 | 37.22% | 41.10% | 44.66% |
| 9 | 1,862 | 99.19% | 99.19% | 99.19% |

The original model made 8,918 Priority 6 predictions on the 2024 holdout and correctly identified 115 of 309 Priority 6 calls. The final ensemble makes 8,815 Priority 6 predictions and correctly identifies 138. Most incorrect Priority 6 predictions are actual Priority 2 calls. On the unlabeled 2025 test set, Priority 6 predictions change from 8,907 (6.62%) in the original baseline to 7,695 (5.72%) in the first refinement and 7,821 (5.82%) in the final ensemble. The 2025 test labels are withheld. These counts measure prediction frequency only.

## Reproduction result

Two independent full runs on Python 3.14.8 produced byte-identical CSVs and validation reports. `verify_match.py` reports 0 of 134,462 predictions differ. The SHA-256 matches the submitted file hash above. A download of the scored Kaggle CSV also matched this file byte for byte, with 0 of 134,462 differing predictions. The CSV has the exact test keys in test order and all Priority values belong to the seven supported classes.
[CONFIRM: rerun on a second machine and record the result here.]
