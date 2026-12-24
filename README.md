# 2026 Data4Good Analytics Competition: refined Kaggle candidate

## Team
- Registered team name: [TEAM NAME]
- Contact email: [REGISTERED EMAIL]
- Members: [NAME 1], [NAME 2], [NAME 3], [NAME 4]

## Matching Kaggle submission
- File in this ZIP: `submission.csv` (134,462 rows, header `PrimaryKey,Priority`)
- SHA-256: `fc8bdefc74c827ddc72bc4cc5505983ee9d0124c10ae903bdab1cbd3b2159d4a`
- Status: **not yet uploaded to Kaggle.** This README must be updated with the upload time, public score and selection once the team uploads this file. If a different file is selected on Kaggle, use the ZIP that matches that file instead.
- Model and CSV branch: `refine-2`.
- Previous selected submission (for reference): SHA-256 `04dbd162a16f1e19fa88141744f340f02ec78f96ab7c6305e9461cc6834aa355`, commit `c3b3090`, public score 0.86514.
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
- The `refine-2` model was run with Python 3.13.18 and the package versions pinned in `requirements.txt` (numpy 2.5.3, pandas 3.0.5, scikit-learn 1.10.0, scipy 1.18.1, LightGBM 4.7.0, CatBoost 1.2.10). Earlier versions were run with Python 3.14.8.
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

The final ensemble combines one LightGBM classifier and one CatBoost classifier to predict Priority (1, 2, 3, 4, 5, 6 or 9). Both use the intake fields plus call-history features.

### Features
- Intake fields: `InitialCaseType`, `InitialCaseTypeTrans`, `InitialCaseTypeGroup`, `HowReceived`, `CallReceivedType`, `CallReceivedGroup`, and `Type_x_How` (call type combined with how the call was received). The LightGBM member also uses `OccurrenceHour`, `OccurrenceWeekday` and `CharacterArea`.
- Call-history features, computed over train and test calls together, looking only backwards in time from each call and never using Priority labels:
  - `lat_missing`: the call has no latitude/longitude.
  - `n_loc_30m`, `n_loc_24h`, `n_loc_7d`: number of earlier calls at the same latitude/longitude (rounded to 5 decimals) in the previous 30 minutes, 24 hours and 7 days.
  - `gap_loc`: seconds since the previous call at the same location (capped at 30 days); `gap_loc_type`: the same for the same location and initial call type.
  - `n_type_grid_2h`: earlier calls with the same initial call type in the same `Grid` in the previous 2 hours.
  - `loc_hist`: how many calls in the training rows came from the same location (fit within each training split).
  Missing-location calls get -1 for the location features. All of these are known when a call comes in, because they only count calls that arrived earlier.

| Member | Input features | Boosting rounds | Class-weight exponent | Ensemble weight |
|---|---|---:|---:|---:|
| LightGBM history | Intake, time, area and call-history features (18) | 100 | 0.5 | 1/3 |
| CatBoost history | Intake and call-history features (15) | 120 | 1.0 | 2/3 |

- Preparation strips padded category codes and groups categories seen fewer than 5 times in the training rows as `RARE`. Category mappings are fit within each training split.
- Each model uses class weights `(1 / (7 × training class frequency)) ^ exponent`.
- LightGBM uses learning rate 0.05, 15 leaves, minimum 500 rows per leaf, row and feature subsampling 0.8, L2 penalty 1.0, and categorical L2 penalty and smoothing of 50.
- CatBoost uses multiclass loss, depth 5, learning rate 0.075, L2 leaf regularization 5, one-hot maximum size 16 and categorical statistic maximum interaction complexity 1. Full parameters appear in `validation_report.json`.
- All models use seed 42. LightGBM uses `num_threads=1`, `deterministic=True` and fixed bagging, feature-sampling and data-sampling seeds; CatBoost uses `random_seed=42` and `thread_count=1`. Python `random`, NumPy and `PYTHONHASHSEED` are set to 42.
- Final training uses all 386,456 labeled rows from 2022–2024. Inference uses the 134,462 unlabeled 2025 rows.

## Blending and score adjustment

For each model, divide predicted probabilities by the product of the training class weight and training class frequency, then normalize the scores within each row. Take the weighted mean using the ensemble weights above. Multiply by the following class-specific factors and predict the class with the highest score.

| Priority | 1 | 2 | 3 | 4 | 5 | 6 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Multiplier | 0.72 | 1.00 | 0.80 | 0.44 | 1.13 | 1.00 | 1.00 |

Multipliers were tuned by coordinate ascent on the mean balanced accuracy of the 2023 and 2024 development splits, with Priority 2 fixed at 1. As a check against overfitting, multipliers tuned on 2023 alone and scored on 2024 (and the reverse) gave similar gains.

## Validation and model selection

| Holdout | Previous selected ensemble | This model (`refine-2`) | Call-type baseline |
|---|---:|---:|---:|
| Sep–Dec 2022 (trained on Jan–Aug 2022) | 0.8463 | 0.8971 | 0.7992 |
| 2023 (trained on 2022) | 0.8663 | 0.9013 | 0.8068 |
| 2024 (trained on 2022–2023) | 0.8702 | **0.9119** | 0.8138 |

The call-history features account for almost all of the gain. Most of it comes from Priority 6, which the previous model rarely recognized: repeat calls from the same address within a day are several times more likely to be Priority 6.

### 2024 recall by class

| Priority | Actual calls | Previous selected ensemble | This model |
|---|---:|---:|---:|
| 1 | 3,657 | 98.69% | 97.92% |
| 2 | 89,517 | 83.73% | 83.57% |
| 3 | 21,725 | 90.09% | 87.14% |
| 4 | 11,841 | 95.28% | 92.91% |
| 5 | 7,163 | 97.52% | 97.36% |
| 6 | 309 | 44.66% | 80.26% |
| 9 | 1,862 | 99.19% | 99.19% |

On the 2024 holdout this model makes 10,316 Priority 6 predictions and correctly identifies 248 of 309 Priority 6 calls (the previous ensemble: 8,815 predictions, 138 correct). On the unlabeled 2025 test set it predicts: 1: 3,330, 2: 78,711, 3: 23,372, 4: 11,809, 5: 5,538, 6: 9,550, 9: 2,152. The 2025 test labels are withheld, so these counts measure prediction frequency only.

## Reproduction result

A full run (`python run.py --data data --out submission.csv`, with validation) and a separate clean-directory run with `--skip-validation` produced byte-identical CSVs on Python 3.13.18 (SHA-256 above). `verify_match.py` reports 0 of 134,462 predictions differ. The CSV has the exact test keys in test order, and all Priority values belong to the seven supported classes.
[CONFIRM: after uploading, download the scored Kaggle CSV and check it matches this file.]
