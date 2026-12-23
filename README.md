# 2026 Data4Good Analytics Competition: Kaggle verification package

## Team
- Registered team name: [TEAM NAME]
- Contact email: [REGISTERED EMAIL]
- Members: [NAME 1], [NAME 2], [NAME 3], [NAME 4]

## Matching Kaggle submission
- File in this ZIP: `submission.csv` (134,462 rows, header `PrimaryKey,Priority`)
- SHA-256: `475e77f64c28fe3be724210f9685d212bb5da38d3c1dcb9799e31bd3ca29eeb7`
- Kaggle submission ID / time: [FILL IN AFTER UPLOADING]
- Kaggle public score: [FILL IN AFTER UPLOADING]

## Files and run order
| File | Purpose |
|---|---|
| `run.py` | The whole pipeline: reads the competition files, builds features, validates, trains the final model and writes the submission CSV |
| `requirements.txt` | Exact package versions and Python version |
| `submission.csv` | The exact CSV submitted to Kaggle |
| `validation_report.json` | Features, seed, boosting rounds and validation scores written by `run.py` |
| `verify_match.py` | Compares a rerun with `submission.csv` row by row |
| `README.md` | This file |

To reproduce:
```
pip install -r requirements.txt
python run.py --data data --out rerun.csv
python verify_match.py submission.csv rerun.csv
```
`run.py` runs top to bottom with no manual steps. It takes about 2 minutes on a laptop CPU (about 1 minute with `--skip-validation`, which skips the 2024 hold-out check and gives the same CSV).

## Environment
- Python 3.13.18, packages pinned in `requirements.txt`.
- CPU only. LightGBM runs single-threaded (`num_threads=1`) with `deterministic=True` so results do not depend on the machine's core count.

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
- Model: LightGBM multiclass gradient boosting that predicts the Priority class (1, 2, 3, 4, 5, 6 or 9) from information available when a call comes in.
- Features (11): `InitialCaseType`, `InitialCaseTypeTrans`, `InitialCaseTypeGroup`, `HowReceived`, `CallReceivedType`, `CallReceivedGroup`, an interaction of call type and how the call was received, `OccurrenceHour`, `OccurrenceWeekday`, `Zone`, `ReportDistrict`.
- Preparation: category codes are stripped of padding spaces; categories seen fewer than 5 times in training are grouped as `RARE`; the category list is built from training data only.
- Class balance: each training row is weighted by the inverse frequency of its Priority class, because Kaggle scores balanced accuracy.
- Key hyperparameters: 100 boosting rounds, learning rate 0.05, 15 leaves, minimum 500 rows per leaf, row and feature subsampling 0.8, L2 penalty 1.0, categorical smoothing 50.
- Seeds: Python `random`, NumPy and `PYTHONHASHSEED` set to 42; LightGBM `seed`, `bagging_seed`, `feature_fraction_seed` and `data_random_seed` set to 42.
- Validation: trained on 2022 and 2023 calls, scored on 2024 calls. Balanced accuracy 0.858, against 0.814 for a baseline that predicts the most common priority for each call type. Adding fine geography (grid, beat, census tract, coordinates) and calendar detail lowered validation scores, so those columns were left out.
- The final model is refit on all of `train.csv` (2022 to 2024) with the same settings and predicts `test.csv`.

## Blending, lookup tables or manual steps
None. No blending, hand-set rules, lookup tables or manual edits to predictions.

## Reproduction result
Two independent runs of `run.py` on the same machine produced byte-identical CSVs (same SHA-256 as above), and `verify_match.py` reports 0 of 134,462 predictions differ.
[CONFIRM: rerun on a second machine and record the result here.]
