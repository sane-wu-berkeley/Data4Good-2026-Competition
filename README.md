# 2026 Data4Good Analytics Competition — causal audit candidate

**Status: corrected candidate model trained and byte-identical clean-worktree rerun verified; not uploaded or selected on Kaggle.** This branch does not replace main's Kaggle-selected file.

## Reproduce
Use the original refinement environment (Python 3.13.18 and pinned package versions):
```sh
pip install -r requirements.txt
python run.py --data data --out submission.csv
python run.py --data data --out rerun.csv --skip-validation
python verify_match.py submission.csv rerun.csv
```
The verifier compares the raw bytes (not sorted rows). `run.py` writes the SHA-256, input hashes, model configuration, historical validation results, and prediction counts to `validation_report.json`. In a clean directory with the same environment, rerun before selecting a file. `--audit-only --report feature_audit.json` performs the feature checks without fitting any model.

Inputs: only competition-provided `data/train.csv` (386,456 rows, 2022–2024) and `data/test.csv` (134,462 rows, unlabeled 2025). No other data or test labels. CSV order and `PrimaryKey,Priority` schema are preserved. Seeds 42; one CPU thread throughout model training and scoring.

## Causal repair
- The original `refine-2` counted same-second calls in input order. All counts now use the half-open interval [current time − window, current time), and all gaps use the strictly previous timestamp. Input rows are sorted by key and UTC timestamp; same-second rows share the same prior history.
- `loc_hist` previously used an entire training-period location frequency (including each row and future calls). Replaced with a strict prior 365-day count, computed identically for a training, validation or inference row. This choice limits the exposure drift between 2024 and 2025.
- Location keys are rounded obscured coordinates; they represent intersections, **not exact addresses**. Missing coordinates, missing type/grid keys, and invalid timestamps are excluded from the corresponding history.
- Combined training and test intake streams are legal only because each feature reads strictly earlier timestamps. Late-2024 observations become available to 2025. Category encodings, rare-level maps and model weights are fit using only the training part of each split. Test labels never enter the model.
- Original LightGBM (100 rounds; weight power 0.5; blend 1/3) and CatBoost (120 rounds; weight power 1.0; blend 2/3), all intake features, and multipliers [0.72,1.00,0.80,0.44,1.13,1.00,1.00] remain unchanged. No hyperparameter tuning was performed after discovering the audit defects.
- The 2023 and 2024 development years were previously used to select multipliers; they are not independent out-of-sample estimates of the fully selected procedure.

## Results
| Holdout | Selected main (reported) | Uncorrected refine-2 (reported) | Causal candidate |
|---|---:|---:|---|
| 2023 | 0.866273 | 0.901334 | 0.903684 |
| 2024 | 0.870217 | 0.911929 | 0.912507 |

The original 0.911929 is **not certified under the strictly earlier-call rule**. It is not yet known how much the defects affect the score. See `AUDIT_REPORT.md` and `audit_diagnostics.json` for the measured impact on features and per-class scores. The full training results and corrected CSV hash will be written by the verification run. Only after byte-identical rerun should a new Kaggle file be considered.

Existing selected Kaggle entry: public score 0.86514, SHA-256 `04dbd162a16f1e19fa88141744f340f02ec78f96ab7c6305e9461cc6834aa355` (main; README records commit c3b3090). Original refine-2 CSV SHA-256 `fc8bdefc74c827ddc72bc4cc5505983ee9d0124c10ae903bdab1cbd3b2159d4a` was independently verified against bytes retrieved from its immutable commit af4ff5e63ea6ef29d8013d09fb5e8bbcac94824f. Its original training rerun has not been independently reproduced by this audit.

Validation cannot predict Kaggle public/private leaderboard rank.

## Verified candidate artifact
SHA-256: `6132c2a5c37de0eb6d9fab1d4fe94fe8d01619973ded4c3946bc23e66c79449f`

Independent corrected rerun was byte-identical. Original rerun result: `MATCH: original rerun byte-identical`.
