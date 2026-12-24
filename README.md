# Tempe 911 priority prediction, fourth candidate

Two independent clean checkouts produced identical CSV bytes and validation matrices.

Submission SHA-256 `c71f4dee5c7936cd8ff06945ba6b6215a4fe12379a7331b2dd250013a1c61f79`. The matching verification package must correspond to the exact selected Kaggle CSV. This experiment does not upload a Kaggle entry or change its selection.

## Reproduction

Use Python 3.13.18 on Linux CPU with the pinned dependencies. Place the unmodified competition train.csv and test.csv in data/. No external records, post-dispatch fields, or withheld labels are used. The output preserves the test key order and seven allowed classes. Prior predictions and reports are never read by run.py.

```sh
python -m pip install -r requirements.txt
python run.py --data data --out rerun.csv
python verify_match.py submission.csv rerun.csv
```

The command rebuilds historical features, validates on 2023 and 2024, calibrates the blend, then refits and predicts. The run uses one thread, CPU, fixed seeds 42 and 43, explicit LF output, and deterministic tie handling. The two replication jobs each run the full command independently in a fresh checkout.

## Features and models

The reference blends LightGBM and CatBoost on initial case type, its group and translation, how the call was received, intake time and geography, and eight strict historical features. A second CatBoost configuration adds counts of earlier calls of the same type at the same obscured intersection, grid and beat, citywide volume, channel-specific time gaps and the relationship of recurrence to local frequency. It uses training rows beginning July 2022 after a change in data coverage. The reference uses all labeled history.

The conditional component uses smoothed class frequencies for intake categories, time blocks, weekday, location, grid, previous same-type gap and trailing local volume. It receives only historical training labels. The first half of 2022 has reduced weight in this component. It redistributes the scores of the six more common priorities and retains the separate Priority 6 score. A zero blend weight disables a component. Exact model settings and the development grid are in validation_report.json.

## Development balanced accuracy

| Year | Prior verified model | Fourth candidate |
|---|---:|---:|
| 2023 | 0.903684 | 0.906511 |
| 2024 | 0.912507 | 0.914239 |

The candidate must preserve 2023 and strictly improve 2024. The final configuration maximizes mean development balanced accuracy among qualifying configurations evaluated. Both years informed selection, so these scores can be optimistic. They cannot establish the Kaggle rank.


## Focused refinements

Two seeded histogram gradient boosting models use hour, weekday, current intake codes, citywide volume and time since earlier calls in the same area. They redistribute scores for priorities 2 through 5 on type and channel combinations where multiple classes had training support. Two binary CatBoost models estimate the relative risk of Priority 6. Both components are evaluated with small, fixed choices of blending weight. We retain the prior model if none preserves 2023 and improves 2024. A zero weight excludes that component from the predictions.

The paired bootstrap resamples calendar months within each development year with the prediction rules fixed. Its ranges describe variation across months and cannot account for tuning or future drift. The transfer diagnostic varies the class multipliers while holding the chosen blend and specialists fixed.

## Chosen model

The two-year search gave the expanded CatBoost model 0% weight and the prior blend 100%. The conditional frequency model redistributed 35% of the score mass outside Priority 6. Relative class multipliers in 1, 2, 3, 4, 5, 6, 9 order were 1.2 / 1.0 / 0.85 / 0.8 / 1.1 / 1.1 / 1.1. They apply to the reference multipliers listed in validation_report.json. The four-class model received 55% weight on eligible rows. The binary Priority 6 model received 0% weight in log space. The final Priority 6 factor was 1.00. A zero weight means the component made no contribution to the output.

See [the audit](AUDIT_REPORT.md) for recalls, errors, distribution shifts and the checks on history. See [the verification run](https://github.com/sane-wu-berkeley/Data4Good-2026-Competition/actions/runs/51507479150) for the two independent fits.
