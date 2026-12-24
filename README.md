# Tempe 911 priority prediction, third candidate

Two independent clean checkouts produced identical CSV bytes and validation matrices.

Submission SHA-256 `1acc4fe30ad6c29d45acddfc67ea8cfa31462e316a3627b783023307a6b7f4a5`. The matching verification package must correspond to the exact selected Kaggle CSV. This experiment does not upload a Kaggle entry or change its selection.

## Reproduction

Use Python 3.13.18 on Linux CPU with the pinned dependencies. Place the unmodified competition train.csv and test.csv in data/. No external records, post-dispatch fields, or withheld labels are used. The output preserves the test key order and seven allowed classes. Prior predictions and reports are never read by run.py.

```sh
python -m pip install -r requirements.txt
python run.py --data data --out rerun.csv
python verify_match.py submission.csv rerun.csv
```

The command rebuilds historical features, validates on 2023 and 2024, calibrates the blend, then refits and predicts. The run uses one thread, CPU, seed 42, explicit LF output, and deterministic tie handling. The two replication jobs each run the full command independently in a fresh checkout.

## Features and models

The reference blends LightGBM and CatBoost on initial case type, its group and translation, how the call was received, intake time and geography, and eight strict historical features. A second CatBoost configuration adds counts of earlier calls of the same type at the same obscured intersection, grid and beat, citywide volume, channel-specific time gaps and the relationship of recurrence to local frequency. It uses training rows beginning July 2022 after a change in data coverage. The reference uses all labeled history.

The conditional component uses smoothed class frequencies for intake categories, time blocks, weekday, location, grid, previous same-type gap and trailing local volume. It receives only historical training labels. The first half of 2022 has reduced weight in this component. It redistributes the scores of the six more common priorities and retains the separate Priority 6 score. A zero blend weight disables a component. Exact model settings and the development grid are in validation_report.json.

## Development balanced accuracy

| Year | Prior verified model | Third candidate |
|---|---:|---:|
| 2023 | 0.903684 | 0.905950 |
| 2024 | 0.912507 | 0.913812 |

The candidate must preserve 2023 and strictly improve 2024. The final configuration maximizes mean development balanced accuracy among qualifying configurations evaluated. Both years informed selection, so these scores can be optimistic. They cannot establish the Kaggle rank.

## Chosen model

The two-year search gave the expanded CatBoost model 0% weight and the prior blend 100%. The conditional frequency model redistributed 35% of the score mass outside Priority 6. Relative class multipliers in 1, 2, 3, 4, 5, 6, 9 order were 1.2 / 1.0 / 0.85 / 0.8 / 1.1 / 1.1 / 1.1. They apply to the reference multipliers listed in validation_report.json. A zero weight means the component made no contribution to the output.

See [the audit](AUDIT_REPORT.md) for recalls, errors, distribution shifts and the checks on history. See [the verification run](https://github.com/sane-wu-berkeley/Data4Good-2026-Competition/actions/runs/51506136894) for the two independent fits.
