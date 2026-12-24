# Third candidate audit

Two independent clean checkouts produced identical CSV bytes and validation matrices.

The prior strict-history model scored 0.903684 on 2023 and 0.912507 on 2024. This candidate scores 0.905950 and 0.913812 respectively. Its SHA-256 is `1acc4fe30ad6c29d45acddfc67ea8cfa31462e316a3627b783023307a6b7f4a5`.

Each development year trains only on earlier years. The 2025 fit uses the competition training years 2022–2024. Category dictionaries, class weights and conditional outcome tables are fit on the training side of each split. Hyperparameters are chosen using both development years. The report includes a diagnostic where a multiplier vector selected in one year is applied to the other with the chosen blend fixed.

History keys use only receipt time, initial type, receipt channel, obscured coordinates, grid and beat. Equal timestamps are excluded from all counters and gaps via the left insertion index. Invalid location keys never participate in location history. All earlier intake records including those in a prior calendar year are eligible. Two separate implementations cross-check overlapping features for every row. Geographic coordinates describe obscured locations, not exact residences. Years with missing coordinates have a separate indicator.

The metric is the unweighted mean of recalls for priorities 1, 2, 3, 4, 5, 6 and 9. Year-specific confusion matrices are in validation_report.json. Priority 6 is rare, so a small change in correct predictions can materially alter balanced accuracy. A leaderboard improvement is uncertain.


## Verified settings

```json
{
  "expanded_weight": 0,
  "conditional_weight": 0.35,
  "multipliers": [
    1.2,
    1.0,
    0.85,
    0.8,
    1.1,
    1.1,
    1.1
  ],
  "balanced_accuracy": [
    0.9059503780895801,
    0.913811748472903
  ],
  "mean": 0.9098810632812415,
  "calibrated": true
}
```

| Priority | 2023 recall | 2024 recall | Test predictions |
|---|---:|---:|---:|
| 1 | 99.15% | 97.92% | 3,339 |
| 2 | 86.80% | 85.36% | 79,506 |
| 3 | 85.35% | 85.85% | 22,267 |
| 4 | 94.29% | 92.84% | 11,644 |
| 5 | 98.05% | 97.28% | 5,538 |
| 6 | 71.43% | 81.23% | 10,016 |
| 9 | 99.09% | 99.19% | 2,152 |
