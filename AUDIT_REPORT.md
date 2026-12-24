# Fourth candidate audit

AWAITING VERIFICATION

The prior strict-history model scored 0.903684 on 2023 and 0.912507 on 2024. This candidate scores BA_2023 and BA_2024 respectively. Its SHA-256 is `CSV_DIGEST`.

Each development year trains only on earlier years. The 2025 fit uses the competition training years 2022–2024. Category dictionaries, class weights and conditional outcome tables are fit on the training side of each split. Hyperparameters are chosen using both development years. The report includes a diagnostic where a multiplier vector selected in one year is applied to the other with the chosen blend fixed.

History keys use only receipt time, initial type, receipt channel, obscured coordinates, grid and beat. Equal timestamps are excluded from all counters and gaps via the left insertion index. Invalid location keys never participate in location history. All earlier intake records including those in a prior calendar year are eligible. Two separate implementations cross-check overlapping features for every row. Geographic coordinates describe obscured locations, not exact residences. Years with missing coordinates have a separate indicator.

The metric is the unweighted mean of recalls for priorities 1, 2, 3, 4, 5, 6 and 9. Year-specific confusion matrices are in validation_report.json. Priority 6 is rare, so a small change in correct predictions can materially alter balanced accuracy. A leaderboard improvement is uncertain.


## Focused refinements

Two seeded histogram gradient boosting models use hour, weekday, current intake codes, citywide volume and time since earlier calls in the same area. They redistribute scores for priorities 2 through 5 on type and channel combinations where multiple classes had training support. Two binary CatBoost models estimate the relative risk of Priority 6. Both components are evaluated with small, fixed choices of blending weight. We retain the prior model if none preserves 2023 and improves 2024. A zero weight excludes that component from the predictions.

The paired bootstrap resamples calendar months within each development year with the prediction rules fixed. Its ranges describe variation across months and cannot account for tuning or future drift. The transfer diagnostic varies the class multipliers while holding the chosen blend and specialists fixed.
