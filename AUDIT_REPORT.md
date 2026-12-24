# Data4Good 2026 — audit of refine-2

**Verdict: original refine-2 FAIL under the strict intake-time rule; corrected candidate PASS on feature causality, both temporal development checks, and byte-identical clean-worktree reproduction. The substantive 0.912 score holds up after correction.**

## Methods and findings
- Exact original branch commit: af4ff5e63ea6ef29d8013d09fb5e8bbcac94824f. Both local competition data blobs matched GitHub (train 403cbdd4e239a613b35d843fbba2f235485c1044; test 46739aa0a048b3863f3ef49bedd45c0ff6c04742). There were 386,456 labeled train rows and 134,462 unlabeled test rows. The dictionary describes OccurrenceDatetime as actual call receipt and the coordinates as obscured intersections.
- 0 invalid timestamps; 195,013 decreases in source row timestamp order. The original history functions sort by key/time but use row order as the upper bound, so same-second records can count one another and produce zero preceding gaps. 2,454 calls share a timestamp citywide. 25 labeled and 8 test rows have an excess exact-location count; 36 labeled and 8 test rows have an excess type-grid count from ties (including missing grids). The full corrected grid-count changes also include invalid keys. In 2024 the respective tie counts are 22 and 21.
- Original loc_hist included itself in 334,580 valid-location training rows and at least one strictly future call in 283,803 of those rows, when fit on all training data. Holdout/test rows instead used only frozen training-period counts; this is an asymmetry, not direct use of holdout labels. The associated train/inference shift may inflate or depress validation. Replaced with a strict rolling 365-day count.
- Historical features are label-free and computed over the combined intake stream. The strict fixed features were compared using the full stream versus a train-only prefix: all eight features were exactly identical for every 2022–2024 row. Synthetic unsorted/tied/invalid-key tests also passed. A second test independently recomputed the complete 2022, 2023, and 2024 prefixes: every feature matched on every row. A direct Boolean-filter oracle independently checked all history features on 464 randomly sampled and equal-time collision rows, with zero mismatches. Date boundaries are chronologically ordered in UTC (2025 test starts 07:00:41 UTC after 2024 train ends 06:59:24 UTC on 2025-01-01).
- Late-2024 history is not discarded: among 2,298 calls in the first test week, 53 have different 24h counts and 747 have different 7d counts when training history is removed.
- Category levels (including rare buckets), class frequencies and CatBoost categorical statistics are fitted on the historical training portion only. No holdout or test labels are used in feature construction or fitting; however, preselected model settings/multipliers were tuned using 2023 and 2024 labels, so those scores are development performance. The 2022 stress period is also not completely independent of 2023/2024 model selection because its labels were included in those later development-training splits.
- Both location coordinates were missing on 52,524 rows; there were no latitude-only/longitude-only mismatches. Grid is missing on 2,086 rows. Missing keys no longer create an artificial pooled location or grid. Fixed feature construction checked using pandas 3.0.5/numpy 2.5.2/Python 3.13. The local shell lacked LightGBM/CatBoost; the GitHub Actions runner installed all pinned packages and completed both original reproduction and corrected training/reproduction in clean worktrees.

## Distributions (full input checks)
Median / 90th percentile on valid rows; lat_missing means proportion missing. Full summaries (including mean, p99 and missing rates) are in audit_diagnostics.json.

| Feature | Original 2024 | Original 2025 | Corrected 2024 | Corrected 2025 |
|---|---:|---:|---:|---:|
| lat_missing | 0.64% | 0.48% | 0.64% | 0.48% |
| n_loc_24h | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 |
| n_loc_30m | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| n_type_grid_2h | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| loc_hist | 26 / 253 | 60 / 567 | 35 / 320 | 37 / 351 |
| gap_loc | 387,534 / 2,592,000 | 399,915 / 2,592,000 | 387,620 / 2,592,000 | 399,915 / 2,592,000 |
| n_loc_7d | 1 / 8 | 1 / 8 | 1 / 8 | 1 / 8 |
| gap_loc_type | 2,592,000 / 2,592,000 | 2,592,000 / 2,592,000 | 2,592,000 / 2,592,000 | 2,592,000 / 2,592,000 |


### Intake feature drift
Total variation distance (half the sum of absolute probability differences) between 2024 and 2025 raw marginal distributions.

| Feature | Total variation distance |
|---|---:|
| InitialCaseType | 6.45% |
| InitialCaseTypeTrans | 5.78% |
| InitialCaseTypeGroup | 2.14% |
| HowReceived | 2.68% |
| CallReceivedType | 2.68% |
| CallReceivedGroup | 1.82% |
| Type_x_How | 7.43% |
| OccurrenceHour | 1.54% |
| OccurrenceWeekday | 0.87% |
| CharacterArea | 2.59% |

The largest marginal shift is type × receipt channel (7.43%); Attempt to Locate fell from 1.93% to 0.62%, while officer-initiated calls rose from 30.26% to 32.08%. These distribution changes limit confidence in transfer of development scores.

Original test prediction mix vs actual training labels (not test ground truth):

| Priority | Train actual | Original 2025 predicted |
|---|---:|---:|
| 1 | 10,072 (2.61%) | 3,330 (2.48%) |
| 2 | 257,780 (66.70%) | 78,711 (58.54%) |
| 3 | 61,235 (15.85%) | 23,372 (17.38%) |
| 4 | 29,423 (7.61%) | 11,809 (8.78%) |
| 5 | 21,779 (5.64%) | 5,538 (4.12%) |
| 6 | 660 (0.17%) | 9,550 (7.10%) |
| 9 | 5,507 (1.43%) | 2,152 (1.60%) |

Priority 6 is heavily overpredicted relative to its 0.17% training prevalence, as expected under aggressive balanced-accuracy weighting. On the 2024 holdout, 248/10,316 Priority-6 predictions were correct (2.40% precision); 7,507 true Priority-2 calls were predicted 6, and 6,752 were predicted 3. Balanced accuracy is not operational precision.

## Historical development scores and per-class recall

| Priority | Main 2023 | Refine-2 2023 | Main 2024 | Refine-2 2024 | Fixed 2023 | Fixed 2024 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 98.85% | 98.77% | 98.69% | 97.92% | 99.01% | 97.70% |
| 2 | 85.60% | 84.73% | 83.73% | 83.57% | 86.91% | 85.52% |
| 3 | 87.67% | 85.75% | 90.09% | 87.14% | 86.13% | 86.76% |
| 4 | 96.56% | 94.87% | 95.28% | 92.91% | 95.07% | 93.39% |
| 5 | 97.30% | 97.83% | 97.52% | 97.36% | 98.00% | 97.28% |
| 6 | 41.33% | 69.90% | 44.66% | 80.26% | 68.37% | 78.96% |
| 9 | 99.09% | 99.09% | 99.19% | 99.19% | 99.09% | 99.14% |
| Balanced accuracy | 0.866273 | 0.901334 | 0.870217 | 0.911929 | 0.903684 | 0.912507 |

## Verification and decision
- Original refine-2 submission has exactly 134,462 rows, exact test key order, and SHA-256 fc8bdefc74c827ddc72bc4cc5505983ee9d0124c10ae903bdab1cbd3b2159d4a, matching its README. The independent original model rerun subsequently matched this exact SHA-256.
- The existing main selected submission independently matches the recorded SHA-256 04dbd162a16f1e19fa88141744f340f02ec78f96ab7c6305e9461cc6834aa355; public score 0.86514 is recorded in main.
- The corrected candidate completed both temporal holdout checks and a byte-identical independent rerun. It is eligible for a Kaggle upload. Do not package corrected code with an older CSV.
- No additional step-2 optimization was accepted: the mandatory audit repair alone improved both scores, and further tuning on the same development years would risk overfitting. Class multipliers were already tuned on both 2023 and 2024 in refine-2. Validation cannot establish the public leaderboard rank.

## Corrected candidate verification

- Original and corrected clean-worktree reruns both matched their respective CSVs byte-for-byte. GitHub Actions run 51500259500 completed successfully.
- Corrected candidate CSV SHA-256: `6132c2a5c37de0eb6d9fab1d4fe94fe8d01619973ded4c3946bc23e66c79449f`. The fetched final CSV has 134,462 rows, exact test key order, unique keys, correct supported classes, and class counts identical to the verified report.
- 2024 Priority 6 precision improved from 2.40% to 2.68% (244/9,100), while recall moved from 80.26% to 78.96%. Priority 2 recall improved to 85.52%.
- 2024 balanced accuracy improved from 0.911929 to 0.912507, 2023 from 0.901334 to 0.903684. Both exceed the selected-main temporal results.

| Priority | Training actual | Corrected 2025 predicted |
|---|---:|---:|
| 1 | 10,072 (2.61%) | 3,332 (2.48%) |
| 2 | 257,780 (66.70%) | 79,738 (59.30%) |
| 3 | 61,235 (15.85%) | 22,770 (16.93%) |
| 4 | 29,423 (7.61%) | 11,753 (8.74%) |
| 5 | 21,779 (5.64%) | 5,538 (4.12%) |
| 6 | 660 (0.17%) | 9,178 (6.83%) |
| 9 | 5,507 (1.43%) | 2,153 (1.60%) |
