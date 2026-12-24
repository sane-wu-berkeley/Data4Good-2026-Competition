# Tempe 911 priority audit, refine-4

**The 0.912 result holds up after repair.** Original refine-2 violated strict intake chronology. The repaired 2024 balanced accuracy was 0.912507. Refine-4 reached 0.914239 on 2024 and 0.906511 on 2023. Relative to the repaired model, gains were 0.173 and 0.283 percentage points respectively.

## What changed

- The source has 195,013 decreases in timestamp order. Original refine-2 sorted by group and time, then allowed calls in the same second to count each other. That affected 22 location counts and 21 type-grid counts in 2024. Its training location frequency included the row itself in 334,580 cases and at least one future call in 283,803. Validation used frozen training counts.
- The repair uses the interval [t − window, t), with a 365-day location frequency. Equal seconds cannot affect one another. Missing locations are excluded from location history. Locations represent obscured intersections. Of 2,298 calls in the first test week, 747 use late-2024 calls in their seven-day location count and 225 in the seven-day same-type location count.
- Each validation model uses earlier years only. Rare-category lists, class weights and outcome tables use training labels or features only. History can include strictly earlier unlabeled calls in the same year. Removing future years and shuffling all 520,918 records did not change any checked value. A separate strict timestamp filter matched the new counters and gaps on 514 sample rows, including 64 same-location tied rows. See feature_checks.json.
- The original [clean rerun](https://github.com/sane-wu-berkeley/Data4Good-2026-Competition/actions/runs/51500259500) reproduced refine-2 SHA-256 `fc8bdefc74c827ddc72bc4cc5505983ee9d0124c10ae903bdab1cbd3b2159d4a`. The repaired model also reproduced exactly. [Two independent fits](https://github.com/sane-wu-berkeley/Data4Good-2026-Competition/actions/runs/51507479150) reproduced this candidate's 134,462 predictions byte for byte. All test keys were unique and in the original order. Both input hashes matched the prior audit.

## Balanced accuracy and recall

The two years are development sets. Model choice and calibration used both years. The selection rule requires a strict 2024 improvement and no 2023 regression. No 2025 labels were used.

| Model | Year | Balanced accuracy | P1 | P2 | P3 | P4 | P5 | P6 | P9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Main | 2023 | 0.866273 | 98.85% | 85.60% | 87.67% | 96.56% | 97.30% | 41.33% | 99.09% |
| Original refine-2 | 2023 | 0.901334 | 98.77% | 84.73% | 85.75% | 94.87% | 97.83% | 69.90% | 99.09% |
| Causal repair | 2023 | 0.903684 | 99.01% | 86.91% | 86.13% | 95.07% | 98.00% | 68.37% | 99.09% |
| Refine-3 | 2023 | 0.905950 | 99.15% | 86.80% | 85.35% | 94.29% | 98.05% | 71.43% | 99.09% |
| Refine-4 | 2023 | 0.906511 | 99.15% | 87.01% | 85.65% | 94.55% | 97.68% | 71.43% | 99.09% |
| Main | 2024 | 0.870217 | 98.69% | 83.73% | 90.09% | 95.28% | 97.52% | 44.66% | 99.19% |
| Original refine-2 | 2024 | 0.911929 | 97.92% | 83.57% | 87.14% | 92.91% | 97.36% | 80.26% | 99.19% |
| Causal repair | 2024 | 0.912507 | 97.70% | 85.52% | 86.76% | 93.39% | 97.28% | 78.96% | 99.14% |
| Refine-3 | 2024 | 0.913812 | 97.92% | 85.36% | 85.85% | 92.84% | 97.28% | 81.23% | 99.19% |
| Refine-4 | 2024 | 0.914239 | 97.92% | 84.50% | 86.68% | 92.84% | 97.28% | 81.55% | 99.19% |

The two-year search gave the expanded CatBoost model 0% weight and the prior blend 100%. The conditional frequency model redistributed 35% of the score mass outside Priority 6. Relative class multipliers in 1, 2, 3, 4, 5, 6, 9 order were 1.2 / 1.0 / 0.85 / 0.8 / 1.1 / 1.1 / 1.1. They apply to the reference multipliers listed in validation_report.json. The four-class model received 55% weight on eligible rows. The binary Priority 6 model received 0% weight in log space. The final Priority 6 factor was 1.00. A zero weight means the component made no contribution to the output.

| Year and model | 2 → 3 | 2 → 6 | 3 → 2 | 3 → 6 | P6 precision |
|---|---:|---:|---:|---:|---:|
| 2023 Repair | 6,972 | 5,705 | 1,424 | 1,105 | 134/7,379 (1.82%) |
| 2023 Refine-4 | 6,771 | 5,791 | 1,379 | 1,298 | 140/7,725 (1.81%) |
| 2024 Repair | 6,042 | 6,465 | 1,131 | 1,490 | 244/9,100 (2.68%) |
| 2024 Refine-4 | 6,482 | 6,942 | 975 | 1,665 | 252/9,829 (2.56%) |

Holding blend weights fixed, multipliers tuned on 2023 scored 0.910975 on 2024, and multipliers tuned on 2024 scored 0.904686 on 2023. This checks sensitivity to calibration. Both years still informed the blend.

With the fitted settings fixed, resampling paired calendar months 2,000 times gives the following 95% ranges for the change from the causal repair. The ranges omit model selection effects and future distribution shifts.

- In 2023, the change ranged from -0.052 to +0.606 percentage points.
- In 2024, the change ranged from -0.019 to +0.348 percentage points.

## Distribution and limits

The 2024 to 2025 total variation distance was 7.43% for case type crossed with receipt channel. Missing coordinates fell from 0.64% to 0.48%. The median trailing location count rose from 35 to 37. Mean same-type calls in the preceding week at a valid location rose from 0.661 to 0.696. Mean citywide calls in the prior hour rose from 17.69 to 17.84. The candidate changes 2,714 test predictions relative to the causal repair.

| Priority | Training labels | Causal repair predictions | Refine-4 predictions |
|---|---:|---:|---:|
| 1 | 10,072 (2.61%) | 3,332 (2.48%) | 3,339 (2.48%) |
| 2 | 257,780 (66.70%) | 79,738 (59.30%) | 78,484 (58.37%) |
| 3 | 61,235 (15.85%) | 22,770 (16.93%) | 23,232 (17.28%) |
| 4 | 29,423 (7.61%) | 11,753 (8.74%) | 11,644 (8.66%) |
| 5 | 21,779 (5.64%) | 5,538 (4.12%) | 5,538 (4.12%) |
| 6 | 660 (0.17%) | 9,178 (6.83%) | 10,073 (7.49%) |
| 9 | 5,507 (1.43%) | 2,153 (1.60%) | 2,152 (1.60%) |

Priority 6 contributes one seventh of the metric despite its low prevalence. A single extra correct Priority 6 call changes 2024 balanced accuracy by 0.000462 with other counts fixed. Its low precision makes these classifications unsuitable for operational dispatch. Validation cannot establish public or private Kaggle rank.

Submission SHA-256 `c71f4dee5c7936cd8ff06945ba6b6215a4fe12379a7331b2dd250013a1c61f79`

## What drives the gain

Against the repaired model, the 2024 result includes eight additional correct Priority 6 calls and 919 fewer correct Priority 2 calls. The net change across all classes was 983 fewer correct calls in 2024 and 66 fewer in 2023. The balanced metric improves because it weights recalls equally. The month-based ranges for both years include zero. Use the result as a competition candidate only.
