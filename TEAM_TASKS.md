# Data4Good 2026: who does what

The repo holds a working, reproducible baseline:
- `run.py` builds the model and writes `submission.csv` (134,462 rows, `PrimaryKey,Priority`).
- Validation (train 2022–2023, score 2024): balanced accuracy **0.858**. A per-call-type baseline scores 0.814.
- A fresh rerun reproduces `submission.csv` exactly (0 rows differ).
- The original baseline was kept as a reference. The refined ensemble from commit `c3b3090` was uploaded and selected on Dec 23, 2026. See the upload log below.

Read `README.md` first. It covers setup, the model and the verification checklist. The team plan doc has the full rubric notes: https://claude.ai/artifact/D8WYoQk6AA6vM2QDggvrAM

## Deadlines (all Pacific)
| When | What |
|---|---|
| Dec 23, 6:00 PM | Last safe time to upload to Kaggle and select final submissions (Kaggle shows "a day to go" with no exact time, so don't cut it closer) |
| Dec 23, 8:59 PM | Verification ZIP and form due (11:59 PM Eastern) |
| Dec 31, 8:59 PM | Poster PDF and video link due |

Kaggle allows **3 uploads per day** and **2 selected final submissions**. Every upload counts, so plan them.

## Setup (everyone)
```
git clone git@github.com:sane-wu-berkeley/Data4Good-2026-Competition.git
cd Data4Good-2026-Competition
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py --data data --out rerun.csv
python verify_match.py submission.csv rerun.csv   # expect "0 of 134462 predictions differ"
```
The data is already in `data/`. Python 3.13 is what the baseline used. Note your version if it differs.

---

## Role 1: Refiner ([NAME])
Goal: beat 0.858 on the 2024 validation without breaking reproducibility.

1. **Secure a valid entry first.** By 10:00 AM, upload the current `submission.csv` to Kaggle and select it as a final submission. Record its submission ID, time and public score in `README.md`. This uses 1 of the 3 daily uploads.
2. Work on a branch: `git checkout -b refine`.
3. Ideas, roughly in order of expected payoff:
   - **Priority 6 is overpredicted.** About 7% of test predictions are 6, but only 0.2% of training rows are. The inverse-frequency class weights cause this. Try capped or square-root weights, or per-class probability thresholds tuned on the 2024 validation.
   - Check per-class recall on 2024 (classes 1, 6 and 9 are small) and look at which call types are confused.
   - Tune `num_leaves`, `min_child_samples`, `learning_rate` and rounds. Bigger models overfit here: 63 leaves and 400 rounds scored about 0.82.
   - Try adding features one at a time. Adding grid, beat, census tract, coordinates and day of year *lowered* the score earlier.
   - Only use information available when a call comes in. No external data unless the team agrees and it goes in the README and the form.
4. Keep every change inside `run.py` with fixed seeds and `num_threads=1`. No notebooks-only steps, no manual edits to predictions.
5. When you have a better model: rerun `python run.py --data data --out submission.csv`, commit the code **and** the new `submission.csv` together, update the README (features, hyperparameters, validation score) and open a pull request to `main`.
6. Upload the improved CSV to Kaggle (2nd upload). Select the best one as final **by 5:30 PM**. Keep at most one upload in reserve.
7. **Code freeze at 6:00 PM.** After that, `main` must hold the exact code and CSV of the selected Kaggle submission. Post the submission ID in the team chat.

## Role 2: Auditor ([NAME])
Goal: make sure what we submit for verification is exactly what Kaggle scored.

1. This morning, rerun from a fresh clone on your own machine and run `verify_match.py`. Report any difference right away.
2. Review the Refiner's pull requests: does the README match the code? Are seeds fixed? Is no data from `test.csv` labels used (there are none) and are no hand rules added?
3. Fill in the README blanks: registered team name, registered email, all four member names, Kaggle submission ID and public score.
4. Check `form_answers_draft.md`. Ask each teammate two questions and record the answers: *Did you use any data besides the competition files?* and *Did you ever view or use withheld Kaggle test answers?*
5. **After the 6:00 PM freeze:** fresh clone again, rerun, `verify_match.py` against the CSV that was selected on Kaggle (download it from Kaggle's submissions page to be sure). Write the result in the README's "Reproduction result" section.
6. **By 7:00 PM:** build the ZIP named with the exact registered team name, e.g. `TeamName_Code.zip` (50 MB max). Include `README.md`, `run.py`, `requirements.txt`, `verify_match.py`, `validation_report.json` and the exact submitted CSV. **Do not include `data/`.** Unzip it once to check every file opens.
7. **By 8:00 PM:** after the team agrees, the registered member submits the verification form with the ZIP and disclosure answers, clicks Continue on the last page, and saves the completion page. Commit a note in the README that it was submitted.

## Role 3: Poster and video ([NAME])
Goal: outline today, full poster and video by Dec 31.

1. Read the poster and video rubrics (links in the team plan doc). Half of each score comes from covering all seven INFORMS Analytics Framework domains.
2. Today: shortlist two Tempe performance metrics from https://performance.tempe.gov/ that faster, more accurate call prioritization could improve, and pick one Tempe strategic priority ("Safe and Secure Communities" fits best).
3. By Dec 26: commit `poster/outline.md`, with one section per IAF domain plus Tempe alignment, take-aways and team learning. Collect everyone's Data4Good badges and certifications.
4. Use the numbers from `README.md` and `validation_report.json` for the model section. Ask the Refiner for the final validation score and per-class results after the freeze.
5. By Dec 29: poster draft (one PDF, 50 MB max). By Dec 30: record a video of 10 minutes or less for a non-technical audience, at a link anyone can open without signing in (test it in a private window). Submit both by Dec 31, 8:59 PM.

---

## How we coordinate
- `main` is always runnable and matches the latest uploaded Kaggle CSV. Work on branches and merge through pull requests the Auditor reviews.
- Write Kaggle uploads in the table below as they happen.
- Never commit `kaggle.json`, passwords or tokens.

| # | Time (PT) | By | File / commit | Validation | Public score | Selected? |
|---|---|---|---|---|---|---|
| 1 | Dec 23, 6:05:52 PM PST | Isaac Oliva-Moreno | `submission.csv` @ `c3b3090` | 0.870217 | 0.86514 | Yes |
| 2 | | | | | | |
| 3 | | | | | | |
