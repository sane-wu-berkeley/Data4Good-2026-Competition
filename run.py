"""Data4Good 2026 Analytics Competition: predict Tempe 911 call Priority.

One command, from the competition files to the submission CSV:
    python run.py --data data --out submission.csv

Steps
1. Read data/train.csv (2022-2024, labeled) and data/test.csv (2025, unlabeled).
2. Build features available when a call comes in (call type, how it was
   received, time, place). No post-dispatch fields, no external data.
3. Validate: train on 2022-2023, score balanced accuracy on 2024.
4. Refit on all of train.csv and predict test.csv.
Everything is seeded and single-threaded so reruns give identical output.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import balanced_accuracy_score

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

TARGET = "Priority"
KEY = "PrimaryKey"

# Categorical columns known at intake (used if present in the files).
CAT_COLS = [
    "InitialCaseType", "InitialCaseTypeTrans", "InitialCaseTypeGroup",
    "HowReceived", "CallReceivedType", "CallReceivedGroup",
    "Zone", "Grid", "ReportBeat", "ReportDistrict", "CharacterArea",
    "PostalCode", "CensusTractID", "OccurrenceDatePart", "OccurrenceWeekday",
]
NUM_COLS = ["OccurrenceHour", "OccurrenceMonth", "OccurrenceWeek",
            "Latitude", "Longitude"]
MODEL_FEATURES = [
    "InitialCaseType", "InitialCaseTypeTrans", "InitialCaseTypeGroup",
    "HowReceived", "CallReceivedType", "CallReceivedGroup", "Type_x_How",
    "OccurrenceHour", "OccurrenceWeekday", "Zone", "ReportDistrict",
]
MIN_COUNT = 5  # categories seen fewer times in training become "RARE"

PARAMS = dict(
    objective="multiclass",
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=500,
    cat_l2=50,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    max_cat_to_onehot=8,
    cat_smooth=50,
    seed=SEED,
    bagging_seed=SEED,
    feature_fraction_seed=SEED,
    data_random_seed=SEED,
    deterministic=True,
    force_row_wise=True,
    num_threads=1,
    verbose=-1,
)


def add_time_features(df):
    out = df.copy()
    if "OccurrenceDatetime" in out.columns:
        dt = pd.to_datetime(out["OccurrenceDatetime"], errors="coerce")
        out["dt_hour"] = dt.dt.hour
        out["dt_minute_of_day"] = dt.dt.hour * 60 + dt.dt.minute
        out["dt_dayofweek"] = dt.dt.dayofweek
        out["dt_dayofyear"] = dt.dt.dayofyear
    return out


def build_frames(train, test):
    cats = [c for c in CAT_COLS if c in train.columns and c in test.columns]
    nums = [c for c in NUM_COLS if c in train.columns and c in test.columns]
    train = add_time_features(train)
    test = add_time_features(test)
    nums += [c for c in ["dt_hour", "dt_minute_of_day", "dt_dayofweek", "dt_dayofyear"]
             if c in train.columns]
    # Interaction: call type x how received (strong signal for priority).
    if "InitialCaseType" in cats and "HowReceived" in cats:
        for d in (train, test):
            d["Type_x_How"] = (d["InitialCaseType"].astype(str).str.strip() + "|"
                               + d["HowReceived"].astype(str).str.strip())
        cats.append("Type_x_How")
    # Encode categoricals using training categories only; rare -> "RARE".
    for c in cats:
        for d in (train, test):
            d[c] = d[c].astype(str).str.strip()  # source pads codes with spaces
        tr = train[c]
        counts = tr.value_counts()
        keep = set(counts[counts >= MIN_COUNT].index)
        levels = sorted(keep) + ["RARE"]
        for d in (train, test):
            s = d[c]
            s = s.where(s.isin(keep), "RARE")
            d[c] = pd.Categorical(s, categories=levels)
    for c in nums:
        for d in (train, test):
            d[c] = pd.to_numeric(d[c], errors="coerce")
    # Final feature set, chosen on 2024 validation: adding fine geography,
    # coordinates and calendar detail lowered balanced accuracy (overfitting).
    feats = [c for c in MODEL_FEATURES if c in cats + nums]
    cats = [c for c in cats if c in feats]
    return train, test, feats, cats


def balanced_weights(y):
    counts = y.value_counts()
    w = len(y) / (len(counts) * counts)
    return y.map(w).astype(float).values


def fit(X, y, cats, classes, rounds):
    y_idx = y.map({c: i for i, c in enumerate(classes)}).values
    ds = lgb.Dataset(X, label=y_idx, weight=balanced_weights(y),
                     categorical_feature=cats, free_raw_data=False)
    params = dict(PARAMS, num_class=len(classes))
    return lgb.train(params, ds, num_boost_round=rounds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--skip-validation", action="store_true")
    args = ap.parse_args()

    train = pd.read_csv(os.path.join(args.data, "train.csv"), low_memory=False)
    test = pd.read_csv(os.path.join(args.data, "test.csv"), low_memory=False)
    train = train[train[TARGET].notna()].reset_index(drop=True)
    train[TARGET] = train[TARGET].astype(int)
    classes = sorted(train[TARGET].unique())
    print(f"train {train.shape}, test {test.shape}, classes {classes}")

    tr, te, feats, cats = build_frames(train, test)
    print(f"{len(feats)} features: {feats}")

    report = {"seed": SEED, "rounds": args.rounds, "features": feats,
              "classes": [int(c) for c in classes]}

    if not args.skip_validation and "OccurrenceYear" in train.columns:
        yr = pd.to_numeric(train["OccurrenceYear"], errors="coerce")
        last = int(yr.max())
        m_tr, m_va = (yr < last).values, (yr == last).values
        # Re-encode with the earlier years only so validation is honest.
        tr_v, va_v, _, _ = build_frames(train[m_tr].reset_index(drop=True),
                                        train[m_va].reset_index(drop=True))
        model_v = fit(tr_v[feats], tr_v[TARGET], cats, classes, args.rounds)
        curve = {}
        for it in sorted(set(list(range(25, args.rounds + 1, 25)) + [args.rounds])):
            p = model_v.predict(va_v[feats], num_iteration=it)
            curve[it] = round(balanced_accuracy_score(
                va_v[TARGET], np.array(classes)[p.argmax(1)]), 4)
        print(f"Validation balanced accuracy by boosting round: {curve}")
        report["validation_curve"] = curve
        bacc = curve[max(curve)]
        # Simple baseline: most common priority per call type.
        mode = tr_v.groupby("InitialCaseType", observed=True)[TARGET].agg(
            lambda s: s.value_counts().idxmax())
        base = va_v["InitialCaseType"].map(mode).astype(float).fillna(
            tr_v[TARGET].mode()[0]).astype(int)
        bacc_base = balanced_accuracy_score(va_v[TARGET], base)
        print(f"Validation (train <{last}, score {last}): balanced accuracy "
              f"model {bacc:.4f} | call-type baseline {bacc_base:.4f}")
        report.update(validation_year=last, balanced_accuracy=round(bacc, 4),
                      baseline_balanced_accuracy=round(bacc_base, 4))

    model = fit(tr[feats], tr[TARGET], cats, classes, args.rounds)
    p = model.predict(te[feats])
    pred = np.array(classes)[p.argmax(1)]
    sub = pd.DataFrame({KEY: test[KEY].values, TARGET: pred.astype(int)})
    sub.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(sub)} rows")
    print(sub[TARGET].value_counts().sort_index().to_string())
    with open(os.path.splitext(args.out)[0] + "_report.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    sys.exit(main())
