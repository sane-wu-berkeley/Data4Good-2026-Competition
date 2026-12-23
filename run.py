"""Data4Good 2026 Analytics Competition: predict Tempe 911 call Priority.

One command, from the competition files to the submission CSV:
    python run.py --data data --out submission.csv

Steps
1. Read data/train.csv (2022-2024, labeled) and data/test.csv (2025, unlabeled).
2. Build features available when a call comes in (call type, how it was
   received, time, place). No post-dispatch fields, no external data.
3. Validate on past-to-future splits in 2022, 2023 and 2024.
4. Refit a calibrated ensemble on all of train.csv and predict test.csv.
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
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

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
CORE_FEATURES = [
    "InitialCaseType", "InitialCaseTypeTrans", "InitialCaseTypeGroup",
    "HowReceived", "CallReceivedType", "CallReceivedGroup", "Type_x_How",
]
TIME_FEATURES = CORE_FEATURES + ["OccurrenceHour", "OccurrenceWeekday"]
MODEL_FEATURES = TIME_FEATURES + ["CharacterArea"]

# Diversify feature scope, boosting algorithm, regularization and the
# strength of inverse-frequency weighting. All members use historical rows only.
MODEL_SPECS = [
    {"name": "intake", "algorithm": "lightgbm", "features": CORE_FEATURES,
     "rounds": 50, "weight_power": 1.0, "blend_weight": 1 / 6},
    {"name": "intake_time", "algorithm": "lightgbm", "features": TIME_FEATURES,
     "rounds": 100, "weight_power": 0.5, "blend_weight": 1 / 6},
    {"name": "intake_time_area", "algorithm": "lightgbm", "features": MODEL_FEATURES,
     "rounds": 100, "weight_power": 1.0, "blend_weight": 1 / 6},
    {"name": "regularized_intake_time", "algorithm": "lightgbm", "features": TIME_FEATURES,
     "rounds": 25, "weight_power": 0.5, "blend_weight": 0.15,
     "params": {"num_leaves": 12, "min_child_samples": 100, "cat_smooth": 100, "cat_l2": 100}},
    {"name": "categorical_intake", "algorithm": "catboost", "features": CORE_FEATURES,
     "rounds": 120, "weight_power": 1.0, "blend_weight": 0.35},
]
# Coarse score multipliers selected on 2023 and 2024 development holdouts.
CLASS_MULTIPLIERS = {1: 0.9, 2: 1.0, 3: 0.8, 4: 0.45, 5: 1.2, 6: 0.7, 9: 1.75}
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


CATBOOST_PARAMS = dict(
    loss_function="MultiClass",
    depth=5,
    learning_rate=0.075,
    l2_leaf_reg=5,
    one_hot_max_size=16,
    max_ctr_complexity=1,
    random_seed=SEED,
    thread_count=1,
    allow_writing_files=False,
    verbose=False,
    task_type="CPU",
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
    # Limit the inputs to the union of the selected members' features.
    feats = [c for c in MODEL_FEATURES if c in cats + nums]
    cats = [c for c in cats if c in feats]
    return train, test, feats, cats


def predict_scores(train, test, feats, cats, classes, specs):
    y_idx = train[TARGET].map({c: i for i, c in enumerate(classes)}).values
    counts = np.bincount(y_idx, minlength=len(classes))
    frequencies = counts / counts.sum()
    predictions = []

    for spec in specs:
        features = [c for c in spec["features"] if c in feats]
        categorical = [c for c in cats if c in features]
        class_weights = (1 / (len(classes) * frequencies)) ** spec["weight_power"]
        if spec["algorithm"] == "catboost":
            # CatBoost learns categorical statistics within its training data.
            cat_train = train[features].copy()
            cat_test = test[features].copy()
            for column in categorical:
                cat_train[column] = cat_train[column].astype(str)
                cat_test[column] = cat_test[column].astype(str)
            dataset = Pool(cat_train, y_idx, cat_features=categorical,
                           weight=class_weights[y_idx])
            prediction_data = Pool(cat_test, cat_features=categorical)
            model = CatBoostClassifier(**CATBOOST_PARAMS, iterations=spec["rounds"])
            model.fit(dataset)
            probabilities = model.predict_proba(prediction_data)
        else:
            dataset = lgb.Dataset(train[features], label=y_idx,
                                  weight=class_weights[y_idx],
                                  categorical_feature=categorical)
            params = dict(PARAMS, num_class=len(classes)) | spec.get("params", {})
            model = lgb.train(params, dataset, num_boost_round=spec["rounds"])
            probabilities = model.predict(test[features])
        # Undo the training weights and divide by the empirical class priors,
        # giving each member a comparable score for balanced accuracy.
        scores = probabilities / (class_weights * frequencies)
        scores /= scores.sum(axis=1, keepdims=True)
        predictions.append(scores)

    multipliers = np.array([CLASS_MULTIPLIERS.get(int(c), 1.0) for c in classes])
    blend_weights = [spec["blend_weight"] for spec in specs]
    return np.average(predictions, axis=0, weights=blend_weights) * multipliers


def predict(train, test, feats, cats, classes, specs):
    scores = predict_scores(train, test, feats, cats, classes, specs)
    return np.array(classes)[scores.argmax(1)]


def class_counts(values, classes):
    return {str(c): int(np.sum(values == c)) for c in classes}


def validate(training, holdout, year, period, classes, specs):
    # Re-encode each holdout using historical rows only.
    tr, va, feats, cats = build_frames(
        training.reset_index(drop=True), holdout.reset_index(drop=True),
    )
    actual = va[TARGET].to_numpy()
    predicted = predict(tr, va, feats, cats, classes, specs)
    matrix = confusion_matrix(actual, predicted, labels=classes)
    recall = matrix.diagonal() / matrix.sum(axis=1)

    mode = tr.groupby("InitialCaseType", observed=True)[TARGET].agg(
        lambda s: s.value_counts().idxmax())
    baseline = va["InitialCaseType"].map(mode).astype(float).fillna(
        tr[TARGET].mode()[0]).astype(int)
    bacc = balanced_accuracy_score(actual, predicted)
    bacc_base = balanced_accuracy_score(actual, baseline)
    print(f"Validation ({period}): balanced accuracy "
          f"model {bacc:.4f} | call-type baseline {bacc_base:.4f}")
    print("Recall by class:", dict(zip(classes, recall.round(4))))
    return {
        "validation_year": year,
        "validation_period": period,
        "training_rows": len(tr),
        "validation_rows": len(va),
        "balanced_accuracy": round(bacc, 6),
        "baseline_balanced_accuracy": round(bacc_base, 6),
        "per_class_recall": {str(c): round(float(r), 6) for c, r in zip(classes, recall)},
        "actual_counts": class_counts(actual, classes),
        "predicted_counts": class_counts(predicted, classes),
        "confusion_matrix": matrix.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--rounds", type=int, help="Override the boosting rounds for every member")
    ap.add_argument("--report", help="Validation report output path")
    ap.add_argument("--skip-validation", action="store_true")
    args = ap.parse_args()
    if args.rounds is not None and args.rounds < 1:
        ap.error("--rounds must be positive")

    train = pd.read_csv(os.path.join(args.data, "train.csv"), low_memory=False)
    test = pd.read_csv(os.path.join(args.data, "test.csv"), low_memory=False)
    train = train[train[TARGET].notna()].reset_index(drop=True)
    train[TARGET] = train[TARGET].astype(int)
    classes = sorted(train[TARGET].unique())
    print(f"train {train.shape}, test {test.shape}, classes {classes}")

    specs = [dict(spec, rounds=args.rounds or spec["rounds"]) for spec in MODEL_SPECS]
    tr, te, feats, cats = build_frames(train, test)
    print(f"{len(feats)} features: {feats}")
    report = {
        "seed": SEED,
        "features": feats,
        "classes": [int(c) for c in classes],
        "models": [dict(spec, features=[c for c in spec["features"] if c in feats])
                   for spec in specs],
        "lightgbm_params": PARAMS,
        "catboost_params": CATBOOST_PARAMS,
        "class_multipliers": CLASS_MULTIPLIERS,
        "ensemble": "Weighted mean of normalized prior-adjusted LightGBM and CatBoost scores, then class multipliers",
    }

    if not args.skip_validation and "OccurrenceYear" in train.columns:
        years = pd.to_numeric(train["OccurrenceYear"], errors="coerce")
        validation_years = sorted(int(year) for year in years.dropna().unique())[1:]
        # The additional within-2022 split checks the final configuration on a
        # smaller, earlier period, apart from the two development holdouts.
        if "OccurrenceMonth" in train.columns and (years == 2022).any():
            months = pd.to_numeric(train["OccurrenceMonth"], errors="coerce")
            earlier = train[(years == 2022) & (months <= 8)]
            later = train[(years == 2022) & (months > 8)]
            if len(earlier) and len(later):
                report["stress_test_2022"] = validate(
                    earlier, later, 2022, "train Jan-Aug 2022, score Sep-Dec 2022", classes, specs)
        validations = [validate(train[years < year], train[years == year], year,
                                f"train <{year}, score {year}", classes, specs)
                       for year in validation_years]
        if validations:
            # Preserve the primary, latest-year score at the report's top level.
            report.update(validations[-1])
            report["temporal_validation"] = validations

    predicted = predict(tr, te, feats, cats, classes, specs)
    sub = pd.DataFrame({KEY: test[KEY].values, TARGET: predicted.astype(int)})
    sub.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(sub)} rows")
    print(sub[TARGET].value_counts().sort_index().to_string())
    report["submission_rows"] = len(sub)
    report["submission_class_counts"] = class_counts(predicted, classes)
    report_path = args.report
    if report_path is None:
        if os.path.basename(args.out) == "submission.csv":
            report_path = os.path.join(os.path.dirname(args.out), "validation_report.json")
        else:
            report_path = os.path.splitext(args.out)[0] + "_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    sys.exit(main())
