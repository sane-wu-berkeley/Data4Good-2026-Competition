"""Data4Good 2026 Analytics Competition: predict Tempe 911 call Priority.

One command, from the competition files to the submission CSV:
    python run.py --data data --out submission.csv

Steps
1. Read data/train.csv (2022-2024, labeled) and data/test.csv (2025, unlabeled).
2. Build features available when a call comes in (call type, how it was
   received, time, place), plus call-history features: how many earlier calls
   came from the same obscured intersection in the last 30 minutes, 24 hours and 7 days,
   the time since the strictly earlier call there, and whether the location is
   missing. History counts use earlier calls only (never later ones) and
   no Priority labels. No post-dispatch fields, no external data.
3. Validate on past-to-future splits in 2022, 2023 and 2024.
4. Refit a calibrated ensemble on all of train.csv and predict test.csv.
Everything is seeded and single-threaded so reruns give identical output.
"""
import argparse
import json
import hashlib
import platform
import os
import random
import sys

# Set hash and native BLAS thread controls before importing numerical libraries.
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "42":
    env = dict(os.environ, PYTHONHASHSEED="42")
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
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
# Call-history features (see add_history_features); all use earlier calls only.
HISTORY_COLS = ["lat_missing", "n_loc_24h", "n_loc_30m", "n_type_grid_2h",
                "loc_hist", "gap_loc", "n_loc_7d", "gap_loc_type"]
NUM_COLS = NUM_COLS + HISTORY_COLS
CORE_FEATURES = [
    "InitialCaseType", "InitialCaseTypeTrans", "InitialCaseTypeGroup",
    "HowReceived", "CallReceivedType", "CallReceivedGroup", "Type_x_How",
]
TIME_FEATURES = CORE_FEATURES + ["OccurrenceHour", "OccurrenceWeekday"]
AREA_FEATURES = TIME_FEATURES + ["CharacterArea"]
HISTORY_FEATURES = AREA_FEATURES + HISTORY_COLS
CAT_HISTORY_FEATURES = CORE_FEATURES + HISTORY_COLS
MODEL_FEATURES = HISTORY_FEATURES

# Diversify feature scope, boosting algorithm, regularization and the
# strength of inverse-frequency weighting. All members use historical rows only.
MODEL_SPECS = [
    {"name": "history_lightgbm", "algorithm": "lightgbm", "features": HISTORY_FEATURES,
     "rounds": 100, "weight_power": 0.5, "blend_weight": 1 / 3},
    {"name": "history_catboost", "algorithm": "catboost", "features": CAT_HISTORY_FEATURES,
     "rounds": 120, "weight_power": 1.0, "blend_weight": 2 / 3},
]
# Score multipliers tuned by coordinate ascent on the 2023 and 2024
# development holdouts together (mean balanced accuracy), class 2 fixed at 1.
CLASS_MULTIPLIERS = {1: 0.72, 2: 1.0, 3: 0.8, 4: 0.44, 5: 1.13, 6: 1.0, 9: 1.0}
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


def _history_groups(t, key, valid):
    """Yield sorted integer-second timestamps and original row positions by key.

    Invalid timestamps/keys are excluded from both queries and reference history.
    Stable ordering is not relied upon for ties: the upper bound is t < current.
    """
    positions = np.flatnonzero(valid)
    frame = pd.DataFrame({"t": t[positions], "k": key[positions], "i": positions})
    frame = frame.sort_values(["k", "t"], kind="mergesort")
    tt, kk, ii = frame["t"].to_numpy(), frame["k"].to_numpy(), frame["i"].to_numpy()
    if not len(tt):
        return
    starts = np.r_[0, np.flatnonzero(kk[1:] != kk[:-1]) + 1]
    for start, end in zip(starts, np.r_[starts[1:], len(tt)]):
        yield tt[start:end], ii[start:end]


def _past_count(t, key, window_s, valid=None):
    """Count calls in [t-window_s, t), never equal-time or future calls."""
    if valid is None:
        valid = np.ones(len(t), dtype=bool)
    out = np.full(len(t), -1, dtype=np.int64)
    for seg, idx in _history_groups(t, key, valid):
        hi = np.searchsorted(seg, seg, side="left")
        lo = np.searchsorted(seg, seg - window_s, side="left")
        out[idx] = hi - lo
    return out


def _prev_gap(t, key, cap=30 * 86400, valid=None):
    """Seconds since the strictly earlier call, capped at cap; invalid -> -1."""
    if valid is None:
        valid = np.ones(len(t), dtype=bool)
    out = np.full(len(t), -1, dtype=np.int64)
    for seg, idx in _history_groups(t, key, valid):
        hi = np.searchsorted(seg, seg, side="left")
        prior = seg[np.maximum(hi - 1, 0)]
        out[idx] = np.where(hi > 0, np.minimum(seg - prior, cap), cap)
    return out


def add_history_features(train, test):
    """Strictly chronological, label-free history from the intake stream.

    Coordinates are obscured intersections, not exact street addresses.
    All rows at the same second receive history based only on earlier seconds.
    loc_hist is a trailing 365-day frequency, not a full-fit-period frequency.
    """
    n_train = len(train)
    raw = pd.concat([train.drop(columns=[TARGET], errors="ignore"),
                     test.drop(columns=[TARGET], errors="ignore")], ignore_index=True)
    dt = pd.to_datetime(raw["OccurrenceDatetime"], format="mixed", utc=True, errors="coerce")
    time_valid = dt.notna().to_numpy()
    t = dt.to_numpy(dtype="datetime64[s]").astype(np.int64)
    t[~time_valid] = 0
    lat = pd.to_numeric(raw["Latitude"], errors="coerce")
    lon = pd.to_numeric(raw["Longitude"], errors="coerce")
    missing = ~(np.isfinite(lat.to_numpy()) & np.isfinite(lon.to_numpy()))
    loc = (lat.round(5).astype(str) + "," + lon.round(5).astype(str)).fillna("").to_numpy().astype(str)
    grid_series = raw["Grid"].astype("string").str.strip()
    type_series = raw["InitialCaseType"].astype("string").str.strip()
    valid_grid = time_valid & grid_series.notna().to_numpy() & grid_series.ne("").fillna(False).to_numpy()
    valid_type = type_series.notna().to_numpy() & type_series.ne("").fillna(False).to_numpy()
    grid = grid_series.fillna("").to_numpy().astype(str)
    ctype = type_series.fillna("").to_numpy().astype(str)
    loc_valid = time_valid & ~missing
    feats = pd.DataFrame(index=raw.index)
    feats["lat_missing"] = missing.astype(int)
    feats["loc_key"] = loc
    for name, window in (("n_loc_24h",86400), ("n_loc_30m",1800),
                         ("n_loc_7d",7*86400), ("loc_hist",365*86400)):
        feats[name] = _past_count(t, loc, window, loc_valid)
    feats["n_type_grid_2h"] = _past_count(
        t, np.char.add(np.char.add(ctype, "|"), grid), 7200, valid_grid & valid_type)
    feats["gap_loc"] = _prev_gap(t, loc, valid=loc_valid)
    feats["gap_loc_type"] = _prev_gap(
        t, np.char.add(np.char.add(ctype, "|"), loc), valid=loc_valid & valid_type)
    train = pd.concat([train.reset_index(drop=True), feats.iloc[:n_train].reset_index(drop=True)], axis=1)
    test = pd.concat([test.reset_index(drop=True), feats.iloc[n_train:].reset_index(drop=True)], axis=1)
    return train, test


def history_self_test():
    # Unsorted inputs, repeated timestamp, boundary inclusion, missing key.
    t = np.array([20, 10, 20, 30, 20, 99])
    k = np.array(["a","a","a","a","b","a"])
    valid = np.array([True,True,True,True,True,False])
    expected = np.array([1,0,1,2,0,-1])
    assert np.array_equal(_past_count(t,k,10,valid), expected)
    assert np.array_equal(_prev_gap(t,k,100,valid), [10,100,10,10,100,-1])
    # Permutation invariance, and no effect from appending strictly future rows.
    order = np.array([2,5,4,0,3,1])
    assert np.array_equal(_past_count(t[order],k[order],10,valid[order])[np.argsort(order)], expected)
    assert np.array_equal(_past_count(np.r_[t,100],np.concatenate([k,["a"]]),10,np.r_[valid,True])[:-1],expected)
    # End-to-end coordinate keys: do not coalesce distinct locations when a missing
    # coordinate exists (some pandas string conversions truncate in this case).
    toy = pd.DataFrame({
        "OccurrenceDatetime": ["2025/01/01 00:00:00+00", "2025/01/01 00:00:01+00",
                               "2025/01/01 00:00:02+00", "2025/01/01 00:00:03+00"],
        "Latitude": [33.4, 33.5, np.nan, 33.4], "Longitude": [-111.9,-111.8,np.nan,-111.9],
        "Grid": ["g1","g2",None,"g1"], "InitialCaseType": ["x","x","x","x"],
    })
    hist, _ = add_history_features(toy, toy.iloc[:0])
    assert hist["n_loc_30m"].tolist() == [0,0,-1,1]
    assert hist["loc_hist"].tolist() == [0,0,-1,1]
    assert hist["n_type_grid_2h"].tolist() == [0,0,-1,1]


def feature_summary(frame):
    results = {}
    for name in HISTORY_COLS:
        v = frame[name].to_numpy()
        good = v[v >= 0]
        results[name] = {
            "missing_fraction": round(float(np.mean(v < 0)), 6),
            "mean": round(float(np.mean(good)), 6) if len(good) else None,
            "median": float(np.median(good)) if len(good) else None,
            "p90": float(np.quantile(good,0.9)) if len(good) else None,
            "p99": float(np.quantile(good,0.99)) if len(good) else None,
            "zero_fraction_valid": round(float(np.mean(good == 0)),6) if len(good) else None,
        }
    return results


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_frames(train, test):
    train = train.copy()
    test = test.copy()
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
    import lightgbm as lgb
    from catboost import CatBoostClassifier, Pool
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
                           weight=class_weights[y_idx], thread_count=1)
            prediction_data = Pool(cat_test, cat_features=categorical, thread_count=1)
            model = CatBoostClassifier(**CATBOOST_PARAMS, iterations=spec["rounds"])
            model.fit(dataset)
            probabilities = model.predict_proba(prediction_data, thread_count=1)
        else:
            dataset = lgb.Dataset(train[features], label=y_idx,
                                  weight=class_weights[y_idx],
                                  categorical_feature=categorical)
            params = dict(PARAMS, num_class=len(classes)) | spec.get("params", {})
            model = lgb.train(params, dataset, num_boost_round=spec["rounds"])
            probabilities = model.predict(test[features], num_threads=1)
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
    ap.add_argument("--audit-only", action="store_true", help="Check features without fitting models")
    args = ap.parse_args()
    if args.rounds is not None and args.rounds < 1:
        ap.error("--rounds must be positive")

    train = pd.read_csv(os.path.join(args.data, "train.csv"), low_memory=False)
    test = pd.read_csv(os.path.join(args.data, "test.csv"), low_memory=False)
    train = train[train[TARGET].notna()].reset_index(drop=True)
    train[TARGET] = train[TARGET].astype(int)
    classes = sorted(train[TARGET].unique())
    history_self_test()
    train, test = add_history_features(train, test)
    print(f"train {train.shape}, test {test.shape}, classes {classes}")

    specs = [dict(spec, rounds=args.rounds or spec["rounds"]) for spec in MODEL_SPECS]
    tr, te, feats, cats = build_frames(train, test)
    print(f"{len(feats)} features: {feats}")
    report = {
        "seed": SEED,
        "history_policy": "Strict earlier timestamps; trailing 365-day loc_hist; no equal-time, invalid-key or invalid-time history.",
        "history_self_test": "passed",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "inputs_sha256": {"train.csv": sha256(os.path.join(args.data, "train.csv")),
                          "test.csv": sha256(os.path.join(args.data, "test.csv"))},
        "train_class_counts": class_counts(train[TARGET].to_numpy(), classes),
        "history_distribution": {
            "2024": feature_summary(train[pd.to_numeric(train["OccurrenceYear"],errors="coerce")==2024]),
            "2025": feature_summary(test),
        },
        "features": feats,
        "classes": [int(c) for c in classes],
        "models": [dict(spec, features=[c for c in spec["features"] if c in feats])
                   for spec in specs],
        "lightgbm_params": PARAMS,
        "catboost_params": CATBOOST_PARAMS,
        "class_multipliers": CLASS_MULTIPLIERS,
        "ensemble": "Weighted mean of normalized prior-adjusted LightGBM and CatBoost scores on intake and call-history features, then class multipliers",
    }

    if args.audit_only:
        path = args.report or "feature_audit.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(f"Wrote feature audit to {path}; no models trained.")
        return 0

    import lightgbm, catboost, sklearn
    report["environment"].update({"lightgbm": lightgbm.__version__, "catboost": catboost.__version__,
                                  "scikit-learn": sklearn.__version__})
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
    assert len(sub) == len(test) and sub[KEY].is_unique
    sub.to_csv(args.out, index=False, lineterminator="\n")
    print(f"Wrote {args.out}: {len(sub)} rows")
    print(sub[TARGET].value_counts().sort_index().to_string())
    report["validation_status"] = "historical development holdouts (not independent of multiplier selection)" if not args.skip_validation else "skipped"
    report["submission_rows"] = len(sub)
    report["submission_sha256"] = sha256(args.out)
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
