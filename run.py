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
3. Validate on 2023 and 2024 development years and jointly calibrate.
4. Refit a calibrated ensemble on all of train.csv and predict test.csv.
Everything is seeded and single-threaded so reruns give identical output.
"""
from pathlib import Path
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



DAY=86400
C=np.array([1,2,3,4,5,6,9])
P=5
def make_features(d):
    def string(col):
        return d[col].astype('string').fillna('').str.strip()
    def ids(s):
        return pd.factorize(s.mask(s.eq('')),sort=False)[0].astype('int64')
    dt=pd.to_datetime(d.OccurrenceDatetime,utc=True,format='mixed',errors='raise')
    assert not dt.isna().any()
    t=dt.to_numpy(dtype='datetime64[s]').astype('int64')
    N=len(t)
    idx=np.arange(N)
    a=string('InitialCaseType')
    h=string('HowReceived')
    b=string('InitialCaseTypeGroup')
    typ=ids(a)
    ch=ids(h)
    group=ids(b)
    grid=ids(string('Grid'))
    beat=ids(string('ReportBeat'))
    loc=ids((d.Latitude.round(5).astype('string')+','+d.Longitude.round(5).astype('string')).fillna(''))
    def pair(x,y):
        return np.where((x<0)|(y<0),-1,x*(y.max()+1)+y)
    def hist(key,windows=(),mask=None,prev=False):
        valid=key>=0
        ref=idx[valid if mask is None else (valid&mask)]
        # Pack sorted key codes and seconds into int64, using a stride larger
        # than the entire date range plus the largest history window.
        k=pd.factorize(key,sort=False)[0].astype('int64')
        base=t.min()-400*DAY
        stride=int(t.max()-base+2)
        v=k*stride+(t-base)
        p=ref[np.argsort(v[ref],kind='stable')]
        z=v[p]
        hi=np.searchsorted(z,v,side='left')
        before=p[np.maximum(hi-1,0)] if len(p) else np.zeros(N,dtype=int)
        ok=valid&(hi>0)&(key[before]==key)
        gap=np.where(valid,np.where(ok,np.minimum(t-t[before],365*DAY),365*DAY),-1)
        counts=[np.where(valid,hi-np.searchsorted(z,v-w,side='left'),-1) for w in windows]
        if prev: return gap,counts,np.where(ok,before,-1)
        return gap,counts
    f={}
    f['is_T']=(h=='T').to_numpy(dtype=int)
    f['is_S']=(h=='S').to_numpy(dtype=int)
    f['hour']=d.OccurrenceHour.to_numpy()
    f['weekday']=((dt-pd.Timedelta(hours=7)).dt.dayofweek).to_numpy()
    f['missing']=(loc<0).astype(int)
    f['gap_loc'],(f['loc30m'],f['loc1d'],f['loc7d'],f['loc90d'],f['loc365d'])=hist(loc,[1800,DAY,7*DAY,90*DAY,365*DAY])
    f['gap_same'],(f['same1d'],f['same7d'],f['same90d'],f['same365d'])=hist(pair(loc,typ),[DAY,7*DAY,90*DAY,365*DAY])
    f['gap_group'],(f['group7d'],f['group90d'])=hist(pair(loc,group),[7*DAY,90*DAY])
    f['gap_grid_type'],(f['grid_type_2h'],f['grid_type_7d'],f['grid_type_90d'])=hist(pair(grid,typ),[7200,7*DAY,90*DAY])
    f['gap_beat_type'],(f['beat_type_1h'],)=hist(pair(beat,typ),[3600])
    f['gap_grid'],(f['grid1h'],)=hist(grid,[3600])
    _,(f['city1h'],)=hist(np.zeros(N,dtype=int),[3600])
    f['gap_type'],(f['type7d'],f['type90d'])=hist(typ,[7*DAY,90*DAY])
    f['gap_channel_type'],(f['tc7d'],f['tc90d'])=hist(pair(typ,ch),[7*DAY,90*DAY])
    for h0 in ['T','9','S']:
        mask=(h==h0).to_numpy(dtype=bool)
        f['gap_same_'+h0],_=hist(pair(loc,typ),mask=mask)
        f['gap_loc_'+h0],_=hist(loc,mask=mask)
        _,(tc,)=hist(typ,[90*DAY],mask=mask)
        f['share_'+h0]=(tc+1)/(f['type90d']+4)
    for code,col in [('same','same365d'),('group','group90d'),('loc','loc365d'),('grid_type','grid_type_90d')]:
        f['rarity_'+code]=np.where(f['gap_'+code]<0,-1,np.log1p(np.maximum(f['gap_'+code],0))+np.log1p(np.maximum(f[col]-1,0)))
    f['rarity_city']=np.where(f['gap_same']<0,-1,np.log1p(np.maximum(f['gap_same'],0))+np.log1p(np.maximum(f['type90d'],0))+np.log1p(np.maximum(f['loc365d'],0)))
    f['recent_ratio']=np.where(f['loc7d']<0,-1,(f['loc7d']+0.5)/np.maximum(f['loc365d']+1,1))
    f['repeat_share']=np.where(f['same7d']<0,-1,(f['same7d']+0.2)/(f['loc7d']+0.5))
    f['known_group']=b.to_numpy()
    f['typ']=a.to_numpy()
    f['h']=h.to_numpy()
    f['howtype']=(a+'|'+h).to_numpy()
    f['area']=string('CharacterArea').to_numpy()
    f['grid']=string('Grid').to_numpy()
    f['trans']=string('InitialCaseTypeTrans').to_numpy()
    f['year']=d.OccurrenceYear.to_numpy(int)
    f['month']=d.OccurrenceMonth.to_numpy(int)
    return pd.DataFrame(f)
def calcs(y,pr):
    mat=np.bincount(y*7+pr,minlength=49).reshape(7,7)
    rec=np.diag(mat)/mat.sum(axis=1)
    return rec.mean(),rec,mat
def table(tr,te,keys,y,weights,smooth=0,prior=None):
    a=tr[keys[0]]
    b=te[keys[0]]
    for k in keys[1:]:
        a=a.astype(str)+'|'+tr[k].astype(str)
        b=b.astype(str)+'|'+te[k].astype(str)
    cat,lev=pd.factorize(a,sort=False)
    new=lev.get_indexer(b)
    tab=np.bincount(cat*7+y,weights=weights,minlength=len(lev)*7).reshape(-1,7)
    v=tab[new]
    v[new<0]=0
    n=v.sum(axis=1,keepdims=True)
    if prior is None:return v,n
    return (v+smooth*prior)/(n+smooth)
def conditional(tr,te,y,frac=.12,early=.03):
    w=np.where((tr.year.to_numpy()==2022)&(tr.month.to_numpy()<=6),early,1.)
    w[y==5]=0
    prior=np.bincount(y,weights=w,minlength=7);prior=prior/prior.sum()
    p=table(tr,te,['known_group'],y,w,5,prior)
    p=table(tr,te,['trans'],y,w,1,p)
    p=table(tr,te,['typ'],y,w,2,p)
    p=table(tr,te,['howtype'],y,w,8,p)
    p2=0
    for k,m,weight in [('time_block',120,.24),('weekday',160,.05),('area',135,.06),('grid',8,.22),('geo',6,.19),('recent',85,.12),('chronic',130,.12)]:
        p2+=weight*table(tr,te,['howtype',k],y,w,m,p)
    return ((1-frac)*p+frac*p2)/np.where(prior>0,prior,1)
def add_aux(d,raw):
    d['time_block']=d.hour//4
    d['geo']=(raw.Latitude.round(5).astype('string')+','+raw.Longitude.round(5).astype('string')).fillna('_')
    d['recent']=np.searchsorted([-1,3600,DAY,7*DAY,30*DAY],d.gap_same)
    d['chronic']=np.searchsorted([-1,0,2,5,15,50,150,500],d.loc365d)
    return d

EXT=['same1d','same7d','same90d','gap_group','gap_grid_type','grid_type_7d',
     'gap_beat_type','beat_type_1h','city1h','gap_same_9','gap_same_S','gap_same_T',
     'gap_loc_9','gap_loc_S','gap_loc_T','rarity_same','rarity_city','rarity_loc',
     'recent_ratio','repeat_share','share_T','share_9','share_S']
EXPANDED=dict(name='repeat_channel_catboost',algorithm='catboost',
              features=HISTORY_FEATURES+EXT,rounds=132,weight_power=0.80,blend_weight=1.0)
BASELINE=np.array([0.9036835871230566,0.9125070495307204])


def components(train, query, aux_train, aux_query):
    # The feature builder never receives the validation labels.
    a,b,cols,cats=build_frames(train.reset_index(drop=True),query.drop(columns=[TARGET],errors='ignore').reset_index(drop=True))
    y=np.searchsorted(C,a[TARGET].to_numpy())
    original=predict_scores(a,b,cols,cats,C,MODEL_SPECS)
    for field in EXT:
        a[field]=aux_train[field].to_numpy()
        b[field]=aux_query[field].to_numpy()
    # June 2022 marks a large change in availability and call coding.
    # Keep the original model intact, train the complementary model on July 2022 onward.
    use=(a.OccurrenceYear!=2022)|(a.OccurrenceMonth>=7)
    expanded=predict_scores(a.loc[use],b,cols+EXT,cats,C,[EXPANDED])
    lookup=conditional(aux_train,aux_query,y,frac=1.0)
    lookup=lookup/np.maximum(lookup.sum(axis=1,keepdims=True),1e-12)
    return original,expanded,lookup


def combine(arr,eta,shrink):
    base,extended,table_scores=arr
    scores=(1-eta)*base+eta*extended
    # Conditional model redistributes only the score mass of the other six classes.
    # Preserve a separate score for the rare follow-up class.
    mass=scores.sum(axis=1)-scores[:,P]
    calibrated=(1-shrink)*scores+shrink*mass[:,None]*table_scores
    calibrated[:,P]=scores[:,P]
    return calibrated


def assessment(y,s,year,n):
    ba,rec,m=calcs(y,s.argmax(1))
    def cd(row): return {str(c):int(x) for c,x in zip(C,row)}
    return dict(validation_year=year,training_rows=int(n),validation_rows=len(y),
                balanced_accuracy=float(ba),per_class_recall={str(c):float(x) for c,x in zip(C,rec)},
                actual_counts=cd(m.sum(axis=1)),predicted_counts=cd(m.sum(axis=0)),
                confusion_matrix=m.tolist())


def fit_scale(scores,ys,opt=(0,1)):
    # Coarse, bounded coordinate search on equally weighted annual class recalls.
    # Class 2 is the fixed reference. Ties prefer a smaller move from 1.
    mult=np.ones(7)
    opts={5:[1,.95,1.05,.90,1.1,.8,1.2,.7,1.35,1.5],
          2:[1,.95,1.05,.9,1.1,.85,1.15],
          0:[1,.9,1.1,.8,1.2],3:[1,.9,1.1,.8,1.2,1.35],
          4:[1,.9,1.1,.8,1.2],6:[1,.9,1.1,.8,1.2]}
    for _ in range(2):
        for k,vals in opts.items():
            vals=np.asarray(vals)
            objective=np.zeros(len(vals))
            for j in opt:
                s=scores[j]*mult
                s[:,k]=-np.inf
                other=s.argmax(1)
                y=ys[j]
                w=1.0/(7*np.bincount(y,minlength=7)[y])
                denom=scores[j][:,k]
                cutoff=s[np.arange(len(y)),other]/np.maximum(denom,1e-24)
                diff=w*((y==k).astype(float)-(y==other).astype(float))
                for ix,v in enumerate(vals):
                    objective[ix]+=diff[(v>cutoff)|((v==cutoff)&(k<other))].sum()
            mult[k]=vals[objective.argmax()]
    return mult


def select(dev,ys):
    candidates=[]
    configs=[(0,0),(0,.35),(0,.65),(.30,0),(.30,.35),(.50,.50),(.65,.2),(1,0)]
    # Include the unchanged reference. A challenger must improve 2024
    # and at least preserve 2023 before comparing the two-year mean.
    for eta,shrink in configs:
        scores=[combine(v,eta,shrink) for v in dev]
        for calibrated in [False,True]:
            mult=fit_scale(scores,ys) if calibrated else np.ones(7)
            metric=[float(calcs(y,(s*mult).argmax(1))[0]) for y,s in zip(ys,scores)]
            candidates.append(dict(expanded_weight=eta,conditional_weight=shrink,
                                   multipliers=mult.tolist(),balanced_accuracy=metric,
                                   mean=float(np.mean(metric)),calibrated=calibrated))
    ref=candidates[0]['balanced_accuracy']
    print("Causal reference",ref,flush=True)
    assert np.max(np.abs(np.array(ref)-BASELINE))<1e-6,'Reference mismatch'
    eligible=[x for x in candidates if x['balanced_accuracy'][0]>=ref[0]-1e-12
              and x['balanced_accuracy'][1]>ref[1]+1e-12]
    chosen=max(eligible,key=lambda x:x['mean']) if eligible else candidates[0]
    scores=[combine(v,chosen['expanded_weight'],chosen['conditional_weight']) for v in dev]
    transfer=[]
    for j in range(2):
        m=fit_scale(scores,ys,(j,))
        other=1-j
        transfer.append(dict(tuned_year=2023+j,scored_year=2023+other,multipliers=m.tolist(),
                             balanced_accuracy=float(calcs(ys[other],(scores[other]*m).argmax(1))[0])))
    return chosen,candidates,transfer


def features(train,test):
    stream=pd.concat([train.drop(columns=[TARGET]),test],ignore_index=True)
    aux=context(add_aux(make_features(stream),stream),stream)
    hist_train,hist_test=add_history_features(train,test)
    for prev,new in [('n_loc_30m','loc30m'),('n_loc_24h','loc1d'),('n_loc_7d','loc7d'),
                     ('loc_hist','loc365d'),('n_type_grid_2h','grid_type_2h')]:
        assert np.array_equal(pd.concat([hist_train[prev],hist_test[prev]]).to_numpy(),aux[new].to_numpy())
    for prev,new in [('gap_loc','gap_loc'),('gap_loc_type','gap_same')]:
        assert np.array_equal(pd.concat([hist_train[prev],hist_test[prev]]).to_numpy(),np.minimum(30*DAY,aux[new].to_numpy()))
    return hist_train,hist_test,aux



def context(d,raw):
    dt=pd.to_datetime(raw.OccurrenceDatetime,format='mixed',utc=True)
    t=dt.to_numpy(dtype='datetime64[s]').astype(np.int64)
    base=t.min()-400*86400
    stride=int(t.max()-base+10)
    for key in ['geo','grid','tract']:
        k=(raw.CensusTractID.astype('string').fillna('') if key=='tract' else d[key].replace('_',''))
        g=pd.factorize(k,sort=False)[0].astype('int64')
        valid=k.ne('').to_numpy()
        v=g*stride+t-base
        for tag,fil in [('Z',d.typ.str.endswith('Z')),('R',d.typ.str.endswith('R')),('new',d.typ.ne('SUPPLE')),('S',d.h.eq('S'))]:
            ref=np.flatnonzero(valid & fil.to_numpy())
            x=np.sort(v[ref])
            if not len(x):
                d['prior_'+key+tag]=np.where(valid,30*86400,-1)
                continue
            hi=np.searchsorted(x,v,side='left')
            gap=np.where(valid,np.minimum(30*86400,np.where(hi>0,v-x[np.maximum(hi-1,0)],30*86400)),-1)
            d['prior_'+key+tag]=gap
    d['late']=np.cos((d.hour-1)*np.pi/12)
    d['daylight']=np.sin((d.hour-1)*np.pi/12)
    d['work']=((d.hour>=7)&(d.hour<18)&(d.weekday<5)).astype(int)
    return d


def contextual(tr,te,y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    w=np.where((tr.year.to_numpy()==2022)&(tr.month.to_numpy()<=6),.025,1.)
    priors=np.bincount(y,weights=w,minlength=7)
    priors=priors/priors.sum()
    arr=[1,2,3,4]
    tab=pd.DataFrame({'g':tr.howtype.to_numpy(),'c':y,'w':w}).pivot_table(index='g',columns='c',values='w',aggfunc='sum',fill_value=0)
    sc=tab.to_numpy()/priors[None,:]
    sc[:,5]=0
    ids=np.sort(sc[:,arr],axis=1)[:,-2]
    K=tab.index[(tab.sum(axis=1)>=70) & (ids>=sc.max(axis=1)*.085)&(np.sort(tab.to_numpy()[:,arr],axis=1)[:,-2]>=6)]
    mt=tr.howtype.isin(K).to_numpy()&np.isin(y,arr)
    me=te.howtype.isin(K).to_numpy()
    X=tr[mt].copy()
    Z=te[me].copy()
    cols=['howtype','area','grid']
    for c in cols:
        kept=X[c].value_counts().nlargest(220).index
        for a in [X,Z]:a[c]=kept.get_indexer(a[c])
    cols+=['hour','weekday','late','daylight','work','loc365d','same365d','gap_loc','gap_same','gap_group','gap_grid_type','gap_beat_type','city1h','gap_same_9','gap_same_S','gap_loc_S','gap_loc_9','gap_loc_T','same7d','loc7d','recent_ratio','repeat_share','loc30m','grid1h']
    cols+=[f for f in X.columns if f.startswith(('prior_geo','prior_grid','prior_tract'))]
    preds=[]
    for seed in (42,43):
        model=HistGradientBoostingClassifier(categorical_features=[0,1,2],min_samples_leaf=45,max_leaf_nodes=8,max_iter=75,l2_regularization=6,learning_rate=.085,random_state=seed,early_stopping=False,max_features=.8)
        model.fit(X[cols].to_numpy(np.float64),y[mt],sample_weight=w[mt])
        preds.append(model.predict_proba(Z[cols].to_numpy(np.float64)))
    prob=np.mean(preds,axis=0)/priors[arr]
    out=np.zeros((len(te),7))
    out[np.ix_(me,arr)]=prob/prob.sum(axis=1,keepdims=True)
    return out

def rare_model(tr,te,y):
    """Estimate relative risk of class 6 using only older labeled training rows."""
    from catboost import CatBoostClassifier,Pool
    w=np.where((tr.year.to_numpy()==2022)&(tr.month.to_numpy()<=6),.05,1.)
    prior=np.bincount(y,weights=w,minlength=7)/w.sum()
    z=(y==P).astype(int)
    cats=['typ','h','howtype','known_group','area']
    cols=cats+['is_T','hour','work','missing','gap_same','gap_loc','gap_group',
               'gap_grid_type','gap_beat_type','same7d','same365d','loc7d','loc365d',
               'gap_loc_T','gap_loc_S','gap_loc_9','gap_same_9','gap_same_S','gap_same_T',
               'rarity_loc','rarity_same','rarity_city','grid_type_90d','type90d','tc90d',
               'share_T','share_S','share_9','prior_geoZ','prior_geoR','prior_geonew','prior_tractR']
    # Undo class weighting for each seed before averaging the log odds.
    pred=[]
    test_pool=Pool(te[cols],cat_features=cats,thread_count=1)
    for seed,wt in [(42,80.),(43,250.)]:
        pool=Pool(tr[cols],z,weight=w*np.where(z==1,wt,1.),cat_features=cats,thread_count=1)
        params=CATBOOST_PARAMS|dict(loss_function='Logloss',depth=5,random_seed=seed,
                                    iterations=100,learning_rate=.1,l2_leaf_reg=8)
        model=CatBoostClassifier(**params)
        model.fit(pool)
        pred.append(model.predict(test_pool,prediction_type='RawFormulaVal',thread_count=1)-np.log(wt))
    odds=np.exp(np.clip(np.mean(pred,axis=0),-30,20))
    return odds/prior[P],prior


def adjust(s,expert,context_weight,rare_weight):
    context_scores,(odds,prior)=expert
    # Condition the common classes on context only where the training fold
    # demonstrated ambiguity. Retain the total score of these four classes.
    a=s.copy()
    mask=context_scores.sum(axis=1)>0
    sub=a[mask,1:5]
    a[mask,1:5]=(1-context_weight)*sub+context_weight*sub.sum(axis=1,keepdims=True)*context_scores[mask,1:5]
    # Scores are scaled by inverse priors. Undo this on non-6 classes to put
    # binary odds on a comparable scale, then interpolate on a log scale.
    if rare_weight:
        prior=prior.copy()
        prior[P]=0
        alt=odds*(s@prior)
        a[:,P]=np.maximum(s[:,P],1e-20)**(1-rare_weight)*np.maximum(alt,1e-20)**rare_weight
    return a


def test_experts(original,extras,ys):
    settings=[(0,0),(.3,0),(.55,0),(.75,0),(0,.2),(.3,.2),(.55,.2),(.55,.4)]
    metrics=[]
    for cw,rw in settings:
        scores=[adjust(s,e,cw,rw) for s,e in zip(original,extras)]
        for scale in ([1.] if not rw else [.85,1.,1.15]):
            vals=[float(calcs(y,(s*np.where(C==6,scale,1)).argmax(1))[0]) for y,s in zip(ys,scores)]
            metrics.append(dict(context_weight=cw,rare_weight=rw,rare_adjustment=scale,
                                balanced_accuracy=vals,mean=float(np.mean(vals))))
    ref=metrics[0]['balanced_accuracy']
    eligible=[x for x in metrics if x['balanced_accuracy'][0]>=ref[0]
              and x['balanced_accuracy'][1]>ref[1]]
    best=max(eligible,key=lambda x:x['mean']) if eligible else metrics[0]
    return best,metrics


def paired_check(original,proposed,y,month):
    """Paired changes at fixed settings. Descriptive, conditional on model selection."""
    a=original.argmax(1)
    b=proposed.argmax(1)
    change=(b==y).astype(int)-(a==y).astype(int)
    sums=np.bincount((month-1)*7+y,weights=change,minlength=84).reshape(12,7)
    den=np.bincount((month-1)*7+y,minlength=84).reshape(12,7)
    # Reweight the paired month blocks jointly to preserve within-month dependence.
    reps=np.random.default_rng(SEED).multinomial(12,np.repeat(1/12,12),size=2000)
    total=reps@den
    keep=(total>0).all(axis=1)
    draws=((reps[keep]@sums)/total[keep]).mean(axis=1)
    return dict(changed_rows=int((a!=b).sum()),newly_correct=int((change>0).sum()),
                newly_wrong=int((change<0).sum()),per_class_net_correct=sums.sum(axis=0).astype(int).tolist(),
                fixed_settings_paired_month_bootstrap_95pct=np.quantile(draws,[.025,.975]).tolist(),
                note='Descriptive month-block resampling only. Both years informed tuning.')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('data'))
    ap.add_argument('--out',type=Path,default=Path('submission.csv'))
    ap.add_argument('--audit-only',action='store_true')
    args=ap.parse_args()
    history_self_test()
    train=pd.read_csv(args.data/'train.csv',low_memory=False)
    test=pd.read_csv(args.data/'test.csv',low_memory=False)
    assert TARGET not in test and train[TARGET].notna().all() and test[KEY].is_unique
    assert len(train)==386456 and len(test)==134462
    train,test,aux=features(train,test)
    if args.audit_only:
        print('History checks passed',len(aux),flush=True)
        return
    import lightgbm,catboost,sklearn
    dev=[]; ys=[]; ns=[]; experts=[]; months=[]
    for year in [2023,2024]:
        tr=train.loc[train.OccurrenceYear<year]
        val=train.loc[train.OccurrenceYear==year]
        dev.append(components(tr,val,aux.loc[tr.index],aux.loc[val.index]))
        ys.append(np.searchsorted(C,val[TARGET].to_numpy()))
        ns.append(len(tr))
        ta,qa=aux.loc[tr.index],aux.loc[val.index]
        yt=np.searchsorted(C,tr[TARGET].to_numpy())
        experts.append((contextual(ta,qa,yt),rare_model(ta,qa,yt)))
        months.append(val.OccurrenceMonth.to_numpy(dtype=int))
        print('Finished development year',year,flush=True)
    best,candidates,transfer=select(dev,ys)
    print('Base selected',best,flush=True)
    def decision(arr):
        return combine(arr,best['expanded_weight'],best['conditional_weight'])*np.array(best['multipliers'])
    original=[decision(arr) for arr in dev]
    extra,extra_grid=test_experts(original,experts,ys)
    print('Specialists',extra,flush=True)
    def apply(s,e):
        return adjust(s,e,extra['context_weight'],extra['rare_weight'])*np.where(C==6,extra['rare_adjustment'],1.)
    improved=[apply(s,e) for s,e in zip(original,experts)]
    vals=[assessment(y,s,year,n) for y,s,year,n in zip(ys,improved,[2023,2024],ns)]
    checks={str(yr):dict(
        vs_causal=paired_check(arr[0],s,y,m),
        vs_third=paired_check(orig,s,y,m))
        for yr,arr,s,orig,y,m in zip([2023,2024],dev,improved,original,ys,months)}
    transfer_final=[]
    for t in transfer:
        j=t['scored_year']-2023
        m=combine(dev[j],best['expanded_weight'],best['conditional_weight'])*np.array(t['multipliers'])
        ba=float(calcs(ys[j],apply(m,experts[j]).argmax(1))[0])
        transfer_final.append(t|dict(balanced_accuracy=ba))
    final=components(train,test,aux.iloc[:len(train)],aux.iloc[len(train):])
    ta,qa=aux.iloc[:len(train)],aux.iloc[len(train):]
    yt=np.searchsorted(C,train[TARGET].to_numpy())
    e=(contextual(ta,qa,yt),rare_model(ta,qa,yt))
    preds=C[apply(decision(final),e).argmax(1)]
    pd.DataFrame({KEY:test[KEY].to_numpy(),TARGET:preds}).to_csv(args.out,index=False,lineterminator='\n')
    report=dict(seed=SEED,additional_seed=43,classes=C.tolist(),models=MODEL_SPECS+[EXPANDED],base_multipliers=CLASS_MULTIPLIERS,
                lgb_params=PARAMS,catboost_params=CATBOOST_PARAMS,conditional_features=['howtype','time_block','weekday','area','grid','geo','recent','chronic'],
                temporal_validation=vals,selection=dict(base=best,specialists=extra),development_grid=candidates,
                specialist_grid=extra_grid,paired_changes=checks,
                specialist_details=dict(context_model='HistGradientBoostingClassifier, classes 2-5, seeds 42 and 43',
                  rare_model='CatBoostClassifier, class 6 vs rest, seeds 42 and 43, weights 80 and 250',
                  fields='Intake-only type, channel, area, grid, time, strictly earlier history including geo, grid and tract gaps'),
                calibration_transfer_fixed_blend=transfer_final,history_self_test='passed',history_policy='Strict earlier intake times, exclude ties, invalid keys excluded.',
                development_note='Blend and multipliers were selected on both years. Transfer checks hold the selected blend fixed.',
                input_sha256={name:sha256(args.data/name) for name in ['train.csv','test.csv']},
                submission_rows=len(preds),submission_sha256=sha256(args.out),
                submission_class_counts={str(c):int(np.sum(preds==c)) for c in C},
                train_class_counts={str(c):int(np.sum(train[TARGET]==c)) for c in C},
                environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                                 sklearn=sklearn.__version__,lightgbm=lightgbm.__version__,catboost=catboost.__version__))
    path=args.out.with_name('validation_report.json' if args.out.name=='submission.csv' else args.out.stem+'_report.json')
    path.write_text(json.dumps(report,indent=2)+'\n')
    print('SHA-256',report['submission_sha256'],flush=True)
if __name__=='__main__':
    main()
