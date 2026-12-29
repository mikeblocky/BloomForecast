"""Inputs, estimators and scores for the 14-day study."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (roc_auc_score, confusion_matrix, f1_score,
                             precision_score, recall_score, log_loss)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "results"
KEY = ["location", "year"]
LOCAL = ["temp7", "temp30", "temp60", "temp120", "high30", "low30",
         "heat7", "heat30", "heat60", "heat120", "chill", "year"]
THERMAL = [f"{kind}{days}" for kind in ["temp", "heat", "force"]
           for days in [7, 14, 30, 45, 60, 90, 120]] + ["chill", "year"]
GRID = {"Logistic": [.001, .01, .1, 1], "Gaussian NB": [1e-9, .1, 1],
        "Ridge": [50, 500, 5000], "XGBoost": [0, 1, 2, 3]}
TREES = [(2, 60, .06), (3, 120, .04), (4, 100, .05), (2, 200, .04)]
VERSIONS = ["basic", "local", "thermal", "station", "regional"]


def load(start, later=False):
    df = pd.read_csv(DATA / f"split_{start}.csv")
    cols = [c for c in THERMAL if c != "year"]
    stations = pd.read_csv(DATA / f"station_{start}.csv").set_index(KEY)
    if later:
        assert start == 2013
        extra = pd.read_csv(DATA / "later_japan.csv")
        df = pd.concat([df[df.year < start], extra], ignore_index=True)
    aligned = stations.reindex(pd.MultiIndex.from_frame(df[KEY])).set_axis(df.index)
    df["station_ok"] = aligned[cols].notna().all(axis=1)
    df[["s_" + c for c in cols]] = aligned[cols].fillna(df[cols]).to_numpy()
    return df[df.year < start].copy(), df[df.year >= start].copy()


def columns(version):
    if version == "basic":
        return ["normal", "year", "temp7", "temp30", "temp120"]
    if version == "local":
        return LOCAL
    if version in ["station", "regional"]:
        return ["s_" + c if c != "year" else c for c in THERMAL]
    return THERMAL


def design(df, means, version):
    cols = columns(version)
    if version == "basic":
        return df[cols]
    ref = means.loc[df.location].set_axis(df.index)
    x = df[cols] - ref
    prefix = "s_" if version in ["station", "regional"] else ""
    winter = ref[prefix + "temp120"] - 5
    x["winter_effect"] = x[prefix + "temp30"] * winter
    if version != "local":
        for name in ["force14", "force45", "heat90", "temp60"]:
            x[name + "_winter"] = x[prefix + name] * winter
    if version == "regional":
        for country in ["Japan", "Switzerland", "South Korea"]:
            for name in ["temp14", "temp45", "temp90", "force30", "year"]:
                field = name if name == "year" else prefix + name
                x[country + "_" + name] = x[field] * df.country.eq(country)
    return x


def fit(train, family, version, value, task):
    means = train.groupby("location")[columns(version)].mean()
    x = design(train, means, version)
    target = "offset" if family == "Ridge" else task
    if family == "Logistic":
        estimator = LogisticRegression(C=value, max_iter=1500)
    elif family == "Gaussian NB":
        estimator = GaussianNB(var_smoothing=value)
    elif family == "Ridge":
        estimator = Ridge(alpha=value)
    else:
        depth, trees, rate = TREES[int(value)]
        cls = XGBRegressor if target == "offset" else XGBClassifier
        estimator = cls(n_estimators=trees, max_depth=depth, learning_rate=rate,
                        min_child_weight=6, reg_lambda=5, subsample=.85,
                        colsample_bytree=.8, random_state=42, n_jobs=2, tree_method="hist")
    model = make_pipeline(StandardScaler(), estimator).fit(x, train[target])
    # Convert date estimates to a probability using training residual spread.
    spread = (train[target] - model.predict(x)).std() if target == "offset" else None
    return dict(model=model, version=version, means=means, spread=spread)


def predict(bundle, df, task):
    x = design(df, bundle["means"], bundle["version"])
    model = bundle["model"]
    if bundle["spread"] is None:
        if task == "window":
            return model.predict_proba(x)[:, 1].astype(float)
        return model.predict(x)
    offset = np.maximum(model.predict(x), df.issue - df.normal)
    if task == "window":
        return ndtr((df.issue + 13.5 - df.normal - offset) / bundle["spread"])
    if task == "timing":
        return np.select([offset <= -3, offset >= 3], [0, 2], default=1)
    return np.asarray(offset)


def score(y, prediction, task, cutoff=.5):
    y, p = np.asarray(y), np.asarray(prediction)
    if task == "offset":
        e = p - y
        return dict(mae=abs(e).mean(), rmse=np.sqrt(np.mean(e**2)), bias=e.mean(),
                    within3=(abs(e)<=3).mean(), within7=(abs(e)<=7).mean(),
                    p90=np.quantile(abs(e),.9))
    label = (p > cutoff).astype(int) if task == "window" else p
    opts = dict(average="macro", labels=[0,1] if task == "window" else [0,1,2], zero_division=0)
    result = dict(accuracy=(y == label).mean(), f1=f1_score(y,label,**opts),
                  precision=precision_score(y,label,**opts), recall=recall_score(y,label,**opts))
    if task == "window":
        tn, fp, fn, tp = confusion_matrix(y,label,labels=[0,1]).ravel()
        result.update(tn=tn,fp=fp,fn=fn,tp=tp,brier=np.mean((y-p)**2),
                      logloss=log_loss(y,p,labels=[0,1]),
                      auc=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan)
    return result

