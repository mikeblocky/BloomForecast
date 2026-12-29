"""Compare decision rules using validation predictions, then freeze and test."""
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from models import OUT, load, fit, predict, score

LABELS = ["country","location","year","normal","issue","bloom_doy","window","timing","offset","station_ok"]


def calibrate(p, y):
    # Two parameters. Clip extreme scores before taking the log odds.
    return LogisticRegression(C=1).fit(logit(np.clip(np.asarray(p), .0001, .9999))[:, None], y)


def apply_calibration(model, p):
    if model is None:
        return np.asarray(p)
    return model.predict_proba(logit(np.clip(np.asarray(p), .0001, .9999))[:, None])[:, 1]


def policy():
    oof = pd.read_csv(OUT / "validation_probabilities.csv")
    rows, models = [], {}
    for name, group in oof.groupby("family"):
        # Only earlier validation predictions can calibrate the next block.
        for start in [2001, 2007]:
            train = group[group.start < start]
            valid = group[group.start == start]
            calibration = calibrate(train.probability, train.window)
            for method, model in [("raw", None), ("scaled", calibration)]:
                p = apply_calibration(model, valid.probability)
                for t in [.30, .35, .40, .45, .50, .55, .60, .65, .70]:
                    rows.append(dict(family=name, start=start, method=method, threshold=t,
                                     **score(valid.window, p, "window", t)))
        models[name] = calibrate(group.probability, group.window)
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "threshold_folds.csv", index=False)
    cv = folds.groupby(["family","method","threshold"], as_index=False)[
        ["accuracy","f1","brier","logloss","auc"]].mean()
    # Lowest Brier score chooses calibration. Highest accuracy then sets the cutoff.
    cv = cv.sort_values(["brier","accuracy","f1"], ascending=[True,False,False])
    cv.to_csv(OUT / "thresholds.csv", index=False)
    rules = cv.drop_duplicates("family").copy()
    rules.to_csv(OUT / "rules.csv", index=False)
    return {r.family:(models[r.family] if r.method == "scaled" else None, r.threshold)
            for r in rules.itertuples()}


def summarize(frame, task, name, prediction, threshold=.5):
    rows = []
    for region, part in [("All",frame), *frame.groupby("country")]:
        rows.append(dict(task=task, family=name, region=region, n=len(part),
                         **score(part[task],part[prediction],task,threshold)))
    return rows


def evaluate():
    rules = policy()
    picks = pd.read_csv(OUT / "shortlist.csv")
    train, test = load(2013)
    result = test[LABELS].copy()
    rows, bundles = [], {}
    for r in picks.itertuples():
        bundle = fit(train,r.family,r.version,r.value,r.task)
        name = r.task + "_" + r.family
        bundles[name] = bundle
        result[name] = predict(bundle,test,r.task)
        if r.task == "window":
            rows.extend(summarize(result,"window",r.family+" raw",name))
            calibration, threshold = rules[r.family]
            result[r.family] = apply_calibration(calibration,result[name])
            rows.extend(summarize(result,"window",r.family,r.family,threshold))
            result["alert_"+r.family] = (result[r.family] > threshold).astype(int)
        else:
            rows.extend(summarize(result,r.task,r.family,name))
    for family, version, value in [("Logistic","local",.1), ("Ridge","local",500)]:
        task = "window" if family == "Logistic" else "offset"
        bundle = fit(train,family,version,value,task)
        name = "Prior " + family
        bundles[name] = bundle
        result[name] = predict(bundle,test,task)
        rows.extend(summarize(result,task,name,name))
    result["Always yes"] = 1.
    result["Median"] = 0.
    rows.extend(summarize(result,"window","Always yes","Always yes"))
    rows.extend(summarize(result,"offset","Median","Median"))
    result.to_csv(OUT / "predictions.csv", index=False)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "benchmark.csv", index=False)
    joblib.dump((bundles,rules), OUT / "models.joblib", compress=3)
    return scores


if __name__ == "__main__":
    with threadpool_limits(1):
        print(evaluate().query("region == 'All'").round(4).to_string(index=False))
