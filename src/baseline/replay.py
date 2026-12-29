"""Annual refit and fixed rules. Keep the original historical normal throughout."""
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from models import OUT, load, fit, predict, score
from baseline.evaluate import summarize, apply_calibration


def replay():
    train, valid = load(2013)
    archive = pd.concat([train,valid])
    picks = pd.read_csv(OUT / "shortlist.csv")
    _, rules = joblib.load(OUT / "models.joblib")
    parts = []
    for year, current in valid.groupby("year"):
        history = archive[archive.year < year]
        assert history.year.max() < year
        part = current[["location","country","year","normal","window","timing","offset"]].copy()
        for family, version, value in [("Logistic","local",.1), ("Ridge","local",500)]:
            for task in (["window","timing"] if family=="Logistic" else ["offset"]):
                model = fit(history,family,version,value,task)
                part["prior_"+task] = predict(model,current,task)
        for r in picks.itertuples():
            model = fit(history,r.family,r.version,r.value,r.task)
            p = predict(model,current,r.task)
            if r.task=="window":
                p = apply_calibration(rules[r.family][0],p)
            part[r.family+"_"+r.task] = p
        parts.append(part)
    df = pd.concat(parts)
    rows = []
    for task in ["window","timing","offset"]:
        rows.extend(summarize(df,task,"Prior", "prior_"+task))
        for r in picks[picks.task==task].itertuples():
            cutoff = rules[r.family][1] if task=="window" else .5
            rows.extend(summarize(df,task,r.family,r.family+"_"+task,cutoff))
    df.to_csv(OUT/"annual_predictions.csv",index=False)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"annual.csv",index=False)
    return result


if __name__=="__main__":
    with threadpool_limits(1):
        print(replay().query("region=='All'")[["task","family","accuracy","f1","brier","auc","mae","rmse"]].round(4))

