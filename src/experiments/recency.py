"""Compare annual refits that discount older seasons, holding inputs and labels fixed."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from models import DATA, OUT, LOCAL, design, score
from experiments.refine import TASKS, forecast
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HALF_LIVES = [0, 5, 10, 20]


def trial(train, test, start):
    assert train.year.max() < start <= test.year.min()
    means = train.groupby("location")[LOCAL].mean()
    x = design(train, means, "local")
    future = design(test, means, "local")
    rows = []
    predictions = test[["country","location","year","issue","normal",*TASKS]].copy()
    for years in HALF_LIVES:
        weights = np.ones(len(train)) if not years else 2 ** ((train.year - start + 1) / years)
        weights = weights / weights.mean()
        for task in TASKS:
            model = Ridge(alpha=500) if task=="offset" else LogisticRegression(C=.1,max_iter=1500)
            pipe = make_pipeline(StandardScaler(), model)
            pipe.fit(x, train[task], **{pipe.steps[-1][0]+"__sample_weight":weights})
            pred = forecast(pipe, future, test, task)
            predictions[f"{task}_{years}"] = pred
            rows.append(dict(start=start, years=years, task=task, **score(test[task],pred,task)))
    return pd.DataFrame(rows), predictions


def run():
    rows = []
    for year in [1995,2001,2007]:
        df = pd.read_csv(DATA / f"split_{year}.csv")
        folds, _ = trial(df[df.year<year], df[df.year>=year], year)
        rows.append(folds)
    cv = pd.concat(rows)
    cv.to_csv(OUT / "recency_folds.csv",index=False)
    chosen = {}
    for task, metric in [("window","brier"),("timing","f1"),("offset","mae")]:
        means = cv[cv.task==task].groupby("years")[metric].mean()
        chosen[task] = means.idxmax() if metric=="f1" else means.idxmin()
    print("Chosen half-lives (0 means equal)",chosen)
    archive = pd.read_csv(DATA/"split_2013.csv")
    later = pd.read_csv(DATA/"later_japan.csv").merge(pd.read_csv(DATA/"power_later.csv"),
                                                     on=["location","year"],validate="one_to_one")
    parts = []
    for start in range(2013,2025):
        test = later if start==2024 else archive[archive.year==start]
        _, pred = trial(archive[archive.year<start],test,start)
        parts.append(pred)
    forecasts = pd.concat(parts,ignore_index=True)
    forecasts.to_csv(OUT/"recency_predictions.csv",index=False)
    rows = []
    for label, sample in forecasts.groupby(forecasts.year>=2024):
        for task in TASKS:
            for years in HALF_LIVES:
                rows.append(dict(period="Japan 2024-25" if label else "2013-23", task=task,
                                 years=years, selected=chosen[task]==years,
                                 **score(sample[task],sample[f"{task}_{years}"],task)))
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"recency_scores.csv",index=False)
    return results


if __name__=="__main__":
    with threadpool_limits(1):
        print(run()[["period","task","years","selected","accuracy","brier","f1","mae","rmse","within7"]].round(4).to_string(index=False))
