"""Test corrections for persistent local errors on each new season."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from models import OUT, DATA, score, LOCAL
from experiments.calendar_test import features
from regional.swiss_trial import load_swiss, features as swiss_features
from threadpoolctl import threadpool_limits


def inputs(start):
    data = pd.read_csv(DATA/f"split_{start}.csv")
    swiss = load_swiss(start)
    return data, swiss


def trial(data, swiss, year, end):
    train = data.year<year
    means = data[train].groupby("location")[LOCAL].mean()
    pooled = features(data,means).to_numpy()
    part = data.country=="Switzerland"
    assert np.array_equal(data.loc[part,["location","year"]],swiss[["location","year"]])
    grids = swiss_features(swiss,swiss.year<year)
    options = {"calendar": (data,pooled), "combined":(swiss,grids["both"]),
               "station":(swiss,grids["station"])}
    for source,(df,x) in options.items():
        past = df.year<year
        future = df.year.between(year,end) & (df.country=="Switzerland")
        x = StandardScaler().fit(x[past]).transform(x)
        site = df.location[past]
        target = df.location[future]
        for task in ["window","offset"]:
            model = Ridge(500) if task=="offset" else LogisticRegression(C=.1,max_iter=1200)
            model.fit(x[past],df.loc[past,task])
            raw = model.predict(x) if task=="offset" else model.predict_proba(x)[:,1]
            residual = df.loc[past,task]-raw[past]
            for half in [2,5,10]:
                age = year-1-df.year[past]
                w = 2**(-age/half)
                total = (w*residual).groupby(site).sum()
                support = w.groupby(site).sum()
                for prior in [1,4,12]:
                    delta = (total/(support+prior)).loc[target].to_numpy()
                    p = raw[future]+delta
                    if task=="offset":
                        p = np.maximum(p, (df.issue-df.normal)[future].to_numpy())
                    else:
                        p = p.clip(.001,.999)
                    yield (source,task,half,prior),p


def run():
    rows = []
    for start in [1995,2001,2007]:
        data,swiss = inputs(start)
        valid = swiss[swiss.year>=start]
        for (source,task,half,prior),p in trial(data,swiss,start,start+5):
            rows.append(dict(start=start,source=source,task=task,half=half,prior=prior,
                             **score(valid[task],p,task)))
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT/"site_folds.csv", index=False)
    keys = ["source","task","half","prior"]
    grid = cv.groupby(keys)[["accuracy","brier","f1","mae"]].mean()
    selected = {"accuracy":grid.sort_values(["accuracy","brier"],ascending=[False,True]).index[0],
                "probability":grid.brier.idxmin(),"date":grid.mae.idxmin()}
    print(selected,flush=True)
    data, swiss = inputs(2013)
    tables = []
    for year in range(2013,2024):
        out = swiss.loc[swiss.year==year,["location","year","window","offset"]].copy()
        for key,p in trial(data,swiss,year,year):
            for k,v in selected.items():
                if key==v:
                    out[k] = p
        tables.append(out)
    result = pd.concat(tables)
    result.to_csv(OUT/"site_predictions.csv",index=False)
    for task in ["accuracy","probability","date"]:
        target = "offset" if task=="date" else "window"
        print(score(result[target],result[task],target))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
