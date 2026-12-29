"""Exploratory use of dated reports at other sites with a two-day publication delay."""
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from models import DATA, OUT, LOCAL, design, load, fit, predict, score
from baseline.evaluate import summarize


def reports(df, archive, start, delay=2):
    if delay < 1:
        raise ValueError("Only reports from earlier days are allowed")
    past = archive[archive.year < start].groupby("location").bloom_doy
    normals = past.median()[past.count() >= 6]
    record = archive[["country","location","year","bloom_doy"]].copy()
    record["median"] = record.location.map(normals)
    record = record.dropna(subset=["median"])
    record["difference"] = record.bloom_doy - record["median"]
    # The row being predicted cannot itself have bloomed before issue.
    by_year = {(c,y): g[["bloom_doy","difference"]].to_numpy()
               for (c,y),g in record.groupby(["country","year"])}
    rows = []
    for country, year, issue in df[["country","year","issue"]].drop_duplicates().itertuples(index=False):
        events = by_year.get((country,year),np.empty((0,2)))
        shown = events[events[:,0] <= issue - delay]
        n = len(shown)
        delta = np.median(shown[:,1]) if n else 0
        early = np.sum(shown[:,1] <= -3)
        rows.append([country,year,issue,np.log1p(n),np.log1p(early),delta*n/(n+5)])
    signals = pd.DataFrame(rows,columns=["country","year","issue","reports","early_reports","departure"])
    return df.merge(signals,on=["country","year","issue"],how="left",validate="many_to_one")


def field_fit(train, version, family, param, task):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    means = train.groupby("location")[LOCAL+["reports","early_reports","departure"]].mean()
    x = field_features(train, means, version)
    model = Ridge(alpha=param) if family=="Ridge" else LogisticRegression(C=param,max_iter=1500)
    pipeline = make_pipeline(StandardScaler(), model).fit(x, train[task])
    return means, pipeline


def field_features(df, means, version):
    x = design(df, means[LOCAL], "local")
    if version == "reports":
        for name in ["reports","early_reports","departure"]:
            x[name] = df[name] - df.location.map(means[name])
    return x


def run():
    archive = pd.read_csv(DATA / "coverage.csv")
    rows = []
    for start in [1995,2001,2007,2013]:
        train, valid = load(start)
        data = reports(pd.concat([train, valid]),archive,start)
        train, valid = data[data.year < start], data[data.year >= start]
        if start==2013:
            settings = pd.DataFrame(rows).groupby(["task","version","param"]).loss.mean().reset_index()
            best = settings.sort_values("loss").drop_duplicates(["task","version"])
            predictions = valid[["country","location","year","issue","reports","departure","window","timing","offset"]].copy()
        for task in ["window","timing","offset"]:
            family = "Ridge" if task=="offset" else "Logistic"
            for version in ["local","reports"]:
                for param in ([50,500,5000] if task=="offset" else [.001,.01,.1,1]):
                    if start==2013 and best.query("task==@task and version==@version").param.iloc[0]!=param:
                        continue
                    means, model = field_fit(train, version, family, param, task)
                    x = field_features(valid,means,version)
                    p = model.predict_proba(x)[:,1] if task=="window" else model.predict(x)
                    if task=="offset":
                        p = np.maximum(valid.issue-valid.normal,p)
                    s = score(valid[task],p,task)
                    loss = s["mae"] if task=="offset" else (s["brier"] if task=="window" else 1-s["f1"])
                    rows.append(dict(start=start,task=task,version=version,param=param,loss=loss,**s))
                    if start==2013:
                        predictions[task+"_"+version]=p
    results = pd.DataFrame(rows)
    predictions.to_csv(OUT / "field_predictions.csv",index=False)
    results.to_csv(OUT / "field.csv",index=False)
    return results.query("start==2013")


if __name__ == "__main__":
    with threadpool_limits(1):
        print(run().round(4).to_string(index=False))
