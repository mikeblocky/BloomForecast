"""Follow-up feature test. Compare like-for-like against the established local inputs."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from models import DATA, OUT, LOCAL, load, design, score

EXTRA = [f"{field}{days}" for field in ["rh","rain","sun"] for days in (7,30,60)]


def inputs(df, means, option):
    x = design(df,means[LOCAL],"local")
    delta = df[EXTRA] - means.loc[df.location,EXTRA].set_axis(df.index)
    if option == "weather":
        return x.join(delta.fillna(0))
    if option == "humidity":
        return x.join(delta[["rh7","rh30","rh60"]].fillna(0))
    return x


def run():
    rows = []
    for start in [1995,2001,2007,2013]:
        past, later = load(start)
        weather = pd.read_csv(DATA / f"moisture_{start}.csv")
        df = pd.concat([past,later]).merge(weather,on=["location","year"],validate="one_to_one")
        train, valid = df[df.year < start], df[df.year >= start]
        means = train.groupby("location")[LOCAL+EXTRA].mean()
        if start == 2013:
            avg = pd.DataFrame(rows).groupby(["task","option","value"]).loss.mean().reset_index()
            best = avg.sort_values("loss").drop_duplicates(["task","option"])
            forecast = valid[["country","location","year","window","timing","offset"]].copy()
        for option in ["local","humidity","weather"]:
            x, v = inputs(train,means,option), inputs(valid,means,option)
            for task in ["window","timing","offset"]:
                for value in ([50,500,5000] if task=="offset" else [.001,.01,.1,1]):
                    if start==2013 and best.query("task==@task and option==@option").value.iloc[0]!=value:
                        continue
                    estimator = Ridge(alpha=value) if task=="offset" else LogisticRegression(C=value,max_iter=1500)
                    model = make_pipeline(StandardScaler(),estimator).fit(x,train[task])
                    pred = model.predict_proba(v)[:,1] if task=="window" else model.predict(v)
                    if task=="offset":
                        pred = np.maximum(pred,valid.issue-valid.normal)
                    s = score(valid[task],pred,task)
                    loss = s["mae"] if task=="offset" else (s["brier"] if task=="window" else 1-s["f1"])
                    rows.append(dict(start=start,task=task,option=option,value=value,loss=loss,**s))
                    if start==2013:
                        forecast[task+"_"+option]=pred
    forecast.to_csv(OUT / "extra_predictions.csv",index=False)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "extra.csv",index=False)
    return results.query("start==2013")


if __name__ == "__main__":
    with threadpool_limits(1):
        print(run()[["task","option","value","accuracy","f1","auc","mae","rmse","brier"]].round(4))
