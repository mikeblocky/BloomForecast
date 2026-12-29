"""Compare station temperatures with the grid under the original Swiss issue rule."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from models import DATA, OUT, score


def load_swiss(start):
    data = pd.read_csv(DATA/f"split_{start}.csv").query("country=='Switzerland'")
    t = pd.read_csv(DATA/f"swiss_{start}.csv.gz")
    df = data.merge(t,on=["location","year","issue"],validate="one_to_one")
    assert len(df)==len(data)
    return df.copy()


def features(df, train):
    t = df.loc[:,"t-121":"t-2"].to_numpy()
    site = df.location
    def anomaly(x):
        values = pd.DataFrame(x,index=df.index)
        ref = values[train].groupby(site[train]).mean().loc[site].to_numpy()
        return values.to_numpy()-ref
    grid = anomaly(df[["temp7","temp14","temp30","temp60","temp90","temp120",
                       "heat7","heat30","heat60","heat120","chill"]])
    local = anomaly(np.column_stack([v[:,-n:].mean(1) for v in
                    [t,np.maximum(t-5,0),np.exp((t-15)/10)] for n in [7,14,30,45,60,90,120]]))
    year = anomaly(df[["year"]])
    calendar = np.column_stack([year,df.issue+14-df.normal,(df.year%4==0).astype(int)])
    climate = df[train].groupby("location").temp120.mean().loc[site].to_numpy()-5
    return {"grid":np.column_stack([calendar,grid,grid[:,2]*climate]),
            "station":np.column_stack([calendar,local,local[:,2]*climate]),
            "both":np.column_stack([calendar,grid,local,local[:,2]*climate]),
            "season":np.column_stack([calendar,grid,local,local*climate[:,None],
                                      local[:,2]**2,local[:,2]*local[:,6]])}


def predictions(df, start, end, keep=None):
    train = df.year < start
    test = df.year.between(start,end)
    for source,x in features(df,train).items():
        scale = StandardScaler().fit(x[train])
        a,b = scale.transform(x[train]),scale.transform(x[test])
        for task in ["window","offset"]:
            for value in ([.001,.01,.1,1] if task=="window" else [50,500,5000]):
                key = (source,task,value)
                if keep is not None and key not in keep:
                    continue
                model = LogisticRegression(C=value,max_iter=1500) if task=="window" else Ridge(value)
                model.fit(a,df.loc[train,task])
                if task=="window":
                    pred = model.predict_proba(b)[:,1]
                else:
                    pred = np.maximum(model.predict(b), (df.issue-df.normal)[test])
                yield key,pred


def run():
    rows = []
    for start in [1995,2001,2007]:
        df = load_swiss(start)
        valid = df[df.year>=start]
        for (source,task,v),p in predictions(df,start,start+5):
            rows.append(dict(start=start,source=source,task=task,penalty=v,
                             **score(valid[task],p,task)))
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT/"swiss_weather_folds.csv",index=False)
    grid = cv.groupby(["source","task","penalty"])[["accuracy","f1","brier","mae"]].mean()
    grid.to_csv(OUT/"swiss_weather_grid.csv")
    selected = {"accuracy":grid.sort_values(["accuracy","brier"],ascending=[False,True]).index[0],
                "probability":grid.brier.idxmin(),"date":grid.mae.idxmin()}
    print(selected,flush=True)
    df = load_swiss(2013)
    parts = []
    for year in range(2013,2024):
        out = df.loc[df.year==year,["location","year","issue","normal","window","offset","station_used"]].copy()
        for key,p in predictions(df,year,year,selected.values()):
            for name,setting in selected.items():
                if key==setting:
                    out[name] = p
        parts.append(out)
    result = pd.concat(parts)
    result.to_csv(OUT/"swiss_weather_predictions.csv",index=False)
    print(score(result.window,result.accuracy,"window"))
    print(score(result.window,result.probability,"window"))
    print(score(result.offset,result.date,"offset"))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
