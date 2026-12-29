"""Forecast Japanese full bloom with station history and archived IFS temperatures."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from models import DATA, OUT, score


def design(df, train, horizon):
    t = df.loc[:, "t-150":f"t{horizon-1}"].to_numpy()
    parts = []
    for weather in [t, np.maximum(t-5,0), np.exp((t-15)/10)]:
        parts.extend(weather[:,150-days:150].mean(1) for days in [7,15,30,45,60,90,120])
        parts.extend(weather[:,i:i+30].mean(1) for i in range(0,121,30))
        if horizon:
            parts.append(weather[:,150:].mean(1))
    x = pd.DataFrame(np.column_stack(parts), index=df.index)
    ref = x[train].groupby(df.location[train]).mean().loc[df.location].to_numpy()
    delta = x.to_numpy()-ref
    climate = ref[:,6]-5
    winter = delta[:,9]
    spring = delta[:,2]
    return np.column_stack([delta,delta*climate[:,None],winter*spring,winter**2,spring**2,
                            spring*climate**2,df.year,df.normal,df.issue+14-df.normal,
                            (df.year%4==0).astype(int)])


def trials(df, start, end):
    train = df.year<start
    test = df.year.between(start,end)
    data = df[test].copy()
    for h in [0,3,6,9]:
        x = design(df,train,h)
        scaler = StandardScaler().fit(x[train])
        a,b = scaler.transform(x[train]), scaler.transform(x[test])
        for alpha in [30,100,300,1000]:
            y = df.offset[train]
            model = Ridge(alpha).fit(a,y)
            errors = y-model.predict(a)
            # Shrink site corrections towards zero when recent reports are scarce.
            w = 2**((df.year[train]-start+1)/5)
            loc = df.location[train]
            bias = (errors*w).groupby(loc).sum()/(3+w.groupby(loc).sum())
            for adjust in [0,1]:
                offset = model.predict(b)+adjust*data.location.map(bias).to_numpy()
                date = np.maximum(data.issue, data.normal+offset)
                p = ndtr((data.issue+13.5-date)/errors.std())
                yield h, "Ridge", alpha, adjust, p, date-data.normal
        for c in [.001,.01,.1,1]:
            model = LogisticRegression(C=c,max_iter=1200).fit(a,df.window[train])
            yield h, "Logistic", c, 0, model.predict_proba(b)[:,1], None


def run():
    df = pd.read_csv(DATA/"japan_daily.csv.gz").copy()
    df["offset"] = df.bloom_doy - df.normal
    df["window"] = (df.bloom_doy-df.issue).between(0,13).astype(int)
    keys = ["days","model","penalty","adjust"]
    rows = []
    for start,end in [(2013,2016),(2017,2020),(2021,2023)]:
        test = df[df.year.between(start,end)]
        for h,m,c,adj,p,d in trials(df[df.year<=end],start,end):
            rows.append(dict(start=start,days=h,model=m,penalty=c,adjust=adj,
                             mae=np.nan if d is None else abs(d-test.offset).mean(),
                             **score(test.window,p,"window")))
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT/"japan_weather_folds.csv",index=False)
    grid = cv.groupby(keys)[["accuracy","brier","f1","mae"]].mean()
    grid.to_csv(OUT/"japan_weather_grid.csv")
    choices = {"accuracy":grid.sort_values(["accuracy","brier"],ascending=[False,True]).index[0],
               "probability":grid.brier.idxmin(), "date":grid.mae.idxmin()}
    print(grid.sort_values("accuracy").tail(6))
    test = df[df.year>=2024]
    out = test[["location","year","issue","normal","bloom_doy","window","offset"]].copy()
    for h,m,c,adj,p,d in trials(df,2024,2025):
        for task, key in choices.items():
            if key==(h,m,c,adj):
                out[task+"_p"] = p
                if d is not None:
                    out[task+"_offset"] = d
                print(task,key,score(test.window,p,"window"),flush=True)
    out.to_csv(OUT/"japan_weather_predictions.csv",index=False)
    print(score(out.offset,out.date_offset,"offset"))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
