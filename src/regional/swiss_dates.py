"""Validate date-based alerts with annual refits and recent local error correction."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from models import OUT, DATA, LOCAL
from experiments.calendar_test import features
from regional.swiss_trial import load_swiss

KEY = ["source","penalty","half_life","shrink"]


def weather(start):
    df = pd.read_csv(DATA/f"split_{start}.csv")
    swiss = load_swiss(start)
    t = swiss.loc[:,"t-121":"t-2"].to_numpy()
    fields = [f"local{n}" for n in [7,30,60,120]]
    station = swiss[["location","year"]].copy()
    for col,n in zip(fields,[7,30,60,120]):
        station[col] = t[:,-n:].mean(1)
    df = df.merge(station,on=["location","year"],how="left",validate="one_to_one")
    for col in fields:
        df[col] = df[col].fillna(df[col.replace("local","temp")])
    return df,fields


def replay(df, fields, year):
    past = df.year<year
    valid = (df.year==year) & (df.country=="Switzerland")
    train = df[past]
    test = df[valid]
    means = train.groupby("location")[LOCAL].mean()
    base = features(df,means)
    local = df[fields].values - train.groupby("location")[fields].mean().loc[df.location].values
    raw = {"grid":base.values, "grid_station":np.column_stack([base,local])}
    for source,values in raw.items():
        x = StandardScaler().fit(values[past]).transform(values)
        for penalty in [50,500,5000]:
            fit = Ridge(penalty).fit(x[past],train.offset)
            residual = train.offset-fit.predict(x[past])
            initial = test.normal.to_numpy()+fit.predict(x[valid])
            for half in [1,2,5,10]:
                weights = 2.**((train.year-year+1)/half)
                total = (weights*residual).groupby(train.location).sum().loc[test.location].values
                support = weights.groupby(train.location).sum().loc[test.location].values
                for shrink in [1,2,4,8]:
                    date = np.maximum(test.issue.values,initial+total/(support+shrink))
                    yield (source,penalty,half,shrink),date


def run():
    rows = []
    for start in [1995,2001,2007]:
        df,fields = weather(start)
        for year in range(start,start+6):
            test = df[(df.year==year)&(df.country=="Switzerland")]
            for key,date in replay(df,fields,year):
                errors = np.abs(date-test.bloom_doy.values)
                vote = date < test.issue.values+13.5
                rows.append(dict(zip(KEY,key),year=year,start=start,n=len(test),
                                 correct=int((vote==test.window.values).sum()),error=errors.sum()))
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT/"swiss_date_folds.csv",index=False)
    blocks = cv.groupby(KEY+["start"])[["n","correct","error"]].sum()
    blocks["accuracy"] = blocks.correct/blocks.n
    blocks["mae"] = blocks.error/blocks.n
    grid = blocks.groupby(KEY)[["accuracy","mae"]].mean().sort_values(["accuracy","mae"],ascending=[False,True])
    grid.to_csv(OUT/"swiss_date_grid.csv")
    best = {"alert":grid.index[0],"mae":grid.mae.idxmin(),
            "station":grid[grid.index.get_level_values(0)=="grid_station"].index[0],
            "grid":grid[grid.index.get_level_values(0)=="grid"].index[0]}
    print(best)
    df,fields = weather(2013)
    parts = []
    for year in range(2013,2024):
        test = df.loc[(df.year==year)&(df.country=="Switzerland"),
                      ["location","year","issue","bloom_doy","normal","window"]].copy()
        for key,date in replay(df,fields,year):
            for name,k in best.items():
                if key==k:
                    test[name+"_day"] = date
        parts.append(test)
    out = pd.concat(parts)
    out.to_csv(OUT/"swiss_date_predictions.csv",index=False)
    for name in best:
        day = out[name+"_day"]
        print(name, ((day<out.issue+13.5)==out.window).sum(), abs(day-out.bloom_doy).mean())


if __name__=="__main__":
    with threadpool_limits(1):
        run()
