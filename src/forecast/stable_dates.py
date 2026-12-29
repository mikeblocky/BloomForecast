"""Date, window and timing scores without previous errors. All choices use earlier blocks."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from models import OUT,score
from forecast.independent import FIELDS
from forecast.spring_inputs import inputs,load_region

KEY = ["weather","years","trend","penalty"]
BLOCKS = {"Japan":[(2013,2016),(2017,2020),(2021,2023)],
          "Switzerland":[(1995,2000),(2001,2006),(2007,2012)]}


def candidates(df,region,start,end,keep=None,delay=2,horizon=6):
    test = df.year.between(start,end)
    designs = inputs(df,start,region,delay,horizon)
    site = pd.get_dummies(df.location,dtype=float).to_numpy()
    age = (df.year.to_numpy()-start)/10
    for version in ["stages","alternate_stages"]:
        for years in [0,20]:
            train = df.year<start
            if years:
                train &= df.year>=start-years
            raw = designs[version]
            x = StandardScaler().fit(raw[train]).transform(raw)
            for trend in [0,5,15]:
                # Separate intercepts and optional slopes, fitted jointly with weather.
                a = np.column_stack([x,site*15,site*age[:,None]*trend])
                for penalty in [100,500,2000]:
                    key = (version,years,trend,penalty)
                    if keep is not None and key not in keep:
                        continue
                    fit = Ridge(penalty).fit(a[train],df.offset[train])
                    day = np.maximum(df.issue[test].values,df.normal[test].values+fit.predict(a[test]))
                    yield key,day


def select(region):
    rows = []
    for start,end in BLOCKS[region]:
        df = load_region(region,start).query("year<=@end").reset_index(drop=True)
        valid = df[df.year>=start]
        for key,day in candidates(df,region,start,end):
            err = day-valid.bloom_doy.values
            acc = ((day<valid.issue.values+13.5)==valid.window.values)
            rows.append(dict(zip(KEY,key),region=region,start=start,n=len(day),mae=abs(err).mean(),
                             mse=np.mean(err**2),accuracy=acc.mean(),worst=pd.Series(acc).groupby(valid.year.values).mean().min()))
    cv = pd.DataFrame(rows)
    means = cv.groupby(KEY)[["accuracy","worst","mae","mse"]].mean()
    # Rank the same three objectives for every model. Average the five best date estimates.
    ranks = means[["accuracy","worst"]].rank(ascending=False).sum(axis=1)+means.mae.rank()
    best = means.loc[ranks.nsmallest(5).index].copy()
    return cv,best


def report(df,region,method):
    totals = [("2024-25",df[df.year<2026])] if region=="Japan" else [("2013-23",df)]
    rows = []
    for period,g in [*totals,*df.groupby("year")]:
        metrics = score(g.window,g.probability,"window")
        dates = score(g.bloom_doy,g.day,"offset")
        def classes(offset):
            return np.select([offset<=-3,offset>=3],[0,2],default=1)
        timing = score(classes(g.offset),classes(g.day-g.normal),"timing")
        rows.append(dict(region=region,method=method,period=period,n=len(g),yes=g.window.mean(),
                         correct=metrics["tn"]+metrics["tp"],timing_accuracy=timing["accuracy"],
                         timing_f1=timing["f1"],**metrics,**dates))
    return rows


def run():
    cv,settings,parts,rows = [],[],[],[]
    for region in BLOCKS:
        folds,best = select(region)
        cv.append(folds)
        settings.append(best.reset_index().assign(region=region))
        print(region,best,flush=True)
        scale = np.sqrt(best.mse.mean())
        df = load_region(region,2013)
        for method in ["Standard","Seven-day delay","Frozen"]:
            if region=="Japan" and method=="Frozen":
                continue
            periods = [(2024,2026)] if region=="Japan" else [(y,y) for y in range(2013,2024)]
            if method=="Frozen":
                periods = [(2013,2023)]
            records = []
            for start,end in periods:
                test = df.loc[df.year.between(start,end),FIELDS].copy()
                days = [day for _,day in candidates(df,region,start,end,set(best.index),
                                                    7 if method=="Seven-day delay" else 2)]
                assert len(days)==5
                test["day"] = np.mean(days,axis=0)
                test["probability"] = ndtr((test.issue+13.5-test.day)/scale)
                test["trained_through"] = start-1
                records.append(test)
            result = pd.concat(records,ignore_index=True)
            parts.append(result.assign(region=region,method=method))
            rows.extend(report(result,region,method))
    pd.concat(cv).to_csv(OUT/"stable_folds.csv",index=False)
    pd.concat(settings).to_csv(OUT/"stable_settings.csv",index=False)
    pd.concat(parts).to_csv(OUT/"stable_cases.csv",index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"stable_scores.csv",index=False)
    print(summary.loc[(summary.method=="Standard")|summary.period.isin(["2013-23","2024-25"]),
        ["region","method","period","correct","n","accuracy","f1","brier","mae","rmse"]].round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
