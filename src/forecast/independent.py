"""Choose models before the test years. No inputs from past prediction errors."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
from models import OUT, score
from forecast.spring_inputs import load_region, inputs

KEY = ["features","family","penalty","site_scale"]
FIELDS = ["location","year","issue","normal","bloom_doy","window","offset"]


def predict(df, start, end, designs, selected=None):
    train = df.year<start
    test = df.year.between(start,end)
    assert df.year[train].max()<df.year[test].min()
    sites = pd.get_dummies(df.location,dtype=float).to_numpy()
    for name,values in designs.items():
        weather = StandardScaler().fit(values[train]).transform(values)
        for scale in [0,5,15]:
            # Site intercepts are regularised jointly with the weather coefficients.
            x = np.column_stack([weather,sites*scale]) if scale else weather
            for family,grid in [("Ridge",[50,500,2500]),("Logistic",[.003,.03,.3])]:
                for penalty in grid:
                    key = (name,family,penalty,scale)
                    if selected is not None and key not in selected:
                        continue
                    if family=="Ridge":
                        model = Ridge(penalty).fit(x[train],df.offset[train])
                        spread = (df.offset[train]-model.predict(x[train])).std()
                        day = np.maximum(df.issue[test].values,df.normal[test].values+model.predict(x[test]))
                        p = ndtr((df.issue[test].values+13.5-day)/spread)
                    else:
                        model = LogisticRegression(C=penalty,max_iter=1000).fit(x[train],df.window[train])
                        p = model.predict_proba(x[test])[:,1]
                        day = None
                    yield key,p,day


def tune(country):
    rows = []
    blocks = [(2013,2016),(2017,2020),(2021,2023)] if country=="Japan" else [
        (1995,2000),(2001,2006),(2007,2012)]
    for start,end in blocks:
        df = load_region(country,start).query("year <= @end").reset_index(drop=True)
        valid = df[df.year>=start]
        designs = inputs(df,start,country)
        for key,p,day in predict(df,start,end,designs):
            loss = np.nan if day is None else np.abs(day-valid.bloom_doy).mean()
            rows.append(dict(zip(KEY,key),region=country,start=start,n=len(p),mae=loss,
                             **score(valid.window,p,"window")))
    cv = pd.DataFrame(rows)
    grid = cv.groupby(KEY)[["accuracy","f1","brier","mae"]].mean()
    grid["minimum"] = cv.groupby(KEY).accuracy.min()
    grid["robust"] = (grid.minimum+grid.accuracy)/2
    rank = grid.sort_values(["robust","f1","brier"],ascending=[False,False,True])
    weather = rank[~rank.index.get_level_values(0).str.contains("stages")]
    choices = {"Stability":rank.index[0],"Probability":rank.brier.idxmin(),
               "Date":rank.mae.idxmin(),"Weather":weather.index[0],
               "Macro F1":rank.f1.idxmax()}
    print(country,choices,flush=True)
    return cv,rank.assign(region=country).reset_index(),choices


def run():
    folds,grids,picks,results = [],[],[],[]
    for country in ["Japan","Switzerland"]:
        cv,grid,chosen = tune(country)
        folds.append(cv)
        grids.append(grid)
        for name,key in chosen.items():
            picks.append(dict(zip(KEY,key),region=country,rule=name))
        df = load_region(country,2013)
        years = [(2024,2026)] if country=="Japan" else [(y,y) for y in range(2013,2024)]
        for start,end in years:
            out = df.loc[df.year.between(start,end),FIELDS].copy()
            out["region"] = country
            out["trained_through"] = start-1
            designs = inputs(df,start,country)
            for key,p,day in predict(df,start,end,designs,chosen.values()):
                for name,setting in chosen.items():
                    if setting==key:
                        out[name] = p
                        if name=="Date":
                            out["day"] = day
            results.append(out)
    pd.concat(folds).to_csv(OUT/"independent_folds.csv",index=False)
    pd.concat(grids).to_csv(OUT/"independent_grid.csv",index=False)
    pd.DataFrame(picks).to_csv(OUT/"independent_settings.csv",index=False)
    df = pd.concat(results,ignore_index=True)
    assert not df.isna().any().any() and len(df)==1218
    df.to_csv(OUT/"independent_cases.csv",index=False)
    rows = []
    for country,sample in df.groupby("region"):
        periods = [("2013-23",sample)] if country=="Switzerland" else [("2024-25",sample[sample.year<2026])]
        for year,g in [*periods,*sample.groupby("year")]:
            for name in chosen:
                rows.append(dict(region=country,period=year,rule=name,n=len(g),
                                 **score(g.window,g[name],"window"),**score(g.bloom_doy,g.day,"offset")))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"independent_scores.csv",index=False)
    print(summary.loc[summary.period.isin(["2013-23","2024-25",2026]) | (summary.rule=="Stability"),
                      ["period","rule","n","accuracy","f1","brier","fp","fn","mae","rmse"]].round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
