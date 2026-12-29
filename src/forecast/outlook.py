"""Ridge models for different lengths of archived weather. Every site keeps its original issue day."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from models import DATA, OUT, score
from forecast.spring_inputs import stage_features, thermal
from forecast.seasons import CH,KR,FOLDS,RESULTS,panel,timing,measures

DST = OUT/"outlook"
KEY = ["location","year","issue"]
NAMES = ["heat","full","combined","rate"]


def adjust(df,train,future):
    """Local thermometer minus earlier same-season forecasts, with five neutral days."""
    prior = pd.read_csv(DATA/"prior_ifs.csv.gz")
    assert prior.lag.between(2,30).all()
    series = prior.assign(delta=prior.observed-prior.forecast).groupby(KEY).delta
    data = pd.read_csv(DATA/"station_offsets.csv").set_index(KEY)
    shift = (series.sum()/(series.size()+5)).clip(-3,3)
    offsets = shift.combine_first(data.degrees).reindex(pd.MultiIndex.from_frame(df[KEY])).fillna(0)
    assert offsets[train.values].eq(0).all()
    return future+offsets.values[:,None],offsets.values


def aligned(df,extra,cols):
    return extra.set_index(KEY)[cols].reindex(pd.MultiIndex.from_frame(df[KEY])).to_numpy(float)


def history(region,start,end,cv):
    if region==CH:
        # Station estimates contain six observed proxy days up to 2023.
        df = panel(CH,2024,True)
    else:
        df = panel(region,start,False)
    df = df[df.year<=end].reset_index(drop=True)
    train = df.year<start
    test = ~train
    later = pd.read_csv(DATA/"outlook.csv")
    cols = [f"f{i}" for i in range(14)]
    if region==CH:
        future = np.full((len(df),14),np.nan)
        future[:,:6] = df[[f"t{i}" for i in range(6)]].values
    else:
        future = aligned(df,pd.read_csv(DATA/"outlook_training.csv.gz"),cols)
    if not cv:
        # Erase the whole evaluation horizon, including historic Swiss observations.
        future[test] = np.nan
    ref = future.copy()
    for source in ["jma_gsm","ecmwf_ifs"]:
        values = aligned(df,later[later.model==source],cols)
        use = test.values[:,None] & np.isfinite(values)
        future[use] = values[use]
    if region=="Japan":
        # Six archived JMA forecast days for 2021–23. Use a nine-day IFS run in 2024.
        if cv:
            ix = test & (df.year>=2021)
            future[ix,:6] = df.loc[ix,[f"t{i}" for i in range(6)]]
        else:
            ix = df.year==2024
            future[ix,:6] = df.loc[ix,[f"t{i}" for i in range(6)]]
            more = pd.read_csv(DATA/"jp_days7_9.csv")
            extra = df.loc[ix,KEY[:2]].merge(more,on=KEY[:2],validate="1:1")
            future[ix,6:9] = extra[["t6","t7","t8"]]
    if region==KR and not cv:
        kr = pd.read_csv(DATA/"kr_ifs.csv")
        ix = test & (df.year==2024)
        a = aligned(df,kr,[f"t{i}" for i in range(9)])
        use = ix.values[:,None] & np.isfinite(a)
        future[:,:9][use] = a[use]
    if region==CH and start==2024:
        ix = test & (df.source=="IFS")
        future[ix,:6] = df.loc[ix,[f"t{i}" for i in range(6)]]
    # Missing training values can only be replaced from the fit period.
    for i in range(6 if region==CH else 14):
        v = pd.Series(ref[:,i])
        mean = v[train].groupby(df.location[train]).mean()
        empty = (train | cv) & ~np.isfinite(future[:,i])
        future[empty,i] = df.location[empty].map(mean).fillna(v[train].mean())
    return df,train,future


def heat_features(df,train,t,h):
    # Accumulated heat from several fixed winter dates. Site centering makes
    # a warm week at a mountain station comparable to a warm week in a city.
    dates = df.issue.to_numpy()[:,None]+np.arange(-120,h)
    x = []
    for rate in [np.maximum(t-5,0),np.exp((t-15)*.11)]:
        x.extend((rate*(dates>=d)).sum(axis=1) for d in [1,32,46,60])
        x.extend(rate[:,120-k:].mean(1) for k in [15,30,60])
    x.extend([t[:,:45].mean(1),t[:,45:90].mean(1),t[:,120:].mean(1)])
    raw = pd.DataFrame(np.column_stack(x))
    ref = raw[train].groupby(df.location[train]).mean().reindex(df.location).fillna(raw[train].mean()).values
    change = raw.values-ref
    winter = (ref[:,-3]-5)/5
    return np.column_stack([change,change*winter[:,None],df.year,df.normal,
                            df.issue+14-df.normal,(df.year%4==0).astype(int)])


def rates(a,fit,t,h):
    # Convert the excess heat since winter into days of warmth near the issue date.
    dates = a.issue.values[:,None]+np.arange(-120,h)
    def normal(x):
        v = pd.Series(x)
        return v[fit].groupby(a.location[fit]).mean().reindex(a.location).fillna(v[fit].mean()).values
    parts = []
    for rate in [np.maximum(t,0),np.maximum(t-5,0),np.exp(.12*(t-15))]:
        unit = normal(rate[:,-7:].mean(1))
        for begin in [16,32,46,60]:
            total = (rate*(dates>=begin)).sum(1)
            parts.append((total-normal(total))/np.maximum(.1,unit))
    winter = t[:,:60].mean(1)
    parts.extend([winter-normal(winter),a.year,a.normal,a.issue+14-a.normal])
    return np.column_stack(parts)


def predictions(region,start,end,cv,correct=True):
    df,train,future = history(region,start,end,cv)
    degrees = np.zeros(len(df))
    if correct and not cv and region!=CH:
        future,degrees = adjust(df,train,future)
    out = df.loc[~train,KEY+["normal","bloom_doy","window","offset"]].copy()
    out["region"] = region
    out["start"] = start
    out["degrees"] = degrees[~train]
    out["horizon"] = np.isfinite(future[~train]).sum(1)
    if region==KR:
        stages = np.column_stack([df.bud_age,df.bud_age>0])
    else:
        stages = stage_features(df,start,region)
    past = df[[f"t{i}" for i in range(-120,0)]].values
    site = pd.get_dummies(df.location,dtype=float).values
    for h in sorted(set(out.horizon)-{0}):
        use = train | (df.index.isin(out.index[out.horizon==h]))
        a = df[use].reset_index(drop=True).copy()
        a[[f"t{i}" for i in range(h)]] = future[use,:h]
        fit = train[use].values
        t = np.column_stack([past[use],future[use,:h]])
        assert np.isfinite(t).all()
        heat = heat_features(a,fit,t,h)
        base = thermal(a,start,h)
        # Compare direct and ordinal decisions on the same weather and stage information.
        values = np.column_stack([base,heat,stages[use]])
        z = StandardScaler().fit(values[fit]).transform(values)
        z = np.column_stack([z,site[use]*3])
        ix = out.horizon==h
        forest = ExtraTreesRegressor(n_estimators=100,min_samples_leaf=3,random_state=14,n_jobs=1)
        forest.fit(z[fit],a.offset[fit])
        out.loc[ix,"trees"] = np.maximum(a.issue[~fit].values,a.normal[~fit].values+forest.predict(z[~fit]))
        for name,model in [("linear",LogisticRegression(C=.03,max_iter=1000)),
                           ("rbf",SVC(C=2,class_weight="balanced"))]:
            for task,y in [("window",a.window.values),("early",a.offset.values<=-3),
                           ("late",a.offset.values>=3)]:
                model.fit(z[fit],y[fit])
                out.loc[ix,name+"_"+task] = model.decision_function(z[~fit])
        for name,x in [("heat",heat),("full",np.column_stack([base,stages[use]])),
                       ("rate",rates(a,fit,t,h)),
                       ("combined",np.column_stack([heat,stages[use]]))]:
            x = StandardScaler().fit(x[fit]).transform(x)
            x = np.column_stack([x,site[use]*5])
            for alpha in [50,500]:
                model = Ridge(alpha).fit(x[fit],a.offset[fit])
                day = a.normal[~fit].values+model.predict(x[~fit])
                out.loc[out.horizon==h,name+str(alpha)] = np.maximum(a.issue[~fit].values,day)
    return out


def make():
    DST.mkdir(exist_ok=True)
    for region in [KR,"Japan",CH]:
        val = []
        for start,end in FOLDS[region]:
            if region==CH:
                continue
            val.append(predictions(region,start,end,True))
        if region==CH:
            # Evaluate transfer on 2013–18 before forecast coverage begins in 2019.
            val = [predictions(CH,y,y,True) for y in range(2013,2019)]
            actual = [predictions(CH,y,y,False) for y in range(2019,2024)]
            actual.append(predictions(CH,2024,2025,False))
        else:
            actual = [predictions(region,2023 if region==KR else 2024,2026,False)]
            raw = predictions(region,2023 if region==KR else 2024,2026,False,False)
            raw.to_csv(DST/f"{region}_raw.csv",index=False)
        for kind,arr in [("validation",val),("test",actual)]:
            data = pd.concat(arr,ignore_index=True)
            data.to_csv(DST/f"{region}_{kind}.csv",index=False)
            print(region,kind,data.groupby("year").horizon.mean().round(2).to_dict(),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        make()
