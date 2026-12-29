"""Earlier seasons select models. The alert policy has a fixed cost ratio."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from models import DATA, OUT, score
from forecast.stable_dates import KEY, BLOCKS, FIELDS, candidates
from forecast.spring_inputs import load_region, thermal, inputs, stage_features

KR = "South Korea"
CH = "Switzerland"
FOLDS = {**BLOCKS, KR:[(2010,2013),(2014,2017),(2018,2022)]}
DATES = ["reference","weighted","regular","blend"]
RESULTS = OUT/"seasons"


def timing(x,low=-3,high=3):
    return np.select([x<=low,x>=high],[0,2],default=1)


def panel(region,start,later):
    if later:
        df = pd.read_csv(DATA/"ch_later.csv.gz")
    elif region==KR:
        df = pd.read_csv(DATA/f"kr_{start}.csv.gz")
    else:
        return load_region(region,min(start,2013))
    df = df.copy()
    df["offset"] = df.bloom_doy-df.normal
    df["window"] = (df.bloom_doy-df.issue).between(0,13).astype(int)
    return df


def anomalies(df,base):
    values = {}
    for days in (30,90):
        key = f"temp{days}"
        t = df[key] if key in df else df[[f"t{i}" for i in range(-days,0)]].mean(axis=1)
        ref = t[base].groupby(df.location[base])
        values[f"z{days}"] = (t-df.location.map(ref.mean()))/df.location.map(ref.std())
    z = pd.DataFrame(values)
    assert np.isfinite(z).all().all()
    return z


def korean_progress(df,start,horizon):
    """Count buds and first flowers reported by other stations at least two days ago."""
    obs = pd.read_csv(DATA/"kr_observations.csv")
    features = [thermal(df,start,horizon),df.bud_age,df.bud_age>0]
    for name in ["germination","blooming"]:
        obs["doy"] = pd.to_datetime(obs[name]).dt.day_of_year
        past = obs[obs.year<start].groupby("location").doy
        normal = past.median().where(past.count()>=5)
        dates = obs.pivot(index="year",columns="location",values="doy")
        days = dates.reindex(index=df.year).values
        other = df.location.to_numpy(dtype=object)[:,None]!=dates.columns.to_numpy(dtype=object)
        seen = other & (days<=df.issue.values[:,None]-2)
        shift = days-normal.reindex(dates.columns).values
        features.extend([np.log1p(seen.sum(1)),np.nansum(np.where(seen,shift,0),axis=1)/(seen.sum(1)+2)])
    raw = np.column_stack(features)
    train = df.year<start
    x = StandardScaler().fit(raw[train]).transform(raw)
    x = np.column_stack([x,pd.get_dummies(df.location,dtype=float).values*5])
    model = Ridge(100).fit(x[train],df.offset[train])
    return np.maximum(df.issue[~train],df.normal[~train]+model.predict(x[~train])).values


def by_weather(cv):
    """Transfer a validation rule for each weather group, shrinking timing limits by half."""
    rows = []
    for flag,g in cv.groupby("unusual"):
        for task in ["window","timing"]:
            for low in ([.5,.55,.6,.65] if task=="window" else [-3,-2.5,-2,-1.5,-1]):
                for high in ([0] if task=="window" else [1,1.5,2,2.5,3]):
                    if task=="window":
                        p = ndtr((g.issue+13.5-g.progress)/g.spread)
                        acc,f1,bal,first = measures(g.window.values,(p>low).astype(int),2)
                    else:
                        y = timing(g.offset)
                        acc,f1,bal,first = measures(y,timing(g.progress-g.normal,low,high),3)
                    rows.append(dict(unusual=flag,task=task,n=len(g),low=low,high=high,accuracy=acc,
                                     f1=f1,balanced=bal,objective=(acc+f1+bal)/3))
    table = pd.DataFrame(rows)
    table["selected"] = table.index.isin(table.groupby(["unusual","task"]).objective.idxmax())
    return table


def local_policy(g,table):
    out = g.copy()
    out["method"] = "Seasonal"
    out["day"] = (g.progress+g.long_progress)/2
    out["p_inside"] = ndtr((g.issue+13.5-out.day)/g.spread)
    use = table[table.selected]
    window = use[use.task=="window"].set_index("unusual")
    limits = use[use.task=="timing"].set_index("unusual")
    out["cutoff"] = g.unusual.map(window.low)
    out["inside"] = (out.p_inside>out.cutoff).astype(int)
    out["actual"] = timing(g.offset)
    out["predicted"] = timing(out.day-g.normal,(g.unusual.map(limits.low)-3)/2,
                              (g.unusual.map(limits.high)+3)/2)
    return out


def forecast(region,start,end,later=False):
    df = panel(region,start,later).query("year<=@end").reset_index(drop=True)
    train = df.year<start
    test = ~train
    # Keep one weather reference across the eleven annual Swiss refits.
    base = df.year<2013 if region==CH and not later and start>=2013 else train
    z = anomalies(df,base)
    unusual = z.abs().max(axis=1)>=1.5
    out = df.loc[test,FIELDS].copy()
    out[["z30","z90"]] = z[test]
    out["unusual"] = unusual[test]
    out["start"] = start
    if region==KR:
        raw = np.column_stack([thermal(df,start,0),df.bud_age,df.bud_age>0])
    elif later:
        raw = np.column_stack([thermal(df,start,6),stage_features(df,start,CH)])
    else:
        raw = inputs(df,start,region)["alternate_stages"]
    site = pd.get_dummies(df.location,dtype=float).values
    x = StandardScaler().fit(raw[train]).transform(raw)
    design = np.column_stack([x,site*15])

    def fit_day(a,penalty,weights=None):
        fit = Ridge(penalty).fit(a[train],df.offset[train],sample_weight=weights)
        day = np.maximum(out.issue.values,out.normal.values+fit.predict(a[test]))
        spread = np.std(df.offset[train].values-fit.predict(a[train]),ddof=1)
        return day,spread

    if region==KR or later:
        day,spread = fit_day(design,500)
    else:
        settings = pd.read_csv(OUT/"stable_settings.csv").query("region==@region")
        chosen = set(settings[KEY].itertuples(index=False,name=None))
        day = np.mean([d for _,d in candidates(df,region,start,end,chosen)],axis=0)
        spread = np.sqrt(settings.mse.mean())
    out["reference"] = day
    out["progress"] = korean_progress(df,start,0) if region==KR else day
    out["spread"] = spread
    # Greater emphasis on unusual springs, with smooth changes above each cutoff.
    excess = np.sign(z)*np.maximum(z.abs()-1.5,0)
    a = np.column_stack([x,site*5,z,excess*3])
    out["weighted"] = fit_day(a,500,1+2*unusual[train].values)[0]
    out["regular"] = fit_day(a,500)[0]
    out["blend"] = (out.reference+out.weighted)/2
    for name,weight in [("direct",None),("balanced","balanced")]:
        for y,k in [(df.window.values,2),(timing(df.offset),3)]:
            fit = LogisticRegression(C=.01,class_weight=weight,max_iter=1000).fit(a[train],y[train])
            p = fit.predict_proba(a[test])
            out[name+str(k)] = p[:,1] if k==2 else p.argmax(axis=1)
    return out


def measures(y,p,k):
    matrix = np.bincount(k*y+p,minlength=k*k).reshape(k,k)
    support = matrix.sum(axis=1)
    hit = matrix.diagonal()
    return (hit.sum()/len(y), np.mean(2*hit/np.maximum(1,support+matrix.sum(axis=0))),
            np.mean(hit/np.maximum(1,support)), hit[0]/max(1,support[0]))


def decisions(g,name,task,low,high):
    if name in DATES:
        if task=="window":
            return ndtr((g.issue+13.5-g[name])/g.spread)
        return timing(g[name]-g.normal,low,high)
    return g[name+("2" if task=="window" else "3")].values


def tune(cv):
    special = cv.unusual.values
    y = timing(cv.offset)
    rows = []
    def add(task,name,low=0,high=0):
        if task=="date":
            e = abs(cv[name]-cv.bloom_doy)
            rows.append(dict(task=task,model=name,mae=e.mean(),unusual_mae=e[special].mean(),
                             objective=-(e.mean()+e[special].mean())/2))
            return
        p = decisions(cv,name,task,low,high)
        if task=="window":
            truth,p,k = cv.window.values,(p>low).astype(int),2
        else:
            truth,k = y,3
        acc,f1,bal,first = measures(truth,p,k)
        rare = measures(truth[special],p[special],k)
        # Macro F1 gives each class a vote. Give stressed cases extra influence.
        value = .5*f1+.2*bal+.15*acc+.15*rare[1]
        rows.append(dict(task=task,model=name,low=low,high=high,accuracy=acc,f1=f1,
                         balanced=bal,first_recall=first,unusual_f1=rare[1],objective=value))
    for name in DATES:
        add("date",name)
        for low in np.arange(-4,-.49,.5):
            for high in np.arange(.5,4.1,.5):
                add("timing",name,low,high)
    for name in ["direct","balanced"]:
        add("timing",name)
    for name in DATES+["direct","balanced"]:
        for cutoff in [.5,.55,.6,.65,.7]:
            add("window",name,cutoff)
    table = pd.DataFrame(rows)
    table["selected"] = table.index.isin(table.groupby("task").objective.idxmax())
    return table


def extended_weather(g,region):
    """Use the same issue dates. Only archived forecasts can extend test inputs."""
    g = g.copy()
    g["extended"] = g.reference
    g["long_progress"] = g.progress
    g["extra_days"] = 0
    if region=="Japan":
        nine = pd.read_csv(OUT/"nine_days.csv")[["location","year","day"]]
        g = g.merge(nine,on=["location","year"],validate="1:1")
        g["extended"] = g.pop("day")
        g["long_progress"] = g.extended
        g["extra_days"] = 3
    if region==KR:
        keys = ["location","year","issue"]
        proxy = pd.read_csv(DATA/"kr_proxy.csv")
        runs = pd.read_csv(DATA/"kr_ifs.csv")
        assert proxy.year.max()<2023<=runs.year.min()
        raw = pd.concat([proxy,runs.drop(columns="run_utc")])
        df = panel(KR,2023,False).merge(raw,on=keys,validate="1:1")
        train = df.year<2023
        x = np.column_stack([thermal(df,2023,9),df.bud_age,df.bud_age>0])
        x = StandardScaler().fit(x[train]).transform(x)
        x = np.column_stack([x,pd.get_dummies(df.location,dtype=float).values*15])
        model = Ridge(500).fit(x[train],df.offset[train])
        test = df.loc[~train,keys].copy()
        test["day"] = np.maximum(df.issue[~train],df.normal[~train]+model.predict(x[~train]))
        test["network"] = korean_progress(df,2023,9)
        g = g.merge(test,on=keys,how="left",validate="1:1")
        g["long_progress"] = g.pop("network").fillna(g.progress)
        g["extra_days"] = 9*g.day.notna().astype(int)
        g["extended"] = g.pop("day").fillna(g.reference)
    return g


def apply_rules(g,table):
    pick = table[table.selected].set_index("task")
    w,t = pick.loc["window"],pick.loc["timing"]
    result = []
    for method in ["Reference","Tuned","Cautious"]:
        old = method=="Reference"
        pred = g.copy()
        pred["method"] = method
        pred["day"] = g["reference" if old else pick.loc["date","model"]]
        pred["p_inside"] = decisions(g,"reference" if old else w.model,"window",0,0)
        cutoff = .5 if old else w.low
        if method=="Cautious":
            cutoff = max(cutoff,2/3)
        pred["cutoff"] = cutoff
        pred["inside"] = (pred.p_inside>cutoff).astype(int)
        pred["actual"] = timing(g.offset)
        pred["predicted"] = timing(g.reference-g.normal) if old else decisions(g,t.model,"timing",t.low,t.high)
        result.append(pred)
    # Exploratory compromise after the tuned comparison. Shrink timing thresholds
    # halfway to the actual label boundaries instead of trusting rare classes fully.
    for method in ["Extended","Moderated"]:
        pred = g.copy()
        pred["method"] = method
        pred["day"] = g.extended
        pred["p_inside"] = ndtr((g.issue+13.5-g.extended)/g.spread)
        pred["cutoff"] = .50 if method=="Extended" else .55
        pred["inside"] = (pred.p_inside>pred.cutoff).astype(int)
        pred["actual"] = timing(g.offset)
        low,high = (-3,3) if method=="Extended" else ((t.low-3)/2,(t.high+3)/2)
        pred["predicted"] = timing(g.extended-g.normal,low,high)
        result.append(pred)
    return pd.concat(result,ignore_index=True)


def summarise(data):
    rows,confusion = [],[]
    for (region,period,method),g in data.groupby(["region","period","method"]):
        share = g.groupby("year").unusual.transform("mean")
        subsets = [("All",g),("Unusual",g[g.unusual]),("Other",g[~g.unusual]),
                   ("Stressed seasons",g[share>=.25]),("Extra weather",g[g.extra_days>0]),
                   ("Warm",g[g.unusual & (g.z30+g.z90>=0)]),
                   ("Cold",g[g.unusual & (g.z30+g.z90<0)]),*g.groupby("year")]
        for subset,d in subsets:
            if d.empty:
                continue
            keys = dict(region=region,period=period,method=method,subset=subset)
            b = score(d.window,d.p_inside,"window",d.cutoff.values)
            m = score(d.actual,d.predicted,"timing")
            counts = np.bincount(3*d.actual+d.predicted,minlength=9).reshape(3,3)
            for i,label in enumerate(["early","usual","late"]):
                confusion.append(dict(**keys,actual=label,early=counts[i,0],usual=counts[i,1],late=counts[i,2]))
            rows.append(dict(**keys,n=len(d),unusual=d.unusual.sum(),always_inside=d.window.mean(),
                             outside_recall=b["tn"]/(b["tn"]+b["fp"]) if b["tn"]+b["fp"] else np.nan,
                             inside_recall=b["tp"]/(b["tp"]+b["fn"]) if b["tp"]+b["fn"] else np.nan,
                             **b,**score(d.bloom_doy,d.day,"offset"),
                             **{"timing_"+k:v for k,v in m.items()}))
    pd.DataFrame(confusion).to_csv(RESULTS/"season_confusion.csv",index=False)
    return pd.DataFrame(rows)


def run():
    RESULTS.mkdir(exist_ok=True)
    tests,grids,folds,policies = [],[],[],[]
    for region,blocks in FOLDS.items():
        cv = pd.concat([forecast(region,a,b) for a,b in blocks],ignore_index=True)
        grids.append(tune(cv).assign(region=region))
        policies.append(by_weather(cv).assign(region=region))
        folds.append(cv.assign(region=region))
        print(region,grids[-1].query("selected")[["task","model","low","high"]],flush=True)
        if region==CH:
            main = pd.concat([forecast(CH,y,y) for y in range(2013,2024)])
            groups = [("2013-23",main),("2024-25",forecast(CH,2024,2025,True))]
        elif region==KR:
            groups = [("2023-26",forecast(region,2023,2026))]
        else:
            jp = forecast(region,2024,2026)
            groups = [("2024-25",jp[jp.year<2026]),("2026",jp[jp.year==2026])]
        for period,g in groups:
            g = extended_weather(g,region)
            tests.append(apply_rules(g,grids[-1]).assign(region=region,period=period))
            local = local_policy(g,policies[-1]).assign(region=region,period=period)
            tests.append(local)
            # Give direct classification an equal vote with the seasonal date estimate.
            mixed = local.copy()
            mixed["method"] = "Mixed"
            mixed["p_inside"] = (local.p_inside+local.direct2)/2
            mixed["cutoff"] = .50
            mixed["inside"] = (mixed.p_inside>.50).astype(int)
            mixed["predicted"] = np.where(local.direct3==local.balanced3,local.direct3,local.predicted)
            tests.append(mixed)
    data = pd.concat(tests,ignore_index=True)
    for name,df in [("grid",pd.concat(grids)),("policies",pd.concat(policies)),
                    ("folds",pd.concat(folds)),("cases",data),
                    ("scores",summarise(data))]:
        df.to_csv(RESULTS/f"season_{name}.csv",index=False)
    df.query("subset=='All' or subset=='Unusual'")[["region","period","method","subset","n",
        "accuracy","f1","outside_recall","inside_recall","tn","fp","fn","tp","timing_accuracy",
        "timing_f1","mae"]].round(5).to_csv(RESULTS/"comparison.csv",index=False)
    print(df.query("subset=='All'")[["region","period","method","n","accuracy","tn","fn","f1",
                                     "timing_accuracy","timing_f1","mae"]].round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
