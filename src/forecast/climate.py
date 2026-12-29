"""Sensitivity to local winter temperature, recent change and neighbour reports."""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from forecast.outlook import KEY, DST, KR, CH, FOLDS, history, adjust, stage_features


def estimate(region,start,end,validation):
    df,train,fc = history(region,start,end,validation)
    if region!=CH and not validation:
        fc,_ = adjust(df,train,fc)
    if region==KR:
        signs = np.column_stack([df.bud_age,df.bud_age>0])
    else:
        signs = stage_features(df,start,region)
    out = df.loc[~train,KEY+["normal","bloom_doy","offset","window"]].copy()
    out["days"] = np.isfinite(fc[~train]).sum(1)
    temp = df[[f"t{i}" for i in range(-120,0)]].values
    for h in out.days.unique():
        ix = train | df.index.isin(out.index[out.days==h])
        a = df[ix].reset_index(drop=True)
        fit = train[ix].values
        t = np.column_stack([temp[ix],fc[ix,:h]])
        site = pd.get_dummies(a.location,dtype=float).values
        age = (a.year.values-start)/10
        def normal(v):
            v = pd.Series(v)
            return v[fit].groupby(a.location[fit]).mean().reindex(a.location).fillna(v[fit].mean()).values
        # Count cold and mild days separately. Centre each temperature variable by site.
        winter = t[:,:60].mean(1)
        climate = (normal(winter)-4)/5
        chill = [(t[:,:75]<k).mean(1) for k in [0,5,10]]
        chill.extend([winter,t[:,30:90].mean(1)])
        heat = []
        for rate in [np.maximum(t-5,0),np.exp((t-15)*.11)]:
            heat.extend(rate[:,120-k:].mean(1) for k in [0,10,20,35,50,75])
            heat.extend([rate[:,120:120+min(5,h)].mean(1),rate[:,-5:].mean(1)])
        w = np.column_stack([v-normal(v) for v in chill])
        x = np.column_stack([v-normal(v) for v in heat])
        common = [x,w,signs[ix],climate,age,a.issue+14-a.normal,(a.year%4==0).astype(int)]
        for name,extra in [("Local",[]),("Chill",[x*climate[:,None],w*climate[:,None],
                         w*climate[:,None]**2,x*w[:,3,None],age*climate])]:
            raw = np.column_stack(common+extra)
            scaled = StandardScaler().fit(raw[fit]).transform(raw)
            forecasts = []
            for penalty,slope in [(100,0),(500,5),(500,15)]:
                design = np.column_stack([scaled,site*10,site*age[:,None]*slope])
                model = Ridge(penalty).fit(design[fit],a.offset[fit])
                forecasts.append(model.predict(design[~fit]))
            day = a.normal[~fit].values+np.mean(forecasts,axis=0)
            out.loc[out.days==h,name] = np.maximum(day,a.issue[~fit].values)
    return out


def run():
    results = []
    for region in [KR,"Japan",CH]:
        blocks = [(y,y) for y in range(2013,2019)] if region==CH else FOLDS[region]
        test = [(2023,2026)] if region==KR else [(2024,2026)]
        if region==CH:
            test = [(y,y) for y in range(2019,2024)]+[(2024,2025)]
        for split,periods in [("validation",blocks),("test",test)]:
            g = pd.concat([estimate(region,y,e,split=="validation") for y,e in periods])
            g["region"] = region
            g["split"] = split
            results.append(g)
    pd.concat(results).to_csv(DST/"climate.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
