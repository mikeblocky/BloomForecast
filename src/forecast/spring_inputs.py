"""Features available when the 14-day window opens. No fitted error inputs."""
import numpy as np
import pandas as pd
from models import DATA, LOCAL
from experiments.calendar_test import features


def stage_features(df, cutoff, country, delay=2):
    # Mask observations before constructing any local or neighbourhood summary.
    if country=="Japan":
        stages = pd.read_csv(DATA/"jp_stages.csv")
        fields = ["first_doy","full_doy"]
        scale = 350
    else:
        sites = pd.read_csv(DATA/"ch_sites.csv").query("km < 1")
        observations = pd.read_csv(DATA/"ch_stages.csv.gz")
        if df.year.max()>2023:
            observations = pd.concat([observations,pd.read_csv(DATA/"ch_later_stages.csv")])
        stages = observations.merge(sites,on="station")
        fields = ["anemone","coltsfoot","chestnut_leaf","hazel_leaf","larch",
                  "cherry_start","dandelion","birch"]
        scale = 35
    lookup = stages.drop_duplicates("location").set_index("location")[["lat","lon"]]
    target = lookup.reindex(df.location)
    dy = 111*(target.lat.values[:,None]-lookup.lat.values)
    dx = 80*(target.lon.values[:,None]-lookup.lon.values)
    weight = np.nan_to_num(np.exp(-np.hypot(dx,dy)/scale))
    own = df.location.to_numpy()[:,None]==lookup.index.to_numpy()
    weight *= ~own
    known = df.issue.values[:,None]-delay
    parts = {}
    latest = np.full(len(df),-999.)
    for name in fields:
        past = stages[stages.year<cutoff].groupby("location")[name]
        ref = past.median().where(past.count()>=5).reindex(lookup.index)
        dates = stages.pivot(index="year",columns="location",values=name)
        matrix = dates.reindex(index=df.year,columns=lookup.index).to_numpy()
        visible = np.where((matrix<=known)&(matrix>0),matrix,np.nan)
        latest = np.maximum(latest,np.nan_to_num(visible,nan=-999).max(1))
        own_day = np.nansum(np.where(own,visible,np.nan),axis=1)
        w = weight * np.isfinite(visible) * np.isfinite(ref.values)
        support = w.sum(1)
        deviation = np.nan_to_num(visible-ref.values)
        if name!="full_doy":
            parts[name+"_seen"] = (own_day>0).astype(float)
            parts[name+"_age"] = np.where(own_day>0,df.issue.values-own_day,0)
        parts[name+"_progress"] = np.log1p(support)
        parts[name+"_shift"] = (w*deviation).sum(1)/(support+2)
    assert (latest<=df.issue.values-delay).all()
    return np.column_stack(list(parts.values()))


def thermal(df, cutoff, horizon):
    past = df.year<cutoff
    t = df.loc[:,[f"t{i}" for i in range(-120,horizon)]].to_numpy()
    assert t.shape==(len(df),120+horizon) and np.isfinite(t).all()
    def anomalies(values):
        data = pd.DataFrame(values,index=df.index)
        # A new station in the Swiss forecast archive can lack a complete training window.
        ref = data[past].groupby(df.location[past]).mean().reindex(df.location).fillna(data[past].mean()).to_numpy()
        return data.values-ref,ref
    parts = []
    for v in [t, np.maximum(t-5,0), np.exp((t-15)/10)]:
        parts.extend(v[:,120-k:120].mean(1) for k in [7,15,30,45,60,90,120])
        parts.extend(v[:,k:k+30].mean(1) for k in [0,30,60])
        if horizon:
            parts.append(v[:,120:].mean(1))
    delta,ref = anomalies(np.column_stack(parts))
    climate = (ref[:,6]-5)/4
    winter = delta[:,7]
    spring = delta[:,3]
    return np.column_stack([delta,delta*climate[:,None],winter*spring,winter**2,
                            spring**2,spring*climate**2,df.year,df.normal,
                            df.issue+14-df.normal,(df.year%4==0).astype(int)])


def forcing(df,cutoff,horizon):
    """Heat since February, expressed in typical days of warmth near issue."""
    t = df.loc[:,[f"t{i}" for i in range(-120,horizon)]].to_numpy()
    past = df.year<cutoff
    columns = []
    for k in [.075,.11,.15]:
        rate = np.exp((t-15)*k)
        for first in [32,46,60]:
            calendar = df.issue.to_numpy()[:,None] + np.arange(-120,horizon)
            total = pd.Series((rate*(calendar>=first)).sum(1),index=df.index)
            heat = pd.Series(rate[:,-6:].mean(1),index=df.index)
            ref = total[past].groupby(df.location[past]).mean().loc[df.location].to_numpy()
            scale = heat[past].groupby(df.location[past]).mean().loc[df.location].to_numpy()
            columns.append((total.to_numpy()-ref)/scale)
    return np.column_stack(columns)


def inputs(df,cutoff,country,delay=2,horizon=6):
    if country=="Japan":
        base = thermal(df,cutoff,horizon)
        alt = np.column_stack([base,forcing(df,cutoff,horizon)])
    else:
        means = df[df.year<cutoff].groupby("location")[LOCAL].mean()
        base = features(df,means).to_numpy(float)
        alt = np.column_stack([base,thermal(df,cutoff,0)])
    events = stage_features(df,cutoff,country,delay)
    return {"weather":base,"alternate":alt,"stages":np.column_stack([base,events]),
            "alternate_stages":np.column_stack([alt,events])}


def load_region(country,start):
    if country=="Japan":
        df = pd.read_csv(DATA/"jp_seasons.csv.gz").copy()
    else:
        df = pd.read_csv(DATA/f"split_{start}.csv").query("country=='Switzerland'")
        station = pd.read_csv(DATA/f"swiss_{start}.csv.gz")
        station = station.rename(columns={f"t{i}":f"t{i+1}" for i in range(-121,-1)})
        n = len(df)
        df = df.merge(station,on=["location","year","issue"],validate="one_to_one").copy()
        assert len(df)==n
    df["offset"] = df.bloom_doy-df.normal
    df["window"] = (df.bloom_doy-df.issue).between(0,13).astype(int)
    assert (df.bloom_doy>=df.issue).all()
    return df
