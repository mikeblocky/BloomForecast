"""Optional collection. Match current MeteoSwiss bloom observations and past IFS forecasts."""
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.parse import urlencode
from urllib.request import urlopen
import numpy as np
import pandas as pd
from downloads.get_spring import ROOT, FOLDER

DATA = ROOT/"BloomForecast/data"
CACHE = ROOT/"data/raw/ifs_swiss"


def cases():
    # Use the original site medians and coordinates. Do not move the forecast window.
    sites = pd.read_csv(DATA/"ch_sites.csv").query("km < 1")
    normals = pd.read_csv(DATA/"split_2013.csv").drop_duplicates("location")
    sites = sites.merge(normals[["location","normal","issue"]],on="location",validate="one_to_one")
    rows = []
    for r in sites.itertuples():
        obs = pd.read_csv(FOLDER/(r.station.lower()+".csv"),sep=";",dtype=str)
        if "mprua65d" not in obs:
            continue
        for dt in pd.to_datetime(obs.mprua65d,format="%Y%m%d",errors="coerce").dropna():
            if dt.year in (2024,2025):
                rows.append([r.location,dt.year,r.normal,int(r.issue),dt.day_of_year])
    df = pd.DataFrame(rows,columns=["location","year","normal","issue","bloom_doy"])
    print("Matched records",len(df),"already bloomed",(df.bloom_doy<df.issue).sum(),flush=True)
    df = df[df.bloom_doy>=df.issue].copy()
    df["date"] = pd.to_datetime(df.year.astype(str)+"-01-01")+pd.to_timedelta(df.issue-1,unit="D")
    links = pd.read_csv(DATA/"swiss_links.csv")
    meta = pd.read_csv(ROOT/"data/raw/swiss_daily/stations.csv",sep=";",encoding="latin1")
    meta["station"] = meta.station_abbr.str.lower()
    df = df.merge(links[["location","station"]],on="location",validate="many_to_one")
    return df.merge(meta[["station","station_coordinates_wgs84_lat","station_coordinates_wgs84_lon"]],
                    on="station",validate="many_to_one")


def fetch(item):
    date,group = item
    path = CACHE/f"{date.date()}.json"
    if path.exists():
        return
    origin = date-timedelta(days=1)
    if origin < pd.Timestamp("2024-03-14"):
        return
    group = group.drop_duplicates("station")
    params = dict(models="ecmwf_ifs",hourly="temperature_2m",forecast_days=9,
                  latitude=",".join(group.station_coordinates_wgs84_lat.round(5).astype(str)),
                  longitude=",".join(group.station_coordinates_wgs84_lon.round(5).astype(str)),
                  run=origin.strftime("%Y-%m-%dT00:00"))
    try:
        url = "https://single-runs-api.open-meteo.com/v1/forecast?"+urlencode(params)
        with urlopen(url,timeout=45) as stream:
            items = json.load(stream)
        if isinstance(items,dict):
            items = [items]
        assert len(items)==len(group)
        out = {}
        for s,data in zip(group.itertuples(),items):
            assert abs(data["latitude"]-s.station_coordinates_wgs84_lat)<.5
            assert abs(data["longitude"]-s.station_coordinates_wgs84_lon)<.5
            h = data["hourly"]
            assert pd.Timestamp(h["time"][0])==origin and data["utc_offset_seconds"]==0
            temps = np.array(h["temperature_2m"][24:24+144],dtype=float).reshape(6,24)
            if np.isfinite(temps).all():
                out[s.station] = temps.mean(axis=1).tolist()
        path.write_text(json.dumps(out))
    except (OSError,ValueError) as exc:
        print(path.name,exc,flush=True)


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    df = cases()
    print(len(df),df.date.min(),df.date.nunique(),flush=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,df.groupby("date")))
    print(len(list(CACHE.glob("*.json"))),"runs")
