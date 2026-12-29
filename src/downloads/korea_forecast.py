"""Optional Korean forecast archive. Use IFS issued at 00 UTC on the preceding day."""
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.request import urlopen
import json
import numpy as np
import pandas as pd
from models import DATA

folder = DATA.parents[1]/"data/raw/korea"
cache = folder/"ifs"
cache.mkdir(exist_ok=True)
obs = pd.read_csv(DATA/"kr_observations.csv")
df = pd.read_csv(DATA/"kr_2023.csv.gz").merge(obs[["location","year","latitude","longitude"]],
                                             on=["location","year"],validate="1:1").copy()
df["date"] = pd.to_datetime(df.year.astype(str)+"-01-01")+pd.to_timedelta(df.issue-1,unit="D")


def fetch(group):
    date,g = group
    run = date-pd.Timedelta(days=1)
    path = cache/f"{date.date()}.json"
    if path.exists() or run<pd.Timestamp("2024-03-14"):
        return
    params = dict(models="ecmwf_ifs",hourly="temperature_2m",forecast_days=11,
                  latitude=",".join(g.latitude.round(5).astype(str)),
                  longitude=",".join(g.longitude.round(5).astype(str)),run=run.strftime("%Y-%m-%dT00:00"))
    try:
        with urlopen("https://single-runs-api.open-meteo.com/v1/forecast?"+urlencode(params),timeout=25) as f:
            raw = json.load(f)
        if isinstance(raw,dict):
            raw = [raw]
        assert len(raw)==len(g)
        rows = []
        for r,item in zip(g.itertuples(),raw):
            assert abs(r.latitude-item["latitude"])<.5 and abs(r.longitude-item["longitude"])<.5
            h = item["hourly"]
            assert pd.Timestamp(h["time"][0])==run and item["utc_offset_seconds"]==0
            assert pd.Timestamp(h["time"][15])+pd.Timedelta(hours=9)==date
            t = np.asarray(h["temperature_2m"][15:231],float).reshape(9,24)
            if np.isfinite(t).all():
                rows.append([r.location,r.year,r.issue,str(run.date()),*t.mean(axis=1)])
        path.write_text(json.dumps(rows))
    except (OSError,ValueError) as exc:
        print(path,exc,flush=True)


if __name__=="__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,df[df.year>=2024].groupby("date")))
    rows = [r for f in sorted(cache.glob("*.json")) for r in json.loads(f.read_text())]
    future = pd.DataFrame(rows,columns=["location","year","issue","run_utc"]+[f"t{i}" for i in range(9)])
    print(future.groupby("year").size())
    if len(future):
        future.to_csv(DATA/"kr_ifs.csv",index=False)
