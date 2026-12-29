"""Optional download. Compare earlier IFS forecasts with stations in the same spring."""
from downloads.get_outlook import D,CACHE,kr
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from urllib.parse import urlencode
import numpy as np
import pandas as pd
import json
import time


def fetch(job):
    run,g = job
    path = CACHE/f"past_ifs_{run.date()}_{g.index[0]}_{len(g)}.json"
    if not path.exists():
        params = dict(models="ecmwf_ifs",hourly="temperature_2m",forecast_days=7,
                      run=run.strftime("%Y-%m-%dT00:00"),latitude=",".join(g.latitude.round(5).astype(str)),
                      longitude=",".join(g.longitude.round(5).astype(str)))
        for i in range(3):
            try:
                with urlopen("https://single-runs-api.open-meteo.com/v1/forecast?"+urlencode(params),timeout=35) as f:
                    data = json.load(f)
                path.write_text(json.dumps(data))
                break
            except OSError:
                time.sleep(3)
        if not path.exists():
            print("No run",run,flush=True)
            return []
    data = json.loads(path.read_text())
    if isinstance(data,dict):
        data = [data]
    assert len(g)==len(data)
    rows = []
    for (_,r),item in zip(g.iterrows(),data):
        assert abs(item["latitude"]-r.latitude)<.6 and abs(item["longitude"]-r.longitude)<.6
        h = item["hourly"]
        assert pd.Timestamp(h["time"][0])==run and item["utc_offset_seconds"]==0
        temp = np.asarray(h["temperature_2m"][15:135],float).reshape(5,24).mean(1)
        for j,v in enumerate(temp):
            d = run+pd.Timedelta(days=j+1)
            lag = (r.date-d).days
            if np.isfinite(v) and 2<=lag<=30:
                rows.append([r.location,r.year,r.issue,run.date(),d.date(),lag,v,r[f"t{-lag}"]])
    return rows


if __name__=="__main__":
    sites = pd.read_csv(D/"jp_stages.csv").drop_duplicates("location").rename(columns={"lat":"latitude","lon":"longitude"})
    jp = pd.read_csv(D/"jp_seasons.csv.gz").merge(sites[["location","latitude","longitude"]],on="location")
    korea = kr.merge(pd.read_csv(D/"kr_2023.csv.gz"),on=["location","year","issue"])
    data = pd.concat([jp,korea],ignore_index=True).query("year>=2024").copy()
    data["date"] = pd.to_datetime(data.year.astype(str)+"-01-01")+pd.to_timedelta(data.issue-1,unit="D")
    jobs = []
    for (year,bucket),part in data.groupby(["year",data.issue//15]):
        anchor = part.date.min()
        for distance in [7,12,17]:
            run = anchor-pd.Timedelta(days=distance)
            if run>=pd.Timestamp("2024-03-14"):
                jobs.extend((run,part.iloc[i:i+22]) for i in range(0,len(part),22))
    with ThreadPoolExecutor(3) as pool:
        rows = [r for group in pool.map(fetch,jobs) for r in group]
    x = pd.DataFrame(rows,columns=["location","year","issue","run","valid","lag","forecast","observed"])
    print(x.assign(error=x.observed-x.forecast).groupby([x.location.str.split("/").str[0],"year"]).error.agg(["mean","size"]))
    x.to_csv(D/"prior_ifs.csv.gz",index=False)
