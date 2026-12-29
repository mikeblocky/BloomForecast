"""Optional archive refresh for forecast temperatures used in the outlook comparison."""
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.request import urlopen
from pathlib import Path
import time
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT.parent/"data/raw/outlook"
CACHE.mkdir(exist_ok=True)
D = ROOT/"data"
cases = pd.read_csv(ROOT/"results/seasons/season_cases.csv").query("method=='Seasonal'")
keys = ["location","year","issue"]
kr = pd.read_csv(D/"kr_2023.csv.gz")[keys].query("year>=2018").merge(
    pd.read_csv(D/"kr_observations.csv")[["location","year","latitude","longitude"]],on=["location","year"])
ch = cases.query("region=='Switzerland' and year>=2018")[keys].merge(
    pd.read_csv(D/"ch_sites.csv")[["location","lat","lon"]],on="location").rename(columns={"lat":"latitude","lon":"longitude"})


def fetch(task):
    code,model,g = task
    start = g.date.min()
    path = CACHE/f"{code}_{model}_{start.date()}_{len(g)}.json"
    if path.exists():
        return json.loads(path.read_text())
    params = dict(models=model,latitude=",".join(g.latitude.round(5).astype(str)),
                  longitude=",".join(g.longitude.round(5).astype(str)))
    if model=="ecmwf_ifs":
        url = "https://single-runs-api.open-meteo.com/v1/forecast?"
        params.update(hourly="temperature_2m",forecast_days=15,
                      run=(start-pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00"))
    else:
        url = "https://previous-runs-api.open-meteo.com/v1/forecast?"
        params.update(hourly=",".join(f"temperature_2m_previous_day{i}" for i in range(2,8)),
                      timezone="Asia/Seoul" if code=="kr" else "GMT",
                      start_date=start.date(),end_date=(g.date.max()+pd.Timedelta(days=5)).date())
    for attempt in range(3):
        try:
            with urlopen(url+urlencode(params),timeout=35) as response:
                items = json.load(response)
            break
        except OSError as exc:
            if attempt==2:
                print(path.name,exc,flush=True)
                return []
            time.sleep(2+attempt)
    if isinstance(items,dict):
        items = [items]
    assert len(items)==len(g)
    rows = []
    for r,item in zip(g.itertuples(),items):
        assert abs(item["latitude"]-r.latitude)<.6 and abs(item["longitude"]-r.longitude)<.6
        h = item["hourly"]
        if model=="ecmwf_ifs":
            assert item["utc_offset_seconds"]==0
            assert pd.Timestamp(h["time"][0])+pd.Timedelta(days=1)==r.date
            assert pd.Timestamp(h["time"][15])+pd.Timedelta(hours=9)==r.date
            t = np.array(h["temperature_2m"][15:351],float).reshape(14,24)
        else:
            assert item["utc_offset_seconds"]==(32400 if code=="kr" else 0)
            i = h["time"].index(r.date.strftime("%Y-%m-%dT00:00"))
            t = np.array([h[f"temperature_2m_previous_day{j+2}"][i+24*j:i+24*j+24]
                          for j in range(6)],float)
        valid = np.isfinite(t).all(axis=1)
        n = int(np.cumprod(valid).sum())
        if n>=3:
            rows.append([r.location,r.year,r.issue,model,n,*t[:n].mean(axis=1)])
    path.write_text(json.dumps(rows))
    return rows


if __name__=="__main__":
    jobs = []
    for code,g in [("kr",kr),("ch",ch)]:
        g["date"] = pd.to_datetime(g.year.astype(str)+"-01-01")+pd.to_timedelta(g.issue-1,unit="D")
        if code=="kr":
            jobs.extend((code,"ecmwf_ifs",v) for _,v in g[g.year>=2025].groupby("date"))
        for _,group in g.sort_values("date").groupby("year"):
            jobs.extend((code,"jma_gsm",group.iloc[i:i+15]) for i in range(0,len(group),15))
    with ThreadPoolExecutor(3) as pool:
        rows = [r for batch in pool.map(fetch,jobs) for r in batch]
    # The archived Japanese runs have a 14-day horizon in 2025 and 2026.
    jp = pd.read_csv(D/"japan_weather.csv").drop_duplicates("location").set_index("location").station
    lookup = {}
    for folder in ["ifs_forecasts","ifs_2026"]:
        for f in (CACHE.parent/folder).glob("*.json"):
            for r in json.loads(f.read_text()):
                issue = pd.Timestamp(r["issue_jst"])
                assert pd.Timestamp(r["run_utc"])+pd.Timedelta(hours=24)==issue
                lookup[r["station"],issue] = r["temp"]
    for r in cases.query("region=='Japan' and year>=2025").itertuples():
        issue = pd.Timestamp(r.year,1,1)+pd.Timedelta(days=r.issue-1)
        t = np.array(lookup[jp[r.location],issue],float).reshape(14,24)
        assert np.isfinite(t).all()
        rows.append([r.location,r.year,r.issue,"ecmwf_ifs",14,*t.mean(axis=1)])
    rows = [r+[np.nan]*(19-len(r)) for r in rows]
    out = pd.DataFrame(rows,columns=keys+["model","days"]+[f"f{i}" for i in range(14)])
    assert not out.duplicated(keys+["model"]).any()
    print(out.groupby([out.location.str.split("/").str[0],"model","year"]).days.agg(["size","mean"]))
    out.to_csv(D/"outlook.csv",index=False,float_format="%.5f")
