"""Compare prior short-range temperature predictions with local readings before issue."""
from downloads.get_outlook import D,CACHE,cases,kr,keys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.request import urlopen
import json
import pandas as pd
import numpy as np

def fetch(g):
    model = g.source.iloc[0]
    zone = "Asia/Tokyo" if g.location.iloc[0].startswith("Japan") else "Asia/Seoul"
    begin = g.date.min()-pd.Timedelta(days=30)
    end = g.date.max()-pd.Timedelta(days=2)
    path = CACHE/f"offset_{model}_{begin.date()}_{len(g)}_{zone.split('/')[-1]}.json"
    if not path.exists():
        params = dict(latitude=",".join(g.latitude.round(5).astype(str)),
                      longitude=",".join(g.longitude.round(5).astype(str)),models=model,
                      start_date=begin.date(),end_date=end.date(),timezone=zone,
                      hourly="temperature_2m_previous_day1")
        url = "https://previous-runs-api.open-meteo.com/v1/forecast?"+urlencode(params)
        with urlopen(url,timeout=45) as f:
            raw = json.load(f)
        path.write_text(json.dumps(raw))
    raw = json.loads(path.read_text())
    if isinstance(raw,dict):
        raw = [raw]
    assert len(raw)==len(g)
    values = []
    for (_,row),item in zip(g.iterrows(),raw):
        assert abs(item["latitude"]-row.latitude)<.6 and abs(item["longitude"]-row.longitude)<.6
        assert item["utc_offset_seconds"]==32400
        h = item["hourly"]
        i = h["time"].index((row.date-pd.Timedelta(days=30)).strftime("%Y-%m-%dT00:00"))
        daily = np.array(h["temperature_2m_previous_day1"][i:i+29*24],float).reshape(29,24).mean(1)
        measured = row[[f"t{j}" for j in range(-30,-1)]].to_numpy(float)
        good = np.isfinite(daily)
        delta = measured[good]-daily[good]
        values.append([row.location,row.year,row.issue,model,len(delta),np.clip(delta.sum()/(len(delta)+5),-3,3)])
    return values


if __name__=="__main__":
    coords = pd.read_csv(D/"jp_stages.csv").drop_duplicates("location").rename(columns={"lat":"latitude","lon":"longitude"})
    jp = pd.read_csv(D/"jp_seasons.csv.gz").query("year>=2024").merge(coords[["location","latitude","longitude"]],on="location")
    korea = kr[kr.year>=2023].merge(pd.read_csv(D/"kr_2023.csv.gz"),on=keys)
    jobs = []
    for df in [korea,jp]:
        df = df.copy()
        df["date"] = pd.to_datetime(df.year.astype(str)+"-01-01")+pd.to_timedelta(df.issue-1,unit="D")
        df["source"] = np.where(df.date<pd.Timestamp("2024-03-15"),"jma_gsm","ecmwf_ifs")
        for _,g in df.sort_values("date").groupby(["year","source"]):
            jobs.extend(g.iloc[i:i+12] for i in range(0,len(g),12))
    with ThreadPoolExecutor(3) as pool:
        rows = [r for part in pool.map(fetch,jobs) for r in part]
    out = pd.DataFrame(rows,columns=keys+["source","n","degrees"])
    print(out.groupby([out.location.str.split("/").str[0],"year"])[["n","degrees"]].mean())
    out.to_csv(D/"station_offsets.csv",index=False)
