"""Optional source preparation. The offline study already contains the prepared files."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import md5
import duckdb
import pandas as pd
from models import DATA, OUT

folder = DATA.parents[1]/"data/raw/korea"
archive = folder/"Prunus.zip"
assert md5(archive.read_bytes()).hexdigest()=="7a576fb936381611cf5735feaf8185de"
with ZipFile(archive) as z:
    def member(name):
        return next(n for n in z.namelist() if n.endswith("/"+name))
    sites = pd.read_csv(z.open(member("stations_23.csv")))
    obs = pd.read_csv(z.open(member("phenology_2000_2026.csv"))).merge(sites,on="station")
    (DATA/"KOGL-Type-1-NOTICE.md").write_bytes(z.read(member("LICENSES/KOGL-Type-1-NOTICE.md")))
    parts = []
    for name in ["daily_temperature_strict_v1.parquet","observed_daily_inputs.parquet"]:
        path = folder/name
        path.write_bytes(z.read(member(name)))
        parts.append(duckdb.read_parquet(str(path)).project(
            "station,spring_year,date_kst,valid_hours,ta_daily_c").df())

obs["location"] = "South Korea/"+obs.station_name_en
obs["year"] = obs.spring_year
obs["bloom_doy"] = pd.to_datetime(obs.blooming).dt.day_of_year
obs["bud"] = pd.to_datetime(obs.germination).dt.day_of_year
cols = ["location","station","year","latitude","longitude","germination","blooming","full_bloom","bloom_doy"]
obs[cols].to_csv(DATA/"kr_observations.csv",index=False)
old = pd.read_csv(folder.parent/"international/south_korea.csv")
audit = obs[cols].merge(old[["location","year","bloom_date"]],on=["location","year"],validate="1:1")
(OUT/"seasons").mkdir(exist_ok=True)
audit.to_csv(OUT/"seasons/kr_overlap.csv",index=False)

temp = pd.concat(parts,ignore_index=True)
temp["date"] = pd.to_datetime(temp.date_kst)
temp.loc[temp.valid_hours<18,"ta_daily_c"] = float("nan")
series = {(station,year):g.set_index("date").ta_daily_c
          for (station,year),g in temp.groupby(["station","spring_year"])}
log,proxy = [],[]
for start,end in [(2010,2013),(2014,2017),(2018,2022),(2023,2026)]:
    history = obs[obs.year<start].groupby("location").bloom_doy
    normals = history.median().where(history.count()>=6)
    rows = []
    for r in obs[obs.year<=end].itertuples():
        reason = "included"
        normal = normals.get(r.location)
        daily = series.get((r.station,r.year))
        if pd.isna(normal):
            reason = "short history"
        elif pd.isna(r.bloom_doy):
            reason = "missing outcome"
        elif r.bloom_doy<round(normal)-14:
            reason = "already open"
        elif daily is None:
            reason = "no weather series"
        else:
            issue = round(normal)-14
            last = pd.Timestamp(r.year,1,1)+pd.Timedelta(days=issue-2)
            w = daily.reindex(pd.date_range(end=last,periods=120))
            if w.isna().sum()>12:
                reason = "insufficient days"
            else:
                age = issue-r.bud if 0<r.bud<=issue-2 else 0
                rows.append([r.location,r.year,issue,normal,r.bloom_doy,age,w.isna().sum(),
                             *w.interpolate(limit_direction="both").values])
                if start==2023 and r.year<start:
                    future = daily.reindex(pd.date_range(last,periods=10)[1:])
                    if future.notna().all():
                        proxy.append([r.location,r.year,issue,*future.values])
        log.append([start,r.location,r.year,r.year>=start,reason])
    panel = pd.DataFrame(rows,columns=["location","year","issue","normal","bloom_doy","bud_age","filled"]
                         +[f"t{i}" for i in range(-120,0)])
    assert panel.notna().all().all()
    panel.to_csv(DATA/f"kr_{start}.csv.gz",index=False,float_format="%.5f")
audit = pd.DataFrame(log,columns=["start","location","year","evaluation","reason"])
audit.to_csv(OUT/"seasons/kr_coverage.csv",index=False)
print(audit[audit.evaluation].groupby(["start","reason"]).size())
pd.DataFrame(proxy,columns=["location","year","issue"]+[f"t{i}" for i in range(9)]).to_csv(
    DATA/"kr_proxy.csv",index=False)
