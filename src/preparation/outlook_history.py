"""Optional weather preparation for training. No test season contributes observed future temperatures."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import duckdb

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.japan_forecast import temperatures,START
D = ROOT/"BloomForecast/data"
rows = []
stations = pd.read_csv(D/"japan_weather.csv").drop_duplicates("location").set_index("location").station
for r in pd.read_csv(D/"jp_seasons.csv.gz").query("year<2024").itertuples():
    index = (pd.Timestamp(r.year,1,1)-START).days+int(r.issue)-1
    rows.append([r.location,r.year,r.issue,*temperatures(stations[r.location])[index:index+14]])

weather = duckdb.read_parquet(str(ROOT/"data/raw/korea/daily_temperature_strict_v1.parquet")).project(
    "station,spring_year,date_kst,valid_hours,ta_daily_c").df()
weather["date"] = pd.to_datetime(weather.date_kst)
weather.loc[weather.valid_hours<18,"ta_daily_c"] = np.nan
daily = {(station,year):g.set_index("date").ta_daily_c for (station,year),g in
         weather.groupby(["station","spring_year"])}
sites = pd.read_csv(D/"kr_observations.csv").drop_duplicates("location").set_index("location").station
kr = pd.concat([pd.read_csv(p)[["location","year","issue"]] for p in D.glob("kr_20*.csv.gz")])
for r in kr.query("year<2023").drop_duplicates().itertuples():
    date = pd.Timestamp(r.year,1,1)+pd.Timedelta(days=r.issue-1)
    y = daily[sites[r.location],r.year].reindex(pd.date_range(date,periods=14))
    rows.append([r.location,r.year,r.issue,*y.values])
data = pd.DataFrame(rows,columns=["location","year","issue"]+[f"f{i}" for i in range(14)])
print(len(data),data.isna().sum().sum())
data.to_csv(D/"outlook_training.csv.gz",index=False,float_format="%.5f")
