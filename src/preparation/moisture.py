"""Rebuild optional pre-issue moisture summaries from cached NASA POWER files."""
from functools import lru_cache
import numpy as np
import pandas as pd
from preparation.prepare import RAW, DATA

START = pd.Timestamp("1981-10-01")


@lru_cache(None)
def daily(location):
    name = location.replace("/", "__").replace(" ", "_") + ".csv"
    path = RAW / "power_extra" / name
    if not path.exists():
        return None
    weather = pd.read_csv(path)
    dates = pd.date_range(START,periods=len(weather))
    assert (weather.YEAR == dates.year).all() and (weather.DOY == dates.day_of_year).all()
    return weather[["PRECTOTCORR","RH2M","ALLSKY_SFC_SW_DWN"]].replace(-999,np.nan).to_numpy()


def summarize(site, year, issue):
    weather = daily(site)
    stop = (pd.Timestamp(year,1,1)-START).days + issue - 1
    if weather is None or stop > len(weather):
        return {}
    out = {}
    for n in [7, 30, 60]:
        rain, rh, sun = weather[stop-n:stop].T
        out[f"rain{n}"] = np.log1p(rain.mean())
        out[f"rh{n}"] = rh.mean()
        out[f"sun{n}"] = sun.mean()
    return out


if __name__ == "__main__":
    for start in [1995,2001,2007,2013]:
        df = pd.read_csv(DATA/f"split_{start}.csv")
        rows = [dict(location=r.location,year=r.year,**summarize(r.location,r.year,r.issue))
                for r in df.itertuples()]
        pd.DataFrame(rows).to_csv(DATA/f"moisture_{start}.csv",index=False,float_format="%.6f")
