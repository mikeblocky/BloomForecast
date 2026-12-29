"""Optional refresh for the 52 Japanese sites. Data for 2024 and 2025 only."""
import io
import time
from urllib.parse import urlencode
from urllib.request import urlopen
import pandas as pd
import numpy as np
from preparation.prepare import DATA, RAW, summarize

URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def fetch(lat, lon):
    params = dict(parameters="T2M,T2M_MAX,T2M_MIN", community="AG", latitude=round(lat,4),
                  longitude=round(lon,4), start="20231001", end="20250531",
                  format="CSV", header="false")
    for attempt in range(3):
        try:
            with urlopen(URL + "?" + urlencode(params), timeout=40) as response:
                data = pd.read_csv(io.BytesIO(response.read()))
            dates = pd.date_range("2023-10-01","2025-05-31")
            assert np.array_equal(data.YEAR,dates.year) and np.array_equal(data.DOY,dates.day_of_year)
            return data.set_axis(dates)
        except Exception as err:
            print(str(err)[:100], flush=True)
            if attempt == 2:
                raise
            time.sleep(3)


def refresh():
    sites = pd.read_csv(RAW / "bloom/japan.csv").query("year >= 1982").drop_duplicates("location")
    later = pd.read_csv(DATA / "later_japan.csv").merge(sites[["location","lat","long"]],
                                                       on="location",validate="many_to_one")
    assert len(later) == 104
    path = DATA / "power_later.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    for site, group in later.groupby("location"):
        if site in [r["location"] for r in rows]:
            continue
        df = fetch(group.lat.iloc[0], group.long.iloc[0])
        for r in group.itertuples():
            end = pd.Timestamp(r.year,1,1) + pd.Timedelta(days=int(r.issue)-1)
            part = df[df.index < end].tail(120)
            assert part.index[-1] == end - pd.Timedelta(days=1)
            window = part[["T2M","T2M_MAX","T2M_MIN"]].replace(-999,np.nan).to_numpy()
            rows.append(dict(location=site,year=r.year,**summarize(window)))
        pd.DataFrame(rows).to_csv(path,index=False,float_format="%.7f")
        print(len(rows), site, flush=True)
        time.sleep(1)


if __name__ == "__main__":
    refresh()
