"""Optional download of public MeteoSwiss daily observations into the parent archive."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT/"data/raw/swiss_daily"
BASE = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/"


def fetch(name):
    assert re.fullmatch("[a-z0-9]{3}", name)
    path = CACHE/(name+".csv")
    if not path.exists():
        try:
            with urlopen(BASE+f"{name}/ogd-smn_{name}_d_historical.csv", timeout=65) as r:
                data = r.read()
            if b"tre200d0" in data[:3000]:
                path.write_bytes(data)
            else:
                print(name, data[:100], flush=True)
        except OSError as err:
            print(name, err, flush=True)


def match():
    stations = pd.read_csv(CACHE/"stations.csv", sep=";", encoding="latin1")
    stations = stations[pd.to_datetime(stations.station_data_since,dayfirst=True).dt.year<=1995]
    sites = pd.read_csv(ROOT/"data/raw/international/meteoswiss.csv").drop_duplicates("location")
    rows = []
    for r in sites.itertuples():
        km = ((111*(r.lat-stations.station_coordinates_wgs84_lat))**2 +
              (76*(r.long-stations.station_coordinates_wgs84_lon))**2)**.5
        height = r.alt - stations.station_height_masl
        distance = (km**2+(height/30)**2)**.5
        for rank, i in enumerate(distance.nsmallest(3).index):
            rows.append([r.location, rank, stations.station_abbr[i].lower(), km[i], height[i]])
    return pd.DataFrame(rows, columns=["location","rank","station","km","height_difference"])


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    if not (CACHE/"stations.csv").exists():
        with urlopen(BASE+"ogd-smn_meta_stations.csv", timeout=30) as r:
            (CACHE/"stations.csv").write_bytes(r.read())
    names = match().station.unique()
    print(len(names), "candidate stations",flush=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, names))
    print(len(list(CACHE.glob("???.csv"))),"stations downloaded")
