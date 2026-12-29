"""Optional public observations of spring stages. Source: MeteoSwiss."""
import csv
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT/"data/raw/swiss_spring"
BASE = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-phenology/"


def fetch(code):
    assert re.fullmatch("[a-z0-9]{3}", code)
    out = FOLDER/(code+".csv")
    if not out.exists():
        try:
            with urlopen(BASE+f"{code}/ogd-phenology_{code}_y.csv",timeout=40) as response:
                data = response.read()
            if b";" in data[:300]:
                out.write_bytes(data)
        except OSError as error:
            print(code,error,flush=True)


if __name__=="__main__":
    FOLDER.mkdir(exist_ok=True)
    for key in ["stations","parameters"]:
        if not (FOLDER/(key+".csv")).exists():
            with urlopen(BASE+f"ogd-phenology_meta_{key}.csv",timeout=30) as response:
                (FOLDER/(key+".csv")).write_bytes(response.read())
    with (FOLDER/"stations.csv").open(encoding="latin1") as f:
        codes = [row["station_abbr"].lower() for row in csv.DictReader(f,delimiter=";")]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,codes))
    print("Files",len(list(FOLDER.glob("???.csv"))),"of",len(codes))
