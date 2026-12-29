"""Optional JMA GSM archive refresh for a second forecast comparison."""
from pathlib import Path
import sys
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from scripts.download_jma_forecasts import get_group
from src.advance_forecast import archived


if __name__=="__main__":
    data = Path(__file__).resolve().parents[2]/"data"
    sites = pd.read_csv(ROOT/"data/raw/bloom/japan.csv").sort_values("year").drop_duplicates("location")
    keys = pd.read_csv(data/"japan_specialist.csv")[["location","station","year","issue"]]
    matches = keys.merge(sites[["location","lat","long"]],on="location",validate="many_to_one")
    latest = matches[matches.year==2026]
    groups = [group for _,group in latest.groupby(latest.issue//10)]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get_group,groups))
    forecasts = archived()
    records = []
    for r in matches.itertuples():
        date = pd.Timestamp(r.year,1,1)+pd.Timedelta(days=int(r.issue)-1)
        records.append([r.location,r.year,*forecasts[r.station,date.date()]])
    out = pd.DataFrame(records,columns=["location","year"]+[f"t{i}" for i in range(6)])
    assert len(out)==154 and out[out.year<2026].notna().all().all()
    out.to_csv(data/"jp_gsm.csv",index=False,float_format="%.5f")
