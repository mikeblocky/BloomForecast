"""Optional build from the parent archive. No past predictions are read."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from downloads.get_spring import FOLDER, ROOT

DATA = Path(__file__).resolve().parents[2]/"data"
sys.path.insert(0,str(ROOT))
from scripts.benchmark_decay import reports_2026
from src.japan_forecast import temperatures, START
from src.ifs_advance import load_ifs
from src.advance_forecast import archived
from src.phenology import _coordinates


def japan():
    raw = pd.read_csv(ROOT/"data/processed/jma_paired.csv")
    obs = pd.concat([raw,reports_2026(raw)],ignore_index=True)
    normal = pd.read_csv(DATA/"later_japan.csv").drop_duplicates("location")
    obs = obs.merge(normal[["location","issue","normal"]],on="location",validate="many_to_one")
    xy = _coordinates()
    obs = obs.join(xy,on="station")
    obs[["location","year","first_doy","full_doy","lat","lon"]].to_csv(DATA/"jp_stages.csv",index=False)
    jma = archived()
    ifs = {**load_ifs(),**load_ifs(ROOT/"data/raw/ifs_2026")}
    other = []
    rows = []
    for r in obs.query("full_doy >= issue and year >= 1953").itertuples():
        date = pd.Timestamp(r.year,1,1)+pd.Timedelta(days=int(r.issue)-1)
        i = (date-START).days
        t = temperatures(r.station)
        past = t[i-150:i]
        if np.isfinite(past).mean()<.8:
            assert r.year<2021
            continue
        past = pd.Series(past).interpolate(limit_direction="both").values
        if r.year<2021:
            future = t[i:i+6]
            if not np.isfinite(future).all():
                continue
        elif r.year<=2023:
            future = jma[r.station,date.date()]
        else:
            future = ifs[r.station,date.date()][:6]
            other.append([r.location,r.year,*jma[r.station,date.date()]])
        rows.append([r.location,r.year,r.issue,r.normal,r.full_doy,*past,*future])
    df = pd.DataFrame(rows,columns=["location","year","issue","normal","bloom_doy"]+
                      [f"t{i}" for i in range(-150,6)])
    print(df.groupby("year").size().tail(8),flush=True)
    assert df.notna().all().all() and (df.year>=2024).sum()==154
    df.to_csv(DATA/"jp_seasons.csv.gz",index=False,float_format="%.5f")
    comparison = pd.DataFrame(other,columns=["location","year"]+[f"t{i}" for i in range(6)])
    assert len(comparison)==154 and comparison[comparison.year<2026].notna().all().all()
    comparison.to_csv(DATA/"jp_gsm.csv",index=False,float_format="%.5f")


def switzerland():
    meta = pd.read_csv(FOLDER/"stations.csv",encoding="latin1",sep=";")
    sites = pd.read_csv(ROOT/"data/raw/international/meteoswiss.csv")
    rows = []
    for r in sites.drop_duplicates("location").itertuples():
        km = np.hypot(111*(meta.station_coordinates_wgs84_lat-r.lat),
                      76*(meta.station_coordinates_wgs84_lon-r.long))
        i = km.idxmin()
        rows.append([r.location,r.lat,r.long,r.alt,meta.station_abbr[i],km[i]])
    links = pd.DataFrame(rows,columns=["location","lat","lon","alt","station","km"])
    links.to_csv(DATA/"ch_sites.csv",index=False)
    names = {"maesh09d":"chestnut_bud","maesh13d":"chestnut_leaf","mtusf65d":"coltsfoot",
             "manen65d":"anemone","mcora65d":"hazel","mcora13d":"hazel_leaf",
             "mlard13d":"larch","mprua60d":"cherry_start","mprua65d":"cherry_peak",
             "mprua62d":"cherry_quarter","mtaro65d":"dandelion","mbetp13d":"birch"}
    obs = pd.concat([pd.read_csv(path,sep=";",encoding="latin1",dtype=str)
                     for path in FOLDER.glob("???.csv")],ignore_index=True)
    out = pd.DataFrame(dict(station=obs.station_abbr,year=obs.reference_timestamp.str[6:10].astype(int)))
    dates = pd.to_datetime(out.year.astype(str)+"-01-01")
    for key,name in names.items():
        out[name] = (pd.to_datetime(obs[key],format="%Y%m%d",errors="coerce")-dates).dt.days+1
    assert not out.duplicated(["station","year"]).any()
    matches = sites.merge(links,on="location").query("km<1 and year>=1982").merge(out,on=["station","year"])
    for key in ["cherry_peak","cherry_quarter","cherry_start"]:
        seen = matches.dropna(subset=[key])
        print(key,len(seen),(seen[key]==seen.bloom_doy).mean())
    out.drop(columns=["cherry_peak","cherry_quarter"]).query("1982 <= year <= 2023").to_csv(
        DATA/"ch_stages.csv.gz",index=False)


if __name__=="__main__":
    switzerland()
    japan()
