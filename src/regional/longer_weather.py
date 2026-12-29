"""Compare a nine-day IFS forecast with six days, keeping the chosen Ridge settings."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
from models import DATA,OUT
from forecast.stable_dates import candidates,load_region,report,KEY,FIELDS


def collect():
    # Uses the parent archive only during optional data preparation.
    import sys
    sys.path.insert(0,str(DATA.parents[1]))
    from src.japan_forecast import START,temperatures,RAW
    from src.ifs_advance import load_ifs
    df = load_region("Japan",2013)
    sites = pd.read_csv(DATA/"japan_weather.csv").drop_duplicates("location").set_index("location")
    runs = {**load_ifs(),**load_ifs(RAW/"ifs_2026")}
    rows = []
    for r in df.itertuples():
        code = sites.station[r.location]
        date = pd.Timestamp(r.year,1,1)+pd.Timedelta(days=int(r.issue)-1)
        if r.year<2024:
            i = (date-START).days
            future = temperatures(code)[i+6:i+9]
        else:
            future = runs[code,date.date()][6:9]
            assert np.isfinite(future).all()
        rows.append([r.location,r.year,*future])
    pd.DataFrame(rows,columns=["location","year","t6","t7","t8"]).to_csv(DATA/"jp_days7_9.csv",index=False)


def run():
    df = load_region("Japan",2013)
    extra = pd.read_csv(DATA/"jp_days7_9.csv")
    df = df.merge(extra,on=["location","year"],validate="one_to_one")
    for k in ["t6","t7","t8"]:
        means = df[df.year<2024].groupby("location")[k].mean()
        assert df.loc[df.year>=2024,k].notna().all()
        df[k] = df[k].fillna(df.location.map(means))
    settings = pd.read_csv(OUT/"stable_settings.csv").query("region=='Japan'")
    best = set(settings[KEY].itertuples(index=False,name=None))
    days = [day for _,day in candidates(df,"Japan",2024,2026,best,horizon=9)]
    out = df.loc[df.year>=2024,FIELDS].copy()
    out["day"] = np.mean(days,axis=0)
    out["probability"] = ndtr((out.issue+13.5-out.day)/np.sqrt(settings.mse.mean()))
    out.to_csv(OUT/"nine_days.csv",index=False)
    scores = pd.DataFrame(report(out,"Japan","IFS nine days"))
    scores.to_csv(OUT/"nine_scores.csv",index=False)
    print(scores[["period","accuracy","fp","fn","mae","f1","brier"]].round(4))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
