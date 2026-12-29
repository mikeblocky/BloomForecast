"""Extra Swiss 2024-25 cohort. Train only through 2023 and keep the original issue rule."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from models import DATA,OUT,score
from forecast.independent import predict, FIELDS
from forecast.spring_inputs import thermal, stage_features


def collect():
    from downloads.swiss_followup import cases, CACHE
    from downloads.get_spring import ROOT,FOLDER
    links = pd.read_csv(DATA/"swiss_links.csv")
    past = pd.read_csv(DATA/"split_2013.csv").query("country=='Switzerland'").merge(
        links[["location","station"]],on="location",validate="many_to_one")
    future = cases()
    combined = pd.concat([past,future],ignore_index=True)
    values = []
    for station,g in combined.groupby("station"):
        path = ROOT/"data/raw/swiss_daily"/(station+".csv")
        obs = pd.read_csv(path,sep=";",encoding="latin1",
                          usecols=["reference_timestamp","tre200d0","tre200dx","tre200dn"])
        obs.index = pd.to_datetime(obs.reference_timestamp,format="%d.%m.%Y %H:%M")
        days = pd.date_range("1981-01-01","2025-12-31")
        temp = obs.tre200d0.fillna((obs.tre200dx+obs.tre200dn)/2).reindex(days)
        climate = temp[days.year<=2012].groupby(days[days.year<=2012].dayofyear).mean()
        for r in g.itertuples():
            date = pd.Timestamp(r.year,1,1)+pd.Timedelta(days=int(r.issue)-1)
            index = pd.date_range(date-pd.Timedelta(days=121),periods=120)
            hist = temp.reindex(index)
            ok = hist.notna().mean()>=.9
            if not ok:
                if r.year<2024:
                    continue
                raise ValueError("Incomplete new season history")
            hist = hist.interpolate(limit_direction="both").values
            if r.year<2024:
                fc = temp.reindex(pd.date_range(date,periods=6)).values
                if not np.isfinite(fc).all():
                    continue
                mode = "proxy"
            else:
                path = CACHE/f"{date.date()}.json"
                runs = json.loads(path.read_text()) if path.exists() else {}
                mode = "IFS" if station in runs else "climate"
                fc = runs.get(station,climate.reindex(range(int(r.issue),int(r.issue)+6)).values)
            values.append([r.location,r.year,r.issue,r.normal,r.bloom_doy,mode,*hist,*fc])
    new = pd.DataFrame(values,columns=["location","year","issue","normal","bloom_doy","source"]+
                       [f"t{i}" for i in range(-120,6)])
    assert len(new[new.year>2023])==98 and new.notna().all().all()
    new.to_csv(DATA/"ch_later.csv.gz",index=False,float_format="%.5f")
    print(new.groupby(["year","source"]).size().tail(6))
    # Update the separate stage file with the two new years only.
    fields = {"maesh13d":"chestnut_leaf","mtusf65d":"coltsfoot","manen65d":"anemone",
              "mcora13d":"hazel_leaf","mlard13d":"larch","mprua60d":"cherry_start",
              "mtaro65d":"dandelion","mbetp13d":"birch"}
    raw = pd.concat([pd.read_csv(p,sep=";",dtype=str) for p in FOLDER.glob("???.csv")],ignore_index=True)
    late = pd.DataFrame(dict(station=raw.station_abbr,year=raw.reference_timestamp.str[6:10].astype(int)))
    dates = pd.to_datetime(late.year.astype(str)+"-01-01")
    for k,v in fields.items():
        late[v] = (pd.to_datetime(raw[k],format="%Y%m%d",errors="coerce")-dates).dt.days+1
    late.query("2024 <= year <= 2025").to_csv(DATA/"ch_later_stages.csv",index=False)


def run():
    df = pd.read_csv(DATA/"ch_later.csv.gz").copy()
    df["offset"] = df.bloom_doy-df.normal
    df["window"] = (df.bloom_doy-df.issue).between(0,13).astype(int)
    out = df.loc[df.year>2023,FIELDS+["source"]].copy()
    designs = {"past":thermal(df,2024,0),"forecast":thermal(df,2024,6)}
    designs["forecast_stages"] = np.column_stack([designs["forecast"],stage_features(df,2024,"Switzerland")])
    # Fixed before scoring. Same penalty and site encoding across weather options.
    settings = [(key,"Ridge",500,15) for key in designs]
    rows = []
    for key,p,day in predict(df,2024,2025,designs,settings):
        name = key[0]
        out[name] = p
        out[name+"_day"] = day
        for period,g in [("2024-25",out),*out.groupby("year")]:
            rows.append(dict(period=period,model=name,n=len(g),always_yes=g.window.mean(),
                             **score(g.window,g[name],"window"),**score(g.bloom_doy,g[name+"_day"],"offset")))
    out.to_csv(OUT/"ch_later_predictions.csv",index=False)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT/"ch_later_scores.csv",index=False)
    print(scores[["period","model","n","always_yes","accuracy","f1","mae"]].round(4))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
