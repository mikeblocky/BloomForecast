"""Optional preparation using original archives. The ready-to-use extracts are included."""
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from preparation.prepare import DATA, RAW, ROOT, temperatures
from preparation.station import station, START
from downloads.get_swiss import CACHE, match


def japan():
    # Continuous predictions from the separate DecayRidge replay in the parent archive.
    scores = pd.read_csv(ROOT.parent/"reports/roc_scores.csv")
    keep = ["station","year","issue","actual"]
    rounded = pd.read_csv(ROOT.parent/"reports/ifs_mix_predictions.csv")
    cases = scores.merge(rounded[keep+["decay_6"]],on=keep,validate="one_to_one",suffixes=("","_rounded"))
    assert len(cases)==154
    assert (np.floor(cases.decay_6+.5)==cases.decay_6_rounded).all()
    sites = pd.read_csv(DATA/"japan_weather.csv")[["location","station"]].drop_duplicates()
    cases = cases.merge(sites,on="station",validate="many_to_one")
    assert len(cases)==154
    cases[["location",*keep,"decay_6"]].to_csv(DATA/"japan_specialist.csv",index=False)
    runs = {}
    for path in sorted((RAW/"ifs_forecasts").glob("*.json")):
        for record in json.loads(path.read_text()):
            issue = pd.Timestamp(record["issue_jst"])
            run = pd.Timestamp(record["run_utc"])
            assert run + pd.Timedelta(hours=15) == issue - pd.Timedelta(hours=9)
            values = np.array(record["temp"][:216], dtype=float)
            if len(values)==216:
                runs[record["station"], issue] = values.reshape(9,24).mean(1)
    archive = pd.read_csv(ROOT.parent/"data/processed/jma_paired.csv")
    sites = pd.read_csv(DATA/"later_japan.csv")[["location","issue","normal"]].drop_duplicates()
    obs = archive.merge(sites,on="location",validate="many_to_one")
    obs = obs.query("1982 <= year <= 2025 and full_doy >= issue")
    rows = []
    for r in obs.itertuples():
        date = pd.Timestamp(r.year,1,1) + pd.Timedelta(days=r.issue-1)
        end = (date-START).days
        temps = station(r.station)[:,0]
        past = temps[end-150:end]
        if r.year<2024:
            future = temps[end:end+9]
        else:
            future = runs[r.station,date]
        if np.isfinite(past).mean()<.8 or not np.isfinite(future).all():
            assert r.year < 2024
            continue
        past = pd.Series(past).interpolate(limit_direction="both").to_numpy()
        rows.append([r.location,r.year,r.issue,r.normal,r.full_doy,*past,*future])
    out = pd.DataFrame(rows,columns=["location","year","issue","normal","bloom_doy"]+
                       [f"t{i}" for i in range(-150,9)])
    assert (out.year>=2024).sum()==104 and not out.isna().any().any()
    out.to_csv(DATA/"japan_daily.csv.gz", index=False, float_format="%.5f")
    print("Japan",out.shape,flush=True)


@lru_cache(None)
def daily(code):
    df = pd.read_csv(CACHE/(code+".csv"),sep=";",encoding="latin1",
                     usecols=["reference_timestamp","tre200d0","tre200dx","tre200dn"])
    df.index = pd.to_datetime(df.reference_timestamp,format="%d.%m.%Y %H:%M")
    t = df.tre200d0.fillna((df.tre200dx+df.tre200dn)/2)
    return t.reindex(pd.date_range(START,"2023-12-31")).to_numpy()


def swiss():
    candidates = match()
    candidates = candidates[candidates.station.map(lambda s:(CACHE/(s+".csv")).exists())]
    dates = pd.date_range(START,"2023-12-31")
    samples = []
    links = []
    for site, group in candidates.groupby("location"):
        # Prefer nearby stations with complete temperatures in the initial training period.
        completeness = {c:np.isfinite(daily(c)[dates.year<1995]).mean() for c in group.station}
        group = group.assign(coverage=group.station.map(completeness))
        picks = group.sort_values(["coverage","rank"],ascending=[False,True])
        good = group[group.coverage>=.9]
        link = (good if len(good) else picks).iloc[0]
        links.append(link)
        samples.append(daily(link.station))
    links = pd.DataFrame(links).reset_index(drop=True)
    links.to_csv(DATA/"swiss_links.csv",index=False,float_format="%.4f")
    temps = dict(zip(links.location,samples))
    for start in [1995,2001,2007,2013]:
        df = pd.read_csv(DATA/f"split_{start}.csv").query("country=='Switzerland'")
        out = []
        for r in df.itertuples():
            end = (pd.Timestamp(r.year,1,1)-START).days + int(r.issue) - 1
            # The extra one-day lag avoids incomplete daily station totals.
            t = temps[r.location][end-121:end-1]
            usable = np.isfinite(t).mean()>=.9
            if not usable:
                t = temperatures(r.location)[end-121:end-1,0]
            if not np.isfinite(t).all():
                t = pd.Series(t).interpolate(limit_direction="both").to_numpy()
            out.append([r.location,r.year,r.issue,int(usable),*t])
        result = pd.DataFrame(out,columns=["location","year","issue","station_used"]+
                              [f"t{i}" for i in range(-121,-1)])
        assert np.isfinite(result.iloc[:,4:]).all().all()
        result.to_csv(DATA/f"swiss_{start}.csv.gz",index=False,float_format="%.4f")
        print(start,result.shape,result.station_used.mean(),flush=True)


if __name__=="__main__":
    japan()
    swiss()
