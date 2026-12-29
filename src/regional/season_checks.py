"""Weather-source sensitivity, paired comparisons and whole-year stability."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
from forecast.stable_dates import KEY, FIELDS, candidates, report, load_region
from models import DATA, OUT


def japan_sources():
    raw = load_region("Japan",2013)
    extra = pd.read_csv(DATA/"jp_gsm.csv").set_index(["location","year"])
    keys = pd.MultiIndex.from_frame(raw[["location","year"]])
    fields = list(extra.columns)
    aligned = extra.reindex(keys).to_numpy()
    current = raw[fields].to_numpy()
    available = np.isfinite(aligned)
    assert not available[raw.year<2024].any()
    settings = pd.read_csv(OUT/"stable_settings.csv").query("region=='Japan'")
    keep = set(settings[KEY].itertuples(index=False,name=None))
    forecasts,results = [],[]
    for weight,method in [(0,"IFS"),(.5,"Equal mix"),(1,"GSM")]:
        df = raw.copy()
        df[fields] = np.where(available,(1-weight)*current+weight*aligned,current)
        days = [d for _,d in candidates(df,"Japan",2024,2026,keep)]
        out = df.loc[df.year>=2024,FIELDS].copy()
        out["method"] = method
        out["gsm_days"] = available[df.year>=2024].sum(1)
        out["day"] = np.mean(days,axis=0)
        out["probability"] = ndtr((out.issue+13.5-out.day)/np.sqrt(settings.mse.mean()))
        forecasts.append(out)
        results.extend(report(out,"Japan",method))
    pd.concat(forecasts).to_csv(OUT/"forecast_sources.csv",index=False)
    scores = pd.DataFrame(results)
    scores.to_csv(OUT/"forecast_scores.csv",index=False)
    print(scores[["period","method","accuracy","f1","fp","fn","mae","brier"]].round(4))


def comparisons():
    standard = pd.read_csv(OUT/"stable_cases.csv").query("method=='Standard'")
    # A diagnostic bound for this ranking only. No cutoff is selected for future use.
    checks = []
    for (region,year),g in standard.groupby(["region","year"]):
        p = g.probability.to_numpy()
        truth = g.window.to_numpy()
        after = p[:,None]>np.unique(np.r_[-1,p])[None,:]
        correct = ((p>.5)==truth).sum()
        needed = int(np.floor(.85*len(g)))+1
        checks.append(dict(region=region,year=year,n=len(g),correct=correct,
                           required=needed,shortfall=max(0,needed-correct),
                           accuracy=correct/len(g),above_85=correct>=needed,
                           hindsight_max=(after==truth[:,None]).mean(0).max()))
    pd.DataFrame(checks).to_csv(OUT/"consistency.csv",index=False)
    df = standard[standard.year<=2025]
    base = pd.read_csv(OUT/"site_forecasts.csv").rename(columns={"site":"location"})
    combined = df.merge(base,on=["region","location","year"],validate="one_to_one")
    assert len(df)==len(combined)==1168
    assert (combined.issue==combined.issue_day).all() and (combined.actual_day==combined.bloom_doy).all()
    combined["new_alert"] = combined.probability_x>.5
    combined["gain"] = (combined.new_alert==combined.window).astype(int)-(combined.calendar_alert==combined.window).astype(int)
    combined["error_change"] = abs(combined.day-combined.actual_day)-abs(combined.calendar_estimated_offset-combined.offset)
    combined[["region","location","year","issue","window","calendar_alert","new_alert","gain","error_change"]].to_csv(
        OUT/"paired_seasons.csv",index=False)
    years = combined.groupby(["region","year"]).agg(n=("gain","size"),gain=("gain","sum"),error=("error_change","sum"))
    years.to_csv(OUT/"year_changes.csv")
    ch = years.loc["Switzerland"]
    draws = np.random.default_rng(42).integers(0,len(ch),size=(5000,len(ch)))
    totals = ch.to_numpy()[draws].sum(1)
    cuts = np.quantile(totals[:,1:]/totals[:,:1],[.025,.975],axis=0)
    pd.DataFrame(cuts,columns=["accuracy","mae"],index=["low","high"]).to_csv(OUT/"swiss_intervals.csv")
    print(years)


if __name__=="__main__":
    with threadpool_limits(1):
        japan_sources()
        comparisons()
