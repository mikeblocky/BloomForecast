"""Compare decisions on identical sites and years. No tuning takes place here."""
import numpy as np
import pandas as pd
from models import DATA, OUT, score

KEY = ["location","year"]


def japan():
    df = pd.read_csv(DATA/"japan_specialist.csv")
    assert not df.duplicated(KEY).any()
    last = df[["station","year"]].copy()
    last["year"] += 1
    last["prior_error"] = df.actual - df.decay_6
    df = df.merge(last,on=["station","year"],how="left",validate="one_to_one")
    assert df.prior_error.isna().equals(df.year==2024)
    df["window"] = (df.actual-df.issue).between(0,13).astype(int)
    df["base_day"] = np.floor(df.decay_6+.5)
    # No adjustment in 2024. Later updates use the preceding season only.
    df["update_day"] = np.maximum(df.issue,np.floor(df.decay_6+df.prior_error.fillna(0)+.5))
    sensitivity = []
    for weight in [0,.1,.2,.25,1/3,.5,1]:
        for year,g in df.groupby("year"):
            day = np.maximum(g.issue, np.floor(g.decay_6 + weight*g.prior_error.fillna(0)+.5))
            correct = ((day<g.issue+14)==g.window).sum()
            sensitivity.append(dict(year=year,weight=weight,correct=correct,n=len(g),
                                    accuracy=correct/len(g),mae=abs(day-g.actual).mean()))
    pd.DataFrame(sensitivity).to_csv(OUT/"japan_weights.csv",index=False)
    df.to_csv(OUT/"japan_update.csv", index=False)
    return df


def results():
    rows, annual, pairs = [], [], []
    def add(region,period,model,df,alert,day):
        out = df[KEY+["issue","actual","window"]].copy()
        out["model"] = model
        out["region"] = region
        out["period"] = period
        out["alert"] = np.asarray(alert,dtype=int)
        out["day"] = np.asarray(day)
        out["correct"] = out.alert==out.window
        assert not out.isna().any().any()
        pairs.append(out)
        for label,g in [("total",out),*out.groupby("year")]:
            stats = score(g.window,g.alert,"window")
            row = dict(region=region,period=period,model=model,n=len(g),correct=g.correct.sum(),
                       **{k:stats[k] for k in ["accuracy","precision","recall","f1","tp","fp","tn","fn"]},
                       **score(g.actual,g.day,"offset"))
            if label=="total":
                rows.append(row)
            else:
                annual.append(dict(year=label,**row))

    old = pd.read_csv(OUT/"site_forecasts.csv").rename(columns={"site":"location"})
    def matched(df):
        ref = old.set_index(KEY).loc[pd.MultiIndex.from_frame(df[KEY])].reset_index()
        assert len(ref)==len(df)
        for a,b in [("actual_day","actual"),("issue_day","issue"),("in_window","window")]:
            np.testing.assert_array_equal(ref[a],df[b])
        return ref

    swiss = pd.read_csv(OUT/"swiss_date_predictions.csv").rename(columns={"bloom_doy":"actual"})
    assert len(swiss)==1064
    ref = matched(swiss)
    def ch(model,alert,day):
        add("Switzerland","2013-23",model,swiss,alert,day)
    ch("Calendar",ref.calendar_alert,ref.normal_day+ref.calendar_estimated_offset)
    for file,name in [("swiss_weather_predictions","Station logistic"),("site_predictions","Local correction")]:
        trial = pd.read_csv(OUT/(file+".csv")).set_index(KEY).loc[pd.MultiIndex.from_frame(swiss[KEY])]
        ch(name,trial.accuracy>.5,swiss.normal+trial.date.to_numpy())
    for field,name in [("alert_day","Grid + station"),("grid_day","Grid only"),("mae_day","Date priority")]:
        ch(name,swiss[field]<swiss.issue+13.5,swiss[field])

    df = japan()
    for period,block in [("2024-25",df[df.year<2026]),("2026",df[df.year==2026])]:
        if period=="2024-25":
            ref = matched(block)
            assert len(block)==104
            add("Japan",period,"Calendar",block,ref.calendar_alert,ref.normal_day+ref.calendar_estimated_offset)
            add("Japan",period,"Original",block,ref.alert,ref.normal_day+ref.estimated_offset)
            simple = pd.read_csv(OUT/"japan_weather_predictions.csv").set_index(KEY)
            simple = simple.loc[pd.MultiIndex.from_frame(block[KEY])]
            add("Japan",period,"Weather only",block,simple.accuracy_p>.5,simple.normal+simple.date_offset)
        for field,name in [("base_day","IFS six days"),("update_day","Prior-year update")]:
            add("Japan",period,name,block,block[field]<block.issue+14,block[field])
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"regional_scores.csv",index=False)
    pd.DataFrame(annual).to_csv(OUT/"regional_years.csv",index=False)
    decisions = pd.concat(pairs,ignore_index=True)
    decisions.to_csv(OUT/"regional_cases.csv",index=False)
    sw = decisions[decisions.region=="Switzerland"]
    counts = sw.groupby(["year","model"]).correct.sum().unstack()
    n = sw.groupby("year").location.nunique().values
    draws = np.random.default_rng(42).integers(0,len(n),size=(5000,len(n)))
    changes = []
    for model in counts:
        diff = (counts[model]-counts.Calendar).values
        sample = diff[draws].sum(1)/n[draws].sum(1)
        low,high = np.quantile(sample,[.025,.975])
        changes.append(dict(model=model,gain=diff.sum(),change=diff.sum()/n.sum(),low=low,high=high))
    pd.DataFrame(changes).to_csv(OUT/"swiss_changes.csv",index=False)
    return summary


if __name__=="__main__":
    print(results()[["period","model","n","correct","accuracy","f1","fp","fn","mae","rmse"]]
          .round(4).to_string(index=False))
