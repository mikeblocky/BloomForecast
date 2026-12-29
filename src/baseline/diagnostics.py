"""Coverage, accuracy, calibration, uncertainty and Japan's matched replay."""
import numpy as np
import pandas as pd
from models import DATA, OUT, score, load


def summarize():
    df = pd.read_csv(OUT / "annual_predictions.csv")
    fixed = pd.read_csv(OUT / "predictions.csv")
    df = df.merge(fixed[["location","year","Prior Logistic"]],on=["location","year"],
                  validate="one_to_one",how="left")
    assert len(df)==len(fixed) and df["Prior Logistic"].notna().all()
    df["old"] = df["Prior Logistic"]
    df["correct"] = (df.prior_window > .5) == df.window
    df["old_correct"] = (df.old > .5) == df.window
    df["confidence"] = np.maximum(df.prior_window,1-df.prior_window)
    rows, coverage, reliability = [], [], []
    rng = np.random.default_rng(42)
    for country, group in [("All",df), *df.groupby("country")]:
        stats = group.groupby("year").agg(n=("window","size"),hits=("correct","sum"),
                                           old=("old_correct","sum")).to_numpy()
        index = rng.integers(len(stats),size=(5000,len(stats)))
        n, hits, old = stats[index].sum(axis=1).T
        low, high = np.quantile(hits/n,[.025,.975])
        dlow, dhigh = np.quantile((hits-old)/n,[.025,.975])
        result = score(group.window,group.prior_window,"window")
        date = score(group.offset,group.prior_offset,"offset")
        timing = score(group.timing,group.prior_timing,"timing")
        rows.append(dict(region=country,n=len(group),always_yes=group.window.mean(),
                         low=low,high=high,delta_low=dlow,delta_high=dhigh,
                         timing_accuracy=timing["accuracy"],timing_f1=timing["f1"],**result,**date))
        for limit in [.5,.6,.7,.75,.8,.85,.9,.95]:
            part = group[group.confidence >= limit]
            coverage.append(dict(region=country,limit=limit,answered=len(part),
                                 review=len(group)-len(part),coverage=len(part)/len(group),
                                 accuracy=part.correct.mean(),yes=(part.prior_window>.5).sum(),
                                 no=(part.prior_window<=.5).sum(),always_yes=part.window.mean()))
        for label, probs in [("Annual logistic",group.prior_window),
                             ("XGBoost",group.XGBoost_window)]:
            bins = pd.cut(probs,np.linspace(0,1,11),include_lowest=True)
            for interval, block in group.assign(p=probs).groupby(bins,observed=True):
                reliability.append(dict(region=country,family=label,bin=str(interval),n=len(block),
                                        predicted=block.p.mean(),observed=block.window.mean()))
    df.groupby("year").agg(n=("window","size"),observed=("window","mean"),
                            predicted=("prior_window","mean"),accuracy=("correct","mean"),
                            prior_accuracy=("old_correct","mean")).to_csv(OUT/"years.csv")
    for name, records in [("overview",rows),("coverage",coverage),("calibration",reliability)]:
        pd.DataFrame(records).to_csv(OUT/f"{name}.csv",index=False)
    return pd.DataFrame(rows)


def weather_check():
    weather = pd.read_csv(DATA/"japan_weather.csv")
    actual = pd.read_csv(DATA/"later_japan.csv")
    df = weather.merge(actual,on=["location","year","issue"],validate="one_to_one")
    assert len(df)==len(weather)==len(actual)==104
    assert (df.actual==df.bloom_doy).all()
    rows=[]
    for name, group in [("Combined",df), *df.groupby("year")]:
        for horizon in [0,6,9]:
            day = group[f"days{horizon}"]
            inside = (day < group.issue + 14).astype(int)
            binary = score(group.window,inside,"window")
            # Rounded dates imply hard labels. Avoid interpreting them as probabilities.
            rows.append(dict(period=name,horizon=horizon,n=len(group),
                             **{k:binary[k] for k in ["accuracy","f1","tp","tn","fp","fn"]},
                             **score(group.actual,day,"offset")))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"weather_check.csv",index=False)
    return result


if __name__=="__main__":
    print(summarize().round(4).to_string(index=False))
    print(weather_check().round(4).to_string(index=False))
