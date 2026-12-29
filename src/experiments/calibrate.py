"""Learn daily timing boundaries and test whether date and probability forecasts agree."""
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from models import DATA, OUT, score
from experiments.recency import trial


def timing(offset, early, late):
    return np.select([offset <= -early, offset >= late], [0, 2], default=1)


def probability(df, weight):
    # Convert the estimated distance inside the 14-day boundary to a soft vote.
    margin = df.issue + 13.5 - df.normal - df.offset_0
    return (1 - weight) * df.window_0 + weight * expit(margin / 2.5)


def run():
    rows = []
    for start in [1995, 2001, 2007]:
        data = pd.read_csv(DATA / f"split_{start}.csv")
        _, valid = trial(data[data.year < start], data[data.year >= start], start)
        for early in np.arange(1, 5.5, .5):
            for late in np.arange(1, 5.5, .5):
                label = timing(valid.offset_0, early, late)
                rows.append(dict(start=start, task="timing", early=early, late=late,
                                 **score(valid.timing, label, "timing")))
        for weight in [0, .25, .5, .75, 1]:
            p = probability(valid, weight)
            for threshold in [.4, .45, .5, .55, .6]:
                rows.append(dict(start=start, task="window", weight=weight, threshold=threshold,
                                 **score(valid.window, p, "window", threshold)))
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT / "boundaries.csv", index=False)
    timing_cv = cv.groupby(["early","late"]).f1.mean()
    early, late = timing_cv.idxmax()
    binary_cv = cv.groupby(["weight","threshold"])[["accuracy","f1"]].mean()
    weight, threshold = binary_cv.sort_values(["accuracy","f1"],ascending=False).index[0]
    data = pd.read_csv(OUT / "recency_predictions.csv")
    data["calibrated_timing"] = timing(data.offset_0,early,late)
    data["blend"] = probability(data,weight)
    data["calibrated_alert"] = (data.blend > threshold).astype(int)
    data[["location","year","calibrated_timing","blend","calibrated_alert"]].to_csv(
        OUT / "boundary_predictions.csv", index=False)
    result = []
    for after, block in data.groupby(data.year>=2024):
        for region, g in [("All",block), *block.groupby("country")]:
            for variant in ["original","candidate"]:
                new = variant=="candidate"
                t = score(g.timing,g.calibrated_timing if new else g.timing_0,"timing")
                w = score(g.window,g.blend if new else g.window_0,"window",threshold if new else .5)
                result.append(dict(period="Japan 2024-25" if after else "2013-23",region=region,
                                   variant=variant,n=len(g),early=early if new else np.nan,
                                   late=late if new else np.nan,weight=weight if new else 0,
                                   cutoff=threshold if new else .5,timing_accuracy=t["accuracy"],
                                   timing_f1=t["f1"],**w))
    results = pd.DataFrame(result)
    results.to_csv(OUT/"boundary_scores.csv",index=False)
    return results


if __name__=="__main__":
    with threadpool_limits(1):
        print(run().query("region=='All'").round(4).to_string(index=False))
