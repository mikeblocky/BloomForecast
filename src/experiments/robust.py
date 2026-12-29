"""Sensitivity to large timing errors, with all test cases retained."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from models import LOCAL, DATA, OUT, design, score

CAPS = [0, 2, 4, 7, 10]


def date_fit(train, test, cap):
    means = train.groupby("location")[LOCAL].mean()
    scaler = StandardScaler()
    x = scaler.fit_transform(design(train, means, "local"))
    future = scaler.transform(design(test, means, "local"))
    y = train.offset.to_numpy()
    model = Ridge(alpha=500).fit(x, y)
    if cap:
        for step in range(6):
            error = np.abs(y - model.predict(x))
            weights = cap / np.maximum(error, cap)
            model.fit(x, y, sample_weight=weights / weights.mean())
    return np.maximum(model.predict(future), (test.issue - test.normal).to_numpy())


def run():
    rows = []
    for start in [1995, 2001, 2007]:
        df = pd.read_csv(DATA/f"split_{start}.csv")
        train, valid = df[df.year < start], df[df.year >= start]
        for cap in CAPS:
            pred = date_fit(train, valid, cap)
            rows.append(dict(start=start, cap=cap, **score(valid.offset, pred, "offset")))
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT/"robust_folds.csv", index=False)
    best = int(folds.groupby("cap").mae.mean().idxmin())
    archive = pd.read_csv(DATA/"split_2013.csv")
    japan = pd.read_csv(DATA/"later_japan.csv").merge(pd.read_csv(DATA/"power_later.csv"),
                                                     on=["location","year"],validate="one_to_one")
    pieces = []
    for start in range(2013, 2025):
        train = archive[archive.year < start]
        test = japan if start == 2024 else archive[archive.year == start]
        part = test[["country","location","year","offset","timing","window","normal","issue"]].copy()
        for cap in CAPS:
            part[f"days_{cap}"] = date_fit(train, test, cap)
        pieces.append(part)
    df = pd.concat(pieces,ignore_index=True)
    df.to_csv(OUT/"robust_predictions.csv",index=False)
    results = []
    for later, group in df.groupby(df.year >= 2024):
        for name, block in [("All",group),*group.groupby("country")]:
            for cap in CAPS:
                results.append(dict(period="Japan 2024-25" if later else "2013-23",
                                    region=name,n=len(block),cap=cap,selected=cap==best,
                                    **score(block.offset,block[f"days_{cap}"],"offset")))
    result = pd.DataFrame(results)
    result.to_csv(OUT/"robust_scores.csv", index=False)
    return result


if __name__=="__main__":
    with threadpool_limits(1):
        print(run().query("region=='All'").round(4).to_string(index=False))
