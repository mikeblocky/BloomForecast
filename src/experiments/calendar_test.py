"""Does the leap day or rounding the issue day matter for the same forecast?"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from models import LOCAL, DATA, OUT, design, score
from experiments.refine import TASKS, train_model, forecast


def features(df, means):
    x = design(df, means, "local")
    # Day 82 is March 22 in a leap year, March 23 otherwise.
    x["leap"] = (df.year % 4 == 0) & ((df.year % 100 != 0) | (df.year % 400 == 0))
    x["rounding"] = df.issue + 14 - df.normal
    return x


def predict_cases(train, test):
    assert train.year.max() < test.year.min()
    means = train.groupby("location")[LOCAL].mean()
    x, future = features(train, means), features(test, means)
    keep = ["country", "location", "year", *TASKS]
    cases = test[[name for name in keep if name in test]].copy()
    for task in TASKS:
        model = train_model(x, train[task], task, 500 if task=="offset" else .1)
        cases["new_"+task] = forecast(model, future, test, task)
    return cases


def run():
    rows = []
    for year in [1995, 2001, 2007]:
        data = pd.read_csv(DATA / f"split_{year}.csv")
        valid = predict_cases(data[data.year < year], data[data.year >= year])
        for task in TASKS:
            rows.append(dict(start=year, task=task, **score(valid[task], valid["new_"+task], task)))
    pd.DataFrame(rows).to_csv(OUT/"calendar_folds.csv", index=False)
    history = pd.read_csv(DATA/"split_2013.csv")
    later = pd.read_csv(DATA/"later_japan.csv").merge(pd.read_csv(DATA/"power_later.csv"),
                                                     on=["location","year"], validate="one_to_one")
    parts = []
    for year in range(2013, 2025):
        test = later if year==2024 else history[history.year==year]
        parts.append(predict_cases(history[history.year<year], test))
    results = pd.concat(parts, ignore_index=True)
    results.to_csv(OUT/"calendar_predictions.csv", index=False)
    rows = []
    for label, group in results.groupby(results.year>=2024):
        for region, sample in [("All",group), *group.groupby("country")]:
            for task in TASKS:
                rows.append(dict(period="Japan 2024-25" if label else "2013-23", region=region,
                                 task=task, n=len(sample), **score(sample[task], sample["new_"+task], task)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"calendar_scores.csv", index=False)
    return table


if __name__=="__main__":
    with threadpool_limits(1):
        print(run().query("region=='All'").round(4).to_string(index=False))
