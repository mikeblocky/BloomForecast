"""Test whether accounting for the order of winter and spring warmth helps."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from models import DATA, LOCAL, OUT, design, score

TASKS = ["window", "timing", "offset"]
VERSIONS = ["local", "seasons", "climate", "regional"]
FIELDS = list(dict.fromkeys(LOCAL + ["temp14", "temp45", "temp90", "heat14",
                                    "force14", "force30", "force60", "force90"]))
PARAMS = {"window": [.001, .01, .1, 1], "timing": [.001, .01, .1, 1],
          "offset": [50, 500, 5000]}


def inputs(df, means, version):
    base = design(df, means[LOCAL], "local")
    if version == "local":
        return base
    ref = means.loc[df.location].set_axis(df.index)
    delta = df[FIELDS] - ref
    # Non-overlapping 30-day blocks end on the day before issue.
    last = delta.temp30
    previous = 2 * delta.temp60 - last
    winter = 2 * delta.temp120 - delta.temp60
    x = base.copy()
    x["previous"] = previous
    x["winter"] = winter
    x["recent_change"] = delta.temp7 - delta.temp14
    x["warm_finish"] = last * winter
    x["spring_curve"] = last ** 2
    x["winter_curve"] = winter ** 2
    if version == "seasons":
        return x
    for days in [14, 30, 60, 90]:
        name = f"force{days}"
        x[name] = delta[name] / ref[name]
    x["day_range"] = delta.high30 - delta.low30
    x["cold_spring"] = last * ref.temp120.clip(upper=0)
    x["warm_winter"] = winter * ref.temp120.clip(lower=5)
    if version == "regional":
        for country in ["Japan", "South Korea", "Switzerland"]:
            for field in ["temp7", "temp30", "temp60", "winter", "year"]:
                x[country + field] = x[field] * (df.country == country)
    return x


def train_model(x, y, task, value):
    estimator = Ridge(alpha=value) if task == "offset" else LogisticRegression(C=value, max_iter=1000)
    return make_pipeline(StandardScaler(), estimator).fit(x, y)


def forecast(model, x, df, task):
    if task == "window":
        return model.predict_proba(x)[:, 1]
    pred = model.predict(x)
    if task == "offset":
        pred = np.maximum(pred, df.issue - df.normal)
    return np.asarray(pred)


def tune():
    rows = []
    for start in [1995, 2001, 2007]:
        data = pd.read_csv(DATA / f"split_{start}.csv")
        train, test = data[data.year < start], data[data.year >= start]
        means = train.groupby("location")[FIELDS].mean()
        for version in VERSIONS:
            x, future = inputs(train, means, version), inputs(test, means, version)
            for task in TASKS:
                for value in PARAMS[task]:
                    model = train_model(x, train[task], task, value)
                    pred = forecast(model, future, test, task)
                    s = score(test[task], pred, task)
                    loss = s["mae"] if task == "offset" else (s["brier"] if task == "window" else 1-s["f1"])
                    rows.append(dict(start=start, task=task, version=version, value=value, loss=loss, **s))
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "season_folds.csv", index=False)
    grid = folds.groupby(["task","version","value"], as_index=False).loss.mean().sort_values("loss")
    grid.to_csv(OUT / "season_grid.csv", index=False)
    return grid.drop_duplicates("task")


def replay(picks):
    archive = pd.read_csv(DATA / "split_2013.csv")
    later = pd.read_csv(DATA / "later_japan.csv").merge(
        pd.read_csv(DATA / "power_later.csv"), on=["location","year"], validate="one_to_one")
    frames = []
    for start in range(2013, 2025):
        train = archive[archive.year < start]
        test = later if start == 2024 else archive[archive.year == start]
        assert train.year.max() < test.year.min()
        means = train.groupby("location")[FIELDS].mean()
        part = test[["country","location","year","issue","normal","window","timing","offset"]].copy()
        for row in picks.itertuples():
            x = inputs(train, means, row.version)
            model = train_model(x, train[row.task], row.task, row.value)
            pred = forecast(model, inputs(test, means, row.version), test, row.task)
            part["new_" + row.task] = pred
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "season_predictions.csv", index=False)
    rows = []
    for name, group in [("2013-23",df[df.year < 2024]), ("2024-25 Japan",df[df.year >= 2024])]:
        for country, region in [("All",group), *group.groupby("country")]:
            for task in TASKS:
                rows.append(dict(period=name, region=country, n=len(region),task=task,
                                 **score(region[task],region["new_"+task],task)))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "season_scores.csv", index=False)
    return result


if __name__ == "__main__":
    with threadpool_limits(1):
        picks = tune()
        print(picks)
        print(replay(picks).query("region=='All'").round(4).to_string(index=False))
