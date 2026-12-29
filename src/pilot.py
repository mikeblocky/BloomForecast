"""Historical replay and a guarded, local CSV interface for supervised trials."""
import argparse
import joblib
import numpy as np
import pandas as pd
from models import DATA, OUT, load, fit, predict, score
from preparation.prepare import summarize


def build(year):
    train, later = load(2013)
    history = pd.concat([train, later]).query("year < @year")
    assert history.year.max() == year - 1
    models = {}
    for task in ["window","timing","offset"]:
        family, setting = ("Ridge",500) if task=="offset" else ("Logistic",.1)
        models[task] = fit(history,family,"local",setting,task)
    models["year"] = year
    models["normal"] = history.drop_duplicates("location").set_index("location").normal
    return models


def make_forecast(models, location, day, weather, status, compare_calendar=False):
    if status != "not-yet-bloomed":
        raise ValueError("Use an observation for sites already in bloom. Verify unknown status first.")
    if location not in models["normal"]:
        raise ValueError("No historical median for this location.")
    normal = models["normal"][location]
    issue = round(normal) - 14
    if day.day_of_year != issue or day.year != models["year"]:
        raise ValueError("The date must match the fitted season and scheduled issue day.")
    expected = pd.date_range(end=day - pd.Timedelta(days=1), periods=120)
    if not pd.DatetimeIndex(pd.to_datetime(weather.date)).equals(expected):
        raise ValueError("Expected 120 consecutive, sorted local dates ending yesterday.")
    values = weather[["T2M","T2M_MAX","T2M_MIN"]].to_numpy(float)
    t, high, low = values.T
    if (not np.isfinite(values).all() or (low < -90).any() or (high > 65).any()
            or (low > t).any() or (t > high).any()):
        raise ValueError("Check temperatures, missing values, min/max order and Celsius units.")
    row = pd.DataFrame([dict(location=location,year=day.year,normal=normal,issue=issue,
                             **summarize(values))])
    p = float(predict(models["window"],row,"window")[0])
    cls = int(predict(models["timing"],row,"timing")[0])
    offset = float(predict(models["offset"],row,"offset")[0])
    date = day + pd.Timedelta(days=int(normal+offset+.5)-issue)
    result = dict(location=location, issue=str(day.date()), window_end=str((day+pd.Timedelta(days=13)).date()),
                probability=round(p,3), estimate=str(date.date()), timing=["early","normal","late"][cls],
                decision="review" if .2 < p < .8 else ("likely" if p >= .8 else "unlikely"))
    if compare_calendar:
        from experiments.calendar_test import predict_cases
        from threadpoolctl import threadpool_limits
        history = pd.read_csv(DATA/"split_2013.csv")
        with threadpool_limits(1):
            other = predict_cases(history[history.year < day.year], row).iloc[0]
        result["calendar_probability"] = round(float(other.new_window), 3)
        change = int(normal + other.new_offset + .5) - issue
        result["calendar_estimate"] = str((day + pd.Timedelta(days=change)).date())
    return result


def later_check():
    df = pd.read_csv(DATA/"later_japan.csv").merge(pd.read_csv(DATA/"power_later.csv"),
                                                on=["location","year"],validate="one_to_one")
    assert len(df)==104
    rows = []
    for year in [2013,2024]:
        bundles = build(year)
        joblib.dump(bundles,OUT/f"pilot_{year}.joblib",compress=3)
        for task in ["window","timing","offset"]:
            key = f"{task}_{year}"
            df[key] = predict(bundles[task],df,task)
            for label, group in [("Combined",df),*df.groupby("year")]:
                rows.append(dict(fit_through=year-1,period=label,task=task,n=len(group),
                                 **score(group[task],group[key],task)))
    df.to_csv(OUT/"pilot_predictions.csv",index=False)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"pilot_later.csv",index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.check:
        print(later_check().round(3).to_string(index=False))
    else:
        model = joblib.load(OUT/"pilot_2013.joblib")
        result = make_forecast(model,"Japan/Kyoto",pd.Timestamp("2013-03-23"),
                               pd.read_csv(DATA/"example.csv"),"not-yet-bloomed",compare_calendar=True)
        for field, value in result.items():
            print(f"{field.replace('_',' '):24} {value}")
