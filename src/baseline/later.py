"""Later Japan check. Use only specifications supported by the station files."""
import joblib
import pandas as pd
from models import load, OUT, fit, predict, score, columns
from baseline.evaluate import apply_calibration


def run():
    train, test = load(2013, later=True)
    assert len(test) == 104 and test.station_ok.all()
    bundles, rules = joblib.load(OUT / "models.joblib")
    picks = pd.read_csv(OUT/"shortlist.csv")
    _, development = load(2013)
    past = pd.concat([train,development])
    output = test[["location","year","normal","issue","bloom_doy","window","timing","offset"]].copy()
    rows = []
    for mode in ["Frozen","Updated"]:
        for row in picks.query("version in ['station','regional']").itertuples():
            assert test[columns(row.version)].notna().all().all()
            model = bundles[row.task + "_" + row.family]
            if mode == "Updated":
                model = fit(past,row.family,row.version,row.value,row.task)
            p = predict(model,test,row.task)
            cutoff = .5
            if row.task == "window":
                calibrator, cutoff = rules[row.family]
                p = apply_calibration(calibrator,p)
            name = mode + "_" + row.family + "_" + row.task
            output[name] = p
            for period, group in [("Combined",output), *output.groupby("year")]:
                rows.append(dict(period=period,mode=mode,task=row.task,family=row.family,
                                 n=len(group),**score(group[row.task],group[name],row.task,cutoff)))
    for period, group in [("Combined",output), *output.groupby("year")]:
        rows.append(dict(period=period,mode="Baseline",task="window",family="Always yes",
                         n=len(group),**score(group.window,[1.]*len(group),"window")))
    output.to_csv(OUT/"japan_predictions.csv",index=False)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT/"japan_later.csv",index=False)
    return tab


if __name__ == "__main__":
    print(run().query("task=='window'")[["period","mode","family","accuracy","f1","brier","fp","fn"]].round(3))
