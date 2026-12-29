"""Tune only on 1995-2012. Save out-of-fold predictions for calibration."""
import pandas as pd
from threadpoolctl import threadpool_limits
from models import GRID, VERSIONS, OUT, load, fit, predict, score

KEYS = ["task", "family", "version", "value"]


def search():
    results, probabilities = [], []
    for start in [1995, 2001, 2007]:
        train, valid = load(start)
        print("Validating", start, "to", start + 5, flush=True)
        for family, settings in GRID.items():
            for version in VERSIONS:
                for value in settings:
                    for task in ["window", "timing", "offset"]:
                        if task == "offset" and family not in ("Ridge", "XGBoost"):
                            continue
                        bundle = fit(train, family, version, value, task)
                        p = predict(bundle, valid, task)
                        key = dict(task=task, family=family, version=version, value=value)
                        results.append(dict(**key, start=start, n=len(valid),
                                            **score(valid[task], p, task)))
                        if task == "window":
                            probabilities.append(valid[["country","location","year","window"]]
                                                 .assign(**key, start=start, probability=p))
    folds = pd.DataFrame(results)
    folds.to_csv(OUT / "folds.csv", index=False)
    cv = folds.groupby(KEYS, as_index=False)[["accuracy","f1","brier","auc","mae","rmse"]].mean()
    cv["loss"] = cv.brier.fillna(cv.mae).fillna(1 - cv.f1)
    cv = cv.sort_values(["task","loss"])
    cv.to_csv(OUT / "grid.csv", index=False)
    picks = cv.drop_duplicates(["task","family"])
    picks.to_csv(OUT / "shortlist.csv", index=False)
    oof = pd.concat(probabilities).merge(picks[KEYS], on=KEYS, validate="many_to_one")
    oof.to_csv(OUT / "validation_probabilities.csv", index=False)
    return picks


if __name__ == "__main__":
    with threadpool_limits(1):
        print(search().round(4).to_string(index=False))
