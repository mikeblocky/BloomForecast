"""Pair forecasts by site and season and resample whole seasons together."""
import numpy as np
import pandas as pd
from models import OUT


def confusion_by_year(frame, truth, predicted, size):
    values = np.zeros((frame.year.nunique(), size, size), dtype=int)
    np.add.at(values, (pd.factorize(frame.year,sort=True)[0],
                      frame[truth].astype(int), frame[predicted].astype(int)), 1)
    return values


def metrics(tables):
    correct = np.diagonal(tables,axis1=1,axis2=2)
    counts = tables.sum(axis=1) + tables.sum(axis=2)
    f1 = np.divide(2.*correct, counts, out=np.zeros_like(correct,dtype=float),where=counts>0)
    return {"accuracy":correct.sum(axis=1)/tables.sum(axis=(1,2)), "macro_f1":f1.mean(axis=1)}


def compare():
    keys = ["location","year"]
    pred = pd.read_csv(OUT/"recency_predictions.csv")
    cut = pd.read_csv(OUT/"boundary_predictions.csv")
    df = pred.merge(cut,on=keys,validate="one_to_one")
    cal = pd.read_csv(OUT/"calendar_predictions.csv")
    df = df.merge(cal[keys+["new_window","new_offset"]],on=keys,validate="one_to_one")
    assert len(df)==len(pred)==len(cut)==len(cal)==1822
    df["alert"] = (df.window_0>.5).astype(int)
    df["calendar_alert"] = (df.new_window>.5).astype(int)
    rng = np.random.default_rng(42)
    rows = []
    for task, first, second, size in [("window","alert","calibrated_alert",2),
                                     ("timing","timing_0","calibrated_timing",3),
                                     ("window","alert","calendar_alert",2)]:
        for label, group in [("2013-23",df[df.year<2024]),("Japan 2024-25",df[df.year>=2024])]:
            a,b = [confusion_by_year(group,task,name,size) for name in [first,second]]
            old,new = [metrics(arr.sum(axis=0,keepdims=True)) for arr in [a,b]]
            if len(a)>2:
                draw = rng.integers(0,len(a),size=(5000,len(a)))
                left,right = [metrics(arr[draw].sum(axis=1)) for arr in [a,b]]
            for name in old:
                lo,hi = (np.quantile(right[name]-left[name],[.025,.975])
                         if len(a)>2 else (np.nan,np.nan))
                rows.append(dict(period=label,task=task,rule=second,metric=name,n=len(group),
                                 previous=old[name][0],candidate=new[name][0],
                                 change=new[name][0]-old[name][0],low=lo,high=hi))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"paired_changes.csv",index=False)
    cases = df[["country","location","year","issue","normal","offset","window","window_0",
                "alert","timing","timing_0","calibrated_timing","offset_0"]].copy()
    cases.columns = ["region","site","year","issue_day","normal_day","observed_offset",
                     "in_window","probability","alert","actual_class","direct_class",
                     "balanced_class","estimated_offset"]
    labels = {0:"early",1:"normal",2:"late"}
    for col in ["actual_class","direct_class","balanced_class"]:
        cases[col] = cases[col].map(labels)
    cases["actual_day"] = (cases.normal_day + cases.observed_offset).astype(int)
    cases["predicted_day"] = np.floor(cases.normal_day + cases.estimated_offset + .5).astype(int)
    cases["needs_review"] = cases.probability.between(.2,.8,inclusive="neither")
    cases["calendar_probability"] = df.new_window
    cases["calendar_alert"] = df.calendar_alert
    cases["calendar_estimated_offset"] = df.new_offset
    cases["calendar_day"] = np.floor(cases.normal_day + df.new_offset + .5).astype(int)
    years = []
    for year, group in cases[cases.year<2024].groupby("year"):
        yes = group.in_window.sum()
        old = (group.in_window==group.alert).sum()
        new = (group.in_window==group.calendar_alert).sum()
        years.append(dict(year=year, n=len(group), always_yes=yes, original=old,
                          calendar=new, gain_over_yes=new-yes, gain_over_original=new-old))
    pd.DataFrame(years).to_csv(OUT/"annual_counts.csv", index=False)
    cases.sort_values(["region","site","year"]).to_csv(OUT/"site_forecasts.csv",index=False)
    return table


if __name__=="__main__":
    print(compare().round(5).to_string(index=False))
