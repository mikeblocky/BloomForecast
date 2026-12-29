"""Pick thresholds using earlier blocks and audit the decisions on unchanged cases."""
import numpy as np
import pandas as pd
from models import score
from forecast.seasons import timing, measures, RESULTS, CH, KR
from forecast.outlook import DST, KEY, NAMES

RIDGE = [name+str(alpha) for name in NAMES for alpha in [50,500]]
DATES = RIDGE+["trees","mean","Local","Chill"]
METHODS = DATES+["linear","rbf"]


def labels(g,model,task,cut):
    if model in ["linear","rbf"]:
        if task=="window":
            return (g[model+"_window"].values>cut).astype(int)
        return np.select([g[model+"_early"]>cut,g[model+"_late"]>cut],[0,2],default=1)
    if task=="window":
        return (g[model].values<g.issue.values+13.5+cut).astype(int)
    return timing(g[model]-g.normal,-cut,cut)


def select(g):
    rows = []
    for task in ["window","timing"]:
        y = g.window.values if task=="window" else timing(g.offset)
        years = g.year.values
        for model in METHODS:
            if model in ["linear","rbf"]:
                cuts = [-.25,0,.25]
            elif task=="window":
                cuts = [-1,-.5,0,.5,1]
            else:
                cuts = [1.5,2,2.5,3,3.5]
            for cut in cuts:
                p = labels(g,model,task,cut)
                acc,f1,rec,first = measures(y,p,2 if task=="window" else 3)
                annual = [(p[years==yr]==y[years==yr]).mean() for yr in np.unique(years)]
                weak = np.quantile(annual,.25)
                value = .35*acc+.30*f1+.20*rec+.15*weak
                rows.append(dict(task=task,model=model,cut=cut,accuracy=acc,macro_f1=f1,recall=rec,
                                 first_recall=first,lower_quartile=weak,objective=value))
    for model in DATES:
        mae = abs(g[model]-g.bloom_doy).mean()
        rows.append(dict(task="date",model=model,mae=mae,objective=-mae))
    df = pd.DataFrame(rows)
    df["selected"] = df.index.isin(df.groupby("task").objective.idxmax())
    return df


def apply(g,table):
    choice = table[table.selected].set_index("task")
    out = g[KEY+["degrees","horizon"]].copy()
    for task,key in [("window","inside"),("timing","predicted")]:
        c = choice.loc[task]
        out[key] = labels(g,c.model,task,c.cut)
    out["day"] = g[choice.loc["date","model"]]
    return out


def compare(g,method,old):
    # Early Swiss seasons have no matching archived run. Keep the original forecast.
    use = old.merge(g[KEY+["inside","predicted","day","degrees","horizon"]],on=KEY,how="left",
                    suffixes=("_old",""),validate="1:1")
    for field in ["inside","predicted","day"]:
        use[field] = use[field].fillna(use[field+"_old"])
    use["horizon"] = use.horizon.fillna(0).astype(int)
    use["degrees"] = use.degrees.fillna(0)
    use["method"] = method
    return use


def consensus(test,old,region):
    # The Korean seasonal estimate lacks forecast inputs for 30 sites.
    # Use the new thermal and tree estimates there. Else retain the earlier
    # model as a third vote where the two forecasts disagree.
    t = test.merge(old[KEY+["day"]],on=KEY,validate="1:1")
    if region==KR:
        t["day"] = (t.combined500+t.trees+t["mean"])/3
    else:
        t["day"] = (t.day+t.full50+t.trees)/3
    t["inside"] = (t.day<t.issue+13.5).astype(int)
    t["predicted"] = timing(t.day-t.normal,-2.5,2.5)
    return t


def metrics(g):
    y,p = g.window.values,g.inside.values.astype(int)
    a,f,rec,outside = measures(y,p,2)
    tn,fp,fn,tp = np.bincount(2*y+p,minlength=4)
    matrix = np.bincount((3*g.actual+g.predicted).astype(int),minlength=9).reshape(3,3)
    m = score(g.actual,g.predicted,"timing")
    return dict(n=len(y),correct=tn+tp,accuracy=a,f1=f,balanced_accuracy=rec,tn=tn,fp=fp,fn=fn,tp=tp,
                outside_recall=outside if tn+fp else np.nan,inside_recall=tp/(tp+fn) if tp+fn else np.nan,
                timing_accuracy=m["accuracy"],timing_f1=m["f1"],late_found=matrix[2,2],late_total=matrix[2].sum(),
                **score(g.bloom_doy,g.day,"offset"))


def run():
    original = pd.read_csv(RESULTS/"season_cases.csv").query("method=='Seasonal'")
    climate = pd.read_csv(DST/"climate.csv")
    def join_climate(df,region,split):
        extra = climate[(climate.region==region)&(climate.split==split)]
        result = df.merge(extra[KEY+["Local","Chill"]],on=KEY,validate="1:1")
        assert len(result)==len(df)
        return result
    fields = KEY+["region","period","normal","bloom_doy","offset","window","actual","unusual","method","inside","predicted","day"]
    cases,grids,diagnostics = [],[],[]
    for region,old in original[fields].groupby("region"):
        old = old.copy()
        cv = pd.read_csv(DST/f"{region}_validation.csv")
        cv = join_climate(cv,region,"validation")
        cv["mean"] = cv[RIDGE].mean(axis=1)
        grid = select(cv)
        grids.append(grid.assign(region=region))
        test = pd.read_csv(DST/f"{region}_test.csv")
        test = join_climate(test,region,"test")
        test["mean"] = test[RIDGE].mean(axis=1)
        if region==CH:
            assert test.year.min()==2019 and len(test)==len(old[old.year>=2019])
        else:
            assert len(test)==len(old)
        assert cv.year.max()<test.year.min()
        cases.append(old)
        selected = compare(apply(test,grid),"Selected",old)
        cases.append(selected)
        # A separate cost scenario. Alert for an inside bloom only on agreement.
        # For timing give either model's late warning priority, otherwise use the new label.
        guard = selected.copy()
        guard["method"] = "Agreement"
        guard["inside"] = np.minimum(guard.inside,guard.inside_old)
        guard["predicted"] = np.where(guard.predicted_old==2,2,guard.predicted)
        cases.append(guard)
        combined = consensus(test,old,region)
        cases.append(compare(combined,"Consensus",old))
        outside = combined.copy()
        outside["inside"] = (outside.day<outside.issue+12.5).astype(int)
        cases.append(compare(outside,"Outside priority",old))
        if region!=CH and not grid.loc[grid.selected,"model"].isin(["Local","Chill"]).any():
            raw = pd.read_csv(DST/f"{region}_raw.csv")
            raw["mean"] = raw[RIDGE].mean(axis=1)
            cases.append(compare(apply(raw,grid),"Unadjusted",old))
        for model in METHODS:
            t = test.copy()
            t["inside"] = labels(t,model,"window",0)
            t["predicted"] = labels(t,model,"timing",0 if model in ["linear","rbf"] else 3)
            t["day"] = t[model] if model in DATES else t["mean"]
            trial = compare(t,model,old)
            for period,g in trial.groupby("period"):
                diagnostics.append(dict(region=region,period=period,model=model,**metrics(g)))
            if model in ["mean","combined500","full50","trees","Local","Chill"]:
                cases.append(trial)
    pd.concat(grids).to_csv(DST/"validation.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(DST/"challengers.csv",index=False)
    data = pd.concat(cases,ignore_index=True)
    data[fields+["degrees","horizon"]].to_csv(DST/"cases.csv",index=False)
    rows,conf = [],[]
    for (region,period,method),g in data.groupby(["region","period","method"]):
        for subset,part in [("All",g),("Unusual",g[g.unusual]),*g.groupby("year")]:
            if part.empty:
                continue
            key = dict(region=region,period=period,method=method,subset=subset)
            rows.append(dict(**key,**metrics(part)))
            for i,name in enumerate(["early","usual","late"]):
                counts = np.bincount(part.predicted[part.actual==i].astype(int),minlength=3)
                conf.append(dict(**key,actual=name,early=counts[0],usual=counts[1],late=counts[2]))
    df = pd.DataFrame(rows)
    annual = df[df.subset.astype(str).str.isnumeric()].copy()
    annual["target"] = np.where(annual.region==KR,.80,.85)
    annual["required"] = np.floor(annual.n*annual.target).astype(int)+1
    annual["shortfall"] = (annual.required-annual.correct).clip(lower=0)
    annual["passed"] = annual.shortfall==0
    annual.to_csv(DST/"annual.csv",index=False)
    df[df.subset=="All"].to_csv(DST/"comparison.csv",index=False)
    df.to_csv(DST/"scores.csv",index=False)
    pd.DataFrame(conf).to_csv(DST/"confusion.csv",index=False)
    print(df.query("subset=='All' and method in ['Selected','Seasonal']")[
        ["region","period","method","n","accuracy","tn","fn","timing_accuracy","timing_f1","mae"]].round(3).to_string(index=False))


if __name__=="__main__":
    run()
