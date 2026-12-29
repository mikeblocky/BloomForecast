"""Check chronology, regenerated scores, model persistence and invalid inputs."""
import ast
import re
import joblib
import nbformat
import numpy as np
import pandas as pd
from models import ROOT, DATA, OUT, load, score, predict
from pilot import make_forecast
from baseline.evaluate import apply_calibration
from baseline.diagnostics import summarize, weather_check


def check_data():
    raw = pd.read_csv(DATA/"coverage.csv")
    assert not raw.duplicated(["location","year"]).any()
    for start in [1995,2001,2007,2013]:
        train, test = load(start)
        assert train.year.max() < test.year.min()
        hist = raw[raw.year < start].groupby("location").bloom_doy
        normal = hist.median()[hist.count()>=6]
        for frame in [train,test]:
            assert not frame.isna().any().any()
            assert (frame.normal == frame.location.map(normal)).all()
            assert (frame.issue == frame.normal.round()-14).all()
            assert (frame.bloom_doy >= frame.issue).all()
            assert (frame.window == (frame.bloom_doy-frame.issue).between(0,13)).all()
            assert (frame.timing == np.select([frame.offset<=-3,frame.offset>=3],[0,2],default=1)).all()
    folds = pd.read_csv(OUT/"folds.csv")
    assert set(folds.start)=={1995,2001,2007} and len(folds)==525
    assert len(pd.read_csv(OUT/"grid.csv"))==175


def check_scores():
    _, test = load(2013)
    frozen = pd.read_csv(OUT/"predictions.csv")
    assert frozen[["location","year"]].equals(test[["location","year"]].reset_index(drop=True))
    inputs = test.drop(columns=["window","offset","timing","status","bloom_doy"])
    models, rules = joblib.load(OUT/"models.joblib")
    for key, model in models.items():
        task = {"Prior Logistic":"window","Prior Ridge":"offset"}.get(key,key.split("_")[0])
        p = predict(model,inputs,task)
        np.testing.assert_allclose(p,frozen[key],atol=1e-7)
        if key.startswith("window_"):
            name = key.split("_")[1]
            calibration, threshold = rules[name]
            prob = apply_calibration(calibration,p)
            np.testing.assert_allclose(prob,frozen[name],atol=1e-7)
            assert np.array_equal(prob>threshold,frozen["alert_"+name])
    all_years = pd.read_csv(OUT/"annual_predictions.csv")
    assert not all_years.duplicated(["location","year"]).any()
    for r in pd.read_csv(OUT/"annual.csv").itertuples():
        df = all_years if r.region=="All" else all_years[all_years.country==r.region]
        key = ("prior" if r.family=="Prior" else r.family)+"_"+r.task
        threshold = rules[r.family][1] if r.family in rules else .5
        for metric, val in score(df[r.task],df[key],r.task,threshold).items():
            assert np.isclose(val,getattr(r,metric)),(r.family,r.region,metric)
    assert len(weather_check())==9
    assert summarize().query("region=='All'").n.iloc[0]==1718
    later = pd.read_csv(OUT/"pilot_predictions.csv")
    for end in [2013,2024]:
        models = joblib.load(OUT/f"pilot_{end}.joblib")
        for task in ["window","timing","offset"]:
            np.testing.assert_allclose(predict(models[task],later,task),later[f"{task}_{end}"])


def check_inputs():
    model = joblib.load(OUT/"pilot_2013.joblib")
    weather = pd.read_csv(DATA/"example.csv")
    day = pd.Timestamp("2013-03-23")
    result = make_forecast(model,"Japan/Kyoto",day,weather,"not-yet-bloomed",compare_calendar=True)
    example = pd.read_csv(OUT/"site_forecasts.csv").query("year==2013 and site=='Japan/Kyoto'").iloc[0]
    assert np.isclose(result["calendar_probability"], example.calendar_probability, atol=.00051)
    assert pd.Timestamp(result["calendar_estimate"]).day_of_year == example.calendar_day
    row = pd.read_csv(OUT/"predictions.csv").query("year==2013 and location=='Japan/Kyoto'").iloc[0]
    assert np.isclose(result["probability"],row["Prior Logistic"],atol=.00051)
    for bad, status in [(weather.iloc[1:],"not-yet-bloomed"),(weather,"unknown"),
                        (weather.assign(T2M=np.nan),"not-yet-bloomed"),
                        (weather.iloc[::-1],"not-yet-bloomed")]:
        try:
            make_forecast(model,"Japan/Kyoto",day,bad,status)
        except ValueError:
            continue
        raise AssertionError("Invalid inputs were accepted")


def check_comparisons():
    keys = ["location", "year"]
    pred = pd.read_csv(OUT/"recency_predictions.csv").set_index(keys)
    assert pred.index.is_unique and len(pred)==1822
    for file, label, n in [("annual_predictions", "prior_{}", 1718),
                           ("pilot_predictions", "{}_2024", 104)]:
        saved = pd.read_csv(OUT/(file+".csv")).set_index(keys)
        assert saved.index.is_unique and len(saved)==n
        for task in ["window", "offset", "timing"]:
            np.testing.assert_allclose(saved[label.format(task)], pred.loc[saved.index, task+"_0"],atol=1e-7)
    cases = pd.read_csv(OUT/"site_forecasts.csv").rename(columns={"site":"location"})
    cases = cases.set_index(keys).loc[pred.index]
    np.testing.assert_allclose(cases.probability, pred.window_0)
    assert (cases.calendar_alert == (cases.calendar_probability > .5)).all()
    assert (cases.in_window == (cases.actual_day-cases.issue_day).between(0,13)).all()
    assert len(pd.read_csv(OUT/"season_grid.csv"))==44
    assert len(pd.read_csv(OUT/"boundaries.csv"))==318
    calendar = pd.read_csv(OUT/"calendar_predictions.csv").set_index(keys).loc[pred.index]
    np.testing.assert_allclose(cases.calendar_probability, calendar.new_window)
    for row in pd.read_csv(OUT/"calendar_scores.csv").itertuples():
        block = calendar[(calendar.index.get_level_values("year")>=2024)==(row.period=="Japan 2024-25")]
        if row.region!="All":
            block = block[block.country==row.region]
        assert len(block)==row.n
        for metric, value in score(block[row.task],block["new_"+row.task],row.task).items():
            assert np.isclose(value,getattr(row,metric),equal_nan=True)


def check_regions():
    daily = pd.read_csv(DATA/"japan_daily.csv.gz")
    assert (daily.year>=2024).sum()==104
    assert not daily.duplicated(["location","year"]).any()
    swiss = pd.read_csv(DATA/"swiss_2013.csv.gz")
    assert swiss.columns[-1]=="t-2" and swiss.iloc[:,4:].notna().all().all()
    assert len(pd.read_csv(OUT/"swiss_date_grid.csv"))==96
    assert pd.read_csv(OUT/"swiss_date_folds.csv").year.max()==2012
    assert len(pd.read_csv(OUT/"japan_weather_grid.csv"))==48
    df = pd.read_csv(OUT/"regional_cases.csv")
    table = pd.read_csv(OUT/"regional_scores.csv")
    for row in table.itertuples():
        group = df[(df.period==row.period)&(df.model==row.model)]
        assert len(group)==row.n and not group.duplicated(["location","year"]).any()
        truth = (group.actual-group.issue).between(0,13)
        assert (truth==group.window).all() and (truth==group.alert).sum()==row.correct
        assert np.isclose((truth==group.alert).mean(),row.accuracy)
        assert np.isclose(abs(group.actual-group.day).mean(),row.mae)
    japan = pd.read_csv(OUT/"japan_update.csv").sort_values(["station","year"])
    old = (japan.actual-japan.decay_6).groupby(japan.station).shift()
    np.testing.assert_allclose(old,japan.prior_error,equal_nan=True)
    actual = pd.read_csv(DATA/"japan_weather.csv")
    previous = japan.merge(actual,on=["station","year","issue","actual"],validate="one_to_one")
    assert len(previous)==104 and (previous.base_day==previous.days6).all()


def check_independent():
    data = pd.read_csv(OUT/"stable_cases.csv")
    selected = data[data.method=="Standard"]
    assert not selected.duplicated(["location","year"]).any()
    assert len(selected)==1218 and (data.trained_through<data.year).all()
    assert (data.loc[data.region=="Japan","trained_through"]==2023).all()
    assert (data.loc[data.method=="Frozen","trained_through"]==2012).all()
    assert not data.isna().any().any()
    for row in pd.read_csv(OUT/"stable_scores.csv").itertuples():
        g = data[(data.region==row.region)&(data.method==row.method)]
        part = g[g.year<=2025] if "-" in row.period else g[g.year==int(row.period)]
        assert len(part)==row.n
        for truth,estimate,task in [("window","probability","window"),("bloom_doy","day","offset")]:
            for metric,value in score(part[truth],part[estimate],task).items():
                assert np.isclose(value,getattr(row,metric),equal_nan=True)
    later = pd.read_csv(OUT/"ch_later_predictions.csv")
    assert len(later)==98 and (later.source=="IFS").sum()==97
    assert (later.window==(later.bloom_doy-later.issue).between(0,13)).all()
    assert not later.duplicated(["location","year"]).any()
    assert (later.bloom_doy>=later.issue).all()
    comp = pd.read_csv(OUT/"forecast_sources.csv").query("method=='IFS'")
    np.testing.assert_allclose(comp.day,selected[selected.region=="Japan"].day)
    bounds = pd.read_csv(OUT/"consistency.csv")
    assert len(bounds)==14 and (bounds.hindsight_max+1e-10>=bounds.accuracy).all()
    assert (bounds.above_85==(bounds.accuracy>.85)).all()
    assert (pd.read_csv(OUT/"stable_settings.csv").groupby("region").size()==5).all()


def check_seasons():
    cases = pd.read_csv(OUT/"seasons/season_cases.csv")
    scores = pd.read_csv(OUT/"seasons/season_scores.csv")
    assert not cases.duplicated(["method","location","year"]).any()
    assert (cases.year>=cases.start).all() and (cases.bloom_doy>=cases.issue).all()
    assert (cases.window==(cases.bloom_doy-cases.issue).between(0,13)).all()
    assert (cases.actual==np.select([cases.offset<=-3,cases.offset>=3],[0,2],1)).all()
    assert (cases.unusual==(cases[["z30","z90"]].abs().max(axis=1)>=1.5)).all()
    assert (cases.inside==(cases.p_inside>cases.cutoff)).all()
    assert cases.groupby("method").size().eq(1402).all()
    for row in scores.query("subset=='All'").itertuples():
        g = cases[(cases.region==row.region)&(cases.period==row.period)&(cases.method==row.method)]
        assert len(g)==row.n
        assert (g.window==g.inside).sum()==row.tp+row.tn
        assert ((g.window==0)&(g.inside==0)).sum()==row.tn
        assert np.isclose(abs(g.day-g.bloom_doy).mean(),row.mae)
        metrics = score(g.actual,g.predicted,"timing")
        for k,v in metrics.items():
            assert np.isclose(v,getattr(row,"timing_"+k))
    current = cases.query("method=='Reference'")
    baseline = pd.read_csv(OUT/"stable_cases.csv").query("method=='Standard'")
    paired = current.merge(baseline,on=["region","location","year"],validate="1:1")
    assert len(paired)==len(baseline)==1218
    np.testing.assert_allclose(paired.day_x,paired.day_y)
    audit = pd.read_csv(OUT/"seasons/kr_overlap.csv")
    assert len(audit)==96 and (audit.bloom_date==audit.full_bloom).sum()==86
    assert (audit.bloom_date!=audit.blooming).all()
    obs = pd.read_csv(DATA/"kr_observations.csv")
    assert len(obs)==573 and obs.station.nunique()==23
    kr = pd.read_csv(DATA/"kr_2023.csv.gz")
    assert kr.year.ge(2023).sum()==86 and (kr.bud_age!=1).all()
    assert (kr.issue==kr.normal.round()-14).all()
    assert not kr.filter(regex=r"^t-").isna().any().any()
    assert pd.read_csv(DATA/"kr_proxy.csv").year.max()<2023
    runs = pd.read_csv(DATA/"kr_ifs.csv")
    issue = pd.to_datetime(runs.year.astype(str)+"-01-01")+pd.to_timedelta(runs.issue-1,unit="D")
    assert len(runs)==56 and (issue-pd.to_datetime(runs.run_utc)==pd.Timedelta(days=1)).all()


def check_outlook():
    folder = OUT/"outlook"
    data = pd.read_csv(folder/"cases.csv")
    prior = pd.read_csv(DATA/"prior_ifs.csv.gz")
    issue = pd.to_datetime(prior.year.astype(str)+"-01-01")+pd.to_timedelta(prior.issue-1,unit="D")
    assert ((issue-pd.to_datetime(prior.valid)).dt.days==prior.lag).all()
    assert prior.lag.between(2,30).all() and (prior.run<prior.valid).all()
    weather = pd.read_csv(DATA/"outlook.csv")
    assert not weather.duplicated(["location","year","model"]).any()
    assert (weather.filter(regex=r"^f[0-9]").count(axis=1)==weather.days).all()
    assert (weather.query("model=='ecmwf_ifs'").days==14).all()
    train = pd.read_csv(DATA/"outlook_training.csv.gz")
    assert train.loc[train.location.str.startswith("Japan/"),"year"].max()==2023
    assert train.loc[train.location.str.startswith("South Korea/"),"year"].max()==2022
    ref = data.query("method=='Seasonal'")
    assert len(ref)==1402
    assert not data.duplicated(["location","year","method"]).any()
    assert data.query("method=='Selected'").shape[0]==1402
    assert data.query("method=='Selected' and region=='South Korea'").horizon.min()==6
    assert (data.window==(data.bloom_doy-data.issue).between(0,13)).all()
    assert (data.day>=data.issue).all()
    keys = ["region","period","method"]
    summary = pd.read_csv(folder/"scores.csv").query("subset=='All'").set_index(keys)
    for key,g in data.groupby(keys):
        row = summary.loc[key]
        assert len(g)==row.n and (g.window==g.inside).sum()==row.correct
        assert ((g.window==0)&(g.inside==0)).sum()==row.tn
        assert ((g.window==1)&(g.inside==0)).sum()==row.fn
        assert np.isclose(abs(g.day-g.bloom_doy).mean(),row.mae)
        assert np.isclose(score(g.actual,g.predicted,"timing")["f1"],row.timing_f1)
    for region,g in ref.groupby("region"):
        folds = pd.read_csv(folder/f"{region}_validation.csv")
        later = pd.read_csv(folder/f"{region}_test.csv")
        assert folds.year.max()<later.year.min()
        assert (later.horizon>0).all()
        assert len(later)==len(g[g.year>=later.year.min()])


def check_files():
    for f in [*ROOT.glob("*.py"), *(ROOT / "src").rglob("*.py")]:
        ast.parse(f.read_text(encoding="utf-8-sig"))
    docs = list(ROOT.glob("*.md"))
    for folder in ("src", "data", "results", "notebooks"):
        docs.extend((ROOT / folder).rglob("*.md"))
    for f in [*docs, *ROOT.glob("notebooks/*.ipynb")]:
        text = f.read_text(encoding="utf-8")
        if f.suffix == ".ipynb":
            book = nbformat.read(f,4)
            nbformat.validate(book)
            for cell in book.cells:
                if cell.cell_type == "code":
                    assert cell.execution_count and all(o.output_type!="error" for o in cell.outputs)
            text = " ".join(c.source for c in book.cells if c.cell_type=="markdown")
        for link in re.findall(r"\]\(([^)]+)\)",text):
            if not link.startswith("https://"):
                assert (f.parent / link).exists(),link


if __name__=="__main__":
    for check in [check_data,check_scores,check_comparisons,check_regions,check_independent,check_inputs,check_seasons,check_outlook,check_files]:
        check()
        print(check.__name__,"passed")
