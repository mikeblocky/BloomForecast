"""Rebuild the three chronological splits from the original plants archive."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = ROOT.parent / "data" / "raw"


def observations():
    japan = pd.read_csv(RAW.parent / "processed/jma_paired.csv")
    japan = japan.rename(columns={"full_doy": "bloom_doy"})
    frames = [japan.assign(country="Japan")]
    for name, country in [("meteoswiss", "Switzerland"), ("south_korea", "South Korea")]:
        df = pd.read_csv(RAW / f"international/{name}.csv")
        assert (pd.to_datetime(df.bloom_date).dt.day_of_year == df.bloom_doy).all()
        frames.append(df.assign(country=country))
    cols = ["country", "location", "year", "bloom_doy"]
    obs = pd.concat([f[cols] for f in frames], ignore_index=True)
    obs = obs.query("1982 <= year <= 2023").dropna(subset=["bloom_doy"])
    assert not obs.duplicated(["location", "year"]).any()
    return obs


@lru_cache(None)
def temperatures(site):
    filename = site.replace("/", "__").replace(" ", "_") + ".csv"
    df = pd.read_csv(RAW / "nasa_power" / filename)
    dates = pd.date_range("1981-01-01", periods=len(df))
    assert (df.YEAR == dates.year).all() and (df.DOY == dates.day_of_year).all()
    return df[["T2M", "T2M_MAX", "T2M_MIN"]].replace(-999, np.nan).to_numpy()


def weather(site, year, issue):
    stop = (pd.Timestamp(year, 1, 1) - pd.Timestamp(1981, 1, 1)).days + issue - 1
    window = temperatures(site)[stop - 120:stop]
    return summarize(window)


def summarize(window):
    assert window.shape == (120, 3) and np.isfinite(window).all()
    mean, high, low = window.T
    features = {}
    for days in [7, 14, 30, 45, 60, 90, 120]:
        features[f"force{days}"] = np.exp((mean[-days:] - 15) / 10).mean()
        features[f"temp{days}"] = mean[-days:].mean()
        features[f"heat{days}"] = np.maximum(mean[-days:] - 5, 0).sum()
        features[f"range{days}"] = (high[-days:] - low[-days:]).mean()
    features["high30"] = high[-30:].mean()
    features["low30"] = low[-30:].mean()
    features["chill"] = ((mean >= 0) & (mean <= 7)).sum()
    return features


def prepare(obs, start, end):
    history = obs[obs.year < start].groupby("location").bloom_doy
    normals = history.median()[history.size() >= 6]
    frame = obs[obs.year <= end].copy()
    frame["normal"] = frame.location.map(normals)
    frame["issue"] = frame.normal.round() - 14
    frame["status"] = np.select(
        [frame.normal.isna(), frame.bloom_doy < frame.issue],
        ["short history", "already bloomed"], default="eligible")
    audit = frame[frame.year >= start].groupby(["country", "status"]).size()
    print(start, audit.unstack(fill_value=0))
    if start == 2013:
        frame.to_csv(DATA / "coverage.csv", index=False)
    frame = frame.query("status == 'eligible'").reset_index(drop=True)
    frame["issue"] = frame.issue.astype(int)
    rows = [weather(r.location, r.year, r.issue) for r in frame.itertuples()]
    df = frame.join(pd.DataFrame(rows))
    df["offset"] = df.bloom_doy - df.normal
    df["timing"] = np.select([df.offset <= -3, df.offset >= 3], [0, 2], default=1)
    df["window"] = (df.bloom_doy < df.issue + 14).astype(int)
    df.to_csv(DATA / f"split_{start}.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    obs = observations()
    for start, end in [(1995, 2000), (2001, 2006), (2007, 2012), (2013, 2023)]:
        prepare(obs, start, end)



