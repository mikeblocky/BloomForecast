"""Optional raw rebuild. Replace Japan's grid estimates with GHCN-Daily observations."""
from calendar import monthrange
from functools import lru_cache
import numpy as np
import pandas as pd
from preparation.prepare import DATA, RAW, ROOT, summarize

START = pd.Timestamp("1981-01-01")


@lru_cache(None)
def station(code):
    values = np.full(((pd.Timestamp("2026-01-01") - START).days, 3), np.nan)
    fields = {b"TAVG": 0, b"TMAX": 1, b"TMIN": 2}
    for line in (RAW / "ghcn" / f"{code}.dly").read_bytes().splitlines():
        year, month = int(line[11:15]), int(line[15:17])
        column = fields.get(line[17:21])
        if column is None or not 1981 <= year <= 2025:
            continue
        start = (pd.Timestamp(year, month, 1) - START).days
        for day in range(monthrange(year, month)[1]):
            pos = 21 + 8 * day
            value = int(line[pos:pos+5])
            if value != -9999 and line[pos+6:pos+7] == b" ":
                values[start + day, column] = value / 10
    mean, high, low = values.T
    values[:, 0] = np.where(np.isfinite(mean), mean, (high + low) / 2)
    return values


def weather(code, year, issue):
    stop = (pd.Timestamp(year, 1, 1) - START).days + int(issue) - 1
    days = station(code)[stop - 120:stop].copy()
    mean = days[:, 0]
    if np.isfinite(mean).mean() < .8:
        return None
    # Interpolate only within this historical window, never across issue day.
    mean = pd.Series(mean).interpolate(limit_direction="both").to_numpy()
    stats = summarize(np.column_stack([mean, mean, mean]))
    return {k: v for k, v in stats.items() if k.startswith(("temp", "heat", "force", "chill"))}


def rebuild():
    obs = pd.read_csv(RAW.parent / "processed/jma_paired.csv")
    codes = obs.set_index("location").station.to_dict()
    for year in [1995, 2001, 2007, 2013]:
        df = pd.read_csv(DATA / f"split_{year}.csv")
        japan = df.query("country == 'Japan'").copy()
        if year == 2013:
            later = obs.query("2024 <= year <= 2025").dropna(subset="full_doy").copy()
            later["country"] = "Japan"
            later["normal"] = later.location.map(japan.set_index("location").normal.to_dict())
            later["issue"] = later.normal.round() - 14
            later["bloom_doy"] = later.full_doy
            later["offset"] = later.bloom_doy - later.normal
            later["window"] = (later.bloom_doy < later.issue + 14).astype(int)
            later["timing"] = np.select([later.offset <= -3, later.offset >= 3], [0, 2], default=1)
            later["status"] = "eligible"
            later[["location", "year", "country", "normal", "issue", "bloom_doy",
                   "window", "timing", "offset"]].to_csv(DATA / "later_japan.csv", index=False)
            print("Later records and eligible", len(later), (later.bloom_doy >= later.issue).sum())
            japan = pd.concat([japan, later[later.bloom_doy >= later.issue].reindex(columns=df.columns)])
        rows = []
        for r in japan.itertuples():
            features = weather(codes[r.location], r.year, r.issue)
            if features is not None:
                rows.append(dict(location=r.location, year=r.year, **features))
        local = pd.DataFrame(rows)
        local.to_csv(DATA / f"station_{year}.csv", index=False, float_format="%.7f")
        print(year, len(local), "station windows out of", len(japan), flush=True)


if __name__ == "__main__":
    rebuild()
