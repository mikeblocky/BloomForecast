"""Optional Japan replay. Run beside the original plants archive to rebuild the extract."""
import sys
from pathlib import Path
from datetime import date, timedelta
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE.parent))
from src.decay import DecayRidge
from src.ifs_advance import load_ifs


def rebuild():
    raw = pd.read_csv(HERE.parent / "data/processed/jma_paired.csv")
    archive = load_ifs()
    past = raw[raw.year < 2024]
    events = raw[raw.year.between(2024, 2025)]
    model = DecayRidge(0).fit(past, 2024)
    df, x, total = model.prepare(events)
    assert len(df) == total == 104
    weather = np.array([archive[r.station, date(r.year, 1, 1) + timedelta(days=r.issue-1)]
                        for r in df.itertuples()])
    inputs = df[["station", "year", "issue", "base"]]
    out = df[["location","station","year","issue","actual"]].copy()
    for h in [0, 6, 9]:
        if h:
            model = DecayRidge(h).fit(past, 2024)
        out[f"days{h}"] = model.predict(inputs, x, events, weather[:, :h])["decay"]
    reference = pd.read_csv(HERE.parent / "reports/ifs_mix_predictions.csv")
    matched = out.merge(reference, on=["station","year","issue","actual"], validate="one_to_one")
    assert len(matched) == 104
    for h in [0, 6, 9]:
        np.testing.assert_array_equal(matched[f"days{h}"], matched[f"decay_{h}"])
    out.to_csv(HERE / "data/japan_weather.csv",index=False)
    print("Replayed all 104 matching station-years for three forecast horizons.")


if __name__ == "__main__":
    with threadpool_limits(1):
        rebuild()

