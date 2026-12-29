"""Offline entry point. From BloomForecast run python run.py --help."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
# Each command starts at its named stage and runs through the final checks.
STEPS = {
    "rebuild": [
        "baseline.tune", "baseline.evaluate", "baseline.replay", "baseline.extra",
        "baseline.field", "baseline.later", "pilot --check", "baseline.diagnostics",
        "experiments.refine", "experiments.recency", "experiments.calibrate",
        "experiments.robust", "experiments.calendar_test", "experiments.compare",
    ],
    "weather": [
        "regional.japan_trial", "regional.swiss_trial", "regional.site_bias",
        "regional.swiss_dates", "regional.region_scores",
    ],
    "independent": [
        "forecast.independent", "forecast.stable_dates", "regional.new_switzerland",
        "regional.season_checks", "regional.longer_weather", "regional.season_chart",
    ],
    "seasons": ["forecast.seasons"],
    "outlook": ["forecast.outlook", "forecast.climate", "forecast.assess_outlook"],
    "notebooks": ["checks.render_notebooks"],
    "check": ["checks.verify"],
}


def run(step):
    name, *args = step.split()
    print(f"Running {name}", flush=True)
    subprocess.run([sys.executable, "-B", "-m", name, *args],
                   cwd=ROOT / "src", check=True)


def show_results():
    import pandas as pd
    original = pd.read_csv(ROOT / "results" / "overview.csv").set_index("region")
    calendar = pd.read_csv(ROOT / "results" / "calendar_scores.csv")
    main = calendar[calendar.period == "2013-23"].set_index("region")
    report = original[["n", "always_yes", "accuracy", "mae"]].copy()
    report["calendar_accuracy"] = main.loc[main.task == "window", "accuracy"]
    report["calendar_mae"] = main.loc[main.task == "offset", "mae"]
    print("Annual replay 2013-23. MAE is in days.")
    print(report.rename(columns={"accuracy":"original_accuracy","mae":"original_mae"})
          .round(4).to_string())
    print("No previous error adjustment. Every eligible case is scored.")
    scores = pd.read_csv(ROOT/"results"/"stable_scores.csv").query("method == 'Standard'")
    print(scores[["region","period","n","correct","accuracy","f1","mae"]].round(4).to_string(index=False))
    print("Additional Swiss test with forecast weather and earlier plant reports")
    later = pd.read_csv(ROOT/"results"/"ch_later_scores.csv").query("model == 'forecast_stages'")
    print(later[["period","n","always_yes","accuracy","f1","mae"]].round(4).to_string(index=False))
    print("Weather stress and outside events. All eligible forecasts.")
    seasons = pd.read_csv(ROOT/"results/seasons/season_scores.csv").query("subset=='All'")
    print(seasons[["region","period","method","n","accuracy","outside_recall","fn",
                   "timing_accuracy","timing_f1","mae"]].round(4).to_string(index=False))
    print("Latest outlook comparison. Earlier Swiss years retain their original calls.")
    table = pd.read_csv(ROOT/"results/outlook/scores.csv").query("subset=='All'")
    print(table[table.method.isin(["Seasonal","Selected","Consensus","Outside priority"])][
        ["region","period","method","n","accuracy","tn","fn","timing_accuracy","timing_f1","mae"]
        ].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check saved results, replay Kyoto or repeat the study.")
    parser.add_argument("action", nargs="?", default="check", choices=["demo", *STEPS],
                        help="rebuild replaces result files and notebook outputs")
    action = parser.parse_args().action
    os.environ["MPLBACKEND"] = "Agg"
    if action == "demo":
        run("pilot")
    else:
        stages = list(STEPS)
        for stage in stages[stages.index(action):]:
            for step in STEPS[stage]:
                run(step)
        show_results()
