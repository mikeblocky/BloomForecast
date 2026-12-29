# BloomForecast source guide

For the final results, start with [notebook 08](../notebooks/08_final_results.ipynb). To see how a forecast becomes a result, read these three files in order.

1. [spring_inputs.py](forecast/spring_inputs.py) builds features from weather and plant reports available on the issue date.
2. [outlook.py](forecast/outlook.py) fits models for different lengths of weather forecast.
3. [assess_outlook.py](forecast/assess_outlook.py) chooses rules using earlier seasons and produces the [comparison table](../results/outlook/comparison.csv).

[models.py](models.py) holds shared data loading, model definitions and scoring. [pilot.py](pilot.py) runs the Kyoto example from notebook 07.

## Where to find each stage

| Folder | What it contains |
|---|---|
| [forecast](forecast/) | Regional forecasts, seasonal models and the latest comparison |
| [baseline](baseline/) | First model search, fixed test, annual refits and diagnostics |
| [experiments](experiments/) | Calendar features, recency, calibration and paired comparisons |
| [regional](regional/) | Earlier Japanese and Swiss weather trials and stability checks |
| [checks](checks/) | Notebook execution and checks on saved data, scores and links |
| [preparation](preparation/) | Optional processing of the original source archives |
| [downloads](downloads/) | Optional downloads of observations and weather forecasts |

## Running the project

From the [BloomForecast folder](../), use [run.py](../run.py). The prepared data are included.

| Command | Effect |
|---|---|
| `python run.py check` | Verify the saved outputs and links |
| `python run.py demo` | Run the Kyoto example |
| `python run.py notebooks` | Execute all eight notebooks and save their outputs |
| `python run.py outlook` | Refit the latest comparison and refresh the notebooks |
| `python run.py rebuild` | Repeat the full offline study, including earlier experiments |

To run a single step from inside this folder, use its module name, for example `python -m checks.verify`. See [Methods](METHODS.md) for intermediate runs, score definitions and the original archive requirements.
