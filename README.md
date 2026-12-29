# BloomForecast

This study tests whether cherry trees will bloom in the next 14 days at sites in Japan, South Korea and Switzerland. It also estimates the bloom date.

## Run locally

Use Python 3.14. From the repository root in PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

The default command checks the saved results. To refit the models and refresh all eight notebooks, run

```powershell
.\.venv\Scripts\python.exe run.py rebuild
```

Both commands work offline after installation. The rebuild uses the [prepared data](data/README.md) and overwrites generated results and notebook outputs.

See the [final notebook](notebooks/08_final_results.ipynb) for the analysis or [comparison.csv](results/outlook/comparison.csv) for the scores.

[Data sources and credits](SOURCES.md)
