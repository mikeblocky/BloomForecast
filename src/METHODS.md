# Reproducing and reading the study

## Latest forecast comparison

Run `python run.py outlook` from BloomForecast. [outlook.py](forecast/outlook.py) separates historic training temperatures from test forecasts and fits the weather, tree and direct classification models. [climate.py](forecast/climate.py) tests station trends and winter response. [assess_outlook.py](forecast/assess_outlook.py) selects the rules on earlier blocks and generates the [current results](../results/outlook/README.md). The packaged inputs need no downloads.

Optional source preparation in the original workspace uses [outlook_history.py](preparation/outlook_history.py) for pre-test Japanese and Korean temperatures, [get_outlook.py](downloads/get_outlook.py) for archived forecasts, [get_station_offsets.py](downloads/get_station_offsets.py) and [align_station.py](downloads/align_station.py) for earlier same-spring weather comparisons. The first uses DuckDB, the parent Japan helper and original data. The downloads need internet access and the original Japanese archive. Cached extracts and reported coverage are fixed in the offline replay.

## Previous seasonal comparison

Use `python run.py seasons` for the [weather and timing tests](forecast/seasons.py). This uses the packaged inputs, earlier Ridge settings and the saved nine-day Japanese predictions. Use `python run.py independent` to rebuild those dependencies as well. The [results guide](../results/seasons/README.md) explains the seven approaches.

The two optional Korean preparation scripts are outside the offline run. They expect the original workspace layout with a sibling data/raw folder. To refresh the prepared observations, place the [source archive](https://zenodo.org/records/23057582) as Prunus.zip in data/raw/korea, retain the original data/raw/international/south_korea.csv and install DuckDB 2.0.1. Run [prepare_korea.py](preparation/prepare_korea.py) and then [korea_forecast.py](downloads/korea_forecast.py) for Open-Meteo data. An online refresh can change coverage. The packaged run fixes the original 56 available forecasts and checks their dates.

## Current workflow without error corrections

Run `python run.py independent` from the project folder. It needs only the packaged inputs. The main outputs are [here](../results/README.md). Earlier corrected model results are retained for comparison.

- [spring_inputs.py](forecast/spring_inputs.py) constructs features. Plant reports are masked to issue minus two days, or seven in the delay check. Local reports and distance-weighted progress at other sites use only visible events. Reporting times are assumptions because the archive records event dates. Swiss station histories end two days before issue. The indexed temperature columns are shifted one position to align the two 120-day summaries. Japan uses observations through the previous day.
- [independent.py](forecast/independent.py) screens 72 configurations per region. [stable_dates.py](forecast/stable_dates.py) ranks 36 Ridge settings per region on three earlier blocks. The training length column labelled years uses zero for all available records. The site intercept and optional time slope are jointly fitted coefficients. A 20-year candidate limits coefficient fitting to those years while the weather reference uses all earlier data. No model reads prior predictions. The final date is the mean of the top five. A normal approximation with the root mean validation MSE converts dates to probabilities.
- Japanese coefficients stop in 2023. Archived JMA GSM temperatures cover 2021–23. Older years use observed temperatures as proxies, including the earlier validation blocks. ECMWF IFS forecasts are used for 2024–26. The Japanese 2026 outcomes come from the parent JMA snapshots described below. [season_checks.py](regional/season_checks.py) compares JMA with IFS and uses IFS for 12 missing JMA days in 2026. [longer_weather.py](regional/longer_weather.py) uses observed weather for the extra training days and archived weather for test days.
- Switzerland uses annual refits and a separate frozen model through 2012. [new_switzerland.py](regional/new_switzerland.py) evaluates 98 eligible records in 2024–25. Each Swiss run starts at 00 UTC the previous day. Daily means use UTC. One missing run uses pre-2013 climatology. Forecast temperature proxies are confined to training for this experiment. Compare different inputs on these same 98 rows.

### Optional regional data preparation

The parent plants archive is needed only for raw reconstruction. [get_spring.py](downloads/get_spring.py) fetches public Swiss plant records. [get_gsm.py](downloads/get_gsm.py) adds the archived Japanese weather comparison. [prepare_independent.py](preparation/prepare_independent.py) builds the two original panels. [swiss_followup.py](downloads/swiss_followup.py) downloads the additional IFS runs. From this directory, `python -c "from regional.new_switzerland import collect; collect()"` and `python -c "from regional.longer_weather import collect; collect()"` build the last two extracts. The older local weather preparation must already be available. All extracts are supplied in the ZIP.

## Targets and eligibility

One location-year is one recorded event. Japan uses full bloom, South Korea first flowering and Switzerland peak bloom. Day numbers start at 1 on January 1. Site medians require at least six historical records. The issue date is the rounded median minus 14 days. Before forecasting, an observer must confirm the event has not occurred earlier. In historical testing we reconstruct this from archived dates.

- **window** is 1 if bloom occurs on issue day through issue + 13 inclusive and 0 otherwise.
- **offset** is the observed day minus the unrounded site median. Negative means early.
- **timing** uses 0 for at least three days early, 2 for at least three days late and 1 between them.
- **status** records insufficient history, already bloomed or eligible. Coverage in data/coverage.csv describes the starting sample. The separate results/coverage.csv measures forecasts retained under a review rule.
- **station_ok** indicates a usable Japanese local temperature window. Other sites use grid temperatures.

## Weather

Numbers after field names are window lengths ending on the day before issue. The 120-day grid window must contain no missing readings. Temperatures are in °C. temp is mean daily temperature, high and low average extremes, range averages daily high minus low, heat sums positive degrees above 5°C and chill counts days between 0 and 7°C. force averages exp((temperature − 15) / 10). The station version uses mean temperatures, with s_ columns created by models.load. Rain uses log(1 + mean daily precipitation), rh averages relative humidity and sun averages incoming shortwave radiation. A missing moisture window becomes a zero departure after subtracting the training site mean.

## Selection and evaluation

- [folds.csv](../results/folds.csv) contains 525 scores, three chronological blocks for each of 175 task and setting combinations. [grid.csv](../results/grid.csv) averages blocks equally. The last block ends in 2012. The original grid uses only earlier blocks for selection. Earlier work had already examined later years. Treat the study as retrospective.
- [shortlist.csv](../results/shortlist.csv) chooses Brier loss for window predictions, 1 minus macro F1 for timing and mean absolute error for dates. Logistic value is C, Gaussian NB value is smoothing, Ridge value is alpha. XGBoost values 0–3 index depth, tree count and learning rate in models.TREES.
- [thresholds.csv](../results/thresholds.csv) compares adjusted and unadjusted probabilities on the last two validation blocks. Each calibration fit uses predictions from earlier blocks. The feature shortlist used all three blocks, so these tuning scores are not independent. [rules.csv](../results/rules.csv) retains the lower-Brier method per family and then the most accurate cutoff. XGBoost and naive Bayes use calibration. Logistic and Ridge use raw probabilities.
- [benchmark.csv](../results/benchmark.csv) is frozen through 2012. The rows labelled raw apply 0.5 to the probability before calibration. The named families apply the rules above. [annual.csv](../results/annual.csv) refits at the beginning of each year using only completed years. The reference medians stay fixed at their 2012 values. Prior refers to the original local specification, refitted when reporting annual scores. The window and timing models use logistic C = 0.1. The date model uses Ridge alpha = 500. Annual results use these inputs even after other models have been tuned.
- [overview.csv](../results/overview.csv) summarises the annual local models. Low and high cover the middle 95% of 5,000 whole-year bootstrap draws. Delta is annual minus fixed accuracy on the same cases. Accuracy, precision, recall, F1 and coverage are proportions. Precision, recall and F1 average classes equally. TN and TP are correct outside and inside decisions. FP is a false alarm, FN a miss. P90 is the 90th percentile of absolute date error. Bias equals predicted minus observed days.
- [extra.csv](../results/extra.csv) and [field.csv](../results/field.csv) contain separate feature tests. The latter assumes two days between an event and the availability of a report from another site. This assumption is unverified. Neither trial is the primary result.
- [pilot_later.csv](../results/pilot_later.csv) checks the local model on refreshed NASA inputs. [japan_later.csv](../results/japan_later.csv) uses shortlisted station-compatible models. The updated versions fit through 2023, then forecast both later years without incorporating 2024 outcomes. [weather_check.csv](../results/weather_check.csv) compares a different Japanese Ridge system with 0, 6 and 9 forecast days on exactly the same 104 cases. It also uses other earlier reports and local historical corrections. Its benefits cannot be attributed solely to future weather when comparing it with the pooled models.

## Follow-up experiments

Run `python run.py rebuild` from the [project folder](../README.md) to repeat the steps. The sequence is listed in [run.py](../run.py). The prepared tables are sufficient. Only the optional raw source scripts below need the original archive.

- [refine.py](experiments/refine.py) tests 44 combinations of seasons, climate, region and penalties. [recency.py](experiments/recency.py) compares equal weights with three half-lives. [robust.py](experiments/robust.py) reduces training weights for large date errors.
- [calibrate.py](experiments/calibrate.py) translates date estimates to classes or a window vote. It retains the observed labels. The boundary search uses 1995–2012 only.
- [calendar_test.py](experiments/calendar_test.py) adds a leap-year indicator and the rounding difference to the original local inputs. Both are available before a site blooms.
- [compare.py](experiments/compare.py) matches site and year across methods. Both predictions stay together in each resampled year. [verify.py](checks/verify.py) checks the saved data, scores, inputs and notebook links.
- [pilot.py](pilot.py) runs the original and calendar models on the Kyoto example. A current season needs a new fit and prospective testing.

## Regional weather experiments

Use `python run.py weather` from the project folder. The compressed daily inputs, specialist scores and all benchmark tables are included.

1. [japan_trial.py](regional/japan_trial.py) uses 150 past days plus up to nine future days. The future columns in japan_daily.csv.gz contain proxy observations before 2024 and archived IFS forecasts from 2024 onwards. This makes the proxy validation optimistic.
2. [swiss_trial.py](regional/swiss_trial.py) compares local and grid temperatures. [site_bias.py](regional/site_bias.py) tests adjustments based on previous years. [swiss_dates.py](regional/swiss_dates.py) fits the pooled model each year, uses earlier residuals at each Swiss site and chooses settings using only 1995–2012. Each block has a fixed historical median. A half-life of five halves the weight for every five years of age. Shrinkage adds observations of zero error.
3. [region_scores.py](regional/region_scores.py) matches cases and produces the final tables. The station logistic and weather-only rows use separately selected regression models for date error. Japan's six-day specialist is a saved output of the parent archive, with a fixed fit through 2023 for 2024–25 and a refit through 2025 for 2026. Scores in japan_specialist.csv come from scripts/benchmark_roc.py in the parent project. Its underlying code and raw archive are required to refit that specialist. The 2026 outcomes are the prior-year fields from the archived JMA pages labelled 2027. Treat them as a historical check. The saved outputs cannot establish the actual time each observation was public.
4. For an optional raw refresh, [get_swiss.py](downloads/get_swiss.py) downloads public daily MeteoSwiss files. [local_weather.py](preparation/local_weather.py) reads them alongside the parent archives and builds the extracts. Temperature histories for Swiss stations stop two days before issue. A 30 m elevation difference carries the same matching penalty as one kilometre of horizontal distance. A site with less than 90% valid readings falls back to NASA data. Confirm all 132 station downloads before refreshing. The included extracts already cover all evaluation cases.

## Optional original-source rebuild

Run individual scripts from the src folder using module names, for example `python -m preparation.prepare`. These commands need the parent plants archive. The ZIP supplies the processed inputs, including the matched Japan replay. Do not run the source builders to read the notebooks.

1. [prepare.py](preparation/prepare.py) builds the core splits from the parent's data/processed/jma_paired.csv and data/raw/international and nasa_power files.
2. [station.py](preparation/station.py) reads GHCN .dly records and generates the station files and later_japan.csv. It rejects quality flags and interpolates only inside the pre-issue window.
3. [moisture.py](preparation/moisture.py) reads the parent power_extra archive. [power_update.py](downloads/power_update.py) requests public NASA POWER Daily v2 grid temperatures, October 2023 to May 2025, and resumes from data/power_later.csv. The prepared update already covers 52 sites.
4. [weather_replay.py](preparation/weather_replay.py) uses the parent src modules, JMA/GHCN inputs, reports/ifs_mix_predictions.csv and archived IFS runs. It checks every resulting date against the earlier archive. The operational availability of every historical input was not independently recorded. Run [diagnostics.py](baseline/diagnostics.py) on the supplied extract for standalone scores.
