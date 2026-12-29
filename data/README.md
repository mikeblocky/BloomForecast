# Prepared inputs

These files support an offline replay. [Study sources and usage terms](../SOURCES.md) cover the observations and forecasts. The original KMA notice is included [here](KOGL-Type-1-NOTICE.md).

| Files | Purpose |
|---|---|
| split, station, moisture and swiss files with a year | Earlier training and validation periods. The year identifies the first forecast year in that split. |
| jp, japan and later_japan files | Japanese bloom observations, station temperatures and weather forecasts. |
| ch files and swiss_links | Swiss plant stages, station matching and the later 2024–25 weather test. |
| kr_observations | First flowering, full bloom where available and germination observations at 23 Korean stations. |
| kr_2010, kr_2014, kr_2018 and kr_2023 | Korean histories with 120 pre-issue temperatures, previous bud reports and the target for each split. A bud age of zero means no usable report. |
| kr_proxy | Observed future temperatures for training years through 2022 only. |
| kr_ifs | Nine daily means from 56 archived ECMWF forecasts. The run date is in UTC and each temperature day is in Korean local time. |
| outlook | Archived JMA and ECMWF forecast means. The days column counts complete days. Source gaps remain blank. |
| outlook_training | Observed temperatures allowed as training and validation proxies only. Korean rows end in 2022 and Japanese rows in 2023. |
| prior_ifs and station_offsets | Pre-issue thermometer comparisons for Japan and Korea. Zero available days means no adjustment from that source. |

Weather forecasts from ECMWF and JMA via [Open-Meteo Single Runs](https://open-meteo.com/en/docs/single-runs-api) and [Previous Runs](https://open-meteo.com/en/docs/previous-runs-api), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include aggregation of hourly temperatures, station alignment and local adjustments.

The Korean data are derived from Kim et al. (2026), [Zenodo release 1.0.0](https://zenodo.org/records/23057582). Research contributions are CC BY 4.0. KMA observations and station information are under KOGL Type 1. Changes include local date conversion, quality checks, interpolation, new windows and targets. The forecasts are research estimates.
