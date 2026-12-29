# Data sources and credits

- Source: [MeteoSwiss spring observations](https://opendatadocs.meteoswiss.ch/a-data-groundbased/a9-phenological-observations). Open use with attribution. Plant stage dates were matched to the original sites and masked before generating predictors.
- [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api) and [Single Runs](https://open-meteo.com/en/docs/single-runs-api), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). JMA GSM and ECMWF IFS hourly forecasts were aggregated to daily temperatures. See [method details](src/METHODS.md) for proxies, missing forecasts and issue timing.

- Source: [MeteoSwiss](https://opendatadocs.meteoswiss.ch/a-data-groundbased/a1-automatic-weather-stations). SwissMetNet daily station observations, open use with source attribution. Matched to bloom sites, filtered and aggregated locally.


- Source: [Japan Meteorological Agency](https://www.data.jma.go.jp/sakura/data/download_ruinenchi.html), full bloom series 005. [Public Data License Version 1.0](https://www.jma.go.jp/jma/en/copyright.html), subject to special notices.
- Source: [Korea Meteorological Administration](https://www.data.go.kr/data/15043643/fileData.do), seasonal observations, Korea Open Government License Type 1 (attribution).
- Source: [MeteoSwiss](https://opendata.swiss/en/dataset/phanologische-beobachtungen1). Open use. Must provide the source.
- Swiss and Korean data were matched to the [GMU competition archive](https://github.com/GMU-CherryBlossomCompetition/peak-bloom-prediction/blob/main/data/README.md).
- For the new first-flowering panel, [Kim et al. (2026), version 1.0.0](https://zenodo.org/records/23057582) provided processed observations at 23 stations. The authors’ original research contributions are CC BY 4.0. Korea Meteorological Administration observations and station information are KOGL Type 1. See the [original notice](data/KOGL-Type-1-NOTICE.md). We recomputed local dates, weather windows and labels. KMA did not issue these forecasts. Archived ECMWF IFS temperatures for Korea and Switzerland also come from Open-Meteo under CC BY 4.0.
- NASA Langley Research Center POWER Project, funded by the NASA Earth Science Division. Daily API v2, AG community. Local archive and later Japan grid data accessed 21 December 2026. [NASA Earth science data policy](https://www.earthdata.nasa.gov/engage/open-data-services-software-policies/data-information-policy) and [POWER attribution guidance](https://power.larc.nasa.gov/docs/referencing/). POWER requests notification of publication or redistribution. No single CC licence was verified for the merged data.
- Japanese station temperatures from [NOAA NCEI GHCN-Daily](https://www.ncei.noaa.gov/pub/data/cdo/documentation/GHCND_documentation.pdf). Research and education permitted. Check the underlying national conditions for commercial use. Missing values, quality flags, daily means and summaries are processed locally.
- Japan weather replay uses ECMWF IFS forecasts via the [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Hourly forecasts were aggregated into daily means.
- [Kyoto Travel](https://www.kyoto.travel/en/getting-around/getting-around-kyoto-by-bus/) supplies transport context only. No bus counts were used.
