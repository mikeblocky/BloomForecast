# Extended forecast results

Start with [comparison.csv](comparison.csv). The [annual audit](annual.csv) counts how many more correct calls were needed for strictly more than 80% in Korea and 85% in each other region. The subset column is the year. [scores.csv](scores.csv) also contains unusual cases and full periods. These groups overlap.

## Which comparison to read

- Seasonal is the previous study on exactly the same cases. No year is removed.
- Selected uses the earlier [validation grid](validation.csv). Japan uses Extra Trees for dates and window alerts, plus the winter model for timing. South Korea uses the winter model and Switzerland uses the local model. Actual early and late labels stay at least three days from the median. The fitted cutoffs for assigning timing classes are three days in Japan, two in Korea and 2.5 in Switzerland.
- Agreement requires both Seasonal and Selected to call an event inside. It adopts a late warning from either model, otherwise it takes the Selected timing label. This follow-up policy was explored after the initial comparison.
- Consensus averages date estimates. For Japan and Switzerland it uses the prior seasonal date, full50 and Extra Trees. For Korea it uses combined500, the eight-Ridge mean and Extra Trees. Outside priority uses the same date with an alert cutoff one day earlier.
- Local and Chill are the two station-trend models. The eight Ridge alternatives use two penalties and four feature sets. Heat is accumulated spring warmth, full includes thermal and plant features, combined joins heat with plant observations, and rate expresses excess warmth as days. The number at the end is the Ridge penalty. Trees uses Extra Trees. The mean averages all eight Ridge predictions.

## Interpreting the data

[Cases](cases.csv) include the outcome, issue, prediction and weather coverage. A horizon of zero means that the previous Swiss prediction was retained for 2013–18. The new comparison begins in 2019. The earlier Swiss years provided proxy validation only. A blank horizon for Seasonal refers to its original inputs. Degrees is a same-spring weather adjustment in °C. It never uses earlier flowering prediction errors.

TN counts correctly recognised outside events. FP is a false inside alert. FN is a missed inside bloom. TP is a correct inside alert. In [three-class confusion counts](confusion.csv), rows are observed classes and columns are predictions. The macro F1 calculation includes all three labels, with zero assigned to an absent label.

[Challengers](challengers.csv) gives all fixed settings at their default boundaries. The two direct classifiers share the mean Ridge date for the regression comparison. Region-specific test and validation files contain the estimated days or classifier margins before threshold selection. Raw files retain results without station temperature alignment. [Climate predictions](climate.csv) record the local and winter fits.

Observed temperatures fill training and some validation horizons. Only archived forecasts supply post-issue test temperatures. The older Swiss calls use their original past-only inputs. This study reuses previously examined years. The results need confirmation on future seasons.
