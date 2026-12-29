# Weather, outside events and timing

Start with [comparison.csv](comparison.csv). It gives the full sample and unusual cases for each model. Use [season_scores.csv](season_scores.csv) for individual years, warm and cold groups, stressed seasons and matched weather coverage. Subsets overlap. Never sum them.

## How to read the scores

- The inside class covers issue day through day 13. The window opens 14 days before the rounded local median. A tree already in bloom before issue cannot receive this forecast.
- TN counts outside events correctly detected. FP counts false bloom alerts. FN counts missed inside blooms. TP counts correct inside alerts. Outside recall is TN divided by TN plus FP. An empty recall means there were no examples of that class.
- For timing, early means at least three days before the unrounded site median. Late means at least three days after it. The middle group is usual. Macro F1 uses all three labels, assigning zero to an absent class. [Confusion counts](season_confusion.csv) have observed labels in rows and predictions in columns.
- The 30-day or 90-day temperature mean must be at least 1.5 historical standard deviations from its site mean to flag a case. The sign of the sum of the two departures separates warm and cold flags. A stressed season has at least 25% flagged cases. The older Swiss weather reference stays fixed through 2012. These are retrospective diagnostic thresholds.
- [Case records](season_cases.csv) use one row per method and eligible site-year. Scores use the inside probability and the row's cutoff. Use the inside column for final decisions. Probabilities are model estimates. A score above 0.55 is an alert when the cutoff is 0.55.

## Seven comparisons

| Method | What changes |
|---|---|
| Reference | Original correction-free Ridge estimates, or a past-weather and local bud model for Korea. |
| Tuned | Earlier validation blocks choose a threshold, a timing rule and a date model separately. |
| Cautious | At least two-thirds probability required for an inside alert. More outside detections can mean more missed blooms. |
| Extended | Nine forecast days in Japan and where available in Korea. Swiss data stay unchanged. |
| Moderated | Extended dates with a 0.55 cutoff. Timing thresholds move halfway back towards ±3 days. |
| Seasonal | Fit separate validation rules by weather group. Average six and nine forecast days in Japan. Add regional Korean buds and flowers and average past and forecast models where available. Swiss dates stay unchanged. |
| Mixed | Average the seasonal and ordinary logistic window probabilities. Use the logistic timing class if ordinary and balanced logistic regression agree. Otherwise keep the seasonal class. |

The later Swiss cohort transfers the earlier Swiss rules to a different station and forecast model. Comparisons were explored on previously inspected seasons. A new season is needed for independent validation.

## Audit trail

- [Validation predictions](season_folds.csv), [first search](season_grid.csv) and [weather rules](season_policies.csv). The last file stores the selected timing cutoffs before shrinking halfway towards ±3.
- [Korean date overlap](kr_overlap.csv) and [coverage](kr_coverage.csv). Filter coverage to start 2023 and evaluation true for the 92 candidates in the final split.
- [Source and usage terms](../../SOURCES.md) and [KMA attribution](../../data/KOGL-Type-1-NOTICE.md).
