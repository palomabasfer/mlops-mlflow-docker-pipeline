- **Retraining matters**: a model trained once has a production error of 71.1 bikes per hour over 18 months; retraining every month gives 68.1. Never retraining against monthly: +3.0 bikes (95% CI +2.0 to +3.9; significant).
- **Lowest error**: retrain monthly, recent window with 38.1 bikes; against monthly retraining -30.0 bikes (95% CI -33.0 to -26.8; significant).
- **What you train on matters more than when**: monthly retraining on all history forecasts on average 55 bikes per hour below demand, against 5 bikes per hour below demand with a recent window. Error by window length: 3 months 39.9, 6 months 38.1, 9 months 37.7, 12 months 68.7; all history 68.1. The service was growing, and older data holds the model back.
- **Without a model**: averaging the same hour over recent weeks gives 51.8 bikes; the frozen model gives 71.1.
- **Data drift is a noisy alarm here**: weather shifts with the season, so a PSI above the threshold fires in 18 of 18 months and a Kolmogorov-Smirnov test at 5% in 18 of 18. Retraining on drift trained 18 times and has MAE 68.1. The alarm never stays quiet, so this is just monthly retraining.
- **Does drift predict error?** Across months, the frozen model's error and the largest PSI have Spearman -0.23 (p = 0.35): no clear link.
- **Reacting to error instead** trained 5 times (MAE 70.1); the champion/challenger gate trained 18 and promoted 16 (MAE 69.9).

18 months of production (2011-07 to 2012-12, 13,129 hours); the first model is trained on the 4,250 hours before. Intervals resample whole days.

| Policy | Production MAE (bikes per hour) | Worst month | Models trained | Models promoted |
|---|---|---|---|---|
| Retrain monthly, recent window | 38.1 | 56 | 18 | 18 |
| No model (same hour, last weeks) | 51.8 | 83 | 0 | 0 |
| Retrain every month | 68.1 | 109 | 18 | 18 |
| Retrain on data drift | 68.1 | 109 | 18 | 18 |
| Champion / challenger gate | 69.9 | 113 | 18 | 16 |
| Retrain on error increase | 70.1 | 109 | 5 | 5 |
| Train once, never again | 71.1 | 115 | 1 | 1 |

Paired differences, Benjamini–Hochberg correction:

| Compared with retraining every month | MAE difference (95% CI) | p (BH-adjusted) |
|---|---|---|
| No model (same hour, last weeks) | -16.2 (-19.9, -12.2) | 0.001 (significant) |
| Train once, never again | +3.0 (+2.0, +3.9) | 0.001 (significant) |
| Retrain monthly, recent window | -30.0 (-33.0, -26.8) | 0.001 (significant) |
| Champion / challenger gate | +1.8 (+1.3, +2.3) | 0.001 (significant) |
| Retrain on data drift | +0.0 (+0.0, +0.0) | 1.000 (not significant) |
| Retrain on error increase | +2.0 (+1.5, +2.6) | 0.001 (significant) |

![error by month and drift](results/policies.png)

Serving policy (lowest error): **Retrain monthly, recent window**; 18 versions in the MLflow registry, the last one aliased `champion`.
