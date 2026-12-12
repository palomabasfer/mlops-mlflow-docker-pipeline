# Methodology

## Replay
For each month from July 2011 to December 2012, a policy sees only earlier months. It may train; its champion then
forecasts every hour of the month. The error is the mean absolute error in rentals per hour.

## Model
`HistGradientBoostingRegressor` with a Poisson loss on season, month, hour, holiday, weekday, working day, weather
type, temperature, felt temperature, humidity and wind. `casual` and `registered` sum to the target and are excluded.
The year is excluded: in production the model cannot know how much the service will have grown.

## Policies
| Policy | Trains | Replaces the champion |
|---|---|---|
| No model | never | mean of the same weekday and hour over the last 4 weeks |
| Never | once | never |
| Monthly | every month, all history | always |
| Recent window | every month, last 6 months (3, 9, 12 as a check) | always |
| Gate | every month, all history up to the month before last | only if better on last month |
| Drift | when a weather variable has PSI > 0.2 in the last month against the champion's training data | always |
| Error | when last month's MAE > 1.25 × the champion's reference MAE (its last 14 training days) | always |

## Statistics
Policies are compared with monthly retraining on the same hours. Intervals come from resampling whole days;
p-values are corrected with Benjamini-Hochberg.

## Registry
Every training is an MLflow run. The policy with the lowest error is replayed once more, storing each promoted
model as a registry version; the `champion` alias points at the last one, and the API loads that alias.

## Limits
One city, one replay. The serving policy and the 6-month window were judged on the same replay. Weather is observed
rather than forecast, and labels arrive without delay.
