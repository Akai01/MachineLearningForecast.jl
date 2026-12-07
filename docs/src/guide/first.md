# Your first forecast

You forecast the next seven days of a daily series with a decision tree, in about ten lines
of code. Then you read the table that comes back and learn the rule that keeps a forecast
honest. The code runs when the documentation is built, so the output is real.

## The data

A time series needs two columns: a time and a value. A NamedTuple of vectors is a table, and
the package accepts any table type. The series below has a weekly rhythm and a little
pseudo-noise. You keep the last seven days back, to compare with later.

```@example g1
using MachineLearningForecast, Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor

ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y  = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]

train = (ds = ds[1:358], y = y[1:358])
(first_days = ds[1:3], first_values = round.(y[1:3]; digits = 2), rows = length(ds))
```

The time column is called `ds` and the target column `y`. Those are the defaults, and the
`time` and `target` keywords of `Forecaster` rename them.

## The forecaster

A `Forecaster` bundles three choices: the model, the features it reads, and the frequency of
the series. The model is any regressor that follows MLJ, the common interface for machine
learning models in Julia. To use another learner, replace `DecisionTreeRegressor` by its
constructor.

```@example g1
model = DecisionTreeRegressor(max_depth = 4, rng = 1)
features = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek))
fc = Forecaster(model; features, freq = Day(1))
```

`Lag(1)` is the value of the day before, and `Lag(7)` the value of the same weekday last
week. `Calendar(:dayofweek)` is the number of the weekday, 1 for Monday to 7 for Sunday.
`freq = Day(1)` says that each row is one day.

The other keywords keep their defaults for now, and each has a later chapter:

- `strategy = Recursive()` forecasts one step at a time (chapter 4).
- `transform = NoTransform()` leaves the target as it is (chapter 5).
- `id = nothing` means one series; a column name means a panel of many (chapter 6).
- `intervals = nothing` gives point forecasts only ([chapter 7](uncertainty.md)).

## Fit and forecast

`fit` trains the model on your table. It returns a new object and leaves `fc`, the model and
your data as they were.

```@example g1
fitted = fit(fc, train)
```

`forecast` takes the fitted object and the number of steps ahead.

```@example g1
fcast = forecast(fitted, 7)
```

The result is a NamedTuple of vectors, so any package that reads tables takes it as it is,
DataFrames or CSV for example. Read it column by column:

- `ds` holds the seven days after the last training day. You pass no dates: the forecaster
  counts forward from the last one it saw, in steps of `freq`.
- `y_hat` holds the forecast of `y` for each of those days, in the unit of `y`.

You held back the last seven days. Put the forecast next to them.

```@example g1
actual = y[359:365]
@assert maximum(abs.(fcast.y_hat .- actual)) < 0.25 # hide
(ds = fcast.ds, y_hat = round.(fcast.y_hat; digits = 2), actual = round.(actual; digits = 2))
```

Look for two things. The forecast follows the weekly cycle, and it misses each actual by
about the size of the noise. The next chapter replaces the eye with a score.

## What the fit remembers

The fitted object keeps what a forecast needs: the trained model, the last training day and
the last values of the series. You do not pass the data to `forecast` again.

```@example g1
@assert fcast.ds[1] == fitted.t_last + Day(1) # hide
(last_day = fitted.t_last, n_train = fitted.n_train, columns = fitted.feature_names,
 starts_next_day = fcast.ds[1] == fitted.t_last + Day(1))
```

The forecast begins the day after `last_day`. `n_train` is the number of rows you gave `fit`,
not the number of rows the tree trained on. The column names are the ones the tree sees.

## Another model

The forecaster does not care which learner it holds. A random forest comes from the same
package as the tree. Replace the model, keep the features, and the rest stays.

```@example g1
using MLJDecisionTreeInterface: RandomForestRegressor

forest = Forecaster(RandomForestRegressor(n_trees = 20, max_depth = 4, rng = 1);
                    features, freq = Day(1))
round.(forecast(fit(forest, train), 7).y_hat; digits = 2)
```

Any model that follows the MLJ interface works this way. [Using different models](../models.md)
compares six of them on real series.

## Why the model needs lags

The tree sees no dates and no series as such. It sees a table with one row per training day
and one column per feature. Here are the first three rows of that table, built by hand.

```@example g1
first_row = MachineLearningForecast.minhistory(features) + 1
@assert first_row == 8 # hide
rows = first_row:(first_row + 2)
(day = rows, y_lag_1 = round.(y[rows .- 1]; digits = 2), y_lag_7 = round.(y[rows .- 7]; digits = 2),
 dayofweek = dayofweek.(ds[rows]), y = round.(y[rows]; digits = 2))
```

The first row is day 8, because `Lag(7)` needs seven earlier days: `minhistory` is the number of
earlier days the features need. The tree trains on every row from there to the last training day.

```@example g1
(first_training_day = first_row, training_rows = length(train.y) - first_row + 1)
```

Each row pairs the features with the value to predict, `y`, and the tree learns which values go
with which. A tree sees only the columns you give it, so without a `Lag` it would know the
weekday and nothing about how high the series is now.

## One step at a time

Give the fitted forecaster a history that ends with the first forecast, and ask for one step.
The answer equals the second forecast.

```@example g1
longer = (ds = vcat(train.ds, fcast.ds[1]), y = vcat(train.y, fcast.y_hat[1]))
next_day = forecast(with_history(fitted, longer), 1)   # with_history trains nothing (chapter 8)
@assert next_day.y_hat[1] ≈ fcast.y_hat[2] # hide
(from_longer_history = round(next_day.y_hat[1]; digits = 4),
 second_forecast = round(fcast.y_hat[2]; digits = 4))
```

For forecast day 2 the model needs `y_lag_1`, the value of the day before, which you do not
know. It uses its own forecast for forecast day 1. This is the `Recursive` strategy, the default.

Each step feeds on the one before, so an error can travel from the first step to the last.
Chapter 4 shows the alternative, one model per step.

!!! note "Why this works"
    A lag turns forecasting into ordinary regression: predict `y` from columns. Every row is
    built from earlier rows only. [What the features compute](../methods/features.md) gives
    the formula of each feature, and [What the strategies compute](../methods/strategies.md)
    shows the forecast step by step.

## Leakage

Leakage is a feature that uses information you would not have when you make the forecast: the
target of its own row, or anything after the forecast origin. The origin is the last day you
know. A leaky model scores well in a test and fails in use.

**Row level.** A feature of a row never reads the target of that row or of a later row. The
smallest lag is 1, and the package refuses a smaller one:

```@example g1
msg = try
    Lag(0)
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert occursin("leak", msg) # hide
println(msg)
```

**Origin level.** A fit sees no target value after its origin, and neither does a fold of the
backtest in the next chapter. The model, any transform and the features that read the target
are built from the rows up to the origin. This holds for one series. Chapter 6 returns to
panels, and to outside variables, where a backtest can read values from after the origin.

Inside the package you do nothing to get either rule. Data you prepare yourself is outside its
reach: scaling by hand, a covariate, a feature you write yourself. Dividing by the mean of the
whole year leaks the forecast week, but the package's `MeanScale` uses training rows only.

[The two rules](../methods/index.md#Two-rules-about-the-past) are written out on the notation
page, with the two cases that need a closer look.

## Try it

Change one thing at a time and rerun the blocks.

- Forecast 28 days instead of 7. Does the weekly pattern continue after the days you can check?
- Use `FeatureSet(Lag(1))`, then `FeatureSet(Calendar(:dayofweek))`. What changes in `y_hat`?
- Set `max_depth` to 2, then to 6. When does the forecast stop changing?
- Replace `Lag(7)` by `Lag(14)` or by `Lag(3)`. Which choice follows the weekly rhythm?
- Train on `ds[1:300]` and `y[1:300]`. Which dates does the forecast cover now?

The next chapter, [Is the forecast any good?](accuracy.md), scores a forecast against simple
baselines.
