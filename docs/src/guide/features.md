# Teaching the model about time

You choose the columns the model reads, and you find out which of them help. Four feature sets,
run through the same backtest, show the rule of this chapter. On this series, a feature helps when
it tells the model where it is in the week.

## The data

The block defines the daily series of the earlier chapters again, so this chapter stands
alone. It also fixes the model: every feature set below uses the same tree, so only the
features differ.

```@example g3
using MachineLearningForecast, Dates, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor

ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y  = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]
daily = (ds = ds, y = y)

model = DecisionTreeRegressor(max_depth = 4, rng = 1)
```

## A gallery of features

A feature is a column that the model reads. A target feature is built from the series
before the row, and a time feature from the date of the row. The block fits one forecaster
with a feature of each family and prints the columns the tree sees.

```@example g3
gallery = FeatureSet(Lag(7), Diff(1), RollingMean(7), RollingMean(7; lag = 7), RollingStd(7),
                     RollingMin(14), RollingMax(14), RollingMedian(7), RollingQuantile(28, 0.9),
                     EWM(0.3), Calendar(:dayofweek, :month), Fourier(7, 2))
seen = fit(Forecaster(model; features = gallery, freq = Day(1)), daily)
@assert seen.feature_names == [:y_lag_7, :y_diff_1_lag_1, :y_rollmean_7_lag_1, # hide
    :y_rollmean_7_lag_7, :y_rollstd_7_lag_1, :y_rollmin_14_lag_1, :y_rollmax_14_lag_1, # hide
    :y_rollmedian_7_lag_1, :y_rollquantile_28_0_9_lag_1, :y_ewm_0_3_lag_1, :dayofweek, # hide
    :month, :fourier_7_0_sin_1, :fourier_7_0_sin_2, :fourier_7_0_cos_1, :fourier_7_0_cos_2] # hide
seen.feature_names
```

A column name reads `y_`, the statistic, the window and `lag_` with the lag, as in
`y_rollmean_7_lag_1`. A decimal point becomes `_`, so 0.9 is written `0_9`, and the period of
`Fourier(7, 2)` is printed as `7.0`. The set shows the columns, and it is not a recommendation.

The table says what each column holds on the day the row stands for, called day ``t``.

| Feature | What the column holds on day ``t`` |
|---|---|
| `Lag(7)` | the value seven days before day ``t`` |
| `Diff(1)` | the last change you know: yesterday minus the day before |
| `RollingMean(7)` | the mean of the seven days before day ``t`` |
| `RollingMean(7; lag = 7)` | the mean of the seven days that end seven days before day ``t`` |
| `RollingStd(7)` | the standard deviation of the seven days before day ``t`` |
| `RollingMin(14)`, `RollingMax(14)` | the lowest and the highest of the fourteen days before |
| `RollingMedian(7)` | the median of the seven days before |
| `RollingQuantile(28, 0.9)` | the 0.9 quantile of the 28 days before |
| `EWM(0.3)` | a weighted mean of all earlier days; 0.3 is the weight of the latest day, and a larger value forgets faster |
| `Calendar(:dayofweek, :month)` | the weekday and the month of day ``t`` itself |
| `Fourier(7, 2)` | two sine and cosine pairs that follow the position in a seven-day cycle |

The rolling features, `Diff` and `EWM` take a `lag` keyword, 1 by default: they stop that many
days before day ``t``. `Lag.(1:7)` is Julia broadcasting. It makes the seven features `Lag(1)` to
`Lag(7)`, and `FeatureSet` takes the vector.

```@example g3
FeatureSet(Lag.(1:7))
```

The family of a feature is its supertype: `Lag` is a target feature, and `Calendar` is a time
feature.

```@example g3
@assert supertype(Lag) == TargetFeature && supertype(Calendar) == TimeFeature # hide
(Lag = supertype(Lag), Calendar = supertype(Calendar))
```

Every target feature stops at or before the day before day ``t``, and the package refuses a smaller
`lag`. The date of day ``t`` is known in advance, so `Calendar` and `Fourier` are not leakage. For
these built-in features you need no care (see [Leakage](first.md#Leakage) in chapter 1, and the
[formulas](../methods/features.md)).

## Four feature sets, one backtest

The loop gives each set its own forecaster and runs the same backtest. The backtest holds out
three consecutive weeks at the end of the data, and each forecast is seven days ahead.

```@example g3
sets = (rollmean_7 = FeatureSet(RollingMean(7)),
        rollmean_3 = FeatureSet(RollingMean(3)),
        fourier_7_1 = FeatureSet(Fourier(7, 1)),
        fourier_7_3 = FeatureSet(Fourier(7, 3)))

results = Dict{Symbol,Any}()
for (name, features) in pairs(sets)
    fc = Forecaster(model; features, freq = Day(1))
    results[name] = backtest(fc, daily; horizon = 7, windows = 3, metrics = (mae, rmse))
end
```

`summarize` gives the mean of each metric over the three folds. The block adds an `oracle`: the
`mae` of a forecast from the true weekly sine, with no learning, as in chapter 2.

```@example g3
means(res) = (s = summarize(res); NamedTuple{Tuple(s.metric)}(Tuple(s.mean)))
truth(day) = 10 + 2 * sin(2π * day / 7)
days = Dates.value.(results[:rollmean_7].forecasts.ds .- ds[1]) .+ 1
oracle_mae = mean(abs.(results[:rollmean_7].forecasts.y .- truth.(days)))

mae_of = Dict(k => means(results[k]).mae for k in keys(sets))
good = [mae_of[:rollmean_3], mae_of[:fourier_7_1], mae_of[:fourier_7_3]]
@assert mae_of[:rollmean_7] > 0.8 "RollingMean(7) mae: $(mae_of[:rollmean_7])" # hide
@assert mae_of[:rollmean_7] > 4 * maximum(good) "good sets: $(good)" # hide
@assert all(good .< 1.5 * oracle_mae) "good sets: $(good), oracle $(oracle_mae)" # hide
@assert maximum(good) - minimum(good) < oracle_mae "spread of good sets: $(good)" # hide
rounded(nt) = map(x -> round(x; digits = 3), nt)
merge(NamedTuple{keys(sets)}(Tuple(rounded(means(results[k])) for k in keys(sets))),
      (oracle = (mae = round(oracle_mae; digits = 3),),))
```

The noise alone makes the oracle miss. A model can match it, but beating it is luck on 21 days.

`RollingMean(7)` misses by far more than the others: it gives the model nothing it can use.
The other three score close to the oracle, and they differ from each other by less than the oracle
itself. With three folds you cannot rank them, so treat them as tied.

`Fourier(7, 3)` adds nothing to `Fourier(7, 1)`: one sine and cosine pair already tells the seven
weekdays apart, and a tree needs no more. Extra harmonics matter for a model that adds its columns
up, such as a linear one, when the weekly shape is not a sine.

## A window as long as the season

Why does `RollingMean(7)` fail while `RollingMean(3)` works? A window of seven days covers one
whole cycle, and the sine adds up to the same sum from any starting day. Compute both means by hand
and compare how far each one moves.

```@example g3
mean_7 = [mean(y[(i - 7):(i - 1)]) for i in 8:365]
mean_3 = [mean(y[(i - 3):(i - 1)]) for i in 8:365]
@assert maximum(mean_7) - minimum(mean_7) < 0.2 # hide
@assert maximum(mean_3) - minimum(mean_3) > 2 # hide
(range_of_the_series = round(maximum(y) - minimum(y); digits = 2),
 range_of_mean_7 = round(maximum(mean_7) - minimum(mean_7); digits = 2),
 range_of_mean_3 = round(maximum(mean_3) - minimum(mean_3); digits = 2))
```

The seven-day mean stays almost flat, so the model sees almost the same input on every weekday. The
three-day mean still rises and falls with the week. Match a window to the season you want to see,
or use it to remove that season.

## Time features need no history

`Fourier(7, 1)` and `Calendar(:dayofweek)` read the date only. A model with only time features
forecasts any horizon without feeding anything back, and its forecast repeats the cycle.

```@example g3
timeonly = fit(Forecaster(model; features = FeatureSet(Fourier(7, 1)), freq = Day(1)), daily)
month_ahead = forecast(timeonly, 28)
@assert month_ahead.y_hat[8:28] == month_ahead.y_hat[1:21] # hide
@assert month_ahead.ds[end] == ds[end] + Day(28) # hide
(first_week = round.(month_ahead.y_hat[1:7]; digits = 2),
 fourth_week = round.(month_ahead.y_hat[22:28]; digits = 2))
```

A series that repeats suits such a model. On one that does not, the model
cannot see that the level has moved. A lag feature sees the latest values, which is why
chapter 1 used `Lag(1)` next to the weekday.

!!! note "Why this works"
    Every feature is a function of the history before the row or of the date. The tree learns
    which values go with which targets. [What the features compute](../methods/features.md)
    gives each function and a check that runs in the build.

## Try it

Change one thing at a time and rerun the blocks. A score that you use to choose a set is
partly luck, so it flatters the winner on those same weeks. Keep the choice and the report apart.

- Replace `RollingMean(3)` by `RollingMean(2)`, then by `RollingMean(5)`. Which windows
  keep the weekday? Try `RollingMean(14)` too: 14 is a multiple of 7.
- Add `Lag(1)` to the `fourier_7_1` set. Does the `mae` move by more than the spread of the
  three good sets?
- Replace `Fourier(7, 3)` by `Calendar(:dayofweek)`. Do the two encodings of the weekday tie?
- Give `RollingMean(7)` a `lag` of 3. Does the window start to help?
- Set `windows = 5` in the loop. Do the three good sets still tie?
- Set `max_depth = 2` in `model`. How many weekdays can a depth-2 tree tell apart?

The next chapter, [One step or many](horizons.md), changes how the forecaster steps through the
horizon.
