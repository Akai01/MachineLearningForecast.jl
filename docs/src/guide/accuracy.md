# Is the forecast any good?

You score the forecast of chapter 1 on several past origins, and you set the score beside two
simple baselines. A number alone says little. A number next to a baseline tells you whether
the model earns its place.

## One week proves little

Chapter 1 checked one week by eye, and a different week might look better or worse. To judge
a model you need many forecast origins, a number for each, and a yardstick. A forecast
origin is the last day the model may see.

The block below defines the data, the model and the features of chapter 1 again, so this
chapter stands alone. This time you keep the whole year in `daily`.

```@example g2
using MachineLearningForecast, Dates, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor

ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y  = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]
daily = (ds = ds, y = y)

features = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek))
fc = Forecaster(DecisionTreeRegressor(max_depth = 4, rng = 1); features, freq = Day(1))
```

## Two baselines

A baseline is a forecast that takes no learning. The naive baseline repeats the last value.
The seasonal naive baseline repeats the value one season ago, which is seven days on a daily
series with a weekly rhythm.

```@example g2
seasonal_naive = Forecaster(SeasonalNaive(7); features = FeatureSet(Lag(7)), freq = Day(1))
naive          = Forecaster(SeasonalNaive(1); features = FeatureSet(Lag(1)), freq = Day(1))
```

`SeasonalNaive(m)` needs no training. It returns its `y_lag_m` column, so the feature set must
hold `Lag(m)`, or the package raises an error. With `m = 1` it is the naive baseline, and both
baselines run through the same functions as your model.

!!! note "Why this works"
    Hyndman and Athanasopoulos use these simple methods as benchmarks. A new method should
    beat them, and if it does not, it is not worth considering (Hyndman and Athanasopoulos
    2021, §5.2). Trust a win only when it holds on enough folds. The sources are listed under
    [References](../references.md).

## Backtest from a start

A fold is one cycle: fit on the rows up to an origin, forecast `horizon` days, and score the
forecast against the days that follow. `backtest` repeats the cycle. With `initial`, the first
fold trains on the first `initial` days, and each next fold moves the origin by `step` days.

```@example g2
r = backtest(fc, daily; horizon = 7, initial = 300, step = 21,
             metrics = (mae, rmse, Mase(7)))
```

The printout gives the mean of each metric over the folds. Each fold fits the model again, on
its own rows only. The result also keeps every forecast and every score.

```@example g2
(forecasts = keys(r.forecasts), scores = keys(r.scores))
```

`r.forecasts` has one row per fold and forecast day: the fold, its origin, the step ahead,
the day `ds`, the actual `y` and the forecast `y_hat`. `r.scores` has one row per fold and
metric, with the metric's name and its `value`.

`summarize` reduces the folds to a mean and a standard deviation for each metric.

```@example g2
@assert length(unique(r.forecasts.fold)) == 3 # hide
summarize(r)
```

`nfolds` is the number of folds behind each mean. `std` is the spread of the score from fold
to fold. It is not the uncertainty of the mean: the folds share training rows, so they are not
independent samples.

## Three metrics

Each metric is lower when the forecast is better.

- `mae` is the average size of the error, in the unit of `y`.
- `rmse` squares the errors before it averages, so one large miss costs more than several
  small ones. The root brings it back to the unit of `y`.
- `Mase(7)` divides the `mae` by the average size of the gap between a training day and the
  day one week earlier. It has no unit, so you can compare it across series.

A MASE below 1 says the forecast errs less than that gap. The seasonal naive baseline
forecasts each day by the value a week earlier, so its errors are such gaps and its MASE is
of the order of 1. The naive baseline's is far above. Compare the model with a baseline
backtested at the same horizon. [What the metrics and the backtest
compute](../methods/evaluation.md#Scaled-errors) gives the formulas.

## From errors to a score

A score is an average of errors, and you can recompute it. Take the first fold. The error is
the actual minus the forecast, so a positive error means the forecast was too low.

```@example g2
fold1 = r.forecasts.fold .== 1
errors = r.forecasts.y[fold1] .- r.forecasts.y_hat[fold1]
(ds = r.forecasts.ds[fold1], step = r.forecasts.step[fold1], error = round.(errors; digits = 2))
```

The average of the absolute errors is the `mae` of the fold. The gap that `Mase(7)` divides
by comes from the training days of the fold, which end at day 300.

```@example g2
score1(name) = only(r.scores.value[(r.scores.fold .== 1) .& (r.scores.metric .== name)])
gap = mean(abs.(y[8:300] .- y[1:293]))     # a training day minus the day a week earlier
@assert mean(abs.(errors)) ≈ score1(:mae)
@assert mean(abs.(errors)) / gap ≈ score1(:mase_7)
(mae_by_hand = round(mean(abs.(errors)); digits = 4), mae = round(score1(:mae); digits = 4),
 mase_by_hand = round(mean(abs.(errors)) / gap; digits = 4), mase = round(score1(:mase_7); digits = 4))
```

Look at the errors by step before you trust the average. A model can be good at step 1 and
poor at step 7, and the mean hides it. Chapter 4 scores each step.

## Score against the baselines

Run the same backtest for the baselines. The folds, the horizon and the metrics are the same,
so the rows of the table are comparable.

```@example g2
run_backtest(spec) = backtest(spec, daily; horizon = 7, initial = 300, step = 21,
                              metrics = (mae, rmse, Mase(7)))
results = (model = r, seasonal_naive = run_backtest(seasonal_naive), naive = run_backtest(naive))

means(res) = (s = summarize(res); NamedTuple{Tuple(s.metric)}(Tuple(s.mean)))
rounded(nt) = map(x -> round(x; digits = 2), nt)
@assert means(results.naive).mae > 5 * means(results.seasonal_naive).mae # hide
@assert 0.5 < means(results.seasonal_naive).mase_7 < 1.5 # hide
map(res -> rounded(means(res)), results)
```

Read the table from the baselines. The seasonal naive row is the bar to clear, and the naive row
shows what ignoring the season costs. Divide the model's row by the seasonal naive row to see
the gap in one line.

```@example g2
ratio = map(/, means(results.model), means(results.seasonal_naive))
@assert all(0.8 .< collect(ratio) .< 1.25) # hide
rounded(ratio)
```

A ratio below 1 means the model beats the seasonal naive baseline on that metric, and a ratio
above 1 means it loses. Here the ratios sit close to 1. A mean can also hide a fold, so look
at the `mae` of each fold.

```@example g2
per_fold(res) = res.scores.value[res.scores.metric .== :mae]
model_folds, seasonal_folds = per_fold(results.model), per_fold(results.seasonal_naive)
@assert any(model_folds .< seasonal_folds) && any(model_folds .> seasonal_folds) # hide
(model = round.(model_folds; digits = 2), seasonal_naive = round.(seasonal_folds; digits = 2))
```

Here each forecaster wins a fold, and with three folds the data cannot separate them.

## How much a model can gain

The series repeats almost exactly every week, so last week's value is a strong forecast. You
can see how strong, because the series is synthetic and you know its pattern. A forecast from
the true weekly sine, with no learning, errs by the noise alone. Call it the oracle.

```@example g2
truth(days) = 10 .+ 2 .* sin.(2π .* days ./ 7)      # the weekly pattern without noise
t = Dates.value.(r.forecasts.ds .- ds[1]) .+ 1
oracle_mae = mean(abs.(r.forecasts.y .- truth(t)))
oracle_train = mean(abs.(y[8:300] .- truth(8:300))) # the same days as `gap`
@assert all(0.5 * oracle_mae .< [means(results.model).mae, means(results.seasonal_naive).mae] .< 1.5 * oracle_mae) # hide
@assert 1.1 < gap / oracle_train < 1.4 # hide
@assert maximum(seasonal_folds) - minimum(seasonal_folds) > gap - oracle_train # hide
(backtest = (oracle = round(oracle_mae; digits = 2), model = round(means(results.model).mae; digits = 2),
             seasonal_naive = round(means(results.seasonal_naive).mae; digits = 2)),
 training_days = (oracle = round(oracle_train; digits = 3), seasonal_naive = round(gap; digits = 3)))
```

On the training days of the first fold, the seasonal naive forecast errs more than the oracle:
it carries last week's noise as well as this week's. That margin is about the most a model can
gain over the baseline here. It is smaller than the spread of the baseline's fold scores, so
three weeks of forecasts cannot show it, and the model and the baseline tie.

On real data you never know the true pattern, so the baseline is your yardstick. A tie with it
is common on a series this regular: prefer the simpler method unless the model wins clearly,
on enough folds. Later chapters use series with a trend or outside variables, where repeating
last season is not enough.

## Backtest from the end

`initial` fixes where training starts. `windows` fixes where testing ends: the last `windows`
folds are placed so that the final one ends on the last day of the data. In both schemes
`step` defaults to the horizon.

```@example g2
recent = backtest(fc, daily; horizon = 7, windows = 3, metrics = (mae, Mase(7)))
recent_origins = unique(recent.forecasts.origin)
@assert diff(recent_origins) == fill(Day(7), 2) # hide
@assert recent.forecasts.ds[end] == ds[end] # hide
(initial = unique(r.forecasts.origin), windows = recent_origins,
 last_forecast_day = recent.forecasts.ds[end])
```

The origin is the last training day of a fold. With `windows`, the three folds are three
consecutive weeks, and the last one ends on `ds[end]`.

```@example g2
summarize(recent)
```

A backtest scores the past. It does not promise the same error next month: the series may
change, and few folds give a noisy mean. [The folds](../methods/evaluation.md#The-folds)
explains both schemes with a picture.

## Try it

Change one thing at a time and rerun the blocks.

- Set `horizon = 14` in every backtest. Does the gap to the seasonal naive baseline change?
- Set `windows = 5`, then `step = 14`. How do the origins move?
- Change `Mase(7)` to `Mase(1)` in the metrics. Why does the value change?
- Replace `SeasonalNaive(7)` and `Lag(7)` by `SeasonalNaive(3)` and `Lag(3)`. What happens?
- Remove `Lag(7)` from `features`. The weekday column still carries the rhythm. Do the ratios move?
- Set `max_depth = 8`. Compare the three folds. Why is it risky to pick the depth that scores
  best on these same folds?

The next chapters improve the model. This chapter's backtest is the test they must pass. Start
with [Teaching the model about time](features.md).
