# MachineLearningForecast.jl

```@raw html
<p style="text-align: center;">
  <img class="docs-light-only" src="assets/logo-wide-tagline.svg"
       alt="MachineLearningForecast.jl logo" width="520"/>
  <img class="docs-dark-only" src="assets/logo-wide-tagline-dark.svg"
       alt="MachineLearningForecast.jl logo" width="520"/>
</p>
```

Generic, composable time-series forecasting built on the MLJ model interface:
any MLJ `Deterministic` regressor is a valid base model.

```julia
using MachineLearningForecast, EvoTrees, Dates

df = (ds = collect(Date(2020,1,1):Day(1):Date(2023,12,31)),
      y  = randn(1461) .+ 10)

fc = Forecaster(EvoTreeRegressor(nrounds=200, eta=0.05);
                features = FeatureSet(Lag(1), Lag(7), RollingMean(7),
                                      Calendar(:dayofweek), Fourier(365.25, 3)),
                strategy = Recursive(),
                freq     = Day(1))

fitted = fit(fc, df)
fcast  = forecast(fitted, 28)
```

MachineLearningForecast is Tables.jl-native: any Tables.jl-compatible source is accepted
(NamedTuple of vectors, `DataFrame`, `CSV.File`, ...), and all tabular results
are columntables (NamedTuples of vectors).

See the [README](https://github.com/Akai01/MachineLearningForecast.jl#readme)
for the full tour: feature catalogue, strategies, backtesting, and the
two-level tuning story, including the **leakage warning** about preferring
`TimeSeriesCV` to MLJ's `CV()` when tuning base models with MLJ's `TunedModel`.

[Leakage and conventions](conventions.md) states what the package guarantees against
leakage, the conventions behind forecasts and backtest scores, how to choose a
strategy, and recipes for custom features.
[Using different models](models.md) compares six MLJ learners on the M3 monthly series.
[Tuning the models](tuning.md) tunes their hyperparameters on a validation window.

## Forecast from newer data without refitting

Train once, then forecast again when new observations arrive.
[`with_history`](@ref) takes a fitted forecaster and the **full** newer history
and returns a forecaster that has the same trained models and the new history.
No model is trained again. The series here is synthetic and the code runs when the
documentation is built:

```@example wh
using MachineLearningForecast, Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor

t = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]

model = DecisionTreeRegressor(max_depth = 4, rng = 1)
features = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek))
fc = Forecaster(model; features, freq = Day(1))

f = fit(fc, (ds = t[1:300], y = y[1:300]))     # trained on 300 days
g = with_history(f, (ds = t, y = y))           # the full 365 days, no refit

g.models === f.models, f.t_last, g.t_last
```

The forecast starts after the new last timestamp:

```@example wh
forecast(g, 3)
```

`f` is unchanged, so `forecast(f, 3)` still starts after day 300.
Four things to keep in mind:

- Pass the full history, not only the new rows. The lags and any
  [`TargetTransform`](@ref) are rebuilt from it, and the transform is fitted again.
- The models do not learn from the new rows. If the series has drifted, refit with
  [`fit`](@ref).
- It is not a backtest: a history that ends before the training end gives forecasts from
  models that have already seen those rows. [`backtest`](@ref) gives honest scores.
- A [`SplitConformal`](@ref) forecaster is refused: refit it with [`fit`](@ref).

With a panel (`id=`), a series the models never saw forecasts too, from its own history:

```@example wh
fcp = Forecaster(model; features, freq = Day(1), id = :id)
only_a = (id = fill("a", 365), ds = t, y = y)
both = (id = vcat(fill("a", 365), fill("b", 365)), ds = vcat(t, t), y = vcat(y, y .+ 5))

fp = fit(fcp, only_a)                          # trained on "a" only
gp = with_history(fp, both)                    # "b" is new
nseries(fp), nseries(gp), unique(forecast(gp, 2).id)
```

The [`with_history`](@ref) docstring has the rules for panels, the hazards and the
interval notes.

## API reference

Every public name, by topic:

- [Forecasting](api/forecasting.md)
- [Features](api/features.md)
- [Target transforms](api/transforms.md)
- [Backtesting and metrics](api/backtesting.md)
- [Intervals and scores](api/probabilistic.md)
- [Tuning](api/tuning.md)
