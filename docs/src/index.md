# MachineLearningForecast.jl

```@raw html
<p style="text-align: center;">
  <img class="docs-light-only" src="assets/logo-wide-tagline.svg"
       alt="MachineLearningForecast.jl logo" width="520"/>
  <img class="docs-dark-only" src="assets/logo-wide-tagline-dark.svg"
       alt="MachineLearningForecast.jl logo" width="520"/>
</p>
```

MachineLearningForecast.jl turns any MLJ regressor into a time-series forecaster. You
describe the features the model reads (lags, rolling statistics, calendar terms, outside
variables) and pick a strategy. The package then builds the training table, fits the model
and forecasts. It also backtests, forecasts many series with one model, gives prediction
intervals, and tunes the whole pipeline.

MachineLearningForecast is Tables.jl-native: any Tables.jl-compatible source is accepted
(NamedTuple of vectors, `DataFrame`, `CSV.File`, ...), and all tabular results
are columntables (NamedTuples of vectors).

## Install

The package is not registered yet, so you add it by its address, together with a package
that provides a model. The examples use a decision tree.

```julia
using Pkg
Pkg.add(url = "https://github.com/Akai01/MachineLearningForecast.jl")
Pkg.add("MLJDecisionTreeInterface")
```

## Quick start

A year of daily data with a weekly rhythm, a `Forecaster` that reads two lags and the day of
the week, and a forecast of the next seven days.

```@example land
using MachineLearningForecast, Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor

ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y  = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]
df = (ds = ds, y = y)

fc = Forecaster(DecisionTreeRegressor(max_depth = 4, rng = 1);
                features = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek)),
                freq = Day(1))
fitted = fit(fc, df)
fcast = forecast(fitted, 7)
nothing # hide
```

The forecast is a NamedTuple of vectors: `ds` holds the seven days after the last row and
`y_hat` the forecast of `y`. Any MLJ regressor works in place of the tree.

```@example land
@assert fcast.ds == ds[end] .+ Day.(1:7) # hide
@assert maximum(abs.(fcast.y_hat .- [10 + 2 * sin(2π * i / 7) for i in 366:372])) < 0.5 # hide
(ds = fcast.ds, y_hat = round.(fcast.y_hat; digits = 2))
```

!!! warning "Tuning a base model with MLJ"
    If you tune the base model with MLJ's `TunedModel`, prefer MLJ's `TimeSeriesCV` to
    `CV()`. Plain K-fold CV trains on rows that come after some of its test rows. For a
    stationary series, pure lag features and a model whose one-step residuals are not
    autocorrelated, this does not bias the estimate. It does for a trending or otherwise non-stationary series, or when
    the model underfits and its residuals are autocorrelated. The result does not cover
    covariates or multi-step targets. `TimeSeriesCV` never trains on rows after its test
    rows on a single series. On a panel the pooled frame is ordered by series, not by time,
    so score on a validation window or use `tune` instead. [Leakage and
    conventions](conventions.md) gives the sources. [Tuning the models](tuning.md) scores on
    a validation window that comes after the training window.

For a guided path, start with [the forecaster's guide](guide/index.md). For the full tour
(feature catalogue, strategies, backtesting, and the two-level tuning story) see the
[README](https://github.com/Akai01/MachineLearningForecast.jl#readme).

## Choose your path

- **Learn.** [The forecaster's guide](guide/index.md) takes you from a first forecast to
  tuning in eight chapters. It assumes no forecasting theory.
- **Do.** The how-to recipes show a task step by step: [custom features and
  transforms](howto/features.md), [covariates](howto/covariates.md),
  [evaluation](howto/evaluation.md), and [updating a forecaster and choosing what it learns
  from](howto/updating.md). The last covers [`with_history`](@ref), which forecasts from newer
  data without refitting, and the training-set controls `weights=` and `max_rows=`.
  [Probabilistic forecasts](probabilistic.md) does the same for intervals and samples.
- **Understand.** [The mathematics](methods/index.md) states what each feature, strategy,
  transform, metric and conformal method computes. [Leakage and
  conventions](conventions.md) states what the package guarantees against leakage. It also
  gives the conventions behind forecasts and backtest scores, and how to choose a strategy.
- **Look up.** The API reference lists every public name by topic:
  [Forecasting](api/forecasting.md), [Features](api/features.md), [Target
  transforms](api/transforms.md), [Backtesting and metrics](api/backtesting.md),
  [Intervals and scores](api/probabilistic.md) and [Tuning](api/tuning.md). The sources are
  under [References](references.md).
- **See it at work.** [Using different models](models.md) compares six MLJ learners on the
  M3 monthly series, and [Tuning the models](tuning.md) tunes their hyperparameters on a
  validation window.
