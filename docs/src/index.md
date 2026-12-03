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
strategy, and recipes for evaluation. The how-to recipes for
[custom features and transforms](howto/features.md) and for
[covariates](howto/covariates.md) have their own pages.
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

## Training-set controls

A series can drift: the level, the trend or the seasonal shape changes, and old rows
describe a world that is gone. Two keywords of the [`Forecaster`](@ref) control which
training rows the models learn from, and how much:

- `weights=` gives each training row a weight in the loss: [`Recency`](@ref) (gradual
  forgetting), [`EqualPerSeries`](@ref) (every series of a panel counts the same) or
  [`ColumnWeights`](@ref) (your own weights).
- `max_rows=` keeps only the last rows of each series (a hard window).

Both change what the models learn, not the features, the history or the forecast
logic. The default, `weights=EqualWeights()` and `max_rows=nothing`, is the plain fit.

A `weights` spec other than `EqualWeights()` needs a model that takes the weights: in MLJ
it declares `supports_weights` and receives them as the fifth argument of `fit`. Any other
model is refused when the [`Forecaster`](@ref) is built, never trained without the
weights; `max_rows` works with any model. The examples below use a weighted mean defined
here. The code runs when the documentation is built, on synthetic data:

```@example tsc
using MachineLearningForecast, Dates
const MMI = MachineLearningForecast.MLJModelInterface

mutable struct WeightedMean <: MMI.Deterministic end
MMI.fit(::WeightedMean, verbosity, X, y, w = ones(length(y))) =
    (sum(w .* y) / sum(w), nothing, NamedTuple())
MMI.predict(::WeightedMean, mean, Xnew) = fill(mean, MMI.nrows(Xnew))
MMI.input_scitype(::Type{WeightedMean}) = MMI.Table(MMI.Continuous)
MMI.target_scitype(::Type{WeightedMean}) = AbstractVector{MMI.Continuous}
MMI.supports_weights(::Type{WeightedMean}) = true
nothing # hide
```

### Recency and max_rows

The level of this series jumps from 10 to 20 on day 201. A forecaster that sees all
rows predicts about 13. [`Recency`](@ref)`(halflife)` weights a row by
`2^(-age/halflife)`, where `age` counts the steps of `freq` back from the series' own last
training row, so a row `halflife` steps older has half the weight of the last (discounted
least squares, Brown 1963). The weights are then scaled to mean 1. `max_rows` cuts the old
rows off instead:

```@example tsc
t = collect(Date(2022, 1, 1):Day(1):Date(2022, 10, 27))
y = [(i <= 200 ? 10.0 : 20.0) + 0.1 * cos(i^2) for i in 1:300]
df = (ds = t, y = y)

make(; kw...) = Forecaster(WeightedMean(); features = FeatureSet(Lag(1)),
                           freq = Day(1), kw...)
next(fc) = round(forecast(fit(fc, df), 1).y_hat[1]; digits = 2)

(all_rows = next(make()),
 recency = next(make(weights = Recency(20))),
 last_50 = next(make(max_rows = 50)))
```

Both are forgetting rules: `Recency` forgets gradually, `max_rows` all at once
(Gama et al. 2014). Neither is right for every series, so treat `halflife` and `max_rows`
as hyper-parameters and choose them by out-of-sample evaluation (Pesaran & Timmermann
2007), which is [`tune`](@ref) over a backtest. Both are tunable fields. Every fold
refits, so each fold weights and cuts relative to its own last training row:

```@example tsc
tune(make(), df;
     grid = (weights = [EqualWeights(), Recency(10), Recency(30), Recency(90)],),
     horizon = 7, initial = 250, metric = mae)
```

```@example tsc
tune(make(), df; grid = (max_rows = [nothing, 30, 100],),
     horizon = 7, initial = 250, metric = mae)
```

These scores come from one synthetic series with one jump. They show how to choose, not
which setting to prefer. The two combine: the cap is applied first, then the weights are
computed over the kept rows.

In a panel whose series end at different dates, use [`ColumnWeights`](@ref) for a
calendar clock.

### A panel with a dominant series

A global model minimises the loss over all pooled rows, so a long series dominates a
short one. [`EqualPerSeries`](@ref)`()` gives every series the same total weight. The
weights have mean 1 over the rows a model trains on, like those of `Recency`.
Weighting by the inverse of the cluster size is a standard rule for clustered data when
the cluster size is informative (Williamson, Datta & Satten 2003). Here series `a` has 300
rows at level 10 and series `b` has 40 rows at level 20:

```@example tsc
panel = (id = vcat(fill("a", 300), fill("b", 40)),
         ds = vcat(t, t[1:40]),
         y = vcat(fill(10.0, 300), fill(20.0, 40)))

fp(; kw...) = Forecaster(WeightedMean(); features = FeatureSet(Lag(1)),
                         freq = Day(1), id = :id, kw...)
(equal = round(forecast(fit(fp(), panel), 1).y_hat[1]; digits = 2),
 per_series = round(forecast(fit(fp(weights = EqualPerSeries()), panel), 1).y_hat[1];
                    digits = 2))
```

`EqualPerSeries` needs a panel (`id=`) and is refused for a single series.

### Your own weights

[`ColumnWeights`](@ref)`(:w)` reads the weight of each row from the data column `:w`.
Use it for known outliers (weight 0), importance weights (a promotion day counts double)
or a calendar clock. The weights are used as given: divide them by their mean if you want
the scale an unweighted fit has. They must be finite and ≥ 0: a `missing`, `NaN` or
negative weight is refused with an error naming the row, on every row the features leave
for training, including rows `max_rows` cuts off. A zero weight removes a row from the
loss, but the row still feeds the lags of later rows. The column is not needed to forecast.

```@example tsc
spike = [i in (50, 120, 200) for i in 1:300]
data = (ds = t, y = ifelse.(spike, 100.0, 10.0 .+ 0.1 .* cos.((1:300) .^ 2)),
        w = Float64.(.!spike))

(plain = round(forecast(fit(make(), data), 1).y_hat[1]; digits = 2),
 weighted = round(forecast(fit(make(weights = ColumnWeights(:w)), data), 1).y_hat[1];
                  digits = 2))
```

The column must not use information after the row it weights. To combine rules, for
example `Recency` and a business weight, multiply them in a column:

```julia
age = 300 .- (1:300)
w = 2.0 .^ (-age ./ 30) .* business_weight   # then ColumnWeights(:w)
```

### Direct, intervals and transforms

- **`Direct`.** The weight of a training pair is the weight of its *target* row: the
  loss being weighted is the loss on that observation. `Recency` uses the age of the
  target row and `ColumnWeights` reads the column there, so a row has the same weight in
  every horizon model, up to the mean-1 scaling of `Recency`.
- **Intervals.** With [`SplitConformal`](@ref), the weights and `max_rows` shape the head
  model, which is fitted without the holdout, so "the last rows" are the rows before the
  holdout. The calibration errors stay unweighted. Weighting them is a different method
  with its own guarantees (Barber et al. 2023) and is not part of the package.
- **Transforms and lags.** `max_rows` limits what the models learn from, not what the
  target transform, the lags and the rolling windows see: they still use the whole
  history. [`with_history`](@ref) trains nothing, so it ignores both controls.

The sources are listed under [References](references.md).

## API reference

Every public name, by topic:

- [Forecasting](api/forecasting.md)
- [Features](api/features.md)
- [Target transforms](api/transforms.md)
- [Backtesting and metrics](api/backtesting.md)
- [Intervals and scores](api/probabilistic.md)
- [Tuning](api/tuning.md)
