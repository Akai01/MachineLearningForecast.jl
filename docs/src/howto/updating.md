# Update a forecaster and choose what it learns from

Recipes for a forecaster that is already in use: forecast from newer data without training
again, and choose which training rows the models learn from and how much each counts. Each code
block runs when the documentation is built, on synthetic series.
[Chapter 8 of the guide](../guide/improving.md) teaches the ideas, and
[the training frame](../methods/strategies.md#How-the-training-frame-is-built) gives the exact
weights.

## Forecast from newer data without refitting

Train once, then forecast again when new observations arrive.
[`with_history`](@ref) takes a fitted forecaster and the **full** newer history
and returns a forecaster that has the same trained models and the new history.
No model is trained again. The series here is synthetic and the code runs when the
documentation is built:

```@example wh
using MachineLearningForecast, Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor

ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]

model = DecisionTreeRegressor(max_depth = 4, rng = 1)
features = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek))
fc = Forecaster(model; features, freq = Day(1))

f = fit(fc, (ds = ds[1:300], y = y[1:300]))
g = with_history(f, (ds = ds, y = y))

@assert g.models === f.models && f.t_last == ds[300] && g.t_last == ds[365] # hide
g.models === f.models, f.t_last, g.t_last
```

The forecast starts after the new last timestamp:

```@example wh
@assert forecast(g, 3).ds == ds[365] .+ Day.(1:3) # hide
@assert forecast(f, 3).ds == ds[300] .+ Day.(1:3) # hide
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
- A [`SplitConformal`](@ref) or [`SeasonalConformal`](@ref) forecaster is refused: refit it
  with [`fit`](@ref).

With a panel (`id=`), a series the models never saw forecasts too, from its own history:

```@example wh
fcp = Forecaster(model; features, freq = Day(1), id = :id)
only_a = (id = fill("a", 365), ds = ds, y = y)
both = (id = vcat(fill("a", 365), fill("b", 365)), ds = vcat(ds, ds), y = vcat(y, y .+ 5))

fp = fit(fcp, only_a)
gp = with_history(fp, both)
@assert (nseries(fp), nseries(gp)) == (1, 2) # hide
@assert unique(forecast(gp, 2).id) == ["a", "b"] # hide
nseries(fp), nseries(gp), unique(forecast(gp, 2).id)
```

The [`with_history`](@ref) docstring has the rules for panels, the hazards and the
interval notes.

## Choose which rows the models learn from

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

The recipes below share one series. Its level jumps from 10 to 20 on day 201. `make` builds a
forecaster of the weighted mean with the weights and the cap you pass, and `next` is the
forecast of that forecaster for the next day, rounded:

```@example tsc
ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 10, 27))
y = [(i <= 200 ? 10.0 : 20.0) + 0.1 * cos(i^2) for i in 1:300]
df = (ds = ds, y = y)

make(; kw...) = Forecaster(WeightedMean(); features = FeatureSet(Lag(1)),
                           freq = Day(1), kw...)
next(fc) = round(forecast(fit(fc, df), 1).y_hat[1]; digits = 2)
@assert findfirst(>(15), y) == 201 # hide
(rows = length(y), first_day_at_20 = ds[findfirst(>(15), y)])
```

### Follow a change of level

A forecaster that sees all rows predicts about 13. [`Recency`](@ref)`(halflife)` weights a
row by `2^(-age/halflife)`, where `age` counts the steps of `freq` back from the series' own
last training row, so a row `halflife` steps older has half the weight of the last
(discounted least squares, Brown 1963). The weights are then scaled to mean 1. `max_rows`
cuts the old rows off instead:

```@example tsc
first_look = (all_rows = next(make()),
              recency = next(make(weights = Recency(20))),
              last_50 = next(make(max_rows = 50)))
@assert 13 < first_look.all_rows < 13.5 && first_look.recency > 17 && first_look.last_50 > 19.9 # hide
first_look
```

Both are forgetting rules: `Recency` forgets gradually, `max_rows` all at once
(Gama et al. 2014). Neither is right for every series, so treat `halflife` and `max_rows`
as hyper-parameters and choose them by out-of-sample evaluation (Pesaran and Timmermann
2007), which is [`tune`](@ref) over a backtest. Both are tunable fields. Every fold
refits, so each fold weights and cuts relative to its own last training row:

```@example tsc
by_weights = tune(make(), df;
                  grid = (weights = [EqualWeights(), Recency(10), Recency(30), Recency(90)],),
                  horizon = 7, initial = 250, metric = mae)
@assert length(by_weights.table.mean_score) == 4 # hide
by_weights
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

### Try other halflives and cap a model without weights

A shorter halflife forgets faster, so the forecast of the series above moves toward the new
level of 20 as the halflife falls. The block gives the forecast for the halflives 10, 30 and 90:

```@example tsc
halflives = (halflife_10 = 10, halflife_30 = 30, halflife_90 = 90)
by_halflife = map(h -> next(make(weights = Recency(h))), halflives)
@assert next(make()) < by_halflife.halflife_90 < by_halflife.halflife_30 < by_halflife.halflife_10 < 20 # hide
by_halflife
```

`max_rows` needs no weights, so it works with a model that refuses them, such as a decision
tree. The first tree below sees only the weekday, so it cannot read the level from its input
and the cap decides what it learns. The second reads `Lag(1)`, which carries the new level in
its input, so it forecasts the new level with or without the cap:

```@example tsc
using MLJDecisionTreeInterface: DecisionTreeRegressor

tree = DecisionTreeRegressor(max_depth = 4, rng = 1)
weekday = FeatureSet(Calendar(:dayofweek))
lagged = FeatureSet(Lag(1))
function next_tree(features; kw...)
    fc = Forecaster(tree; features, freq = Day(1), kw...)
    return round(forecast(fit(fc, df), 1).y_hat[1]; digits = 2)
end

tree_caps = (weekday_all_rows = next_tree(weekday),
             weekday_last_50 = next_tree(weekday; max_rows = 50),
             lag_all_rows = next_tree(lagged),
             lag_last_50 = next_tree(lagged; max_rows = 50))
@assert tree_caps.weekday_all_rows < 14 && tree_caps.weekday_last_50 > 19.5 # hide
@assert tree_caps.lag_all_rows > 19.5 && tree_caps.lag_last_50 > 19.5 # hide
tree_caps
```

### Count every series of a panel the same

A global model minimises the loss over all pooled rows, so a long series dominates a
short one. [`EqualPerSeries`](@ref)`()` gives every series the same total weight. The
weights have mean 1 over the rows a model trains on, like those of `Recency`.
Weighting by the inverse of the cluster size is a standard rule for clustered data when
the cluster size is informative (Williamson, Datta and Satten 2003). Here series `a` has 300
rows at level 10 and series `b` has 40 rows at level 20:

```@example tsc
panel = (id = vcat(fill("a", 300), fill("b", 40)),
         ds = vcat(ds, ds[1:40]),
         y = vcat(fill(10.0, 300), fill(20.0, 40)))

fp(; kw...) = Forecaster(WeightedMean(); features = FeatureSet(Lag(1)),
                         freq = Day(1), id = :id, kw...)
shares = (equal = round(forecast(fit(fp(), panel), 1).y_hat[1]; digits = 2),
          per_series = round(forecast(fit(fp(weights = EqualPerSeries()), panel), 1).y_hat[1];
                             digits = 2))
@assert count(==("a"), panel.id) == 300 && count(==("b"), panel.id) == 40 # hide
@assert 10.5 < shares.equal < 11.5 && 14.5 < shares.per_series < 15.5 # hide
shares
```

`EqualPerSeries` needs a panel (`id=`) and is refused for a single series:

```@example tsc
refusal = try
    make(weights = EqualPerSeries())
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert occursin("has a single series", refusal) # hide
println(refusal)
```

### Weight rows by your own rule

[`ColumnWeights`](@ref)`(:w)` reads the weight of each row from the data column `:w`.
Use it for known outliers (weight 0), importance weights (a promotion day counts double)
or a calendar clock. The weights are used as given: divide them by their mean if you want
the scale an unweighted fit has. They must be finite and ≥ 0: a `missing`, `NaN` or
negative weight is refused with an error naming the row, on every row the features leave
for training, including rows `max_rows` cuts off. A zero weight removes a row from the
loss, but the row still feeds the lags of later rows. The column is not needed to forecast.

```@example tsc
spike = [i in (50, 120, 200) for i in 1:300]
data = (ds = ds, y = ifelse.(spike, 100.0, 10.0 .+ 0.1 .* cos.((1:300) .^ 2)),
        w = Float64.(.!spike))

outliers = (plain = round(forecast(fit(make(), data), 1).y_hat[1]; digits = 2),
            weighted = round(forecast(fit(make(weights = ColumnWeights(:w)), data), 1).y_hat[1];
                             digits = 2))
@assert 10.5 < outliers.plain < 11.5 && 9.9 < outliers.weighted < 10.2 # hide
outliers
```

A negative weight is refused with an error that names the row and the time:

```@example tsc
negative = merge(data, (w = [i == 7 ? -1.0 : 1.0 for i in 1:300],))
refusal = try
    fit(make(weights = ColumnWeights(:w)), negative)
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert occursin("row 7", refusal) && occursin("negative", refusal) # hide
@assert try fit(make(weights = ColumnWeights(:w), max_rows = 50), negative); false catch e; e isa ArgumentError end # hide
println(refusal)
```

The column must not use information after the row it weights. To combine rules, for
example `Recency` and a business weight, multiply them in a column. The weights here are those
of `Recency(30)` times a weight of 2 on every 14th day. With a business weight of 1 the column
gives the same forecast as `Recency(30)` here, because the weighted mean does not depend on
the scale of the weights: `Recency` scales its weights to mean 1, and `ColumnWeights` uses
them as given:

```@example tsc
age = 300 .- (1:300)
business_weight = [i % 14 == 0 ? 2.0 : 1.0 for i in 1:300]
row_weights(business) = 2.0 .^ (-age ./ 30) .* business
next_with(business) = round(forecast(fit(make(weights = ColumnWeights(:w)),
                                         merge(df, (w = row_weights(business),))), 1).y_hat[1];
                            digits = 2)
@assert next_with(ones(300)) == next(make(weights = Recency(30))) # hide
(recency_30 = next(make(weights = Recency(30))),
 with_business_weight = next_with(business_weight))
```

### Combine the controls with Direct, intervals and transforms

- **`Direct`.** The weight of a training pair is the weight of its *target* row: the
  loss being weighted is the loss on that observation. `Recency` uses the age of the
  target row and `ColumnWeights` reads the column there, so a row has the same weight in
  every horizon model, up to the mean-1 scaling of `Recency`.
- **Intervals.** With [`SplitConformal`](@ref) or [`SeasonalConformal`](@ref), the weights and `max_rows` shape the head
  model, which is fitted without the holdout, so "the last rows" are the rows before the
  holdout. The calibration errors stay unweighted. Weighting them is a different method
  with its own guarantees (Barber et al. 2023) and is not part of the package.
- **Transforms and lags.** `max_rows` limits what the models learn from, not what the
  target transform, the lags and the rolling windows see: they still use the whole
  history. [`with_history`](@ref) trains nothing, so it ignores both controls.

The sources are listed under [References](../references.md).
