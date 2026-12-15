# Improving and maintaining

You search a small grid for a better pipeline. You make the model forget old rows when the series
moves, and you forecast from new data without fitting again. The search finds an optimistic best
score, so you check it on rows it never saw.

## The data

The block defines the daily series and the starting forecaster of the earlier chapters.

```@example g8
using MachineLearningForecast, Dates, Random, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor

ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y  = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]
daily = (ds = ds, y = y)

features = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek))
start = Forecaster(DecisionTreeRegressor(max_depth = 4, rng = 1); features, freq = Day(1))
```

## Search a grid

`tune` backtests every candidate and ranks them by one metric, lower being better. A candidate
overrides `Forecaster` fields: the model, the features, the strategy, the transform, the weights or
`max_rows`. `GridSearch()`, the default and here passed as `tuner`, tries every combination of the grid
below, on the data up to day 330.

```@example g8
early = (ds = ds[1:330], y = y[1:330])
grid = (model = [DecisionTreeRegressor(max_depth = d, rng = 1) for d in (2, 4)],
        strategy = [Recursive(), Direct(7)])
res = tune(start, early; grid, tuner = GridSearch(), horizon = 7, windows = 3, metric = Mase(7))

depths = [m.max_depth for m in res.table.model]
shallow, deep = res.table.mean_score[depths .== 2], res.table.mean_score[depths .== 4]
@assert minimum(shallow) > 2 * maximum(deep) && maximum(deep) - minimum(deep) < 0.1 "mase: $(res.table.mean_score)" # hide
(depth = depths, strategy = res.table.strategy, mase = round.(res.table.mean_score; digits = 3))
```

Depth 2 is far behind, because a tree with four leaves has little room for the weekly pattern. The
two depth-4 candidates sit close together, and three folds cannot separate two candidates this
close. The last five weeks are not used by the search.

```@example g8
# res.best is the winner unfitted; res.best_fitted is it fitted on early.
report(fc) = only(summarize(backtest(fc, daily; horizon = 7, windows = 3,
                                     metrics = (Mase(7),))).mean)
best = argmin(res.table.mean_score)
@assert res.best.model.max_depth == res.table.model[best].max_depth && res.best.strategy == res.table.strategy[best] # hide
later = (start = report(start), winner = report(res.best))
@assert later.winner > later.start "later rows: $(later)" # hide
(winner_when_chosen = round(minimum(res.table.mean_score); digits = 3),
 start_on_later_rows = round(later.start; digits = 3), winner_on_later_rows = round(later.winner; digits = 3))
```

The first number is the winner's score on the tuning folds. The other two score the winner and the
start on the same later weeks, and there the winner does not beat the start. Its lead did not carry
over, so with candidates this close, keep the simpler forecaster.

## Search at random

A larger space grows fast: three depths, two feature sets and two strategies make twelve
combinations. `RandomSearch(n)` draws `n` of them, with replacement, so a candidate can appear
twice. Pass a generator to make the draw repeatable.

```@example g8
space = (model = [DecisionTreeRegressor(max_depth = d, rng = 1) for d in (2, 3, 4)],
         features = [FeatureSet(Lag(7), Calendar(:dayofweek)), features],
         strategy = [Recursive(), Direct(7)])
rs = tune(start, early; grid = space, tuner = RandomSearch(5; rng = Xoshiro(1)),
          horizon = 7, windows = 3, metric = Mase(7))
@assert length(rs.table.mean_score) == 5 # hide
@assert all(rs.table.mean_score[[m.max_depth == 2 for m in rs.table.model]] .> 1.5 * minimum(rs.table.mean_score)) # hide
(depth = [m.max_depth for m in rs.table.model], n_features = length.(rs.table.features),
 strategy = rs.table.strategy, mase = round.(rs.table.mean_score; digits = 3))
```

Five candidates cost five backtests, even when a candidate repeats. The best of five draws need not
be the best of twelve.

`RandomSearch(3; rng = Xoshiro(2))` would draw three candidates with another generator. A search
strategy is a `TuningStrategy`.

```@example g8
fewer = RandomSearch(3; rng = Xoshiro(2))
@assert supertype(typeof(fewer)) == TuningStrategy # hide
supertype(typeof(fewer))
```

!!! note "Why the best score is optimistic"
    The winner was picked because it scored best on these folds, and part of that lead is luck.
    If the same folds give the score you report, it is too good. Choose on one set of folds and
    report on another. [The tuning page](../tuning.md) measures the effect on real series.

## Forget old rows

A series can move: its level changes, and old rows then describe a world that is gone. `weights`
gives each training row a weight in the loss, and `max_rows` keeps only the last rows. The block
below makes a copy of the series whose level rises by 5 on day 301.

```@example g8
shifted = (ds = ds, y = y .+ 5 .* (1:365 .> 300))
(before = round(mean(shifted.y[1:300]); digits = 1), after = round(mean(shifted.y[301:365]); digits = 1))
```

`Recency(30)` halves the weight of a row for every 30 days of age. It is one of the weight
rules, each a `WeightSpec`.

```@example g8
@assert supertype(Recency) == WeightSpec # hide
supertype(Recency)
```

A weight rule needs a model that takes weights. A decision tree does not, so the package refuses
the pair when you build the forecaster.

```@example g8
refusal = try
    Forecaster(DecisionTreeRegressor(max_depth = 4, rng = 1); features, freq = Day(1),
               weights = Recency(30))
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert occursin("needs a model that supports observation weights", refusal) # hide
println(refusal)
```

The model below is a toy that predicts the weighted mean of the target, the shortest model that
takes weights. It declares `supports_weights`, and the package passes the weights as the fifth
argument of `fit`.

```@example g8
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

Score three versions of it on the last three weeks, which all lie after the jump. `max_rows`
works with any model, and it keeps the last 60 rows.

```@example g8
make(; kw...) = Forecaster(WeightedMean(); features = FeatureSet(Lag(1)), freq = Day(1), kw...)
mae_of(fc) = only(summarize(backtest(fc, shifted; horizon = 7, windows = 3,
                                     metrics = (mae,))).mean)
specs = (all_rows = make(), recency_30 = make(weights = Recency(30)), last_60 = make(max_rows = 60))
scores = map(mae_of, specs)
@assert scores.recency_30 < 0.6 * scores.all_rows && scores.last_60 < 0.6 * scores.all_rows "mae: $(scores)" # hide
@assert minimum(values(scores)) > 1 "mae: $(scores)" # hide
map(x -> round(x; digits = 2), scores)
```

Both rules forget the old level, so both score far below the forecaster that keeps every row. The
weighted mean is a toy that cannot follow the weekly pattern, so even the best score is not small.
With no jump, the same rules only drop or discount useful rows, which can cost accuracy.

`max_rows` and `weights` are tunable fields, so `tune` can choose the cap. The folds are those of
the last block, so the scores repeat, and the selection warning applies.

```@example g8
cap = tune(make(), shifted; grid = (max_rows = [nothing, 60],), horizon = 7, windows = 3,
           metric = mae)
@assert cap.best.max_rows == 60 && cap.table.mean_score ≈ [scores.all_rows, scores.last_60] # hide
(max_rows = cap.table.max_rows, mae = round.(cap.table.mean_score; digits = 2), best = cap.best.max_rows)
```

A grid over `weights`, such as `[EqualWeights(), Recency(10), Recency(30)]`, works the same way.
[The training frame](../methods/strategies.md#How-the-training-frame-is-built) gives the exact weights.

## Forecast from new data

A model that is fitted does not need refitting every day. `with_history` takes a fitted forecaster and
the full newer history, and returns a fitted forecaster with the same trained models and the new
history. Here a model fitted on 300 days forecasts from day 365.

```@example g8
fitted_300 = fit(start, (ds = ds[1:300], y = y[1:300]))
newer = with_history(fitted_300, daily)
@assert newer.models === fitted_300.models && newer.t_last == ds[end] # hide
(last_day = (fitted = fitted_300.t_last, newer = newer.t_last),
 same_models = newer.models === fitted_300.models, first_forecast_day = forecast(newer, 3).ds[1])
```

Pass the full history, not only the new rows: the lags are rebuilt from it, and so is a target
transform, which is fitted again. The models do not learn from the new rows, so a refit can forecast
differently.

```@example g8
refit = fit(start, daily)
@assert forecast(newer, 7).y_hat != forecast(refit, 7).y_hat # hide
(with_history = round.(forecast(newer, 7).y_hat; digits = 2),
 refit = round.(forecast(refit, 7).y_hat; digits = 2))
```

Refit when the series has drifted. Score with `backtest`, not `with_history`: a history that ends
before the training end gives forecasts from models that saw the later rows. A forecaster with
`SplitConformal` or `SeasonalConformal` intervals is refused, because its errors belong to the
data it was fitted on, so refit it with `fit`.

## Your own search

`tune` asks a search strategy for the next candidate and tells it the score. `GridSearch` and
`RandomSearch` are two such strategies. To write another, such as a Bayesian search, subtype
[`TuningStrategy`](@ref) and implement [`ask!`](@ref MachineLearningForecast.ask!) and
[`tell!`](@ref MachineLearningForecast.tell!). The [tuning API](../api/tuning.md) has an example.

## What to read next

- [Using different models](../models.md) fits six learners to the same panel of monthly series.
- [Tuning the models](../tuning.md) tunes the hyperparameters of each learner on a validation window.
- [Add your own features and transforms](../howto/features.md) gives recipes for a holiday
  feature, the median and zero counts of the history, a feature of a covariate's history, and
  a target transform of your own.
- [Work with covariates](../howto/covariates.md) shows which feature each kind of covariate
  needs, with a panel and a parent total.
- [Evaluate a forecaster](../howto/evaluation.md) gives recipes for a naive baseline, scores
  per step and per series, a metric of your own, and the M5 scaling.
- [Update a forecaster and choose what it learns from](../howto/updating.md) shows
  `with_history`, and `weights` and `max_rows` with a panel and your own weight column.
- [Probabilistic forecasts](../probabilistic.md) shows intervals for panels, `Direct`, transforms and
  tuning, with every refusal.
- [The mathematics](../methods/index.md) gives the formulas behind each feature, strategy, transform
  and score.

## Try it

Change one thing at a time and rerun the blocks. A winner chosen on the folds that you report is
too good. Choose on one set of folds and report on another.

- Add `6` to the depths of the first grid. Does the winner change?
- Replace `Mase(7)` by `mae` in the first search. Does the ranking change?
- Draw `RandomSearch(8; rng = Xoshiro(2))`. Which candidates repeat?
- Set `windows = 5` in the first search. Does the winner on later rows beat `start` now?
- Use `Recency(10)` and `Recency(90)`, and `max_rows = 30`. Which forgets best on `shifted`?
- Run `tune(make(), shifted; grid = (weights = [EqualWeights(), Recency(10), Recency(30)],),
  horizon = 7, windows = 3, metric = mae)`. Which half-life wins?
- Fit on 200 days, call `with_history` with 365 days, and compare with a refit on all 365.

That ends the guide. You have fitted, scored, extended and checked a forecaster. The pages above go
deeper into any one step.
