# Trends and seasons

A tree cannot forecast a value higher than any it has seen, so on a series with a trend its
forecast stalls. A transform changes the target before the model sees it, and the package maps
the forecasts back to the unit of `y`. You watch the stall, then score the transforms that
could remove it.

## The data

The monthly series has a trend of 0.2 per month, a yearly season and pseudo-noise, over ten
years. The block also computes the next twelve true values, which a real series does not give
you. Here they let you check the forecasts.

```@example g5
using MachineLearningForecast, Dates, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor
import MachineLearningForecast: dropped_rows

M(i) = 50 + 10 * sin(2π * i / 12) + 0.2 * i + sin(i^2)
y  = [M(i) for i in 1:120]
ds = collect(Date(2012, 1, 1):Month(1):Date(2021, 12, 1))
monthly = (ds = ds, y = y)
truth = [M(i) for i in 121:132]

model    = DecisionTreeRegressor(max_depth = 4, rng = 1)
features = FeatureSet(Lag(1), Lag(12), Calendar(:month))
(rows = length(y), lowest = round(minimum(y); digits = 1), highest = round(maximum(y); digits = 1))
```

The features are a lag of one month, a lag of one year and the calendar month. The forecaster
steps in months, so `freq = Month(1)` in the code below.

## A tree stays inside what it has seen

Forecast the twelve months after the data, and put the true values beside the forecast.

```@example g5
function forecast_with(transform; h = 12)
    fc = Forecaster(model; features, freq = Month(1), transform)
    return forecast(fit(fc, monthly), h).y_hat
end

flat = forecast_with(NoTransform())
@assert maximum(flat) <= maximum(y) # hide
@assert maximum(truth) > maximum(y) # hide
@assert mean(truth .- flat) > 1 "mean gap: $(mean(truth .- flat))" # hide
(ds = ds[end] .+ Month.(1:12), truth = round.(truth; digits = 1),
 forecast = round.(flat; digits = 1), highest_in_data = round(maximum(y); digits = 1))
```

The forecast keeps the yearly shape but it does not climb. A tree predicts the mean of the
targets in a leaf, so no forecast exceeds the highest target it trained on. The true peak of
the next year is higher than anything in the data, and the tree cannot reach it.

## Take the trend out

`Difference(1)` replaces each value by its change from the month before. The changes have no
trend, so the tree meets a series it knows. The package adds the forecast changes to the last
value to rebuild the level.

```@example g5
stepped = forecast_with(Difference(1))
gap(f) = round(mean(abs.(f .- truth)); digits = 2)
err_flat, err_stepped = abs.(flat .- truth), abs.(stepped .- truth) # hide
@assert maximum(stepped) > maximum(y) # hide
@assert abs(maximum(stepped) - maximum(truth)) < 3 "peaks: $(maximum(stepped)), $(maximum(truth))" # hide
@assert err_stepped[4] < err_flat[4] && argmax(truth) == 4 # hide
@assert sum(err_stepped[5:12]) > sum(err_flat[5:12]) "errors: $(err_flat), $(err_stepped)" # hide
@assert abs(mean(err_stepped) - mean(err_flat)) < 0.5 "gaps: $(gap(flat)), $(gap(stepped))" # hide
(truth = round.(truth; digits = 1), no_transform = round.(flat; digits = 1),
 difference_1 = round.(stepped; digits = 1),
 mean_error = (no_transform = gap(flat), difference_1 = gap(stepped)))
```

The rebuilt forecast rises above anything in the data and is nearer the true peak. After the
peak it is further away, which offsets the gain, so its mean error is close to that of the
stalled forecast. One forecast cannot decide, so the backtest below scores several.

The transform is fitted on the training rows only. [What the transforms
compute](../methods/transforms.md) gives the formulas and checks that each one maps back
correctly.

## A scale does nothing for a tree

`MeanScale()` divides the series by its mean, and `LastScale(12)` by the mean of the last
twelve months. A tree on one series gives the same forecast with or without them, as long as
the model and the transform are fitted on the same rows (as in `fit` then `forecast`).

```@example g5
scaled = (mean_scale = forecast_with(MeanScale()), last_scale = forecast_with(LastScale(12)))
@assert all(maximum(abs.(s .- flat)) < 1e-9 for s in scaled) "scaled: $(map(s -> maximum(abs.(s .- flat)), scaled))" # hide
map(s -> round(maximum(abs.(s .- flat)); digits = 6), scaled)
```

The printed differences are zero. The lags are divided by the same constant, so their order is
unchanged, and every split gain changes by the same factor. The tree therefore picks the same
splits ([why a tree does not extrapolate](../methods/transforms.md#Why-a-tree-does-not-extrapolate)).

A scale pays off when one model learns several series of different size, which chapter 6 does
with `MeanScale()`.

## Two transforms in a row

`Deseasonalize(12)` divides the series by a seasonal index, but only when the series passes a
test for a season. It removes the season and leaves the trend.

```@example g5
season_only = forecast_with(Deseasonalize(12))
@assert mean(truth .- season_only) > 0 "mean gap: $(mean(truth .- season_only))" # hide
@assert maximum(season_only) > maximum(y) # hide
(truth = round.(truth; digits = 1), season_only = round.(season_only; digits = 1),
 mean_error = gap(season_only), mean_gap = round(mean(truth .- season_only); digits = 2))
```

The forecast can pass the highest value in the data, because the seasonal index multiplies it
back. It does not remove the trend, and on average it sits below the truth.

`TransformChain` applies transforms in the order you list them and undoes them in the reverse
order. Take the season out first, then the trend.

```@example g5
season_then_trend = TransformChain(Deseasonalize(12), Difference(1))
```

Each transform keeps its own state. The order matters, because a transform sees what the
one before it produced.

## Score them on past origins

One forecast of twelve months proves little. Run each transform through the same backtest,
with four folds of twelve months. The score of a fold is on the original series, and
`dropped_rows` counts the first rows that a transform uses up.

```@example g5
setups = ["none" => NoTransform(), "MeanScale()" => MeanScale(),
          "LastScale(12)" => LastScale(12), "Deseasonalize(12)" => Deseasonalize(12),
          "Difference(1)" => Difference(1), "Difference(12)" => Difference(12),
          "LogRatio(12)" => LogRatio(12), "chain" => season_then_trend]

scores = Dict{String,Vector{Float64}}()
for (name, transform) in setups
    fc = Forecaster(model; features, freq = Month(1), transform)
    r = backtest(fc, monthly; horizon = 12, windows = 4, metrics = (mae, Mase(12)))
    scores[name] = summarize(r).mean
end
```

```@example g5
mae_of(name) = scores[name][1]
others = ["Deseasonalize(12)", "Difference(1)", "LogRatio(12)", "chain"]
@assert 0.4 * mae_of("none") < mae_of("Difference(12)") < 0.6 * mae_of("none") "scores: $(scores)" # hide
@assert all(abs(mae_of(n) - mae_of("none")) < 0.15 * mae_of("none") for n in others) "scores: $(scores)" # hide
@assert all(abs(mae_of(n) - mae_of("none")) < 1e-6 for n in ("MeanScale()", "LastScale(12)")) "scores: $(scores)" # hide
@assert [dropped_rows(tr) for (_, tr) in setups] == [0, 0, 0, 0, 1, 12, 12, 1] # hide
[(transform = name, mae = round(scores[name][1]; digits = 2), mase_12 = round(scores[name][2]; digits = 2),
  dropped_rows = dropped_rows(tr)) for (name, tr) in setups]
```

`mase_12` divides the error by that of repeating the value of the same month a year earlier,
measured on the training rows (chapter 2). It lets you read a row against that yearly baseline
without knowing the unit of `y`.

The two scales match `none` to the digits shown. `Difference(12)` takes out the trend and the
season in one step. On this series the change from a year before is 12 × 0.2 = 2.4 plus noise: the
season cancels, and the trend becomes a constant. Its error is about half that of `none`. The
other four rows stay close to `none`.

With four folds the table cannot rank those four, so read no winner into it. A likely reason
that `Difference(1)` falls short of `Difference(12)` is how it rebuilds the level. It sums a
forecast change at every step, so a bias in the changes grows into a drift
([the formula](../methods/transforms.md#Differencing)).

## Try it

Change one thing at a time and rerun the blocks. Choosing a transform by its score on these
four folds flatters the winner. Choose on one set of folds and report on another.

- Extend `truth` to `121:144`, then compare `gap(forecast_with(NoTransform(); h = 24))` with `gap(forecast_with(Difference(1); h = 24))`. Which grows more?
- Add `LogRatio(6)` and `Difference(2)` to `setups`. Do they remove the stall too?
- Build `TransformChain(Deseasonalize(12), Difference(12))` and score it. How many rows does it drop?
- Set `max_depth = 2` in `model`. Does the stall change, and does `Difference(1)` still help?
- Remove `Lag(12)` and `Calendar(:month)` from `features`. Predict which transforms still work, then run it.
- Replace `0.2 * i` by `0.05 * i` in `M`. Does the stall shrink?

The next chapter, [Covariates and many series](covariates-panels.md), adds outside variables
and fits one model to many series.
