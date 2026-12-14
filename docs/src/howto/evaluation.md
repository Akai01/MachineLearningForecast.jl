# Evaluate a forecaster

Recipes for the score of a forecast: a naive and a seasonal naive baseline to beat, scores per
horizon step and per series, a scaled metric of your own, and the M5 way of scaling a series
that starts late. Each code block runs when the documentation is built, on small synthetic
series. [Chapter 2 of the guide](../guide/accuracy.md) teaches how to read a score, and
[the mathematics](../methods/evaluation.md) gives the formulas of the metrics and the folds.
The sources are listed under [References](../references.md).

The two baseline recipes use the daily series of the guide, with a weekly pattern.

```@example howb
using MachineLearningForecast, Dates

ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y  = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]
df = (ds = ds, y = y)
rounded(s) = merge(s, (mean = round.(s.mean; digits = 3), std = round.(s.std; digits = 3)))
(rows = length(y), first_day = ds[1], last_day = ds[end])
```

## Score a naive forecaster as a baseline

A model that returns `y_lag_1` is a naive forecaster: under `Recursive` every
step repeats the last observed value. Backtesting it gives the score to beat.

`NaiveLast` is an MLJ model, so it needs MLJModelInterface (for `MMI`): in your own project
write `import MLJModelInterface as MMI`. This page reaches it through the package, which the
docs environment has. The package has the same model built in, as
[`SeasonalNaive`](@ref)`(1)`, and the block checks that the two score the same.

```@example howb
import MachineLearningForecast.MLJModelInterface as MMI

mutable struct NaiveLast <: MMI.Deterministic end
MMI.fit(::NaiveLast, verbosity, X, y) = (nothing, nothing, NamedTuple())
MMI.predict(::NaiveLast, fitresult, Xnew) =
    collect(Float64, MMI.selectcols(Xnew, :y_lag_1))
MMI.input_scitype(::Type{NaiveLast}) = MMI.Table(MMI.Continuous)
MMI.target_scitype(::Type{NaiveLast}) = AbstractVector{MMI.Continuous}

naive = Forecaster(NaiveLast(); features = FeatureSet(Lag(1)), freq = Day(1))
scores = summarize(backtest(naive, df; horizon = 7, windows = 3, metrics = (mae, rmse)))

built_in = Forecaster(SeasonalNaive(1); features = FeatureSet(Lag(1)), freq = Day(1))
built_in_scores = summarize(backtest(built_in, df; horizon = 7, windows = 3,
                                     metrics = (mae, rmse)))
@assert forecast(fit(naive, df), 7).y_hat == fill(y[end], 7) # hide
@assert scores.mean == built_in_scores.mean # hide
rounded(scores)
```

A base model must not keep the table `predict` receives. `forecast` reuses its
columns at later steps, so a model that stores `Xnew`, or a column of it, can see it
change afterwards. Copy what you need, as `collect(Float64, ...)` does above.

## Score a seasonal naive forecaster as a baseline

Naive and seasonal naive forecasts are the standard benchmarks (Hyndman and
Athanasopoulos 2021, §5.2). When the data are seasonal with period `m`, backtest
[`SeasonalNaive`](@ref)`(m)`: a model that returns `y_lag_m`, with `Lag(m)` as the
only feature, under `Recursive`. For a horizon above `m` the fed-back
predictions equal the lagged values, so each step repeats the value one or more
seasons earlier, which is the seasonal naive forecast. Under `Direct` it does
not: `Lag(m)` is then `y[T+1-m]` at every step (`T` is the last observed row), as explained in
[the `Lag` rule](../methods/strategies.md#The-Lag-phase-rule).

```@example howb
m = 7
snaive = Forecaster(SeasonalNaive(m); features = FeatureSet(Lag(m)), freq = Day(1))
season_scores = summarize(backtest(snaive, df; horizon = 14, windows = 3,
                                   metrics = (mae, rmse)))

direct = Forecaster(SeasonalNaive(m); features = FeatureSet(Lag(m)),
                    strategy = Direct(14), freq = Day(1))
@assert forecast(fit(snaive, df), 14).y_hat == vcat(y[(end - 6):end], y[(end - 6):end]) # hide
@assert forecast(fit(direct, df), 14).y_hat == fill(y[end - 6], 14) # hide
rounded(season_scores)
```

## Score each horizon step and each series

`BacktestResult.forecasts` has one row per fold, step and series with `:step`,
`:y` and `:y_hat` (and the id column for a panel), so any score is a few lines. The panel
here has four series of daily data with a weekly pattern. They are 10, 20, 30 and 40 times
the same shape, and the fourth starts 40 days late.

```@example hows
using MachineLearningForecast, Dates, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor

days = collect(Date(2022, 1, 1):Day(1):Date(2022, 4, 30))
first_day = (1, 1, 1, 41)
panel = (id = String[], ds = Date[], y = Float64[])
for k in 1:4, i in first_day[k]:120
    push!(panel.id, "s$k")
    push!(panel.ds, days[i])
    push!(panel.y, 10 * k * (1 + 0.2 * sin(2π * i / 7) + 0.02 * cos(k * i^2)))
end

panel_fc = Forecaster(DecisionTreeRegressor(max_depth = 4, rng = 1);
                      features = FeatureSet(Lag(1), Lag(7)), freq = Day(1), id = :id)
@assert [count(==(id), panel.id) for id in unique(panel.id)] == [120, 120, 120, 80] # hide
rounded(s) = merge(s, (mean = round.(s.mean; digits = 3), std = round.(s.std; digits = 3)))
(series = unique(panel.id), rows = [count(==(id), panel.id) for id in unique(panel.id)])
```

```@example hows
H = 7
r = backtest(panel_fc, panel; horizon = H, windows = 3)
f = r.forecasts
err = abs.(f.y .- f.y_hat)
by_step = [mean(err[f.step .== s]) for s in sort(unique(f.step))]
by_series = [id => mean(err[f.id .== id]) for id in unique(f.id)]
@assert keys(f) == (:fold, :origin, :step, :id, :ds, :y, :y_hat) # hide
@assert length(by_step) == H && length(by_series) == 4 # hide
(by_step = round.(by_step; digits = 2),
 by_series = [id => round(e; digits = 2) for (id, e) in by_series])
```

These are errors in the unit of each series, so a difference between two series can come from
their levels alone. To compare series, use a percentage error such as [`mape`](@ref) as
[chapter 6](../guide/covariates-panels.md) does, or a metric that is scaled per series, as in the
next recipe.

## Write a metric that is scaled per series

A metric called as `metric(y, ŷ; y_train)` is scaled: in each fold, [`backtest`](@ref) gives
it the actuals and forecasts of one series and that series' training target up to the fold's
origin, so the scale never sees a value it scores, and averages the scores of the series,
weighted by the points scored. Tell the package so by defining `metric_inputs`
for your function. The block divides the `mae` by the mean level of the training window,
which puts the four series of the panel in the same unit. `metric_inputs` is public but not
exported, so import it.

```@example hows
import MachineLearningForecast: metric_inputs, Scaled

nmae(y, ŷ; y_train) = mae(y, ŷ) / mean(abs, y_train)
metric_inputs(::typeof(nmae)) = Scaled()

scaled = summarize(backtest(panel_fc, panel; horizon = H, windows = 3,
                            metrics = (mae, nmae)))
@assert scaled.metric == [:mae, :nmae] && all(0 .< scaled.mean) # hide
@assert metric_inputs(mae) === MachineLearningForecast.Point() # hide
rounded(scaled)
```

The metric is named after its function. It is undefined (`Inf` or `NaN`) when the training
window is all zero, and large when its mean level is near zero, as on an intermittent series.
For a callable struct of your own (the package names `Mase(12)` `:mase_12`), define
[`metric_name`](@ref MachineLearningForecast.metric_name) too, or name the metric in place
with a NamedTuple, `metrics = (nmae = nmae,)`.

## Scale a late-starting series the M5 way

[`mase`](@ref) and [`rmsse`](@ref) take the scale from the whole training window
(Hyndman and Koehler 2006; Hyndman and Athanasopoulos 2021, §5.8). The M5 competition
computed it only from the first non-zero value on, because products there launch
late and the leading zeros mean "not yet launched" (Makridakis, Spiliotis and
Assimakopoulos 2022; M Open Forecasting Center 2020). To score that way, trim
`y_train` to start at its first non-zero value, that value included, and delegate.
On a series with many zeros inside, also see
[the choice between `mase` and `rmsse`](../methods/evaluation.md#Scaled-errors), which runs
an intermittent series.

```@example howm
using MachineLearningForecast
import MachineLearningForecast: metric_inputs, Scaled

function from_first_nonzero(y_train)
    i = findfirst(!iszero, y_train)
    return i === nothing ? y_train : y_train[i:end]
end

rmsse_m5(y, ŷ; y_train, m = 1) = rmsse(y, ŷ; y_train = from_first_nonzero(y_train), m)
mase_m5(y, ŷ; y_train, m = 1) = mase(y, ŷ; y_train = from_first_nonzero(y_train), m)
metric_inputs(::typeof(rmsse_m5)) = Scaled()
metric_inputs(::typeof(mase_m5)) = Scaled()

y_train = [0.0, 0.0, 0.0, 4.0, 6.0, 5.0, 7.0]
@assert rmsse_m5([2.0, 3.0], [2.0, 2.0]; y_train) ≈ sqrt(0.5 / 3) # hide
@assert rmsse_m5([2.0, 3.0], [2.0, 2.0]; y_train) ≈ rmsse([2.0, 3.0], [2.0, 2.0]; y_train = y_train[4:end]) # hide
rmsse_m5([2.0, 3.0], [2.0, 2.0]; y_train)
```

Pass `rmsse_m5` or `mase_m5` to [`backtest`](@ref) or [`tune`](@ref) like any
metric. They are called without `m`, so the scale is that of the one-step naive
forecast, as in M5. For a season, fix `m` in a function of its own,
`rmsse_m5_7(y, ŷ; y_train) = rmsse_m5(y, ŷ; y_train, m = 7)`, and declare it
`Scaled()` too, as `Mase(12)` fixes it for `mase` (see `mase12` in
[Models](../models.md)). The series below is zero for its first 60 days, then has a
weekly pattern, and the backtest scores the same forecasts with the scale of the whole
window and with the M5 scale:

```@example howm
using Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor

late = (ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 5, 30)),
        y = [i <= 60 ? 0.0 : 20 + sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:150])
fc = Forecaster(DecisionTreeRegressor(max_depth = 4, rng = 1);
                features = FeatureSet(Lag(1), Lag(7)), freq = Day(1))
r = backtest(fc, late; horizon = 7, initial = 100, step = 14, metrics = (rmsse, rmsse_m5))
s = summarize(r)
@assert s.metric == [:rmsse, :rmsse_m5] && s.mean[2] > 2 * s.mean[1] # hide
merge(s, (mean = round.(s.mean; digits = 3), std = round.(s.std; digits = 3)))
```

The leading zeros and the jump to the weekly level make one large step in the training
window. The whole-window scale counts that step, so it is large and `rmsse` is small. The M5
scale starts after the step, so it is the size of the weekly changes, and `rmsse_m5` is larger.

Trim only when leading zeros mean "not yet launched". Where they are genuine zero
demand, they belong to the series and trimming discards them. An all-zero window has
nothing to trim, so it is passed on unchanged: the scale is zero, and the metric warns
and returns `Inf`, as `rmsse` and `mase` do for any constant window; the same happens
when the values from the first non-zero on are constant. A window with `m` or fewer
values from its first non-zero value on is too short for the scale, so `rmsse` and
`mase` throw their usual `ArgumentError` (`length(y_train) > m`), and a `backtest`
over such a series fails.

```@example howm
using Logging

zero_window = with_logger(NullLogger()) do
    rmsse_m5([1.0, 2.0], [1.0, 1.0]; y_train = zeros(6))
end
constant_window = with_logger(NullLogger()) do
    rmsse_m5([1.0, 2.0], [1.0, 1.0]; y_train = [0.0, 0.0, 3.0, 3.0, 3.0])
end
too_short = try
    rmsse_m5([1.0], [1.0]; y_train = [0.0, 0.0, 5.0])
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
tiny = (ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 1, 30)), y = vcat(zeros(20), repeat([5.0, 6.0], 5))) # hide
@assert try backtest(fc, tiny; horizon = 3, initial = 21, metrics = (rmsse_m5,)); false catch e; e isa ArgumentError && occursin("rmsse needs length(y_train) > m", e.msg) end # hide
@assert zero_window == Inf && constant_window == Inf && startswith(too_short, "rmsse needs length(y_train) > m") # hide
(all_zero = zero_window, constant_after_first_nonzero = constant_window, too_short = too_short)
```
