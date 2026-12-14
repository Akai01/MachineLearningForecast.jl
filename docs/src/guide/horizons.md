# One step or many

You forecast a week two ways: with one model that feeds on its own forecasts, and with one model
for each step. Then you score both step by step. You also meet the two traps of the second way:
a lag that points at the wrong day, and a horizon that is too long.

## The data

The block defines the daily series and the model of the earlier chapters again, so this chapter
stands alone. It keeps the last seven days back, as chapter 1 did.

```@example g4
using MachineLearningForecast, Dates, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor

ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y  = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]
daily  = (ds = ds, y = y)
train  = (ds = ds[1:358], y = y[1:358])
actual = y[359:365]

model    = DecisionTreeRegressor(max_depth = 4, rng = 1)
features = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek))
```

## Two strategies

The strategy decides how one model becomes a forecast of many steps. `Recursive()` is the
default. `Direct(7)` trains one model for each of the steps 1 to 7.

```@example g4
recursive = Forecaster(model; features, strategy = Recursive(), freq = Day(1))
direct    = Forecaster(model; features, strategy = Direct(7), freq = Day(1))
rec, dir  = fit(recursive, train), fit(direct, train)
@assert (length(rec.models), length(dir.models)) == (1, 7) # hide
(recursive_models = length(rec.models), direct_models = length(dir.models))
```

Both forecast the held-back week. Put the two forecasts next to the actual values.

```@example g4
f_rec, f_dir = forecast(rec, 7), forecast(dir, 7)
@assert f_rec.ds == f_dir.ds # hide
@assert maximum(abs.(f_rec.y_hat .- actual)) < 0.2 # hide
@assert maximum(abs.(f_dir.y_hat .- actual)) < 0.2 # hide
@assert maximum(abs.(f_rec.y_hat .- f_dir.y_hat)) < 0.15 # hide
(ds = f_rec.ds, recursive = round.(f_rec.y_hat; digits = 2),
 direct = round.(f_dir.y_hat; digits = 2), actual = round.(actual; digits = 2))
```

Both stay close to the actual week, and they nearly agree. This series is
regular enough that either strategy forecasts it well.

## What Recursive does

`SeasonalNaive(7)` returns its `y_lag_7` column unchanged. A forecaster built on it therefore
shows what a strategy hands to a model. Ask for two weeks under `Recursive()`.

```@example g4
naive_7 = Forecaster(SeasonalNaive(7); features = FeatureSet(Lag(7)), freq = Day(1))
two_weeks = forecast(fit(naive_7, train), 14).y_hat
@assert two_weeks[1:7] == y[352:358] # hide
@assert two_weeks[8:14] == two_weeks[1:7] # hide
(last_week_of_data = round.(y[352:358]; digits = 2),
 week_1 = round.(two_weeks[1:7]; digits = 2), week_2 = round.(two_weeks[8:14]; digits = 2))
```

Week 1 is the last week of the data. Week 2 is week 1 again. On day 8, the lag a week back is the
forecast of day 1, which the strategy feeds in as an observation. A wrong forecast of day 1
therefore enters the features of day 8 here, and of day 2 with `Lag(1)`.

## What Direct does

Under `Direct`, every model computes the target features as if it forecast the first day, from the
history up to the forecast origin, the last day you know. It reads the time features of the day it
forecasts. Nothing is fed back. Run the same seasonal naive forecaster with `Direct(7)`.

```@example g4
naive_direct = Forecaster(SeasonalNaive(7); features = FeatureSet(Lag(7)),
                          strategy = Direct(7), freq = Day(1))
from_origin = forecast(fit(naive_direct, train), 7).y_hat
miss = abs.(from_origin .- actual)
@assert from_origin == fill(y[352], 7) # hide
@assert miss[1] < 0.3 && mean(miss[2:7]) > 1 # hide
(direct = round.(from_origin; digits = 2), miss_by_step = round.(miss; digits = 2))
```

The seven forecasts are one value, because `Lag(7)` is the day a week before the first forecast
day, whatever the step. A lag is in phase when it points at the same weekday as the day you forecast.
Under `Direct`, `Lag(7)` is in phase at steps 1, 8, 15 and so on, and at no other step
([the phase rule](../methods/strategies.md#The-Lag-phase-rule) explains and checks it).

!!! note "Why this works"
    The model of step 3 trains on pairs of the history up to a day and the value three days after.
    It learns the three-step relation directly, and its weekday column is that of the day it
    forecasts. The [strategies page](../methods/strategies.md) builds the pairs and checks what each
    model reads.

## Scores per step

`SeasonalNaive` stands in for any model that reads the lag as the same weekday last week, and a tree
is not that model. Backtest four setups on the same folds: the recursive forecaster, the direct one, and
two direct ones without a weekday column. `Lag.(1:7)` holds an in-phase lag at every step.

```@example g4
setups = (recursive = (Recursive(), features),
          direct = (Direct(7), features),
          direct_lag_7 = (Direct(7), FeatureSet(Lag(7))),
          direct_lags_1_to_7 = (Direct(7), FeatureSet(Lag.(1:7))))

results = Dict{Symbol,Any}()
for (name, (strategy, feats)) in pairs(setups)
    fc = Forecaster(model; features = feats, strategy, freq = Day(1))
    results[name] = backtest(fc, daily; horizon = 7, windows = 3)
end
```

Each result keeps every forecast with its `step`. The score of a step is the mean absolute error over
the three folds, and each setup has seven of them.

```@example g4
function step_mae(r)
    f = r.forecasts
    return [mean(abs.(f.y[f.step .== s] .- f.y_hat[f.step .== s])) for s in 1:7]
end
by_step = NamedTuple{keys(setups)}(Tuple(step_mae(results[k]) for k in keys(setups)))
@assert all(all(v .< 0.2) for v in by_step) "mae by step: $(by_step)" # hide
@assert maximum(maximum, by_step) - minimum(minimum, by_step) < 0.2 "band: $(by_step)" # hide
map(v -> round.(v; digits = 2), by_step)
```

Every setup stays near the noise at every step. Each score is a mean of three numbers, so the small
differences between the rows are too small to rank.

The two setups without `Calendar` still score well. On this series the value of a lag
identifies the weekday, and the tree reads it from there. The setups with `Calendar` get the weekday
of the forecast day from the column itself. A noisier series would blur the lag value, so under
`Direct` give the model the weekday with `Calendar` or `Lag.(1:7)`, not with `Lag(7)` alone.

## A horizon that is too long

`Direct(7)` trained no model for step 8, so it refuses to forecast one. The error names the fix.
`Recursive()` has no such limit here, because it reuses one model.

```@example g4
msg = try
    forecast(dir, 8)
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert occursin("max_horizon=7", msg) && occursin("Refit with Direct(8)", msg) # hide
@assert length(forecast(rec, 28).y_hat) == 28 # hide
println(msg)
```

`backtest` checks the same limit before it fits anything.

```@example g4
bmsg = try
    backtest(direct, daily; horizon = 8, windows = 3)
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert occursin("max_horizon=7", bmsg) # hide
println(bmsg)
```

`Direct(h)` fits `h` models for each fold. Keep `h` no larger than the longest horizon you need,
and keep the folds few while you explore.

## Which to choose

On US monthly macroeconomic series, iterated linear autoregressions were usually more
accurate than direct ones, more so at longer horizons (Marcellino, Stock and Watson 2006).
Which is better in your case depends on how well the one-step model fits; Ben Taieb et al.
(2012) review the strategies. Both are under [References](../references.md).

- `Recursive` fits one model on the most data and carries its errors forward.
- `Direct` carries nothing forward. Each step's model learns from its own pairs, so neighbouring
  steps can jump.

Backtest both, and prefer the simpler `Recursive()` when the scores tie.
[What the strategies compute](../methods/strategies.md#Recursive-or-Direct) gives the argument.

## Try it

Change one thing at a time and rerun the blocks. Choosing a strategy on the same weeks that you
report makes the score look better than it is. Decide on one set of folds and report on another.

- Forecast 28 days with `rec`, and compare weeks 1 and 4. Do they differ?
- Fit `Direct(3)` and call `forecast(…, 7)`. Read the error and apply its fix.
- Remove `Calendar(:dayofweek)` from `features`. Does either strategy lose accuracy? Predict first, then rerun.
- Replace `SeasonalNaive(7)` and `Lag(7)` by `SeasonalNaive(3)` and `Lag(3)` in both naive
  forecasters. At which steps is the direct forecast right?
- Set `windows = 5` in the backtest. Do the step scores change by more than the noise?
- Use `Direct(14)` and `horizon = 14` with `Lag.(1:14)`. Compare the number of fits with `Recursive()`.

The next chapter, [Trends and seasons](transforms.md), takes a trend out of the series before
the model sees it.
