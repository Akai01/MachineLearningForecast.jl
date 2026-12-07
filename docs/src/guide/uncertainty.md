# How sure are we?

A forecast is one number for each day, and the actual day will not match it. You put an
interval around each forecast, read it, and count how often the actual days land inside. Then
you set a second interval, one that needs no model, beside it.

## The data

The block defines the daily series of the earlier chapters again, so this chapter stands alone.
You keep the last seven days back, to compare with the forecast.

```@example g7
using MachineLearningForecast, Dates, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor

ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y  = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]
daily = (ds = ds, y = y)

train = (ds = ds[1:358], y = y[1:358])
ahead = (ds = ds[359:365], y = y[359:365])
(train_rows = length(train.y), days_kept_back = length(ahead.y))
```

## An interval around the forecast

An interval says where the actual is likely to fall. `SplitConformal(holdout = 50)` sets the
last 50 rows aside, forecasts them with a model that is not trained on them, and records the errors.
At forecast time it adds those errors to the forecast.

```@example g7
model = DecisionTreeRegressor(max_depth = 4, rng = 1)
features = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek))
fc = Forecaster(model; features, freq = Day(1), intervals = SplitConformal(holdout = 50))

fitted = fit(fc, train)
fcast = forecast(fitted, 7; levels = (80, 95))
keys(fcast)
```

`levels` is a list of percentages. Each level adds a lower and an upper column, `lo_95` and `hi_95`
for 95. A level with a decimal part gets an underscore, so 97.5 gives `lo_97_5`.

```@example g7
inside = count(fcast.lo_95 .<= ahead.y .<= fcast.hi_95)
@assert all(fcast.lo_95 .<= fcast.lo_80) && all(fcast.hi_80 .<= fcast.hi_95) # hide
@assert all(fcast.lo_80 .< fcast.hi_80) && inside >= 5 "inside: $(inside)" # hide
(ds = fcast.ds, lo_95 = round.(fcast.lo_95; digits = 2), y_hat = round.(fcast.y_hat; digits = 2),
 hi_95 = round.(fcast.hi_95; digits = 2), actual = round.(ahead.y; digits = 2), inside = inside)
```

The 95 % interval holds the 80 % interval, so it is the wider one. `inside` counts the actual days
within the 95 % bounds.

## The forecast moved

With `intervals`, the model is fitted without the last `holdout` rows, because those rows measure
its errors. So `y_hat` differs a little from that of the same forecaster without intervals.

```@example g7
plain = fit(Forecaster(model; features, freq = Day(1)), train)
y_plain = forecast(plain, 7).y_hat
@assert y_plain != fcast.y_hat && maximum(abs.(y_plain .- fcast.y_hat)) < 0.05 # hide
(with_intervals = round.(fcast.y_hat; digits = 2), without = round.(y_plain; digits = 2))
```

The features still read the whole history when they forecast. Only the training of the model
leaves the held-out rows out.

## A holdout that is too small

A level needs enough errors. A call of `h` steps has `holdout - h + 1` errors at every step, and a
95 % interval needs at least 39. A holdout of 40 cannot give a 95 % interval seven days ahead, and
the package refuses it before it returns a number.

```@example g7
small = Forecaster(model; features, freq = Day(1), intervals = SplitConformal(holdout = 40))
msg = try
    forecast(fit(small, train), 7; levels = (95,))
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert occursin("needs at least 39 calibration errors", msg) && occursin("holdout >= 45", msg) # hide
println(msg)
```

The message names the fix. A larger holdout supports more levels and longer horizons, and it trains the
model on fewer rows. [Choosing `holdout`](../probabilistic.md#Choosing-holdout) shows the whole table.

## Does the interval hold?

A 95 % interval should contain about 95 % of the actuals. Check it on past origins, as chapter 2
checked the point forecast. `levels = (95,)` adds the interval columns to the backtest, and
`Coverage(95)` is the share of actuals inside.

```@example g7
r = backtest(fc, daily; horizon = 7, windows = 4, levels = (95,),
             metrics = (Coverage(95), IntervalWidth(95)))
s = summarize(r)
(metric = s.metric, mean = round.(s.mean; digits = 3))
```

`IntervalWidth(95)` is the mean width. A narrow interval is better only when its coverage is as good.
You can recompute the coverage from the forecast table, which has `lo_95` and `hi_95` for every
scored day.

```@example g7
f = r.forecasts
hit = f.lo_95 .<= f.y .<= f.hi_95
@assert mean(hit) ≈ only(s.mean[s.metric .== :coverage_95]) # hide
@assert count(.!hit) <= 2 "misses: $(count(.!hit))" # hide
@assert length(f.y) == 28 # hide
(scored_days = length(f.y), misses = count(.!hit), coverage = round(mean(hit); digits = 3),
 one_miss = round(1 / length(f.y); digits = 3))
```

The coverage lands near the nominal 0.95, which proves little. One more miss would lower it by
about four points, and neighbouring days are not independent. Do not read a small gap, above or
below 0.95, as a failure or a success.

## What a level does not promise

!!! warning "A nominal level is not a promise"
    The 95 is the level you asked for, not a guarantee. The coverage guarantee of split conformal
    prediction (Papadopoulos et al. 2002; Lei et al. 2018) needs exchangeable data, where the
    order of the rows carries no information. A time series usually is not exchangeable, and
    the intervals here are a variant that has no such guarantee even then. A trend or a level
    shift can break the coverage. A persistent series, one that stays close to its last value,
    can fall short at long horizons. Errors whose spread changes with the season make the
    coverage uneven across the season. [`SeasonalConformal`](@ref) divides the errors by a
    scale for each position in the season. The [probabilistic page](../probabilistic.md#An-error-scale-that-follows-the-season)
    shows when that helps. Nothing warns you at run time, so measure coverage on
    your own data, over many origins.
    [What the split conformal intervals do not guarantee](@ref sc-limits) lists what is known.

!!! note "Why this works"
    A model's errors on rows it did not see show how far its forecasts miss. Adding them to a new
    forecast gives a range as wide as the model has been wrong. The
    [probabilistic page](../probabilistic.md) has the recipes for panels, `Direct` and transforms.
    The sources are listed under [References](../references.md).

## Samples, not only bounds

The interval is read from a set of samples. `forecast_samples` returns them in long format.
Sample `i` adds, at every step, the errors of the forecast whose first day is the `i`-th day of
the holdout (1 is the oldest). So it is a path of seven days. There is no random generator, so
the same call gives the same table.

```@example g7
paths = forecast_samples(fitted, 7)
@assert length(paths.y_hat) == 7 * 44 && extrema(paths.sample) == (1, 44) # hide
(columns = keys(paths), rows = length(paths.y_hat), samples = extrema(paths.sample))
```

Use the samples when you need more than a bound, such as the
[CRPS](../methods/conformal.md#The-CRPS). The sum of each path over the week gives samples of
the weekly total. That is the least reliable use, and [the limits](@ref sc-limits) say what it
needs.

## An interval with no model

`ConformalSeasonalPool` (CSP) trains nothing: it forecasts the value one season ago, here seven
days. It draws around it from past seasonal differences and from past values of the same weekday.
The package builds the forecaster for you, because the method is defined only around the seasonal
naive forecast.

```@example g7
csp = ConformalSeasonalPool(7; freq = Day(1))
csp_fcast = forecast(fit(csp, train), 7; levels = (95,))
@assert csp_fcast.y_hat ≈ y[352:358] # hide
(ds = csp_fcast.ds, lo_95 = round.(csp_fcast.lo_95; digits = 2), y_hat = round.(csp_fcast.y_hat; digits = 2),
 hi_95 = round.(csp_fcast.hi_95; digits = 2))
```

Its `y_hat` is the seasonal naive forecast, and CSP draws each day on its own, so its samples are
not paths, and their sums over the week do not give the weekly total. It has no coverage
guarantee, and the paper reports empirical coverage only (Manokhin 2026). Its draws come from a
seeded generator, so the backtest below can differ on another Julia version.

```@example g7
r_csp = backtest(csp, daily; horizon = 7, windows = 4, levels = (95,),
                 metrics = (Coverage(95), IntervalWidth(95)))
means(res) = (s = summarize(res); NamedTuple{Tuple(s.metric)}(Tuple(round.(s.mean; digits = 3))))
both = map(means, (split_conformal = r, seasonal_pool = r_csp))
@assert abs(both.split_conformal.coverage_95 - both.seasonal_pool.coverage_95) <= 0.05 "coverage: $(both)" # hide
@assert both.split_conformal.interval_width_95 < 0.9 * both.seasonal_pool.interval_width_95 "width: $(both)" # hide
both
```

Read coverage first: the two methods cover about the same share of days. The model's interval is
narrower at that coverage, so it is the sharper. Both rest on 28 days, and another series could
rank them the other way.

CSP is a training-free baseline to set beside a model's intervals, not a way to put intervals on
a model. [Conformal Seasonal Pools](@ref csp-algorithm) gives its algorithm, and
[what they do not promise](@ref csp-limits) the limits.

## Try it

Change one thing at a time and rerun the blocks.

- Add `50` to `levels` and forecast 7 days. Which columns appear?
- Set `holdout = 45`, then `holdout = 44`, and forecast 7 days at 95 %. Which one is refused?
- Forecast 14 days at 95 % with `holdout = 50`. Read the message and apply its fix.
- Use `strategy = Direct(7)` in `fc`. Compare the interval widths in the backtest.
- Set `windows = 8` in both backtests. Does the coverage move by more than one miss?
- Change `0.1 * cos(i^2)` to `0.5 * cos(i^2)` in the series. Do the intervals widen, and does the
  coverage stay near 0.95?
- Import `FixedWeight` with `using MachineLearningForecast: FixedWeight` and give the CSP
  `weight = FixedWeight(0.0)`. What happens to the width?

The next chapter, [Improving and maintaining](improving.md), improves the pipeline and keeps
it current when new data arrives.
