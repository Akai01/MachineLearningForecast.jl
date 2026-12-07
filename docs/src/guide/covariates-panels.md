# Covariates and many series

Until now the model saw one series and its own past. Here it also reads an outside variable
(`exogenous`), a column that is not the target, such as a promotion or a price. Then one model
learns four series at once, and you learn when a backtest of an outside variable flatters the model.

## The data

The target follows a price with a delay of three days, and it jumps on every 14th day, a
promotion. You keep the last seven days back, to compare. You know the promotion ahead because
it is planned, and the price only up to today.

```@example g6
using MachineLearningForecast, Dates, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor

n = 197
price(i) = 5 + sin(2π * i / 30)
promo = [i % 14 == 0 for i in 1:n]
y  = [20 + 3 * price(i - 3) + 6 * promo[i] + 0.1 * cos(i^2) for i in 1:n]
ds = collect(Date(2022, 1, 1):Day(1):(Date(2022, 1, 1) + Day(n - 1)))

data  = (ds = ds, y = y, price = price.(1:n), promo = promo)
train = map(col -> col[1:190], data)
ahead = map(col -> col[191:197], data)
(columns = keys(data), training_rows = length(train.y), promo_in_the_week_ahead = findall(ahead.promo))
```

## A covariate you know ahead

`Exogenous(:promo)` gives the model the promotion flag of the day it forecasts. A forecast
cannot invent that value, so you pass `future`: a table with the time column and the
covariate for every forecast day.

```@example g6
model = DecisionTreeRegressor(max_depth = 4, rng = 1)
known = Forecaster(model; features = FeatureSet(Lag(1), Exogenous(:promo)), freq = Day(1))
fitted = fit(known, train)

future  = (ds = ahead.ds, promo = ahead.promo)
planned = forecast(fitted, 7; future)
what_if = forecast(fitted, 7; future = (ds = ahead.ds, promo = fill(false, 7)))
@assert findfirst(ahead.promo) == 6 # hide
refusal(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end # hide
short = refusal(() -> forecast(fitted, 7; future = (ds = ahead.ds[1:6], promo = ahead.promo[1:6]))) # hide
@assert occursin("missing 1 of the 7 timestamps", short) && occursin("first missing: $(ahead.ds[7])", short) # hide
@assert occursin("`future` is missing column :promo", refusal(() -> forecast(fitted, 7; future = (ds = ahead.ds,)))) # hide
@assert planned.y_hat[6] - what_if.y_hat[6] > 2 "promo effect: $(planned.y_hat[6] - what_if.y_hat[6])" # hide
@assert abs(planned.y_hat[6] - ahead.y[6]) < 3 "promo day error: $(planned.y_hat[6] - ahead.y[6])" # hide
(ds = planned.ds, promo = Int.(ahead.promo), planned = round.(planned.y_hat; digits = 1),
 no_promo = round.(what_if.y_hat; digits = 1), actual = round.(ahead.y; digits = 1))
```

The forecast jumps on the promotion day, and the second call shows the same week without the
promotion. Change the promotion column and you get a what-if forecast. `forecast` refuses a
`future` that lacks a day or a column, and its message says how many days are missing and
names the first.

## Does the covariate help?

Backtest the same model with and without the promotion flag. Four folds of seven days cover two
promotion days. The backtest reads the promotion of the held-out days from the data. A score is
ex-post when it uses a value of a predictor from after the origin, and ex-ante when it uses only
what was known then. Ex-post is fair here, because you plan the promotion.

```@example g6
function backtest_mae(features; strategy = Recursive())
    fc = Forecaster(model; features, strategy, freq = Day(1))
    r = backtest(fc, data; horizon = 7, windows = 4, metrics = (mae,))
    return only(summarize(r).mean)
end

@assert sum(promo[(n - 27):n]) == 2 # hide
lags_only  = backtest_mae(FeatureSet(Lag(1)))
with_promo = backtest_mae(FeatureSet(Lag(1), Exogenous(:promo)))
@assert with_promo < 0.8 * lags_only "mae: $(lags_only), $(with_promo)" # hide
(lags_only = round(lags_only; digits = 2), with_promo = round(with_promo; digits = 2))
```

The model that sees the promotion errs less. It had to be told: a lag of one day cannot know
that a promotion comes. `Exogenous` is a feature of its own family:

```@example g6
@assert supertype(Exogenous) == ExogenousFeature # hide
supertype(Exogenous)
```

## A covariate you know only up to today

The price is known only up to today, so `future` could not supply it. Under `Direct`,
`ExogenousLag(:price, k)` reads the price `k` days before the first day it forecasts, so
`k = 1` is the last price you know. `ExogenousLag.(:price, 1:3)` makes three such columns, and
under `Direct(7)` any step up to seven works with no `future` for the price.

```@example g6
price_sets = (promo = FeatureSet(Exogenous(:promo)),
              promo_lag_1 = FeatureSet(Lag(1), Exogenous(:promo)),
              promo_lag_1_price = FeatureSet(Lag(1), Exogenous(:promo), ExogenousLag.(:price, 1:3)...))
direct_mae = map(fs -> backtest_mae(fs; strategy = Direct(7)), price_sets)
@assert direct_mae.promo_lag_1 < 0.8 * direct_mae.promo "mae: $(direct_mae)" # hide
@assert direct_mae.promo_lag_1_price < 0.5 * direct_mae.promo_lag_1 "mae: $(direct_mae)" # hide
map(x -> round(x; digits = 2), direct_mae)
```

All three sets know the promotion, and the third reads the price. The second set errs less than
the first, because the target follows the price and its last value carries part of what the
price says. The price lags cut the error much further.

Each of the seven models reads the same three prices, the last ones you know, so the step it
forecasts decides which delays it learns. At step `h` the set `1:3` covers the delays `h` to
`h + 2` ([the rule](../methods/features.md#Covariates)). The target follows the price three
days late, so up to step 3 the set holds the very price that drives the target. Beyond that,
three past prices still show whether the price rises or falls, which one past value cannot.
A backtest reads the promotion ex-post, and only the price lags are ex-ante.

## The limit under Recursive

`Recursive()` feeds its own forecasts back, but it has no forecast of the price to feed. At step
`h`, a lag of `k` days reads a day after the last one you know whenever `h` exceeds `k`. The
horizon may therefore not exceed the smallest `k` of the set, and the package names the fix.

```@example g6
limited = Forecaster(model; features = FeatureSet(Lag(1), ExogenousLag(:price, 3)),
                     strategy = Recursive(), freq = Day(1))
lfit = fit(limited, train)
msg = try
    forecast(lfit, 7)
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert length(forecast(lfit, 3).y_hat) == 3 # hide
@assert occursin("limits Recursive forecasts to 3 steps", msg) # hide
@assert occursin("Use Direct(7)", msg) # hide
println(msg)
```

Three steps work, because the price three days back is known. Seven do not.
[What the strategies compute](../methods/strategies.md#Covariates-under-each-strategy) gives
the rule.

## Known ahead, or only up to today

How a backtest scores a covariate depends on the feature. Ex-ante and ex-post are defined in
[Does the covariate help?](#Does-the-covariate-help?) (Hyndman and Athanasopoulos 2021, §7.6, under
[References](../references.md)). A target value from after the origin is never used.

- `ExogenousLag` reads the covariate only up to the fold's origin, so its backtest is ex-ante.
- `Exogenous` takes the covariate of the held-out days from the data, so its backtest is ex-post.
- That is fair for a promotion you plan, and optimistic for a variable you would first have to forecast.

The [evaluation page](../methods/evaluation.md#Ex-ante-and-ex-post) states the same two rules.

## Many series, one model

A panel is several series in one table, with a column that tells them apart. The block makes
four series of daily data with a weekly pattern. They are 10, 20, 30 and 40 times the same
shape, each with its own small noise, and the fourth starts 40 days late, so it is shorter.

```@example g6
days = collect(Date(2022, 1, 1):Day(1):Date(2022, 4, 30))
first_day = (1, 1, 1, 41)
panel = (id = String[], ds = Date[], y = Float64[])
for k in 1:4, i in first_day[k]:120
    push!(panel.id, "s$k")
    push!(panel.ds, days[i])
    push!(panel.y, 10 * k * (1 + 0.2 * sin(2π * i / 7) + 0.02 * cos(k * i^2)))
end

ids = unique(panel.id)
@assert [count(==(id), panel.id) for id in ids] == [120, 120, 120, 80] # hide
(series = ids, rows = [count(==(id), panel.id) for id in ids],
 mean_level = [round(mean(panel.y[panel.id .== id]); digits = 1) for id in ids])
```

`id = :id` names the column and makes the forecaster a panel forecaster. Each series gets its own
features, transform and forecast origin. One model then trains on the stacked rows of all four,
and it is not told which series a row came from.

Without a transform, the tree must learn four levels at once. `MeanScale()` divides each series
by its own mean first, so all four look alike and the model learns one shape.

```@example g6
panel_fc(transform) = Forecaster(DecisionTreeRegressor(max_depth = 4, rng = 1);
                                 features = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek)),
                                 freq = Day(1), id = :id, transform)
runs = map(tr -> backtest(panel_fc(tr), panel; horizon = 7, initial = 92, metrics = (mae, Mase(7))),
           (none = NoTransform(), mean_scale = MeanScale()))

means(r) = (s = summarize(r); NamedTuple{Tuple(s.metric)}(Tuple(round.(s.mean; digits = 2))))
map(means, runs)
```

`Mase(7)` is computed for each series on its own training rows, then averaged over the series,
weighted by the days each is scored (the same for all four here). No series dominates it. The `mae` over
all rows of all series at once is dominated by the largest series.

`initial = 92` counts days of the whole panel and cuts every series at the same day, which gives
four folds of seven days. If the series ended on different dates, `windows` would cut each at its
own end. The model would then train on rows of other series from after that cut
([the folds](../methods/evaluation.md#The-folds)).

## Score each series

The forecast table of a panel backtest holds the `id`, so you can score each series alone. A
percentage error does not depend on the level of the series, and no value here is near zero,
where it fails ([the error measures](../methods/evaluation.md#The-error-measures)).

```@example g6
function error_by_series(r)
    f = r.forecasts
    return [100 * mape(f.y[f.id .== id], f.y_hat[f.id .== id]) for id in ids]
end
by_series = map(error_by_series, runs)
@assert all(by_series.mean_scale .< by_series.none) "percent errors: $(by_series)" # hide
@assert means(runs.mean_scale).mase_7 < means(runs.none).mase_7 # hide
(series = ids, none = round.(by_series.none; digits = 1), mean_scale = round.(by_series.mean_scale; digits = 1))
```

`MeanScale()` gives the smaller error for every series, and the smaller `Mase(7)` above. A scale
transform did nothing in chapter 5, where there was one series. These series share one shape by
construction; real series differ, and then one model per series can do better.

```@example g6
pfit = fit(panel_fc(MeanScale()), panel)
fp = forecast(pfit, 7)
@assert keys(fp) == (:id, :ds, :y_hat) && length(fp.y_hat) == 28 # hide
@assert length(pfit.series) == 4 && all(s -> s isa SeriesState, pfit.series) # hide
@assert all(fp.ds[fp.id .== id] == days[end] .+ Day.(1:7) for id in ids) # hide
(columns = keys(fp), first_day = minimum(fp.ds), state_per_series = typeof(pfit.series[1]),
 s1 = round.(fp.y_hat[fp.id .== "s1"][1:3]; digits = 1), s4 = round.(fp.y_hat[fp.id .== "s4"][1:3]; digits = 1))
```

Each series is forecast from its own last day, in its own unit. The table carries the `id`
before the time column, and the fitted forecaster keeps one `SeriesState` for each series.
[One global model on a panel](../methods/strategies.md#One-global-model-on-a-panel) says what
pooling costs.

## Try it

Change one thing at a time and rerun the blocks. Choosing a feature set or a transform by its score
on these folds flatters the winner. Choose on one set of folds and report on another.

- Put `fill(true, 7)` in `what_if`. What happens on the days that are not promotion days?
- Use `FeatureSet(Lag(1), ExogenousLag(:promo, 1))` in `known`, then forecast 7 days. Read the error.
- Score `Direct(7)` with `ExogenousLag(:price, 3)` alone, next to `Lag(1)` and the promotion. Does it match the three lags?
- Replace `initial = 92` by `windows = 4` in the panel backtest. Predict whether the errors by series change, then run it.
- Set `max_depth = 2` in `panel_fc`. Does the gap between `none` and `mean_scale` grow?
- Change `10 * k` to `10^k` in the panel. Which of the two forecasters copes?

The next chapter, [How sure are we?](uncertainty.md), puts an interval around each forecast.
