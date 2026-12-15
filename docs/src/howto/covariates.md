# Work with covariates

Recipes for a covariate: a column that is not the target, such as a price, a promotion or a
store size. The first one helps you pick the feature, and the others show it at work. Each code
block runs when the documentation is built, and any MLJ regressor works in place of `model`.
[Chapter 6 of the guide](../guide/covariates-panels.md) teaches
the ideas, and [the mathematics](../methods/features.md#Covariates) gives the rules. The sources
are listed under [References](../references.md).

The recipes on one series use a daily series that follows a price, with a promotion
every 14th day. It is the series of chapter 6: the price is known up to today, and the promotion
is planned.

```@example howc
using MachineLearningForecast, Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor

n = 197
price(i) = 5 + sin(2π * i / 30)
promo = [i % 14 == 0 for i in 1:n]
y  = [20 + 3 * price(i - 3) + 6 * promo[i] + 0.1 * cos(i^2) for i in 1:n]
ds = collect(Date(2022, 1, 1):Day(1):(Date(2022, 1, 1) + Day(n - 1)))

data  = (ds = ds, y = y, price = price.(1:n), promo = promo)
train = map(col -> col[1:190], data)
ahead = map(col -> col[191:197], data)
model = DecisionTreeRegressor(max_depth = 4, rng = 1)
(rows = length(data.y), training_rows = length(train.y), promo_in_the_week_ahead = findall(ahead.promo))
```

The two recipes on a panel use four series of daily data with a weekly pattern. They are 10,
20, 30 and 40 times the same shape, the fourth starts 40 days late, and each has a store size
that is constant within it.

```@example howp
using MachineLearningForecast, Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor

days = collect(Date(2022, 1, 1):Day(1):Date(2022, 4, 30))
first_day = (1, 1, 1, 41)
store_size = (3.0, 5.0, 8.0, 2.0)
panel = (id = String[], ds = Date[], y = Float64[], size = Float64[])
for k in 1:4, i in first_day[k]:120
    push!(panel.id, "s$k")
    push!(panel.ds, days[i])
    push!(panel.y, 10 * k * (1 + 0.2 * sin(2π * i / 7) + 0.02 * cos(k * i^2)))
    push!(panel.size, store_size[k])
end
model = DecisionTreeRegressor(max_depth = 4, rng = 1)
@assert [count(==(id), panel.id) for id in unique(panel.id)] == [120, 120, 120, 80] # hide
(series = unique(panel.id), rows = [count(==(id), panel.id) for id in unique(panel.id)], size = store_size)
```

## Choose a feature for a covariate

A covariate is *known in the future*, *observed only up to the origin* or *constant
per series* (Lim et al. 2021 separate known-future, observed-only and static inputs).
The feature follows from the kind.

| The covariate is | Use | `future` must hold |
|---|---|---|
| known in the future (calendar effects, planned promotions, prices you set) | [`Exogenous`](@ref) | its values for every step |
| observed only up to the origin (a competitor's price, the weather, a parent total) | [`ExogenousLag`](@ref)`(col, k)` | nothing |
| constant per series (store size, a region code) | [`StaticCovariate`](@ref)`(col)` | nothing |

## Forecast with a covariate you know only up to now

A covariate that is observed only up to the origin has no values for the forecast
period, so [`Exogenous`](@ref) cannot take it: `future` would have to supply them.
Shifting the column by `k` and passing it to `Exogenous` is safe only for
`k ≥ horizon`. For a smaller `k` the shifted values at the forecast dates lie after
the origin. `forecast` would need them in `future`, where they are not yet known. A
`backtest` reads them from the held-out rows, under `Recursive` and `Direct` alike, so it
scores a forecast that could not have been made.
[`ExogenousLag`](@ref)`(col, k)` is the covariate lagged by `k`
(under `Direct` it counts back from the origin, as [`Lag`](@ref) counts the target; see the
first rule below), and needs no `future`. It follows the dynamic
regression with lagged predictors of Hyndman and Athanasopoulos (2021, §10.6).

```@example howc
lagged = Forecaster(model;
                    features = FeatureSet(Lag(1), ExogenousLag.(:price, 1:7)...),
                    strategy = Direct(7), freq = Day(1))
fitted = fit(lagged, train)
week = forecast(fitted, 7)                                     # no future table
r = backtest(lagged, data; horizon = 7, windows = 3, metrics = (mae,))   # ex-ante
@assert week.ds == ahead.ds && length(week.y_hat) == 7 # hide
(forecast = round.(week.y_hat; digits = 1), actual = round.(ahead.y; digits = 1),
 backtest_mae = round.(summarize(r).mean; digits = 2))
```

Four rules to know:

- Under [`Direct`](@ref) one `ExogenousLag(:price, k)` is `price[T+1-k]` at every
  horizon (`T` is the last observed row), as `Lag(k)` counts back from the origin. At
  horizon `h` it lies `h + k - 1` steps before the target, so the delay is `k` only
  at `h = 1`. For the same delay `m` at every horizon up to `m`, use
  `ExogenousLag.(:price, 1:m)`, as `Lag.(1:m)` does for the target.
- Under [`Recursive`](@ref) the horizon may not exceed the smallest `k` in the set.
  `forecast`, `backtest` and `tune` throw an `ArgumentError` before any model is
  fitted or called, and the message points to `Direct` first. With [`SplitConformal`](@ref) the
  calibration errors reach at most the smallest `k` steps deep.
- A `backtest` of lagged covariates is ex-ante. A set may mix them with
  `Exogenous(:promo)`, whose held-out values are still realised ones (ex-post).
- The column must be in the data of [`fit`](@ref) and of [`with_history`](@ref), with
  no `missing` or `±Inf` (`NaN` reaches the model). `with_history` needs the
  covariate up to the new end of the history.

The block prints the refusal of the second rule and the missing column of the fourth, in
`fit` and in `with_history`. It then sets the price of the last week to a huge number, to
show the third rule: the ex-ante backtest does not move at all. A backtest with
`Exogenous(:price)` does move, because it reads the held-out price, but only a little: a
tree sends any price above the highest it has seen to the same leaf, so a huge price is not
an extreme input to it. How far the ex-post score moves depends on the model.

```@example howc
recursive = Forecaster(model; features = FeatureSet(Lag(1), ExogenousLag(:price, 3)),
                       strategy = Recursive(), freq = Day(1))
refused = try forecast(fit(recursive, train), 7) catch e; e.msg end
no_column = try fit(lagged, (ds = train.ds, y = train.y)) catch e; e.msg end
no_history = try with_history(fitted, (ds = data.ds, y = data.y)) catch e; e.msg end
@assert occursin("limits Recursive forecasts to 3 steps", refused) && occursin("Use Direct(7)", refused) # hide
@assert occursin("column :price", no_column) # hide
@assert startswith(no_history, "with_history:") && occursin(":price", no_history) # hide
foreach(println, (refused, no_column, no_history))

later = merge(data, (price = [i > n - 7 ? 1e6 : p for (i, p) in enumerate(data.price)],))
mean_mae(fc, d) = only(summarize(backtest(fc, d; horizon = 7, windows = 3, metrics = (mae,))).mean)
same_day = Forecaster(model; features = FeatureSet(Lag(1), Exogenous(:price)), freq = Day(1))
@assert mean_mae(lagged, later) == mean_mae(lagged, data) # hide
@assert 0.01 < abs(mean_mae(same_day, later) - mean_mae(same_day, data)) < 0.5 # hide
(lagged = (before = round(mean_mae(lagged, data); digits = 2), after = round(mean_mae(lagged, later); digits = 2)),
 exogenous = (before = round(mean_mae(same_day, data); digits = 2), after = round(mean_mae(same_day, later); digits = 2)))
```

A feature of the covariate's history of your own, such as a change or a rolling mean of
the price, is a recipe in [Add your own features and transforms](features.md); see also
[`pastcolumns`](@ref MachineLearningForecast.pastcolumns).

To lag the target itself use [`Lag`](@ref). Compare `Direct` and `Recursive` with
[`backtest`](@ref) as usual.

## Add a constant per series

A value that is constant per series (a store's size, a region code) is read by
[`StaticCovariate`](@ref)`(:size)`. The column holds the constant in every row of the
table you fit, `forecast` needs no `future`, and a series that `with_history` brings in
for the first time carries its own constant. A category must be encoded as a number
first, as for any covariate column. A column that changes within a series is refused when
you fit, with the series and two of its values in the message, so a covariate that varies
belongs in [`Exogenous`](@ref) or [`ExogenousLag`](@ref).

```@example howp
fc = Forecaster(model; features = FeatureSet(Lag(1), StaticCovariate(:size)),
                freq = Day(1), id = :id)
fitted = fit(fc, panel)

h = 7
ids = unique(panel.id)
sizes = [panel.size[findfirst(==(id), panel.id)] for id in ids]
fp = forecast(fitted, h)
@assert all(allequal(panel.size[panel.id .== id]) for id in ids) # hide
@assert keys(fp) == (:id, :ds, :y_hat) && length(fp.y_hat) == 28 # hide
(series = ids, size = sizes, first_forecast = [round(fp.y_hat[findfirst(==(id), fp.id)]; digits = 1) for id in ids])
```

A column that is not constant is refused before any model is fitted.

```@example howp
changing = merge(panel, (size = [i == 5 ? 9.0 : s for (i, s) in enumerate(panel.size)],))
text = try
    fit(fc, changing)
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert occursin("is not constant", text) && startswith(text, "series id=\"s1\"") # hide
println(text)
```

`backtest` checks the rows each fold trains on, so a column that is constant up to a
fold's origin and changes after it is accepted by that fold, and refused by the first fold
whose training rows contain the change. The package cannot see how the constant was
computed. A constant computed from the whole series (its mean, its total, a target
encoding) uses the future in a `backtest`: every fold sees a number that includes the
held-out rows. Metadata that is known at the origin (a category, a store size, a region, an
encoded id) is safe. A value that changes at a known date, such as a store that grows
next month, is a known-future covariate: use `Exogenous(:size)` and give it in `future`.

## Use a parent total as a covariate

The total over all series (the parent in a hierarchy) is not known for the
forecast period, but its value `H` steps ago is, as long as `H` is at least the
forecast horizon. Shift it by `H`, then pass it through [`Exogenous`](@ref): the
shifted column is a known-future one, and `future` carries it. The recipe assumes
that every series ends on the same date and that the dates are contiguous.
The column holds only values up to the forecast origin in `fit`, in
`forecast` and in `backtest`, so the backtest measures the ex-ante error. If the total
is a column of the panel table and you want lags below the horizon, see
"Forecast with a covariate you know only up to now" above: [`ExogenousLag`](@ref) needs no
shifted column and no `future`.

```@example howp
H = 7                                   # at least the horizon
dates = sort(unique(panel.ds))
total = [sum(panel.y[panel.ds .== d]) for d in dates]
lagged = Dict(d + H * Day(1) => v for (d, v) in zip(dates, total))

# Dates before the first lag have no value: drop them.
keep = [haskey(lagged, d) for d in panel.ds]
train = (id = panel.id[keep], ds = panel.ds[keep], y = panel.y[keep],
         parent_lag = [lagged[d] for d in panel.ds[keep]])

panel_fc = Forecaster(model; features = FeatureSet(Lag(1), Exogenous(:parent_lag)),
                      freq = Day(1), id = :id)
panel_fitted = fit(panel_fc, train)

stores = unique(panel.id)
future_dates = collect(dates[end] + Day(1):Day(1):dates[end] + Day(H))
future_data = (id = repeat(stores, inner = H), ds = repeat(future_dates, length(stores)),
               parent_lag = [lagged[d] for _ in stores for d in future_dates])
pf = forecast(panel_fitted, H; future = future_data)
r = backtest(panel_fc, train; horizon = H, windows = 2, metrics = (mae,))
@assert dates == collect(dates[1]:Day(1):dates[end]) # hide
@assert all(train.parent_lag[i] == total[findfirst(==(train.ds[i] - Day(H)), dates)] for i in eachindex(train.ds)) # hide
@assert length(panel.y) - length(train.y) == count(in(dates[1:H]), panel.ds) # hide
@assert all(future_data.parent_lag .== [total[findfirst(==(d - Day(H)), dates)] for _ in stores for d in future_dates]) # hide
@assert length(pf.y_hat) == 4 * H # hide
(dropped_rows = length(panel.y) - length(train.y), forecast_rows = length(pf.y_hat),
 backtest_mae = round.(summarize(r).mean; digits = 2))
```

With a horizon above `H`, the lagged column would hold values from after the
origin, and the backtest would leak them.

## Shift a covariate by at least the horizon

The same rule works for any covariate: shift it by `k ≥ horizon` and the column
is known at the origin, so `Exogenous` is safe. For a shift below the horizon this
leaks; use [`ExogenousLag`](@ref) ("Forecast with a covariate you know only up to now" above).
For a single series with a `price` vector, here the one of the first recipes:

```@example howc
k = 14                                  # at least the horizon
h = 7
single = (ds = data.ds[(k + 1):end], y = data.y[(k + 1):end],
          price_lag14 = data.price[1:(end - k)])
shifted = Forecaster(model; features = FeatureSet(Lag(1), Exogenous(:price_lag14)),
                     freq = Day(1))
shifted_fit = fit(shifted, single)

future = (ds = data.ds[end] .+ Day.(1:h), price_lag14 = data.price[(n - k + 1):(n - k + h)])
sf = forecast(shifted_fit, h; future)
@assert h <= k # hide
@assert future.price_lag14 == [data.price[findfirst(==(d - Day(k)), data.ds)] for d in future.ds] # hide
(shifted_by = k, future_days = (first = future.ds[1], last = future.ds[end]),
 price_used = round.(future.price_lag14; digits = 2), forecast = round.(sf.y_hat; digits = 1))
```
