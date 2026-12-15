# Add your own features and transforms

Four recipes for what the built-in features and transforms do not cover: a feature of the
date, a feature of the target's history, a feature of a covariate's history, and a transform
of the target. Each runs when the documentation is built, on small synthetic series.

```@example howf
using MachineLearningForecast, Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor

ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 12, 31))
y  = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:365]
daily = (ds = ds, y = y)
model = DecisionTreeRegressor(max_depth = 4, rng = 1)
```

`daily` is the daily series of the guide, with a weekly pattern. `model` is the small tree
the guide uses; any MLJ regressor works in its place.

## Add a holiday feature

A feature that depends on the date only subtypes
[`TimeFeature`](@ref MachineLearningForecast.TimeFeature). It needs
`outputnames` and `featurevalues!`; `minhistory` is 0 for every time feature,
and the default `materialize!` fills the training column by calling
`featurevalues!` on every row.

```@example howf
import MachineLearningForecast: outputnames, featurevalues!
import MachineLearningForecast: FeatureContext # hide

struct Holiday <: TimeFeature
    days::Set{Date}
end
outputnames(::Holiday) = [:is_holiday]
featurevalues!(out, f::Holiday, ctx) = (out[1] = Float64(Date(ctx.t) in f.days); nothing)

holidays = Holiday(Set([Date(2022, 1, 1), Date(2022, 5, 1), Date(2022, 12, 25), Date(2023, 1, 1)]))
fc = Forecaster(model; features = FeatureSet(Lag(1), holidays), freq = Day(1))
fitted = fit(fc, daily)
week = forecast(fitted, 7)
row(t) = (out = zeros(1); featurevalues!(out, holidays, FeatureContext(Float64[], t, 0, nothing)); out[1]) # hide
@assert fitted.feature_names == [:y_lag_1, :is_holiday] # hide
@assert week.ds[1] == Date(2023, 1, 1) && length(week.y_hat) == 7 # hide
@assert [row(d) for d in (Date(2022, 5, 1), Date(2023, 1, 1), Date(2022, 5, 2))] == [1.0, 1.0, 0.0] # hide
(columns = fitted.feature_names, first_forecast_day = week.ds[1],
 is_holiday = [d in holidays.days for d in week.ds])
```

`ctx.t` is the timestamp of the row's target, so the feature needs no
`future` table: the forecast above runs without one, and its first day is a holiday. See
[`featurevalues!`](@ref MachineLearningForecast.featurevalues!)
and [`anchor`](@ref MachineLearningForecast.anchor) for the contract.

## Add the median, a weighted mean and zero counts of the history

The series here is intermittent: most days are zero, some are not.

```@example howf
n = 200
counts = ifelse.(sin.((1:n) .^ 2) .> 0.6, ceil.(5 .* abs.(sin.(1:n))), 0.0)
intermittent = (ds = ds[1:n], y = counts)
@assert count(iszero, counts) > n ÷ 2 # hide
(zero_days = count(iszero, counts), demand_days = count(!iszero, counts))
```

[`RollingMedian`](@ref) and [`EWM`](@ref) are built in. [`CustomFeature`](@ref) turns
any other function of the history into a feature. The history `h` is a vector in
forecasting and a view in training: read it, do not keep it. In training the function
is called once per row, so keep it cheap.

```@example howf
# The window is shorter at the start of the series.
zero_share = CustomFeature(:zero_share_28,
                           h -> count(iszero, @view h[max(1, end - 27):end]) / min(28, length(h)),
                           1)
# No non-zero value yet: count the whole history.
since_nonzero = CustomFeature(:since_nonzero,
                              h -> (i = findlast(!iszero, h);
                                    i === nothing ? length(h) : length(h) - i),
                              1)

features = FeatureSet(Lag(1), RollingMedian(7), EWM(0.3), zero_share, since_nonzero)
fc = Forecaster(model; features, freq = Day(1))
fitted = fit(fc, intermittent)
fitted.feature_names
```

`RollingMedian(7)` is the median of the last 7 values and `EWM(0.3)` the
exponentially weighted mean of the whole history. For a `CustomFeature` the last
argument is `minhistory`, the number of history values the function needs: 1 here, as
both functions work on any non-empty history.

All five features work under `Recursive` and `Direct`, and in `backtest`. Under `Recursive`
the history includes the earlier predictions, so after the first step the two zero counts
count predicted zeros, which a model of the mean seldom gives; under `Direct` they stay at
the origin.

Whether the features help is for [`backtest`](@ref) to say. The block below evaluates both
functions on short histories, then forecasts under `Direct` and backtests.

```@example howf
import MachineLearningForecast: FeatureContext

ctx(h) = FeatureContext(h, Date(2022, 1, 1), 0, nothing)
value(f, h) = (out = zeros(1); featurevalues!(out, f, ctx(h)); out[1])
@assert [value(zero_share, [0.0, 2.0, 0.0]), value(since_nonzero, [0.0, 2.0, 0.0])] ≈ [2 / 3, 1.0] # hide
@assert [value(zero_share, [3.0]), value(since_nonzero, [3.0]), value(since_nonzero, [0.0, 0.0])] == [0.0, 0.0, 2.0] # hide
direct = Forecaster(model; features, strategy = Direct(7), freq = Day(1))
direct_week = forecast(fit(direct, intermittent), 7)
@assert length(direct_week.y_hat) == 7 # hide
r = backtest(fc, intermittent; horizon = 7, windows = 2, metrics = (mae,))
@assert length(summarize(r).mean) == 1 # hide
(zero_share_of_0_2_0 = round(value(zero_share, [0.0, 2.0, 0.0]); digits = 2),
 steps_since_nonzero = value(since_nonzero, [0.0, 0.0]),
 backtest_mae = round.(summarize(r).mean; digits = 2))
```

## Add a feature of a covariate's history

A covariate that is observed only up to the forecast origin (a price, the weather) is read
through `ctx.past`. The feature declares the column with `pastcolumns`, is
[`AtOrigin`](@ref MachineLearningForecast.AtOrigin) (it describes the feature row, like a
lag), and indexes the history from the row's own position: `p[n + 1 - k]` with
`n = length(ctx.y)` is the value `k` rows back, exactly what [`Lag`](@ref) and
[`ExogenousLag`](@ref) read. This one is the last change of the price, `x[n] - x[n-1]`.
`AbstractFeature` is not exported, so the type qualifies it.

```@example howf
import MachineLearningForecast: pastcolumns, anchor, minhistory
import MachineLearningForecast: ColumnAccumulator, TrainingSeries, materialize!

struct PriceChange <: MachineLearningForecast.AbstractFeature end
outputnames(::PriceChange) = [:price_change]
minhistory(::PriceChange) = 2
pastcolumns(::PriceChange) = [:price]
anchor(::PriceChange) = MachineLearningForecast.AtOrigin()
function featurevalues!(out, ::PriceChange, ctx)
    p = ctx.past[:price]
    n = length(ctx.y)
    n <= length(p) || throw(ArgumentError("PriceChange needs Direct: Recursive " *
                                          "has no price beyond the first step"))
    out[1] = p[n + 1 - 1] - p[n + 1 - 2]
    return nothing
end

price = [50 + 5 * sin(2π * i / 30) + cos(i^2) for i in 1:365]
priced = (ds = ds, y = y, price = price)
fc = Forecaster(model; features = FeatureSet(Lag(1), PriceChange()),
                strategy = Direct(3), freq = Day(1))
fitted = fit(fc, priced)
week = forecast(fitted, 3)

# Training row i reads x[i-1] - x[i-2]; the origin is served the same rule.
out = ColumnAccumulator()
materialize!(out, PriceChange(), TrainingSeries(y, ds, priced, 0))
trained = last(only(out))
served = zeros(1)
featurevalues!(served, PriceChange(),
               MachineLearningForecast.FeatureContext(y, ds[end], 365, nothing,
                                                      (price = priced.price,)))
step2 = MachineLearningForecast.FeatureContext(vcat(y, 0.0), ds[end] + Day(1), 365, # hide
                                               nothing, (price = priced.price,)) # hide
@assert try featurevalues!(zeros(1), PriceChange(), step2); false catch e; e isa ArgumentError end # hide
@assert trained[300] == price[299] - price[298] # hide
@assert served[1] == price[365] - price[364] # hide
@assert length(week.y_hat) == 3 # hide
(columns = fitted.feature_names, in_training_row_300 = trained[300],
 served_at_origin = served[1])
```

Never read the last element, `p[end]`. In training it is the covariate just before the
row, but under [`Recursive`](@ref) the stored history does not grow with the predictions,
so at every step after the first `p[end]` is still the covariate at the origin, while
training read the one just before that step's row. `p[n + 1 - k]` has no such skew; under
`Recursive` it runs past the stored history after `k` steps and throws a `BoundsError`
with no feature name, also in `backtest` and in `fit` with [`SplitConformal`](@ref). The
`n <= length(p)` check above turns it into an `ArgumentError` that names the limit; or use
the feature with [`Direct`](@ref), as here. The column must be in the data of [`fit`](@ref) and
[`with_history`](@ref), with no `missing` or `±Inf`. See
[`pastcolumns`](@ref MachineLearningForecast.pastcolumns).

## Transform the target with your own rule

A [`TargetTransform`](@ref) maps the training target `y` to the series `z` that the model
learns, and maps the forecasts of `z` back. You implement `fit_transform` and `untransform`,
and `dropped_rows` when `z` is shorter than `y`. The three are public but not exported, so
import them. This one models the log growth rate of one plus the value,
`z_t = log(1 + y_t) - log(1 + y_{t-1})`, which unlike a plain log is defined for counts
that include zeros. The block fits it on the first 150 values of `counts`, the intermittent
series of the second recipe.

```@example howf
import MachineLearningForecast: fit_transform, untransform, dropped_rows

struct Log1pGrowth <: TargetTransform end

# z is one value shorter, aligned to the end of y.
function fit_transform(::Log1pGrowth, y::AbstractVector{Float64})
    l = log1p.(y)
    return diff(l), l[end]
end
untransform(::Log1pGrowth, ẑ::AbstractVector{Float64}, last) = expm1.(last .+ cumsum(ẑ))
dropped_rows(::Log1pGrowth) = 1

T0 = 150
zt, state = fit_transform(Log1pGrowth(), counts[1:T0])
znew = diff(log1p.(counts[T0:end]))
@assert length(zt) == T0 - dropped_rows(Log1pGrowth()) # hide
@assert untransform(Log1pGrowth(), znew, state) ≈ counts[(T0 + 1):end] # hide
(rows_of_z = length(zt), dropped = dropped_rows(Log1pGrowth()),
 rebuilt = untransform(Log1pGrowth(), znew, state)[1:5], actual = counts[(T0 + 1):(T0 + 5)])
```

`fit_transform` returns `z` and a state that `untransform` needs; here the state is the last
value of `log(1 + y)`. `untransform` receives the forecasts `ẑ` of `z`, step 1
first, and returns the forecasts of `y`. The block computes the growth rates of the next
values of `counts`, and `untransform` rebuilds the values from them. `dropped_rows` says by
how many rows `z` is shorter: `fit` then checks each
series against the feature set's history plus that number before it calls `fit_transform`, so
a panel skips a series that is too short. Without the method the default is 0, and a transform
that drops rows anyway is checked after it ran. Features are computed on `z`, and the first
rows of `y` that `z` lacks are dropped from the training table.

Pass the transform to the forecaster. A chain applies the transforms in order and undoes them
in reverse, and its `dropped_rows` is the sum of its parts.

```@example howf
grow = Forecaster(model; features = FeatureSet(Lag(1), Lag(7)), freq = Day(1),
                  transform = Log1pGrowth())
chain = TransformChain(LastScale(7), Log1pGrowth())
chained = Forecaster(model; features = FeatureSet(Lag(1), Lag(7)), freq = Day(1),
                     transform = chain)
f = map(fc -> round.(forecast(fit(fc, daily), 7).y_hat; digits = 2), (grow = grow, chain = chained))
@assert dropped_rows(chain) == 1 && all(abs.(f.grow .- 10) .< 4) && all(abs.(f.chain .- 10) .< 4) # hide
(dropped_by_chain = dropped_rows(chain), forecast = f)
```

`Log1pGrowth` needs `1 + y > 0`. A value of `-1` makes `z` infinite, and `fit` refuses a
transform that returns a non-finite `z` and names the row. Below `-1`, `log1p` throws its own
`DomainError`.

```@example howf
bad = (ds = ds[1:n], y = [i == 100 ? -1.0 : v for (i, v) in enumerate(counts)])
msg = try
    fit(grow, bad)
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert occursin("non-finite value (-Inf) at row 100", msg) # hide
msg = replace(msg, r"^transform=\S+ " => "transform=Log1pGrowth() ") # hide
println(msg)
below = (ds = ds[1:n], y = [i == 100 ? -2.0 : v for (i, v) in enumerate(counts)]) # hide
@assert try fit(grow, below); false catch e; e isa DomainError end # hide
```
