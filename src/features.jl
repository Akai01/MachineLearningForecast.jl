"Ordered accumulator of materialized feature columns (name => column pairs)."
const ColumnAccumulator = Vector{Pair{Symbol,Vector{Union{Missing,Float64}}}}

"""
    AbstractFeature

Root of the feature hierarchy. Concrete features are one of:

- [`TargetFeature`](@ref): computed from the target's history (updated during
  recursive forecasting), e.g. [`Lag`](@ref), [`RollingMean`](@ref).
- [`TimeFeature`](@ref): computed from the timestamp only (always computable
  for future rows), e.g. [`Calendar`](@ref), [`Fourier`](@ref).
- [`ExogenousFeature`](@ref): passed through from user data (must be provided
  for the forecast as `future`), i.e. [`Exogenous`](@ref).

Every concrete feature implements three methods:

- `outputnames(f)`: the names of the columns it produces, a `Vector{Symbol}`.
- `minhistory(f)`: the number of history rows it needs before it is defined.
- [`featurevalues!`](@ref)`(out, f, ctx)`: writes its values for the one row
  that the [`FeatureContext`](@ref) `ctx` describes.

Training, `forecast` and `backtest` all compute a feature through
`featurevalues!`, so by default (unless the feature overrides `materialize!`) the
training columns and the forecast-time values cannot disagree. Optionally a
feature defines [`materialize!`](@ref) (a faster way to fill its training
columns), [`inputcolumns`](@ref) (the user columns it reads; an
[`ExogenousFeature`](@ref) must), [`pastcolumns`](@ref) (the user columns whose observed
history it reads; it must then be [`AtOrigin`](@ref)) and [`anchor`](@ref) (which row its
columns describe under `Direct`; a feature that subtypes `AbstractFeature` directly must).

`ctx.y` holds the target history strictly before the row's target: a
`TargetFeature` never sees the current or a later target value, so rolling and
difference features require `lag ≥ 1`. Under `Direct` the history is fixed at
the forecast origin. An `AtOrigin` feature (every `TargetFeature` by default)
should read only `ctx.y` and `ctx.past`: under `Direct` its training column comes from the
feature row, while `ctx.t` and `ctx.step` describe the feature row in training
and the target row when forecasting. See [`anchor`](@ref).
"""
abstract type AbstractFeature end

"""
    TargetFeature

Abstract supertype of the features computed from the target's history (updated
during recursive forecasting), such as [`Lag`](@ref) and [`RollingMean`](@ref).
Subtype it for your own, then implement the methods listed under
[`AbstractFeature`](@ref). Its anchor is `AtOrigin` by default.

# Example
```julia
import MachineLearningForecast: outputnames, minhistory, featurevalues!

struct LastValue <: TargetFeature end
outputnames(::LastValue) = [:last_value]
minhistory(::LastValue) = 1
featurevalues!(out, ::LastValue, ctx) = (out[1] = ctx.y[end]; nothing)

FeatureSet(LastValue(), Lag(7))
```
"""
abstract type TargetFeature <: AbstractFeature end

"""
    TimeFeature

Abstract supertype of the features computed from the timestamp only, so always
computable for future rows, such as [`Calendar`](@ref) and [`Fourier`](@ref).
Subtype it for your own, then implement the methods listed under
[`AbstractFeature`](@ref). Its anchor is `AtTarget` by default.

# Example
```julia
using Dates
import MachineLearningForecast: outputnames, featurevalues!

struct IsWeekend <: TimeFeature end
outputnames(::IsWeekend) = [:is_weekend]
featurevalues!(out, ::IsWeekend, ctx) = (out[1] = Float64(dayofweek(ctx.t) >= 6); nothing)

FeatureSet(Lag(1), IsWeekend())
```
"""
abstract type TimeFeature <: AbstractFeature end

"""
    ExogenousFeature

Abstract supertype of the features passed through from the user's columns,
which must be passed to `forecast` as `future`, such as
[`Exogenous`](@ref). Subtype it for your own, implement the methods listed under
[`AbstractFeature`](@ref), and declare the columns it reads with
[`inputcolumns`](@ref). Its anchor is `AtTarget` by default. A feature that reads
`ctx.exog` itself must check its own values: only [`Exogenous`](@ref) rejects `±Inf`.

# Example
```julia
import MachineLearningForecast: outputnames, inputcolumns, featurevalues!

struct DoubledPromo <: ExogenousFeature end
outputnames(::DoubledPromo) = [:promo2]
inputcolumns(::DoubledPromo) = [:promo]
featurevalues!(out, ::DoubledPromo, ctx) = (out[1] = 2.0 * ctx.exog.promo; nothing)

FeatureSet(Lag(1), DoubledPromo())
```
"""
abstract type ExogenousFeature <: AbstractFeature end

"""
    FeatureContext(y, t, step, exog)
    FeatureContext(y, t, step, exog, past)

The row a feature is asked about, passed to [`featurevalues!`](@ref). It is
read-only: do not keep a reference to it or to `y` or `past`. The four-argument
form has `past = nothing`.

- `y`: the target history strictly before the row's target (a `Vector` when
  forecasting, a view in training). It is empty at the first row when
  `minhistory(f) == 0`.
- `t`: the timestamp of the row's target.
- `step`: the 0-based step index of the row's target. It counts `freq` steps
  from the first (transformed) training timestamp, and from the earliest usable
  series' first (transformed) timestamp on a panel.
- `exog`: a `NamedTuple` of the user columns at the row (it may hold more than
  `inputcolumns(f)` when forecasting, so index it by name). When `inputcolumns(f)` is
  empty it may be `nothing` or a `NamedTuple` (forecasting with another exogenous
  feature): do not read it then.
- `past`: `nothing`, or a `NamedTuple` of the observed histories of the user columns
  that features declare with [`pastcolumns`](@ref) (as `ExogenousLag` does), each an
  `AbstractVector{Float64}` that ends strictly before the row's target (in training the
  same length as `y`; when forecasting the stored history, the same for every step). An
  `AtOrigin` feature may read it as well as `y`. In training it is `nothing` unless the
  feature itself reads covariate histories; when forecasting it holds every such column
  of the set (or is `nothing` if none). A feature of your own asks for columns with
  [`pastcolumns`](@ref); without it, do not read `past`.

# Example
```julia
using Dates
ctx = MachineLearningForecast.FeatureContext([1.0, 2.0, 3.0], Date(2022, 1, 4), 3, nothing)
ctx.y[end]   # 3.0
ctx.past     # nothing
```
"""
struct FeatureContext{Y<:AbstractVector{Float64},T,E,P}
    y::Y
    t::T
    step::Int
    exog::E
    past::P
end
FeatureContext(y, t, step, exog) = FeatureContext(y, t, step, exog, nothing)

"""
    TrainingSeries(y, t, data, step0)

What [`materialize!`](@ref) reads: one series' training columns. `y` is the
(transformed) target, `t` the time column, `data` the whole columntable (for
the columns named by [`inputcolumns`](@ref)) and `step0` the step index of row
1, so that row `i` has `ctx.step == step0 + i - 1`.

# Example
```julia
using Dates
s = MachineLearningForecast.TrainingSeries([1.0, 2.0], [Date(2022, 1, 1), Date(2022, 1, 2)],
                                           (;), 0)
s.step0   # 0
```
"""
struct TrainingSeries{T<:AbstractVector,D<:NamedTuple}
    y::Vector{Float64}
    t::T
    data::D
    step0::Int
end

"""
    featurevalues!(out, f, ctx)

Write the values of feature `f` for the row that the
[`FeatureContext`](@ref) `ctx` describes into `out`, a `Vector{Float64}` of
`length(outputnames(f))` entries (write every one of them); the return value
is ignored. This is the one method a feature must implement for its values:
training, `forecast` and `backtest` all call it, so by default (unless the feature
overrides [`materialize!`](@ref)) they cannot disagree.

# Example
```julia
import MachineLearningForecast: outputnames, minhistory, featurevalues!

struct LastTwo <: MachineLearningForecast.TargetFeature end
outputnames(::LastTwo) = [:last_two]
minhistory(::LastTwo) = 2
featurevalues!(out, ::LastTwo, ctx) = (out[1] = ctx.y[end] + ctx.y[end-1]; nothing)
```
"""
function featurevalues!(out, f::AbstractFeature, ctx)
    throw(ArgumentError(
        "$(typeof(f)) does not implement featurevalues!(out, f, ctx). The feature " *
        "contract changed from featurevalues(f, y_hist, t_next, exog_row) and a " *
        "vectorised materialize!(out, f, y, t, data) to one method that writes the " *
        "values of the row ctx describes; define MachineLearningForecast." *
        "featurevalues!(out, f::$(nameof(typeof(f))), ctx). See CONTRIBUTING.md."))
end

"""
    materialize!(out, f, s::TrainingSeries)

Push the training columns of feature `f` over the series `s` onto `out`
(a vector of `name => column` pairs), with `missing` in the first
`minhistory(f)` rows. The default calls [`featurevalues!`](@ref) for every row
from `minhistory(f) + 1` on, so a feature gets this for free; it leaves a row
`missing` when one of its [`inputcolumns`](@ref) is `missing` there. Define a
method only for speed or to validate a column before any row is read, as
[`Calendar`](@ref), [`Fourier`](@ref) and [`Exogenous`](@ref) do.

# Example
```julia
using MachineLearningForecast
using MachineLearningForecast: ColumnAccumulator, TrainingSeries, materialize!
out = ColumnAccumulator()
materialize!(out, Lag(1), TrainingSeries([1.0, 2.0, 3.0], 1:3, (;), 0))
out   # [:y_lag_1 => [missing, 1.0, 2.0]]
```
"""
function materialize!(out, f::AbstractFeature, s::TrainingSeries)
    cols = inputcolumns(f)
    for c in cols
        _require_input_column(s.data, c)
    end
    pcols = unique(_pastcolumns(f))
    columns = [Vector{Union{Missing,Float64}}(missing, length(s.y))
               for _ in outputnames(f)]
    source = isempty(cols) ? nothing :
             NamedTuple{Tuple(cols)}(Tuple(s.data[c] for c in cols))
    past = isempty(pcols) ? nothing :
           NamedTuple{Tuple(pcols)}(Tuple(_past_column(s.data, c, f, s.t) for c in pcols))
    _materialize_rows!(columns, f, s, source, past)
    for (name, col) in zip(outputnames(f), columns)
        push!(out, name => col)
    end
    return out
end

function _require_input_column(data::NamedTuple, c::Symbol)
    haskey(data, c) || throw(ArgumentError(
        "features contain Exogenous(:$c) but column :$c is not present in the " *
        "training data. Available columns: $(join(keys(data), ", ")). Add " *
        "column :$c to the data, or remove it from the Exogenous feature."))
    return nothing
end

function _past_column(data::NamedTuple, c::Symbol, f, t)
    haskey(data, c) || throw(ArgumentError(
        "feature $f reads the history of column :$c, which is not present in the " *
        "data. Available columns: $(join(keys(data), ", ")). Add column :$c to the " *
        "data (with_history needs it too), or remove the feature."))
    vals = _past_values(data[c], c, f, t)
    _check_past(f, vals, c, t)
    return vals
end

"A hook for a feature that checks the whole column it reads."
_check_past(::AbstractFeature, vals, c::Symbol, t) = nothing

# A function barrier: data[c] is only known at run time.
function _past_values(raw, c::Symbol, f, t)
    vals = Vector{Float64}(undef, length(raw))
    for i in eachindex(raw)
        ismissing(raw[i]) && throw(ArgumentError(
            "column :$c, read by $f, has a missing value at time $(t[i]). A " *
            "covariate column read from its history must be complete: impute it " *
            "first (NaN is allowed)."))
        vals[i] = _to_float(raw[i], c, t[i], "the training data")
    end
    return vals
end

_past_row(::Nothing, i) = nothing
_past_row(past::NamedTuple, i) = map(c -> view(c, 1:(i - 1)), past)

# Barriers keep the context type concrete in the row loops.
function _materialize_rows!(columns, f, s::TrainingSeries, ::Nothing, past)
    buf = Vector{Float64}(undef, length(columns))
    for i in (minhistory(f) + 1):length(s.y)
        ctx = FeatureContext(view(s.y, 1:(i - 1)), s.t[i], s.step0 + i - 1, nothing,
                             _past_row(past, i))
        _store_row!(columns, buf, f, ctx, i)
    end
    return nothing
end

function _materialize_rows!(columns, f, s::TrainingSeries, source::NamedTuple, past)
    buf = Vector{Float64}(undef, length(columns))
    for i in (minhistory(f) + 1):length(s.y)
        exog = map(col -> col[i], source)
        any(ismissing, values(exog)) && continue
        ctx = FeatureContext(view(s.y, 1:(i - 1)), s.t[i], s.step0 + i - 1, exog,
                             _past_row(past, i))
        _store_row!(columns, buf, f, ctx, i)
    end
    return nothing
end

function _store_row!(columns, buf, f, ctx, i)
    featurevalues!(buf, f, ctx)
    for q in eachindex(buf)
        columns[q][i] = buf[q]
    end
    return nothing
end

"""
    Lag(k)

Lagged target `y_{t-k}` as feature column `y_lag_k`. Requires a whole number `k ≥ 1`
(a `Bool` is refused).

Under [`Direct`](@ref), `Lag(k)` counts back from the forecast origin, so at horizon `h`
it is `y[t0-k+1]` (`t0` is the index of the last observed value), not `y[target-k]`;
`Lag(m)` is in phase with the target only when `h = 1 (mod m)`; use `Lag.(1:m)`, which
holds an in-phase lag at every `h`, or [`Recursive`](@ref).

# Example
```julia
Lag(7)   # the target seven steps ago, column :y_lag_7
```
"""
struct Lag <: TargetFeature
    k::Int
    function Lag(k)
        k isa Real && !(k isa Bool) && isinteger(k) || throw(ArgumentError(
            "lag must be a whole number of steps, got Lag($(repr(k))). Use e.g. Lag(7)."))
        k ≥ 1 || throw(ArgumentError(
            "lag must be ≥ 1, got Lag($k), which would leak the current or a future " *
            "target. Use Lag(1) or a larger lag."))
        k ≤ typemax(Int) || throw(ArgumentError(
            "lag must be at most $(typemax(Int)), got Lag($k). Use e.g. Lag(7)."))
        new(k)
    end
end

outputnames(f::Lag) = [Symbol("y_lag_", f.k)]
minhistory(f::Lag) = f.k

function featurevalues!(out::AbstractVector{Float64}, f::Lag, ctx::FeatureContext)
    out[1] = ctx.y[end - f.k + 1]
    return nothing
end

for (T, stem, fun, minw, example) in (
        (:RollingMean, "rollmean", :(Statistics.mean), 1,
         "RollingMean(7)        # mean of the 7 values before the current row"),
        (:RollingStd,  "rollstd",  :(Statistics.std),  2,
         "RollingStd(28)        # std of the 28 values before the current row"),
        (:RollingMin,  "rollmin",  :(minimum),         1,
         "RollingMin(14)        # min of the 14 values before the current row"),
        (:RollingMax,  "rollmax",  :(maximum),         1,
         "RollingMax(14)        # max of the 14 values before the current row"),
        (:RollingMedian, "rollmedian", :(Statistics.median), 1,
         "RollingMedian(7)      # median of the 7 values before the current row"))
    docstr = """
        $T(window; lag=1)

    Rolling statistic of the target over `window` values ending `lag` steps
    before the current row, as column `y_$(stem)_<window>_lag_<lag>`. The shift
    `lag` is applied *before* the window, so with the default `lag=1` the window
    at row `t` covers `y[t-lag-window+1 : t-lag]` and never includes `y[t]`
    (no leakage). Requires `window ≥ $minw` and `lag ≥ 1`. A `NaN` in
    the window gives `NaN`.

    # Example
    ```julia
    $example
    ```
    """
    @eval begin
        @doc $docstr
        struct $T <: TargetFeature
            window::Int
            lag::Int
            function $T(window::Integer, lag::Integer)
                _nobool(window, $(string(T, " window")),
                        $(string("Use e.g. ", T, "(7).")))
                _nobool(lag, $(string(T, " lag")), "Use lag=1, the default.")
                window ≥ $minw || throw(ArgumentError(
                    string($(string(T)), " window must be ≥ ", $minw, ", got ", window,
                           ". Use e.g. ", $(string(T)), "(7).")))
                lag ≥ 1 || throw(ArgumentError(
                    string($(string(T)), " lag must be ≥ 1, got ", lag, ", which ",
                           "would include the current or a future target (leakage). ",
                           "Use lag=1, the default.")))
                new(Int(window), Int(lag))
            end
        end
        $T(window::Integer; lag::Integer=1) = $T(window, lag)
        outputnames(f::$T) = [Symbol("y_", $stem, "_", f.window, "_lag_", f.lag)]
        _roll_fun(::$T) = $fun
    end
end

"Union of the rolling-statistic features, for shared method definitions."
const RollingFeature = Union{RollingMean,RollingStd,RollingMin,RollingMax,
                             RollingMedian}

minhistory(f::RollingFeature) = f.window + f.lag - 1

function featurevalues!(out::AbstractVector{Float64}, f::RollingFeature,
                        ctx::FeatureContext)
    hi = length(ctx.y) - f.lag + 1
    out[1] = _roll_fun(f)(view(ctx.y, (hi - f.window + 1):hi))
    return nothing
end

"""
    RollingQuantile(window, q; lag=1)

Rolling `q`-quantile of the target over `window` values ending `lag` steps before
the current row, as column `y_rollquantile_<window>_<q>_lag_<lag>` (`0.9` is
written `0_9`). The quantile is the Hyndman and Fan (1996) type 7 estimate used by
`Statistics.quantile`: with the window sorted as `x₍₁₎ ≤ … ≤ x₍ₙ₎`,
`h = (n - 1) q + 1`, `j = floor(h)`, `g = h - j`, the value is
`x₍ⱼ₎ + g (x₍ⱼ₊₁₎ - x₍ⱼ₎)`. So `q = 0` is the minimum, `q = 1` the maximum and
`q = 0.5` the median. Requires `window ≥ 1`, `0 ≤ q ≤ 1` and `lag ≥ 1`; the window at
row `t` covers `y[t-lag-window+1 : t-lag]` and never includes `y[t]` (no leakage).
A `NaN` in the window gives `NaN`. Each row copies its
window to sort it, so a fit costs `O(n · window)`.

# Example
```julia
RollingQuantile(28, 0.9)           # 90% quantile of the 28 values before the row
RollingQuantile.(28, [0.1, 0.9])   # one column per quantile
RollingQuantile(7, 0.5; lag=7)     # median of the week ending a week back
```
"""
struct RollingQuantile <: TargetFeature
    window::Int
    q::Float64
    lag::Int
    function RollingQuantile(window::Integer, q::Real, lag::Integer)
        fix = "Use e.g. RollingQuantile(28, 0.9)."
        _nobool(window, "RollingQuantile window", fix)
        _nobool(q, "RollingQuantile q", fix; noun="number")
        _nobool(lag, "RollingQuantile lag", "Use lag=1, the default.")
        window ≥ 1 || throw(ArgumentError(
            "RollingQuantile window must be ≥ 1, got $window. $fix"))
        0 ≤ q ≤ 1 || throw(ArgumentError(
            "RollingQuantile q must be in [0, 1], got $q. $fix"))
        lag ≥ 1 || throw(ArgumentError(
            "RollingQuantile lag must be ≥ 1, got $lag, which would include the " *
            "current or a future target (leakage). Use lag=1, the default."))
        # -0.0 + 0.0 is 0.0, so equal q gives one name.
        new(Int(window), Float64(q) + 0.0, Int(lag))
    end
end
RollingQuantile(window::Integer, q::Real; lag::Integer=1) = RollingQuantile(window, q, lag)

function outputnames(f::RollingQuantile)
    q = replace(string(f.q), "." => "_")
    return [Symbol("y_rollquantile_", f.window, "_", q, "_lag_", f.lag)]
end

minhistory(f::RollingQuantile) = f.window + f.lag - 1

function featurevalues!(out::AbstractVector{Float64}, f::RollingQuantile,
                        ctx::FeatureContext)
    hi = length(ctx.y) - f.lag + 1
    w = view(ctx.y, (hi - f.window + 1):hi)
    # quantile throws on NaN, so propagate it instead.
    out[1] = any(isnan, w) ? NaN : Statistics.quantile(w, f.q)
    return nothing
end

"""
    EWM(alpha; lag=1)

Exponentially weighted mean of the target, as column `y_ewm_<alpha>_lag_<lag>` (`0.3`
is written `0_3`). It is the level of simple exponential smoothing (Hyndman and
Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., section 8.1):
`lⱼ = α yⱼ + (1 - α) lⱼ₋₁` (FPP3 section 8.1), started at `l₁ = y₁`, so `lⱼ` is a
weighted average of all values up to `j`. The weight of `yⱼ₋ᵢ` is `α(1 - α)ⁱ`,
except for `y₁`, which keeps the rest, `(1 - α)^(j-1)`. The value at row `t`
is `l` after the last value `lag` steps back, over the whole history before the row
(`y[1 : t-lag]`), so it never includes `y[t]` (no leakage). A larger `alpha` forgets
faster; for finite values, `alpha = 1` is `Lag(lag)`. Requires `0 < alpha ≤ 1` and
`lag ≥ 1`.

The start `l₁ = y₁` is a choice of this package (heuristic starting values are
reviewed in Gardner, 2006): the first rows hold little more than `y₁`. To drop them,
add a feature with a larger `minhistory`, for example `Lag(30)`. A `NaN` in the
history gives `NaN`. A fit costs `O(n)`, a forecast step `O(history)`.

# Example
```julia
EWM(0.3)              # smoothed level of the target up to the previous row
EWM.([0.1, 0.5])      # one column per alpha
EWM(0.2; lag=7)       # the level as of a week ago
```
"""
struct EWM <: TargetFeature
    alpha::Float64
    lag::Int
    function EWM(alpha::Real, lag::Integer)
        fix = "Use e.g. EWM(0.3)."
        _nobool(alpha, "EWM alpha", fix; noun="number")
        _nobool(lag, "EWM lag", "Use lag=1, the default.")
        0 < alpha ≤ 1 || throw(ArgumentError(
            "EWM alpha must be in (0, 1], got $alpha. $fix"))
        lag ≥ 1 || throw(ArgumentError(
            "EWM lag must be ≥ 1, got $lag, which would include the current or a " *
            "future target (leakage). Use lag=1, the default."))
        new(Float64(alpha), Int(lag))
    end
end
EWM(alpha::Real; lag::Integer=1) = EWM(alpha, lag)

function outputnames(f::EWM)
    a = replace(string(f.alpha), "." => "_")
    return [Symbol("y_ewm_", a, "_lag_", f.lag)]
end

minhistory(f::EWM) = f.lag

# One shared step, so both paths agree bitwise.
_ewm_step(m::Float64, y::Float64, a::Float64) = a * y + (1 - a) * m

function _ewm_level(y::AbstractVector{Float64}, alpha::Float64, J::Int)
    m = y[1]
    for j in 2:J
        m = _ewm_step(m, y[j], alpha)
    end
    return m
end

function featurevalues!(out::AbstractVector{Float64}, f::EWM, ctx::FeatureContext)
    out[1] = _ewm_level(ctx.y, f.alpha, length(ctx.y) - f.lag + 1)
    return nothing
end

# The default would rerun the loop per row: O(n^2).
function materialize!(out::ColumnAccumulator, f::EWM, s::TrainingSeries)
    col = Vector{Union{Missing,Float64}}(missing, length(s.y))
    J = length(s.y) - f.lag
    if J ≥ 1
        m = s.y[1]
        col[1 + f.lag] = m
        for j in 2:J
            m = _ewm_step(m, s.y[j], f.alpha)
            col[j + f.lag] = m
        end
    end
    push!(out, only(outputnames(f)) => col)
    return out
end

"""
    Diff(k; lag=1)

Lagged difference of the target, `y_{t-lag} - y_{t-lag-k}`, as column
`y_diff_<k>_lag_<lag>`. Requires `k ≥ 1` and `lag ≥ 1`.

# Example
```julia
Diff(1)       # first difference of yesterday: y_{t-1} - y_{t-2}
Diff(7)       # week-over-week change as of yesterday: y_{t-1} - y_{t-8}
```
"""
struct Diff <: TargetFeature
    k::Int
    lag::Int
    function Diff(k::Integer, lag::Integer)
        _nobool(k, "Diff k", "Use e.g. Diff(1) for the first difference.")
        _nobool(lag, "Diff lag", "Use lag=1, the default.")
        k ≥ 1 || throw(ArgumentError(
            "Diff k must be ≥ 1, got $k. Use e.g. Diff(1) for the first difference."))
        lag ≥ 1 || throw(ArgumentError(
            "Diff lag must be ≥ 1, got $lag, which would use the current or a future " *
            "target (leakage). Use lag=1, the default."))
        new(Int(k), Int(lag))
    end
end
Diff(k::Integer; lag::Integer=1) = Diff(k, lag)

outputnames(f::Diff) = [Symbol("y_diff_", f.k, "_lag_", f.lag)]
minhistory(f::Diff) = f.k + f.lag

function featurevalues!(out::AbstractVector{Float64}, f::Diff, ctx::FeatureContext)
    i = length(ctx.y) + 1
    out[1] = ctx.y[i - f.lag] - ctx.y[i - f.lag - f.k]
    return nothing
end

const CALENDAR_PARTS = Dict{Symbol,Function}(
    :year       => Dates.year,
    :quarter    => Dates.quarterofyear,
    :month      => Dates.month,
    :weekofyear => Dates.week,
    :dayofweek  => Dates.dayofweek,
    :dayofmonth => Dates.dayofmonth,
    :dayofyear  => Dates.dayofyear,
    :hour       => Dates.hour,
    :minute     => Dates.minute,
)

"""
    Calendar(parts::Symbol...)

Calendar features extracted from the time column, one column per part. Valid
parts: `:year`, `:quarter`, `:month`, `:weekofyear`, `:dayofweek`,
`:dayofmonth`, `:dayofyear`, `:hour`, `:minute`.

# Example
```julia
Calendar(:dayofweek, :month)   # columns :dayofweek and :month
```
"""
struct Calendar <: TimeFeature
    parts::Vector{Symbol}
    function Calendar(parts::Vector{Symbol})
        isempty(parts) && throw(ArgumentError(
            "Calendar needs at least one part, e.g. Calendar(:dayofweek)."))
        bad = setdiff(parts, keys(CALENDAR_PARTS))
        isempty(bad) || throw(ArgumentError(
            "unknown Calendar part$(length(bad) == 1 ? "" : "s") " *
            "$(join(repr.(bad), ", ")); " *
            "valid parts are $(join(repr.(sort!(collect(keys(CALENDAR_PARTS)))), ", "))."))
        new(copy(parts))
    end
end
Calendar(parts::Symbol...) = Calendar(collect(Symbol, parts))

outputnames(f::Calendar) = f.parts
minhistory(::TimeFeature) = 0

function materialize!(out::ColumnAccumulator, f::Calendar, s::TrainingSeries)
    t = s.t
    for p in f.parts
        if p in (:hour, :minute)
            i = findfirst(v -> !(v isa Dates.AbstractDateTime), t)
            i === nothing || throw(ArgumentError(
                "Calendar($(repr(p))) needs a sub-daily time column, but the time " *
                "column has element type $(typeof(t[i])). Use a DateTime time column, " *
                "or drop $(repr(p)) from the Calendar feature."))
        end
        push!(out, p => Vector{Union{Missing,Float64}}(Float64.(CALENDAR_PARTS[p].(t))))
    end
    return out
end

function featurevalues!(out::AbstractVector{Float64}, f::Calendar, ctx::FeatureContext)
    for (j, p) in enumerate(f.parts)
        out[j] = Float64(CALENDAR_PARTS[p](ctx.t))::Float64
    end
    return nothing
end

"""
    Fourier(period, order)

Fourier seasonal terms `sin(2πkn/period)`, `cos(2πkn/period)` for `k = 1:order`,
where `n` is an integer step index (0-based from the first (transformed) training timestamp,
incremented by 1 per `freq` step). The index continues seamlessly into the
forecast horizon, so there is no phase jump at the train/forecast boundary. In a
panel, `n` counts from the earliest usable series' first (transformed) training
timestamp, so every series has the same Fourier values on the same date.

`period` is expressed in units of `freq` steps, e.g. `365.25` for annual
seasonality with daily data. `order` K produces 2K columns:
`fourier_<p>_sin_1..K`, then `fourier_<p>_cos_1..K`, where `<p>` is the period as a
`Float64` with `.` written `_`: `Fourier(7, 2)` gives `fourier_7_0_sin_1`,
`fourier_7_0_sin_2`, `fourier_7_0_cos_1`, `fourier_7_0_cos_2`, and `Fourier(365.25, 3)`
gives `fourier_365_25_sin_1` and so on.

# Example
```julia
Fourier(365.25, 3)   # annual seasonality, 3 harmonics, for daily data
Fourier(7, 2)        # weekly seasonality, 2 harmonics, for daily data
```
"""
struct Fourier <: TimeFeature
    period::Float64
    order::Int
    function Fourier(period::Real, order::Integer)
        _nobool(period, "Fourier period", "Use e.g. Fourier(7, 2) for weekly " *
                "seasonality on daily data."; noun="number")
        _nobool(order, "Fourier order", "Use e.g. Fourier(7, 2) for two harmonics.")
        period > 0 || throw(ArgumentError(
            "Fourier period must be > 0 (in freq steps), got $period. " *
            "Use e.g. Fourier(7, 2) for weekly seasonality on daily data."))
        order ≥ 1 || throw(ArgumentError(
            "Fourier order must be ≥ 1, got $order. Use e.g. Fourier($period, 2) for " *
            "two harmonics."))
        new(Float64(period), Int(order))
    end
end

function outputnames(f::Fourier)
    p = replace(string(f.period), "." => "_")
    return vcat([Symbol("fourier_", p, "_sin_", k) for k in 1:f.order],
                [Symbol("fourier_", p, "_cos_", k) for k in 1:f.order])
end

# Reducing k * n first makes whole periods repeat bit for bit.
_fourier_angle(f::Fourier, k::Integer, n::Integer) = 2π * mod(k * n, f.period) / f.period

function materialize!(out::ColumnAccumulator, f::Fourier, s::TrainingSeries)
    idx = s.step0:(s.step0 + length(s.y) - 1)
    names = outputnames(f)
    θ = [_fourier_angle.(Ref(f), k, idx) for k in 1:f.order]
    append!(out, [names[k] => Vector{Union{Missing,Float64}}(sin.(θ[k]))
                  for k in 1:f.order])
    append!(out, [names[f.order + k] => Vector{Union{Missing,Float64}}(cos.(θ[k]))
                  for k in 1:f.order])
    return out
end

function featurevalues!(out::AbstractVector{Float64}, f::Fourier, ctx::FeatureContext)
    n = ctx.step
    for k in 1:f.order
        θ = _fourier_angle(f, k, n)
        out[k] = sin(θ)
        out[f.order + k] = cos(θ)
    end
    return nothing
end

"""
    Exogenous(cols::Symbol...)

Pass-through of user-supplied covariate columns that are known in the future
(e.g. promotions, prices, holidays). At `forecast` time these columns must be
supplied for the full horizon via the `future` keyword; in `backtest` they
are sliced from the held-out data automatically. Exogenous columns must be
numeric (`Real` or `Bool`). `missing` and `±Inf` throw an `ArgumentError`.

`NaN` is passed to the model unchanged. Learners built for missing values read it as
missing: sparsity-aware trees learn a default direction for it (Chen and Guestrin 2016,
KDD, §3.4), as does "missing incorporated in attributes" (Twala, Jones and Hand 2008,
Pattern Recognition Letters 29(7), 950-956), which Josse et al. (2019,
arXiv:1902.06931) recommend over imputation for trees. XGBoost, the system of the
first citation, is one such learner. Learners without missing-value handling may
treat NaN as an extreme value or refuse it; impute for those.

A backtest uses the realised values of the covariates, so it scores ex-post forecasts
(Hyndman and Athanasopoulos 2021, §7.6). For covariates not known at the origin (a
competitor's price, the weather) this typically understates the error of the real,
ex-ante forecast, which also carries the error of forecasting the covariate. For
covariates known in advance (calendar effects, planned promotions, prices you set)
ex-ante and ex-post agree. One table holds one value per row, so a covariate forecast
made at each origin can be held for a single fold only: with several folds, only a column
shifted by at least the horizon is ex-ante. A covariate known only up to the origin is the
case of [`ExogenousLag`](@ref): it needs no `future`, and its backtest is ex-ante.

# Example
```julia
Exogenous(:promo, :price)
```
"""
struct Exogenous <: ExogenousFeature
    cols::Vector{Symbol}
    function Exogenous(cols::Vector{Symbol})
        isempty(cols) && throw(ArgumentError(
            "Exogenous needs at least one column, e.g. Exogenous(:promo)."))
        new(copy(cols))
    end
end
Exogenous(cols::Symbol...) = Exogenous(collect(Symbol, cols))

outputnames(f::Exogenous) = f.cols
minhistory(::ExogenousFeature) = 0

"""
    inputcolumns(f) -> Vector{Symbol}

The user columns the feature `f` reads. `forecast` and `backtest` pick exactly these columns
from `future` (or from the held-out rows), and training reads them from the training data
too, so they must be present there: `fit` throws otherwise (unless the feature overrides
`materialize!`). The default is `Symbol[]`, [`Exogenous`](@ref) returns its columns, and an
[`ExogenousFeature`](@ref) of your own must define it, otherwise an `ArgumentError` is
thrown. Any feature may define it.

# Example
```julia
inputcolumns(Exogenous(:promo, :price))   # [:promo, :price]
inputcolumns(Lag(1))                      # Symbol[]
```
"""
inputcolumns(::AbstractFeature) = Symbol[]
inputcolumns(f::Exogenous) = f.cols
inputcolumns(f::ExogenousFeature) = throw(ArgumentError(
    "$(typeof(f)) is an ExogenousFeature but defines no inputcolumns method. " *
    "forecast and backtest read the columns it needs from `future` through " *
    "inputcolumns(f). Define MachineLearningForecast.inputcolumns(f::" *
    "$(nameof(typeof(f)))) = [...], a Vector{Symbol}."))

"""
    pastcolumns(f) -> Vector{Symbol}

The user columns whose observed history the feature `f` reads through `ctx.past`, for
a covariate that is known only up to the forecast origin (a price, the weather). The
default is `Symbol[]`; [`ExogenousLag`](@ref) returns its column. Anything but a
`Vector{Symbol}` is an `ArgumentError`. `fit` and `with_history` store each column
per series, so unlike [`inputcolumns`](@ref) it is not asked of `future`: the column
must be in the data of `fit` and `with_history`, complete (`missing` and `±Inf` are
errors, `NaN` passes).

`ctx.past` is then a `NamedTuple` with an entry for each declared column (when
forecasting also those of the other features of the set: index it by name), an
`AbstractVector{Float64}` `p` whose concrete type is not part of the contract. In
training `p` holds the column over the rows before the row, the same length as `ctx.y`.
When forecasting it is the stored history, whose last element is the covariate at the
origin `T`, with the same length for every step. Read the value `k` rows back from the
row's own position as `p[length(ctx.y) + 1 - k]`, the rule of [`Lag`](@ref) and
[`ExogenousLag`](@ref), and never as `p[end]`: that is `x_{i-1}` in training but `x_T`
at every `Recursive` step. Under `Direct` the two agree. The stored history does not
grow with the predictions, so under `Recursive` step `s` reaches `p[length(p) + s - k]`,
which exists only while `s <= k`: a feature with such a limit must check
`length(ctx.y) + 1 - k <= length(p)` and throw an `ArgumentError` that names the limit,
or be used with `Direct`. Without the check the `BoundsError` carries no feature name or
series id, and it arises in `forecast`, in `backtest` and in `fit` with
[`SplitConformal`](@ref), whose calibration reaches `holdout - 8` steps.

A feature that declares past columns must be [`AtOrigin`](@ref) (see
[`anchor`](@ref)): `FeatureSet` refuses an [`AtTarget`](@ref) one, whose forecast value
would come from the history at the origin and its training value from the target row.
The function is public but not exported: `import MachineLearningForecast: pastcolumns`.

# Example
```julia
using MachineLearningForecast
import MachineLearningForecast: outputnames, minhistory, featurevalues!, pastcolumns,
    anchor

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
    out[1] = p[n + 1 - 1] - p[n + 1 - 2]   # the last two values before the row
    return nothing
end

pastcolumns(PriceChange())   # [:price]
FeatureSet(Lag(1), PriceChange())
```
"""
pastcolumns(::AbstractFeature) = Symbol[]

# Rejects what the engine cannot index by name.
function _pastcolumns(f::AbstractFeature)
    cols = pastcolumns(f)
    cols isa Vector{Symbol} || throw(ArgumentError(
        "pastcolumns(f) for $(typeof(f)) must return a Vector{Symbol}, got " *
        "$(repr(cols)). Define MachineLearningForecast.pastcolumns(f::" *
        "$(nameof(typeof(f)))) = [:price], the names of the user columns the " *
        "feature reads."))
    return cols
end

"""
    Anchor

Abstract supertype of [`AtOrigin`](@ref) and [`AtTarget`](@ref): which row a
feature's columns describe. See [`anchor`](@ref).

# Example
```julia
anchor(Lag(1)) isa Anchor   # true
```
"""
abstract type Anchor end

"""
    AtOrigin()

The [`anchor`](@ref) of a feature whose columns describe the feature row, that
is the target history up to the forecast origin (lags, rolling statistics).

# Example
```julia
anchor(Lag(1))   # AtOrigin()
```
"""
struct AtOrigin <: Anchor end

"""
    AtTarget()

The [`anchor`](@ref) of a feature whose columns describe the row being
predicted (calendar, Fourier and exogenous columns).

# Example
```julia
anchor(Calendar(:month))   # AtTarget()
```
"""
struct AtTarget <: Anchor end

"""
    anchor(f) -> Anchor

Which row the columns of feature `f` describe, [`AtOrigin`](@ref) or
[`AtTarget`](@ref). [`Direct`](@ref) fitting needs it: model `i` pairs the
target `i` steps ahead with the `AtOrigin` columns of the feature row and with
the `AtTarget` columns of the target row, which is what `forecast` feeds. A
[`TargetFeature`](@ref) is `AtOrigin`; a [`TimeFeature`](@ref) or an
[`ExogenousFeature`](@ref) is `AtTarget`. A feature of any other kind must
define it, otherwise an `ArgumentError` is thrown when `Direct` fits.

An `AtOrigin` feature may read only `ctx.y` and `ctx.past`, the histories before the row:
its training value comes from the feature row and its forecast value from the origin,
while `ctx.t`, `ctx.step` and `ctx.exog` describe the context's row (the feature row in
training, the target row when forecasting), so reading them would train on one thing and
serve another. An `AtTarget` feature should not read `ctx.y`: under `Direct` it
is trained on history up to the target row but served the history at the
forecast origin. A feature that reads `ctx.t`, `ctx.step` or `ctx.exog` and not
`ctx.y` is `AtTarget`: subtype `TimeFeature` or `ExogenousFeature`, or define
`anchor(f) = AtTarget()`; one that reads both is correct only under `Recursive`.

# Example
```julia
anchor(Lag(1))             # AtOrigin()
anchor(Calendar(:month))   # AtTarget()
```
"""
anchor(::TargetFeature) = AtOrigin()
anchor(::TimeFeature) = AtTarget()
anchor(::ExogenousFeature) = AtTarget()
anchor(f::AbstractFeature) = throw(ArgumentError(
    "$(typeof(f)) has no anchor. Direct fitting must know whether its columns " *
    "describe the feature row (target history) or the target row (time, " *
    "exogenous). Subtype TargetFeature, TimeFeature or ExogenousFeature, or define " *
    "MachineLearningForecast.anchor(f::$(nameof(typeof(f)))) = " *
    "MachineLearningForecast.AtOrigin() or MachineLearningForecast.AtTarget()."))

"""
    ExogenousLag(col, k)

The covariate `col` lagged by `k`, `x_{t-k}` (`k = 1` is the latest value, at the
origin), as feature column `<col>_lag_<k>` (`price_lag_7`). Use it for a covariate that
is *observed* only up to the origin (a competitor's price, the weather, a parent
total), the one kind [`Exogenous`](@ref) cannot take because `future` would have to
supply its unknown values. Requires a whole number `k ≥ 1` (a `Bool` is refused) and
`col` a `Symbol`; the column must be in the data of `fit` and `with_history`, complete
(`missing` and `±Inf` are errors, `NaN` is passed to the model), and need not be in
`future`. Several lags: `ExogenousLag.(:price, 1:7)`. To lag the target itself use
[`Lag`](@ref).

In training the value in row `i` is `x[i-k]`. Under [`Direct`](@ref) a forecast at any
step is `x[T+1-k]` (`T` the last observed row): it counts back from the origin, as
`Lag(k)` does under `Direct`, so at horizon `h` the covariate lies `h + k - 1` steps
before the target. For a delay that holds at every horizon up to `m` use
`ExogenousLag.(col, 1:m)`, as `Lag.(1:m)` does. Under [`Recursive`](@ref) step `s` reads
`x[T+s-k]`, `k` steps before its target as `Lag(k)` does, but `Lag` reads its own
forecasts there and the covariate has none, so it is known only for `s ≤ k`: the
horizon may not exceed the smallest `k` of the set, and `forecast`, `backtest` and
`tune` throw an `ArgumentError` naming the feature before any model is fitted or
called. Use `Direct(h)` first, which has no such limit; a lag of at least `h`, or
`Exogenous` with the values known in the future, also works. With `SplitConformal`
under `Recursive` the error triangle is only as deep as that limit, so a longer horizon
needs `Direct`.

A `backtest` of a set whose only covariates are lagged ones is ex-ante: every fold is
fitted on the rows up to its origin and the held-out covariate values are never read,
unlike [`Exogenous`](@ref), which scores ex-post forecasts (Hyndman and Athanasopoulos
2021, §7.6). A set may mix both kinds, `Exogenous(:promo)` and `ExogenousLag(:price, 2)`.
The covariate is not transformed by the target `transform`; `ExogenousLag(:y, k)` on
the target column reads the transformed target, as `Lag(k)` does. Lagged predictors are
the dynamic regression of Hyndman and Athanasopoulos (2021, §10.6).

# Example
```julia
using Dates
# Under Direct any horizon up to 7 works, with no future table.
Forecaster(model;
           features=FeatureSet(Lag(1), ExogenousLag(:price, 7)),
           strategy=Direct(7), freq=Day(1))
# Under Recursive the horizon may not exceed the smallest lag, here 1.
Forecaster(model;
           features=FeatureSet(Lag(1), ExogenousLag.(:price, 1:3)...),
           strategy=Recursive(), freq=Day(1))
```
"""
struct ExogenousLag <: AbstractFeature
    col::Symbol
    k::Int
    function ExogenousLag(col::Symbol, k::Integer)
        _nobool(k, "ExogenousLag k", "Use e.g. ExogenousLag(:price, 7).")
        k ≥ 1 || throw(ArgumentError(
            "ExogenousLag k must be ≥ 1, got $k in ExogenousLag(:$col, $k), which " *
            "would use the current row's covariate, unknown when forecasting " *
            "(leakage). Use k ≥ 1, or Exogenous(:$col) with the value known in the " *
            "future, passed in future."))
        new(col, Int(k))
    end
end

outputnames(f::ExogenousLag) = [Symbol(f.col, "_lag_", f.k)]
minhistory(f::ExogenousLag) = f.k
pastcolumns(f::ExogenousLag) = [f.col]
anchor(::ExogenousLag) = AtOrigin()

function featurevalues!(out::AbstractVector{Float64}, f::ExogenousLag,
                        ctx::FeatureContext)
    out[1] = ctx.past[f.col][length(ctx.y) + 1 - f.k]
    return nothing
end

"""
    StaticCovariate(cols...)

A column that is constant within each series (a store's size, a region code encoded as a
number) as a feature, one output column per input column, named as the input. The value at
every row is the constant of the series. In training it is read from the covariate
history strictly before the row, so one row of history is lost, as with `Lag(1)`
(`minhistory` is 1); when forecasting it is read from the stored history through the
origin, the same value since the column is constant. Unlike
[`Exogenous`](@ref) it needs no `future`: `forecast` reads the constant from the data of
`fit` or [`with_history`](@ref), and a series that `with_history` sees for the first time
brings its own. [`with_history`](@ref) accepts a changed constant for a known series, but
the model learned from the old value and may never have seen the new one: refit if a
static value changes. The column must be complete (`missing` and `±Inf` are errors, a
constant `NaN` is passed to the model) and numeric: encode a category as a number first,
as for `Exogenous`. In the taxonomy of Lim et al. (2021) these are the static inputs,
against the known-future ([`Exogenous`](@ref)) and the observed-only
([`ExogenousLag`](@ref)) ones.

`fit`, `with_history` and the calibration of [`SplitConformal`](@ref) and
[`SeasonalConformal`](@ref) refuse a column that is not constant within a series with an
`ArgumentError` that names the series and two values that differ (a `NaN` against a
number is a change, `0.0` and `-0.0` are equal). [`backtest`](@ref) checks the rows each
fold trains on, so a fold is accepted when its training rows are constant, whatever the
column holds after its origin.
A transform that drops rows leaves them out of the check, as the model never sees them.
It sets no horizon limit under [`Recursive`](@ref) and is the same under [`Direct`](@ref).

The feature cannot leak: its value is read from the earlier rows of a column that cannot
change. What the package cannot see is how you computed the constant. A constant computed
from the whole series (its mean, its total, a target encoding) already contains the future
of every `backtest` fold, and the backtest then scores a forecast that could not have been
made. Use metadata known at the forecast origin (a category, a size, a region, an encoded
id). Compare with and without the feature in [`backtest`](@ref): no accuracy gain is
promised.

For this feature the last element `p[end]` of the covariate history is right, because the
history is constant; it is not the pattern for a varying column (see
[`pastcolumns`](@ref)).

# Example
```julia
using Dates
# `size` holds one value per series in `data`; forecast needs no future table.
fc = Forecaster(model;
                features=FeatureSet(Lag(1), StaticCovariate(:size)),
                freq=Day(1), id=:store)
fitted = fit(fc, data)
forecast(fitted, 7)
# Several columns: StaticCovariate(:size, :region)
```
"""
struct StaticCovariate <: AbstractFeature
    cols::Vector{Symbol}
    function StaticCovariate(cols::Vector{Symbol})
        isempty(cols) && throw(ArgumentError(
            "StaticCovariate needs at least one column, e.g. StaticCovariate(:size)."))
        new(copy(cols))
    end
end
StaticCovariate(cols::Symbol...) = StaticCovariate(collect(Symbol, cols))

outputnames(f::StaticCovariate) = f.cols
minhistory(::StaticCovariate) = 1
pastcolumns(f::StaticCovariate) = f.cols
anchor(::StaticCovariate) = AtOrigin()

Base.show(io::IO, f::StaticCovariate) =
    print(io, "StaticCovariate(", join(repr.(f.cols), ", "), ")")

function featurevalues!(out::AbstractVector{Float64}, f::StaticCovariate,
                        ctx::FeatureContext)
    for (j, c) in enumerate(f.cols)
        out[j] = ctx.past[c][end]
    end
    return nothing
end

function _check_past(f::StaticCovariate, vals, c::Symbol, t)
    isempty(vals) && return nothing
    v0 = vals[1]
    for i in 2:length(vals)
        v = vals[i]
        (v == v0 || (isnan(v) && isnan(v0))) && continue
        throw(ArgumentError(
            "column :$c, read by $f, is not constant: it is $v0 at time $(t[1]) and " *
            "$v at time $(t[i]). A static covariate has one value per series. Use " *
            "Exogenous for a covariate known in the future, or ExogenousLag for one " *
            "observed up to the origin."))
    end
    return nothing
end

"The most steps a `Recursive` forecast may take with the feature."
_recursive_limit(::AbstractFeature) = typemax(Int)
_recursive_limit(f::ExogenousLag) = f.k

function materialize!(out::ColumnAccumulator, f::Exogenous, s::TrainingSeries)
    for c in f.cols
        _require_input_column(s.data, c)
        push!(out, c => _exog_column(s.data[c], c, s.t))
    end
    return out
end

# A function barrier: data[c] is only known at run time.
function _exog_column(raw, c::Symbol, t)
    vals = Vector{Union{Missing,Float64}}(missing, length(raw))
    for i in eachindex(raw)
        ismissing(raw[i]) || (vals[i] = _to_float(raw[i], c, t[i], "the training data"))
    end
    return vals
end

function _to_float(v, name::Symbol, t, source::AbstractString)
    v isa Real || throw(ArgumentError(
        "exogenous column :$name has non-numeric value $(repr(v)) " *
        "(type $(typeof(v))). Exogenous columns must be numeric (Real or " *
        "Bool). Encode categorical columns numerically first."))
    x = Float64(v)
    isinf(x) && throw(ArgumentError(
        "exogenous column :$name has the infinite value $x at time $t in $source. " *
        "Infinite values turn into Inf or NaN in the model's arithmetic; replace " *
        "or clip them (NaN is allowed and is passed to the model unchanged; some " *
        "models, such as XGBoost-style learners, read it as missing, others fail " *
        "or mis-train)."))
    return x
end

function featurevalues!(out::AbstractVector{Float64}, f::Exogenous, ctx::FeatureContext)
    for (j, c) in enumerate(f.cols)
        haskey(ctx.exog, c) || throw(ArgumentError(
            "`future` is missing exogenous column :$c required by Exogenous. " *
            "Provide it for every forecast timestamp."))
        out[j] = _to_float(ctx.exog[c], c, ctx.t, "`future` (or the held-out rows)")
    end
    return nothing
end

"""
    CustomFeature(name, f, minhistory)

A user-defined target-history feature. `f` is a function of the target history
vector *up to and excluding* the current row, returning one finite real number
(the value of the feature for that row). NaN and ±Inf throw an `ArgumentError`.
`minhistory` is the minimum number of history values `f` needs; rows with less
history get `missing` during training and are dropped.

During recursive forecasting, `f` is called on the growing history vector
(actuals followed by earlier predictions), so it sees exactly the same kind of
input as during training.

A function that reads anything but its argument, such as a captured series or `parent(h)`,
bypasses the leakage guarantee: `f` must read only the history it is given.

In training `f` is called once per row on the history before it, so a function
that loops over the whole history makes `fit` O(n^2) in the series length; keep
it cheap or use a built-in rolling feature.

# Example
```julia
using Statistics
# mean of the entire history so far (needs at least 1 observation)
CustomFeature(:hist_mean, mean, 1)
```
"""
struct CustomFeature{F<:Function} <: TargetFeature
    name::Symbol
    f::F
    minhistory::Int
    function CustomFeature(name::Symbol, f::F, minhistory::Integer) where {F<:Function}
        _nobool(minhistory, "CustomFeature minhistory", "Pass the number of history " *
                "values f needs, e.g. 1.")
        minhistory ≥ 0 || throw(ArgumentError(
            "CustomFeature minhistory must be ≥ 0, got $minhistory. Pass the number " *
            "of history values f needs, or 0 if it needs none."))
        new{F}(name, f, Int(minhistory))
    end
end

# The default show would print the type parameter.
function Base.show(io::IO, f::CustomFeature)
    show(io, CustomFeature)
    print(io, "(")
    show(io, f.name)
    print(io, ", ")
    show(io, f.f)
    print(io, ", ")
    show(io, f.minhistory)
    print(io, ")")
end

outputnames(f::CustomFeature) = [f.name]
minhistory(f::CustomFeature) = f.minhistory

function featurevalues!(out::AbstractVector{Float64}, f::CustomFeature,
                        ctx::FeatureContext)
    out[1] = _custom_value(f, ctx.y, ctx.t)
    return nothing
end

function _custom_value(f::CustomFeature, h::AbstractVector, t)
    v = try
        f.f(h)
    catch err
        err isa BoundsError && isdefined(err, :a) && err.a === h || rethrow()
        throw(ArgumentError(
            "CustomFeature(:$(f.name)) indexed past its history at time $t, where f " *
            "sees $(_nvalues(h)): $(sprint(showerror, err)). If f needs more values, " *
            "raise minhistory (now $(f.minhistory)) to that number."))
    end
    # isa Real is the fast path; applicable keeps the rest.
    v isa Real || applicable(Float64, v) || throw(ArgumentError(
        "CustomFeature(:$(f.name)) returned $(repr(v)) at time $t, where f sees " *
        "$(_nvalues(h)), but f must return one real number, e.g. mean(h)."))
    x = Float64(v)
    isfinite(x) || throw(ArgumentError(
        "CustomFeature(:$(f.name)) returned $x at time $t, where f sees " *
        "$(_nvalues(h)), but f must return a finite number. " * _nonfinite_fix(f, h)))
    return x
end

# Only Recursive histories hold predictions.
_nonfinite_fix(f::CustomFeature, h) = any(!isfinite, h) ?
    "Its history holds a non-finite value. Under Recursive the history includes " *
    "earlier predictions, so a non-finite prediction (for example from a NaN exogenous " *
    "value fed to a learner that cannot handle it) is the likely cause. Impute " *
    "the NaN exogenous values or use a learner that handles missing values." :
    "Guard the computation (a variance over too few values, 0/0), or raise " *
    "minhistory (now $(f.minhistory))."

_nvalues(h) = string(length(h), " history value", length(h) == 1 ? "" : "s")

# Features are value objects: equal params, equal hash.

function Base.:(==)(a::AbstractFeature, b::AbstractFeature)
    typeof(a) === typeof(b) || return false
    return all(getfield(a, i) == getfield(b, i) for i in 1:nfields(a))
end

function Base.hash(f::AbstractFeature, h::UInt)
    h = hash(typeof(f), h)
    for i in 1:nfields(f)
        h = hash(getfield(f, i), h)
    end
    return h
end
