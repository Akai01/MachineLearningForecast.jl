# Interval methods that hold out the last rows.
abstract type HoldoutIntervals end

"""
    SplitConformal(; holdout)

Interval method for any model: the value of the `intervals` field of a
[`Forecaster`](@ref). The last `holdout` rows of each series measure the model's own
forecast errors, and the errors give intervals and sample paths. There is no default for
`holdout`: pick it from the guide below.

`fit` trains the head model (one model per step under `Direct`) on the rows before the
holdout (a panel: before the earliest holdout start of any series). The head model then
forecasts from every origin in the holdout, which gives each series one error path per
origin. The published forecast comes from the head model, forecasting from the full
history. There is no second fit on all rows, so the errors in the pool are the errors of
the model that forecasts. This means `y_hat` differs from a forecaster without
`intervals`: the head model saw fewer rows, and `y_hat` changes when you add `intervals`.
`fit` costs the model fits of one normal fit plus the error paths. The `weights` and
`max_rows` of the [`Forecaster`](@ref) shape the head model only: "the last rows" of a
[`Recency`](@ref) weighting and of a cap are the rows before the holdout, and the errors in
the pool stay unweighted.

# Intervals and samples

`forecast_samples(f, h)` returns the error paths: sample `i` is the point forecast plus
the errors of calibration origin `i` (1 is the oldest), at every step. At each step the
paths are the atoms of the crisp split conformal predictive distribution (Vovk et al.
2020, eq. 17). Vovk et al. prove validity for the randomized version of this
construction for IID data; the crisp form, which our samples follow, has no such
theorem. There is no resampling and no rng, so calls are deterministic. The pairing of
errors across steps into paths is our design.
`forecast(f, h; levels)` returns type 6 sample quantiles of the same matrix, so intervals
and samples agree. Only origins that have all `h` actuals count: a call of `h` steps has
`K = holdout - h + 1` samples, and a longer call uses fewer, older origins at every step.
This keeps the sample matrix rectangular.

A level `L` (in percent) needs at least `need(L) = 2 / (1 - L / 100) - 1` errors,
rounded up: 9 for 80 %, 19 for 90 %, 39 for 95 %. A call that has fewer is refused with
the level the errors support and the fix. Samples need at least 9 errors per step, so
`forecast_samples` and `levels` reach at most `holdout - 8` steps; plain `forecast(f, h)`
is never refused by this rule. A `Direct(D)` strategy also refuses `h > D`. Rows needed
for a level are `need(L) + h - 1`, for example `holdout >= 50` for 95 % at 12 steps. This
rule makes the interval computable, it does not make it accurate.

# What the method promises

The method has no coverage guarantee. The intervals are empirical prediction intervals.
Their coverage is about `L` when the calibration errors and the error of the published
forecast are exchangeable, for example one step ahead from a well specified model with
independent shocks on a long series. Type 6 gives about `L`, not at least `L`: for
normal errors up to about 2 points above `L` at 80 % with small `K`, and about half a
point at 95 % near `K = 50`, less as `K` grows (our check). Time series are in general not
exchangeable. Lee and Scholtes (2014) give conditions for asymptotic validity of empirical
prediction intervals, for a forecaster refitted on a fixed window at every origin.
Chernozhukov, Wüthrich and Zhu (2018) permute blocks of observations: their method has
exact coverage under exchangeability (Theorem 1) and, for stationary strongly mixing
series and an accurate fitted model, approximate coverage with an explicit bound
(Theorem 2). None of these results is about the errors of one head model, and none gives
it a finite-sample guarantee. Measure coverage by step with [`backtest`](@ref) and
[`Coverage`](@ref).

In our simulations (known generating processes, `n` = 240 and 400, 200 replications per
cell (960 for the seasonal error scale); no real-data check), on a short-memory series
(AR(0.5) errors) with at least 100 errors the 95 % interval one step ahead covered 0.94 to
0.95 for gradient-boosted trees, single trees and a correctly specified linear model, and
the 80 % interval 0.79 to 0.81 (a linear model that cannot represent the season covered
0.96 and 0.82). At 12 steps coverage at 95 % was 0.93 to 0.96 for the same models; a linear
model that cannot represent the season covered 0.90 at 12 steps, with a wide spread
between fits.

The coverage of one fit is random given its calibration set: its standard deviation is
about 0.033 at `K = 40` and 0.015 at `K = 200` for a 95 % interval (our computation), so
a few hundred errors are needed before the tails are steady.

# Choosing `holdout`

There is no default rule. Give each series at least `need(L) + h - 1` rows for the level
`L` and the longest horizon `h` you will ask for:

| `h` | 80 % | 90 % | 95 % |
|----:|-----:|-----:|-----:|
|   1 |    9 |   19 |   39 |
|  12 |   20 |   30 |   50 |
|  24 |   32 |   42 |   62 |

A larger `holdout` gives a better pool of errors and a weaker model, because the head
model sees fewer rows. For a start take 20 to 30 % of the series, never fewer rows than
the table. In our simulations (`n` = 240, untuned trees, a short-memory series) that share
gave a better interval score and a better point forecast than 50 % or more (interval score
at 80 % about 2 to 5 % lower, mean squared error about 5 to 10 % lower than at 50 %;
coverage unchanged). Keep the head model's rows well above the feature set's history. A
series that is too short is refused, and the message names the fix.

Under `Recursive`, the calibration costs about `holdout^2 / 2` predict rows per series and
stores `8 holdout (holdout - 8)` bytes per series (25 MB per 1000 series at 60, 307 MB at
200). In our runs, `fit` with `holdout = 100` on 100 series of 300 rows took about 0.4 to
0.8 s under `Recursive` (0.06 to 0.1 s without intervals) and the process stayed under
0.9 GB; at `holdout = 200` it took 1.8 to 3.5 s. These times come from a shared two-core
machine and are not a promise.

# Differences from `ConformalSeasonalPool`

Unlike [`ConformalSeasonalPool`](@ref), which has no fitted model and reads one pool of
seasonal differences for all steps, `SplitConformal` fits a model on all but the last
`holdout` rows and stores the errors of that model at each step, one error path per
origin. `PoolIntervals` follows the paper and does not refuse a small pool;
`SplitConformal` refuses a level the sample cannot support.

# Limits

- The method assumes that the errors in the holdout resemble the errors of the forecast. A
  trending or seasonal series needs a [`TargetTransform`](@ref) such as
  [`Difference`](@ref) or [`LastScale`](@ref) first, as Lee and Scholtes (2014) require
  stationary data. Trees do not extrapolate: in our simulations, on a series with a trend
  or a random walk with drift, without a `Difference` or `LastScale` transform, with a
  holdout of half the series (`n` = 240) 95 % intervals covered 0.62 to 0.81 at 1 to 12
  steps, and 0.46 to 0.56 at 24 steps (a random walk, `n` = 400, holdouts 63 and 183);
  shorter holdouts covered more, and coverage fell as the holdout grew. With
  `Difference(1)` or `LastScale(12)` at the half-series holdout they covered 0.94 to 0.95
  at one step and 0.89 to 0.96 at 12. A level shift in the holdout is not followed: in our
  simulations, without a transform, it reduced 80 % coverage to 0.57 to 0.69 and 95 %
  coverage to 0.88 to 0.93 at 3 and 12 steps. A transform's state is fitted on all rows
  while the head model was trained under the state of the earlier rows; the errors include
  that.
- At long horizons coverage falls short for persistent series. In our simulations with
  fitted models (95 %, `h = 12`), a linear model on a random walk with drift covered 0.80
  to 0.84 at `K` = 40 to 52, 0.86 at 80, 0.82 to 0.85 at 109 and 0.88 at 160 to 172; on
  AR(0.9) the models covered 0.83 to 0.89 at `K` = 40, 0.88 to 0.92 at 80 and 0.92 to 0.94
  at 160. With known parameters, AR(0.5) covered 0.93, 0.94 and 0.95 at those `K`, and
  independent errors showed no shortfall. For a random walk the shortfall matches
  `0.5 (h - 1) / K`, our own fit, up to `K` of about 50, and is about twice that at `K` of
  100 or more, so a larger `holdout` repairs it only slowly (13 points short at `K` = 40,
  7 at `K` = 160 for a linear model); it depends on the persistence of the series. The
  coverage of one fit also varies more (standard deviation 0.11 to 0.12 at `K = 40` for a
  linear model on the random walk against 0.033 for independent errors). There is no
  warning at run time.
- The errors use the realised values of `Exogenous` columns, so for covariates that are
  not known in advance the intervals are too narrow by the error of forecasting them (see
  [`backtest`](@ref)). The calibration rejects `missing` in every input column of an
  exogenous feature, even for a custom [`ExogenousFeature`](@ref) that handles `missing`
  itself, so it is stricter here than a plain `fit`.
- Panels: one head model fits all series, and each series has its own pool of errors. The
  head trains on rows before the earliest holdout start, so the forecast of a series that
  ends later comes from a model that has not seen its last rows, and it moves when a
  series with an earlier end is added. A series that ended long ago pulls the cutoff back
  for every series: leave out the series that ends earliest (under `Direct` the refusal
  names it) or lower `holdout`; trimming the later series does not help. A fold of a
  [`backtest`](@ref) that drops a series too short to calibrate trains on fewer series.
  Coverage is correlated across series. In our simulations, with the common cutoff, coverage
  by series was within about 1 point of the aligned case when the series ends differed by
  up to 24 steps with `holdout` 60 and 120 (trees); larger spreads were not tested.
- `show` of the fitted forecaster and `SeriesState.n_train` report the history length,
  not the rows the head model was fitted on.
- An error scale that depends on the season gives uneven coverage by month, though the
  average is near `L`: in our simulations 95 % coverage was between 0.89 and 0.995 by
  calendar month while the average was 0.95 (80 %: 0.68 to 0.94). Intervals of sums over
  steps, such as annual totals, are the least reliable use and need `K` well above
  `need(L)`: the 12-step sums from the error paths covered about 0.90 at the 95 % level
  for a short-memory series and for AR(0.9) at `K` = 109 (0.84 for a linear model on a
  random walk, 0.56 to 0.60 for trees), against 0.50 to 0.83 for sums that treat the
  errors as independent. The lower bound can fall below zero for positive data.
- [`crps`](@ref) on the `K` atoms is the CRPS of the crisp predictive distribution. Its
  plug-in form is biased upward by a factor of about `(K + 1) / K` (1.2, 1.1 and 1.025 at
  `K` = 5, 10 and 40), so compare different `K` with [`fair_crps`](@ref).
- [`tune`](@ref) chooses candidates on rows that include the holdout, so the chosen
  forecaster is no longer provably calibrated (Vovk et al. 2020, Algorithm 3).

# Example
```julia
using MachineLearningForecast, Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor
dates = collect(Date(2010, 1, 1):Month(1):Date(2019, 12, 1))
df = (ds=dates, y=[10 + 3 * sin(2pi * i / 12) + sin(i^2) for i in eachindex(dates)])

fc = Forecaster(DecisionTreeRegressor(max_depth=4);
                features=FeatureSet(Lag(1), Lag(12)), freq=Month(1),
                intervals=SplitConformal(holdout=60))
fitted = fit(fc, df)                       # the model is fitted without the last 60 rows
forecast(fitted, 12; levels=(80, 95))      # y_hat, lo_80, hi_80, lo_95, hi_95
forecast_samples(fitted, 12)               # 49 error paths of 12 steps each
backtest(fc, df; horizon=12, initial=84, step=12, levels=(95,),
         metrics=(crps, Coverage(95)))
```
"""
struct SplitConformal <: HoldoutIntervals
    holdout::Int
    function SplitConformal(; holdout=nothing)
        holdout === nothing && throw(ArgumentError(
            "SplitConformal needs holdout, the number of last rows of each series " *
            "that measure forecast errors. It has no default. Pass e.g. " *
            "SplitConformal(holdout=60), which is enough for a 95 % interval up to " *
            "12 steps ahead (it needs holdout >= 50 there)."))
        fix = "Pass the number of last rows that measure errors, e.g. " *
              "SplitConformal(holdout=60)."
        _whole(holdout, "SplitConformal holdout", fix)
        holdout >= 9 || throw(ArgumentError(
            "SplitConformal holdout must be a whole number >= 9 (the last rows of " *
            "each series that measure forecast errors; 9 errors give an 80 % " *
            "interval at one step), got $holdout. Pass e.g. SplitConformal(holdout=60)."))
        return new(Int(holdout))
    end
end

SplitConformal(x) = throw(ArgumentError(
    "SplitConformal takes the keyword holdout, got the positional argument " *
    "$(repr(x)). Pass e.g. SplitConformal(holdout=60)."))

Base.show(io::IO, iv::SplitConformal) =
    print(io, "SplitConformal(holdout=", iv.holdout, ")")

# Floats give 2 / (1 - 0.8) = 10.000000000000002.
function _need_errors(L::Float64)
    Lr = round(Int, L * 10_000)
    return cld(2_000_000, max(1_000_000 - Lr, 1)) - 1
end

# Floor, so the printed level is always supported.
function _max_level_text(K::Integer)
    q = (10_000 * (K - 1)) ÷ (K + 1)
    return "$(q ÷ 100).$(lpad(q % 100, 2, '0'))"
end

_depth(strategy, c::Integer) = min(horizon_limit(strategy), c - 8)
_depth(strategy, features, c::Integer) = min(horizon_limit(strategy, features), c - 8)

_level_text(L::Float64) = isinteger(L) ? string(Int(L)) : string(L)

# Levels nothing or empty get the depth rule only.
function _support_message(c::Int, h::Int, depth::Int, levels, who::AbstractString,
                          name::AbstractString="SplitConformal(holdout=$c)")
    K = c - h + 1
    back = who == "backtest horizon"
    if h > depth
        n = "$depth step$(depth == 1 ? "" : "s")"
        steps = back ? "Use horizon <= $depth" : "Forecast at most $n"
        return "$who $h needs at least 9 calibration errors per step, but " *
               "intervals=$name gives $(max(K, 0)) at that " *
               "horizon (the origins that have $h actuals). $steps, or fit with " *
               "holdout >= $(h + 8)."
    end
    (levels === nothing || isempty(levels)) && return nothing
    L = maximum(levels)
    need = _need_errors(L)
    K >= need && return nothing
    top = _max_level_text(K)
    max_h = c - need + 1
    n = "$max_h step$(max_h == 1 ? "" : "s")"
    steps = max_h < 1 ? "" : back ? "use horizon <= $max_h, " : "forecast at most $n, "
    return "levels=($(_level_text(L)),) needs at least $need calibration errors per " *
           "step, but intervals=$name gives $K at $who $h " *
           "(the origins that have $h actual$(h == 1 ? "" : "s")), which supports " *
           "central levels up to $top. Pass levels <= $top, $(steps)or fit with " *
           "holdout >= $(need + h - 1)."
end

# Bounds the history copies that one call holds.
const _CALIBRATION_STATES = 4096

function _check_rows(iv::HoldoutIntervals, fc::Forecaster{M,S,Nothing},
                     groups) where {M,S}
    c, mh = iv.holdout, minhistory(fc)
    n = nrows(only(groups)[2])
    n ≥ c + mh + 1 && return nothing
    low = n - mh - 1
    lower = low ≥ 9 ? " or lower holdout to $low or less" : ""
    hist = iszero(dropped_rows(fc.transform)) ? "history " : ""
    throw(ArgumentError(
        "the data has $n rows. intervals=$iv holds out the last $c rows to measure " *
        "errors and leaves $(max(n - c, 0)) to train the calibration model, but " *
        "$(_history_who(fc)) more than $mh $(hist)row$(mh == 1 ? "" : "s"). " *
        "Provide at least " *
        "$(c + mh + 1) rows$lower."))
end

# Series with n <= mh are the point fit's to skip.
function _check_rows(iv::HoldoutIntervals, fc::Forecaster{M,S,Symbol},
                     groups) where {M,S}
    c, mh = iv.holdout, minhistory(fc)
    short = [(id, nrows(sub)) for (id, sub, _) in groups if mh < nrows(sub) < c + mh + 1]
    isempty(short) && return nothing
    k = length(short)
    names = join((string(fc.id, "=", repr(id), " (", n, " rows)")
                  for (id, n) in first(short, 5)), ", ")
    low = minimum(last, short) - mh - 1
    fix = low ≥ 9 ? "Provide longer series, leave these series out, or lower holdout " *
                    "to $low or less." : "Provide longer series or leave these series out."
    throw(ArgumentError(
        "$k series $(k == 1 ? "is" : "are") too short for intervals=$iv, which holds " *
        "out the last $c rows of each series to measure errors and needs at least " *
        "$(c + mh + 1) rows per series: $names$(k > 5 ? ", ..." : ""). $fix"))
end

function _hist_text(fc)
    mh, d = minhistory(fc), dropped_rows(fc.transform)
    rows(k, what) = "$k $what row$(k == 1 ? "" : "s")"
    return iszero(d) ? "the feature set's $(rows(mh, "history"))" :
           "the feature set's $(rows(mh - d, "history")) and the transform's " *
           rows(d, "dropped")
end

# The earliest holdout start, and the rows before it.
function _cutoff_rows(c, usable)
    cutoff = minimum(p.t[length(p.t) - c + 1] for p in usable)
    return cutoff, [searchsortedfirst(p.t, cutoff) - 1 for p in usable]
end

_check_head(iv, fc, ::Recursive, usable, rs, cutoff) = nothing
function _check_head(iv::HoldoutIntervals, fc::Forecaster{M,S,Nothing}, s::Direct,
                     usable, rs, cutoff) where {M,S}
    c, mh, D = iv.holdout, minhistory(fc), s.max_horizon
    r = only(rs)
    r - mh ≥ D && return nothing
    n = length(only(usable).t)
    low = n - mh - D
    lower = low ≥ 9 ? "Lower holdout to $low or less, use" : "Use"
    throw(ArgumentError(
        "intervals=$iv leaves $r of the $n rows to train the calibration model, " *
        "$(r - mh) after $(_hist_text(fc)), but $s needs $D. " *
        "$lower Direct($(r - mh)) or a shorter max_horizon, or provide at least " *
        "$(c + mh + D) rows."))
end

function _check_head(iv::HoldoutIntervals, fc::Forecaster{M,S,Symbol}, s::Direct,
                     usable, rs, cutoff) where {M,S}
    c, mh, D = iv.holdout, minhistory(fc), s.max_horizon
    r = maximum(rs)
    r - mh ≥ D && return nothing
    low = c - D + r - mh
    lower = low ≥ 9 ? "Lower holdout to $low or less, use" : "Use"
    setter = usable[findfirst(p -> p.t[length(p.t) - c + 1] == cutoff, usable)]
    throw(ArgumentError(
        "intervals=$iv trains the calibration model on rows before $cutoff, the " *
        "earliest holdout start (series $(fc.id)=$(repr(setter.id))). That leaves $r " *
        "rows in the series with the most rows before it, $(r - mh) after " *
        "$(_hist_text(fc)), but $s needs $D. $lower Direct($(r - mh)) or a shorter " *
        "max_horizon, or provide " *
        "$(D - r + mh) more rows before $cutoff in that series."))
end

_head_rows(::Forecaster{M,S,Nothing}, n, cutoff) where {M,S} = "the first $n rows"
_head_rows(::Forecaster{M,S,Symbol}, n, cutoff) where {M,S} = "the $n rows before $cutoff"

_published_states(usable, step0s) =
    SeriesState[_series_state(p, s0) for (p, s0) in zip(usable, step0s)]

function _nonfinite_error(fc, p, o, j, v)
    who = fc.id === nothing ? "" : "series $(fc.id)=$(repr(p.id)): "
    return ArgumentError(
        "$(who)the calibration forecast from origin $(p.t[o]) (row $(p.rows[o])) is $v " *
        "at step $j. A non-finite forecast cannot give an interval. Check the " *
        "model's hyperparameters and the training data; a smaller holdout " *
        "calibrates fewer steps.")
end

# End-aligned at row o: a prefix may drop other rows.
function _past_slice(fc, p, o, n)
    isempty(p.past) && return Dict{Symbol,Vector{Float64}}()
    dz = length(p.yraw) - length(p.z)
    o - n < dz && throw(ArgumentError(
        "transform=$(fc.transform) drops $(o - n) rows of this prefix but the whole " *
        "series drops $dz, so the covariate history of this origin would start " *
        "before its first stored value. Use a transform that drops the same rows " *
        "from every prefix, or remove the lagged covariate features."))
    return Dict{Symbol,Vector{Float64}}(
        c => v[(o - dz - n + 1):(o - dz)] for (c, v) in p.past)
end

# A fit on rows 1..o would get this state.
function _pseudo_state(iv, fc, p, o, step0)
    yp = p.yraw[1:o]
    try
        _, z, state = _transform_table(fc, NamedTuple{(fc.target,)}((yp,)), yp)
        past = _past_slice(fc, p, o, length(z))
        return SeriesState(p.id, yp, p.t[o], p.t[1], o, z, state, step0, past)
    catch err
        err isa ArgumentError || rethrow()
        who = fc.id === nothing ? "" : "series $(fc.id)=$(repr(p.id)): "
        throw(ArgumentError("$(who)intervals=$iv, calibrating the origin at row " *
                            "$(p.rows[o]): " * err.msg))
    end
end

# Scans the rows a fit would, as build_training_frame does.
function _scan_exogenous(fc, p, sub, cols)
    mh = minhistory(fc)
    return _in_series(fc, p.id) do
        foreach(c -> _require_input_column(sub, c), cols)
        for c in cols, i in (mh + 1):length(p.t)
            ismissing(sub[c][i]) && throw(ArgumentError(
                "feature column :$c has a missing value at row $(p.rows[i]) " *
                "(time $(p.t[i])). Missing values in exogenous columns are not " *
                "supported; impute or drop them before fitting."))
        end
    end
end

function _exogenous_history(fc, usable, groups)
    cols = unique(exogenous_columns(fc.features))
    isempty(cols) && return nothing
    names = Tuple(cols)
    subs = Dict(g[1] => g[2] for g in groups)
    return map(usable) do p
        sub = subs[p.id]
        _scan_exogenous(fc, p, sub, cols)
        return NamedTuple[NamedTuple{names}(Tuple(sub[c][i] for c in cols))
                          for i in eachindex(p.t)]
    end
end

function _origins_text(::Forecaster{M,S,Nothing}, usable, is, c) where {M,S}
    p = only(usable)
    a, b = (p.rows[_origin_row(c, p, i)] for i in (first(is), last(is)))
    return "at rows $a to $b"
end
_origins_text(::Forecaster{M,S,Symbol}, usable, is, c) where {M,S} =
    "$(first(is)) to $(last(is)) of the $c in each series (origin 1 is the last " *
    "row before its holdout)"

# The row of series p's i-th calibration origin.
_origin_row(c, p, i) = length(p.t) - c + i - 1

# Origin-major: the first non-finite is chunk-independent.
function _calibrate_chunk!(E, iv, fc, head, usable, step0s, exog, is, depth)
    c = iv.holdout
    states = SeriesState[]
    hs = Int[]
    exog_rows = exog === nothing ? nothing : Vector{NamedTuple}[]
    for i in is, (k, p) in enumerate(usable)
        o = _origin_row(c, p, i)
        push!(states, _pseudo_state(iv, fc, p, o, step0s[k]))
        push!(hs, min(c - i + 1, depth))
        exog === nothing || push!(exog_rows, exog[k][(o + 1):(o + hs[end])])
    end
    grids = _grids(states, fc.freq, hs)
    preds = try
        _forecast_states(head, states, hs, grids, exog_rows)
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("intervals=$iv, calibrating origins " *
                            _origins_text(fc, usable, is, c) * ": " * err.msg))
    end
    m = 0
    for i in is, (k, p) in enumerate(usable)
        m += 1
        o = _origin_row(c, p, i)
        for j in 1:hs[m]
            v = preds[m][j]
            isfinite(v) || throw(_nonfinite_error(fc, p, o, j, v))
            E[k][i, j] = p.yraw[o + j] - v
        end
    end
    return nothing
end

# One place for the head rule: fit, folds and tune.
function _head_cutoff(iv::HoldoutIntervals, fc::Forecaster, usable)
    cutoff, rs = _cutoff_rows(iv.holdout, usable)
    _check_head(iv, fc, fc.strategy, usable, rs, cutoff)
    _check_phase_rows(iv, fc, usable, rs, cutoff)
    return cutoff, rs
end

# The head rule's prefix of each usable series.
function _head_groups(fc, groups, usable, rs)
    mh = minhistory(fc)
    rmap = Dict(p.id => r for (p, r) in zip(usable, rs))
    return [(id, row_subset(sub, 1:rmap[id]), rows[1:rmap[id]])
            for (id, sub, rows) in groups if get(rmap, id, 0) > mh]
end

function _in_head(f, iv, fc, n, cutoff)
    try
        return f()
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("intervals=$iv, fitting the calibration model on " *
                            _head_rows(fc, n, cutoff) * ": " * err.msg))
    end
end

# Fit's row and transform checks, without a model fit.
function _check_calibratable(iv::HoldoutIntervals, fc::Forecaster, tbl)
    groups = _series_groups(fc, tbl)
    _check_rows(iv, fc, groups)
    usable, _ = _prepare_all(fc, groups)
    cols = unique(exogenous_columns(fc.features))
    subs = Dict(g[1] => g[2] for g in groups)
    foreach(p -> _scan_exogenous(fc, p, subs[p.id], cols), usable)
    cutoff, rs = _head_cutoff(iv, fc, usable)
    _scales(iv, fc, usable, rs)
    head_groups = _head_groups(fc, groups, usable, rs)
    _in_head(iv, fc, sum(g -> nrows(g[2]), head_groups), cutoff) do
        _prepare_all(fc, head_groups)
    end
    for i in 1:iv.holdout, p in usable
        _pseudo_state(iv, fc, p, _origin_row(iv.holdout, p, i), 0)
    end
    return nothing
end

# The head model and what the calibration origins need.
function _fit_head(iv::HoldoutIntervals, fc::Forecaster, groups)
    _check_rows(iv, fc, groups)
    usable, short = _prepare_all(fc, groups)
    _warn_short(fc, short)
    exog = _exogenous_history(fc, usable, groups)
    cutoff, rs = _head_cutoff(iv, fc, usable)
    scales = _scales(iv, fc, usable, rs)
    head_groups = _head_groups(fc, groups, usable, rs)
    head_tbl = _vcat_frames([g[2] for g in head_groups])
    head_base = reduce(vcat, [g[3] for g in head_groups])
    head = _in_head(iv, fc, nrows(head_tbl), cutoff) do
        _fit_point(fc, head_tbl, head_base)
    end
    step0s = [_step0(fc, p.tz, head.origin) for p in usable]
    return head, usable, step0s, exog, scales
end

"""
    _calibrate(iv, fc, groups; chunk) -> (head, triangles, states)

Fit the head model on the rows before the common cutoff and measure its errors at the
last `iv.holdout` origins of every series. `triangles[k]` is a `holdout x depth` matrix,
row `i` the origin `i` rows into the holdout and column `j` step `j`; entries without an
actual stay `NaN`. `states` are the full-history states the head forecasts from.
`chunk` is the number of origins per `_forecast_states` call.
"""
function _calibrate(iv::HoldoutIntervals, fc::Forecaster, groups;
                    chunk::Integer=max(1, _CALIBRATION_STATES ÷ length(groups)))
    c = iv.holdout
    head, usable, step0s, exog, scales = _fit_head(iv, fc, groups)
    depth = _depth(fc.strategy, fc.features, c)
    E = [fill(NaN, c, depth) for _ in usable]
    for lo in 1:chunk:c
        is = lo:min(lo + chunk - 1, c)
        _calibrate_chunk!(E, iv, fc, head, usable, step0s, exog, is, depth)
    end
    return head, _scaled(iv, E, usable, scales), _published_states(usable, step0s)
end

_check_pairing(model, features, strategy, transform, ::HoldoutIntervals) = nothing
_require_intervals(::HoldoutIntervals, who) = nothing

# SplitConformal uses its errors as they are.
_scales(::SplitConformal, fc, usable, rs) = nothing
_scaled(::SplitConformal, E, usable, scales) = E
_check_phase_rows(::SplitConformal, fc, usable, rs, cutoff) = nothing
_check_fold_phase(::SplitConformal, fc, r, o, t_all) = nothing

# The head publishes: no final fit on all rows.
function _fit_spec(iv::HoldoutIntervals, fc, tbl, base)
    head, E, states = _calibrate(iv, fc, _series_groups(fc, tbl, base))
    return FittedForecaster(fc, head.models, states, head.feature_names, E, head.origin)
end

# A fold needs the published head, not the triangle.
function _fit_fold(iv::HoldoutIntervals, fc, tbl, base)
    head, usable, step0s, _ = _fit_head(iv, fc, _series_groups(fc, tbl, base))
    return FittedForecaster(fc, head.models, _published_states(usable, step0s),
                            head.feature_names, Matrix{Float64}[], head.origin)
end

function _sample_matrices(iv::HoldoutIntervals, f::FittedForecaster, preds)
    E = getfield(f, :calibration)
    hmax = max(1, maximum(length, preds))
    depth = _depth(f.spec.strategy, f.spec.features, iv.holdout)
    hmax > depth && throw(ArgumentError(
        _support_message(iv.holdout, hmax, depth, nothing, "forecast horizon", string(iv))))
    K = iv.holdout - hmax + 1
    return Matrix{Float64}[preds[k] .+ transpose(E[k][1:K, 1:length(preds[k])])
                           for k in eachindex(preds)]
end

_strategy(f::FittedForecaster) = f.spec.strategy
_strategy(fc::Forecaster) = fc.strategy
_features(f::FittedForecaster) = f.spec.features
_features(fc::Forecaster) = fc.features

# A new history leaves the errors on the old rows.
_check_history(iv::HoldoutIntervals, f) = throw(ArgumentError(
    "intervals=$iv cannot be used with `with_history`: its errors measure the head " *
    "model on the holdout of the data it was fitted on, which a new history does not " *
    "change. Refit with `fit(f.spec, data)`."))

# Direct's own horizon check goes first, so its text stands.
function _check_support(iv::HoldoutIntervals, f, lv, h, who)
    _check_horizon(f, h)
    depth = _depth(_strategy(f), _features(f), iv.holdout)
    msg = _support_message(iv.holdout, h, depth, lv, who, string(iv))
    msg === nothing || throw(ArgumentError(msg))
    return nothing
end

const _MOVE_FOLD = "Move the first fold later (raise initial, or reduce windows, step " *
                   "or horizon)"

_fold_extra(::Recursive) = 1
_fold_extra(s::Direct) = s.max_horizon
_fold_who(::Recursive, c, mh) = ("", " to fit and calibrate")
_fold_who(s::Direct, c, mh) = (" with $s", " ($c + $mh + $(s.max_horizon))")
_fold_use(::Recursive, c, mh, o) = ""
_fold_use(::Direct, c, mh, o) = o - c - mh >= 1 ? " use Direct($(o - c - mh))," : ""

# Fold 1 is the smallest, so it fails first.
function _check_fold_rows(iv::HoldoutIntervals, fc::Forecaster{M,S,Nothing}, origins,
                          t_all) where {M,S}
    c, mh, st = iv.holdout, minhistory(fc), fc.strategy
    o = Int(first(origins))
    need = c + mh + _fold_extra(st)
    o >= need && return _check_fold_phase(iv, fc, o - c, o, t_all)
    with, detail = _fold_who(st, c, mh)
    low = o - mh - _fold_extra(st)
    lower = low >= 9 ? " lower holdout to $low or less," : ""
    throw(ArgumentError(
        "backtest fold 1 (origin $(t_all[o])): intervals=$iv$with needs at least " *
        "$need training rows$detail, but the fold trains on $o. $_MOVE_FOLD,$lower" *
        "$(_fold_use(st, c, mh, o)) or provide more data."))
end

# Series with n <= mh are the point fit's to skip.
function _fold_train_rows(iv::HoldoutIntervals, fc::Forecaster{M,S,Symbol}, groups, cut,
                          train_rows, k, origin) where {M,S}
    c, mh = iv.holdout, minhistory(fc)
    need = c + mh + 1
    ns = [haskey(cut, key) ? searchsortedlast(sub[fc.time], cut[key]) : 0
          for (key, sub, _) in groups]
    short = [(g[1], n) for (g, n) in zip(groups, ns) if mh < n < need]
    kept = train_rows
    if !isempty(short)
        any(>=(need), ns) || throw(_no_calibratable(iv, mh, maximum(ns), need, k, origin))
        drop = Set{Int}(i for (g, n) in zip(groups, ns) if mh < n < need for i in g[3])
        kept = filter(i -> i ∉ drop, train_rows)
        _warn_left_out(fc, iv, short, need, k, origin)
    end
    usable = [(id=g[1], t=view(g[2][fc.time], 1:n))
              for (g, n) in zip(groups, ns) if n >= need]
    isempty(usable) && return kept
    _in_fold(() -> _head_cutoff(iv, fc, usable), k, origin)
    return kept
end

function _no_calibratable(iv, mh, longest, need, k, origin)
    low = longest - mh - 1
    lower = low >= 9 ? " lower holdout to $low or less," : ""
    return ArgumentError(
        "backtest $(_fold_at(k, origin)): intervals=$iv needs at least $need rows in " *
        "a series up to the fold's cut, but the longest has $longest. " *
        "$_MOVE_FOLD,$lower or provide longer series.")
end

function _warn_left_out(fc, iv, short, need, k, origin)
    names = join((string(fc.id, "=", repr(id), " (", n, " rows)")
                  for (id, n) in first(short, 5)), ", ")
    @warn "backtest $(_fold_at(k, origin)): leaving out $(length(short)) series with " *
          "fewer than $need rows up to the fold's cut, the minimum to calibrate with " *
          "intervals=$iv; the fold trains on the other series: " *
          "$names$(length(short) > 5 ? ", …" : "")"
    return nothing
end

"""
    SeasonalConformal(; holdout, period)

Interval method for any model whose error scale depends on the season: the value of the
`intervals` field of a [`Forecaster`](@ref). It is [`SplitConformal`](@ref) with the
holdout errors divided by a scale for each position in the season. Neither keyword has a
default. `holdout` is as for `SplitConformal`, `period` is the season length in steps of
`freq` (7 for daily data with a weekly season, 12 for monthly data).

# What it does

The head model, the holdout and the error triangle are those of `SplitConformal`: the
model trains on the rows before the holdout and forecasts from every origin in the
holdout. On top of this, for each series:

1. The scale of phase `p` is `s_p`, the mean of `|y[t] - y[t - period]|` over the rows `t`
   of that phase among the rows before the holdout (a panel: before the common cutoff).
   The phase of row `t` is `mod1(t, period)`, counted from the first row of the series.
   The scale is read from the original `y`, whatever the `transform`.
2. Each holdout error is divided by the scale of the phase of the row it forecasts.
3. At each step, all `K` standardised errors give the quantiles (type 6, as for
   `SplitConformal`), and the interval is `y_hat` plus the quantile times the scale of the
   phase of the row being forecast.

So an interval is wider in a phase where the series moves more. `forecast_samples(f, h)`
returns the same error paths as `SplitConformal`, each rescaled to the phase of its step;
`forecast(f, h; levels)` reads their type 6 quantiles, so intervals and samples agree.
There is no resampling and no rng. `period = 1` has one phase and equals `SplitConformal`
exactly, also for a constant series. `forecast`, `forecast_samples`, [`backtest`](@ref)
and [`tune`](@ref) work as for `SplitConformal`, with the same rules for horizons and
levels; each fold of a backtest measures its own scales from its own rows.

# Setting `holdout` and `period`

Choose `holdout` by the table of [`SplitConformal`](@ref). The scales need at least 20
seasonal differences in every phase among the rows before the holdout, so at least
`21 * period` rows: 147 for `period = 7`, 252 for 12, 504 for 24. A series needs
`holdout + 21 * period` rows (`period > 1`). Fewer rows are refused with a message that
names the numbers and `SplitConformal`. Monthly series seldom qualify. The rule of 20 is
ours: it guards efficiency, not coverage (see below).

# What the method promises

The method has no coverage guarantee, in the words of [`SplitConformal`](@ref). The
intervals are empirical prediction intervals. Their coverage is about `L` in each phase
when the standardised errors are exchangeable across origins and the forecast's own
standardised error belongs to them. Time series are in general not exchangeable, and
`SplitConformal`'s limits all apply. Dividing errors by a scale fitted on a separate part
of the data is the scaled score of Lei et al. (2018, Sec. 5.2), whose spread is fitted on
a split that the scores do not use, as here. That the mean absolute seasonal difference is
the scale, the signed type 6 read of the standardised errors, the count rule of 20 and
the refusal of a zero scale are our own.

# What we measured

In our simulations (known generating processes, `DecisionTreeRegressor` and EvoTrees,
`Recursive` and `Direct`; no real-data check):

- With an error scale that depends on the weekday (`period = 7`, 80 %): the spread of the
  coverage between the best and the worst weekday fell from 0.42 for `SplitConformal` to
  0.02, and at 95 % from 0.20 to 0.01; the mean interval score was 0.89 and 0.76 times
  that of `SplitConformal`. At `period = 12` with 20 differences per phase the spread fell
  from 0.32–0.38 to 0.03–0.08 at 80 %; the interval score was 0.82 to 1.01 times
  that of `SplitConformal` (a smooth scale profile 0.91 to 0.95, a one-phase spike 0.82 to
  1.01 depending on level and horizon). Mean coverage was within 0.007 of `L` in those
  cells.
- Where the errors are the same in every phase it costs interval score, because the scales
  are noisy: up to 4 % at `period = 7` (95 %), and at `period = 12` up to 9 % with 20
  differences per phase, up to 19 % with 10 and up to 39 % with 5. This is why fewer than
  20 are refused.
- Under [`Difference`](@ref)`(1)` with an error scale that depends on the weekday, and
  under [`LastScale`](@ref) with a scale proportional to the level (`Recursive`,
  `period = 7`, 80 %), the spread still fell, from 0.21 to 0.05 and from 0.20 to 0.07.
  With `LastScale` and a constant error scale, where the unevenness comes from the
  transform, it did not (0.33 against 0.35). No other transform was tried.

# Limits

- A drift in the seasonal differences, such as a random-walk level, enters every phase
  alike, flattens the ratio of the scales and shrinks the gain (spread 0.11 to 0.14
  against 0.29 to 0.32 for `SplitConformal` in our runs). One outlier among the rows
  before the holdout inflates the scale of its phase for good.
- It repairs an error scale that follows the season. A bias of the model by phase with an
  even noise is not repaired: the intervals then look like those of `SplitConformal`.
- A phase with a zero scale (a closed day, every value equal) is refused, naming the
  phase; so is a scale below `1e-9` times the largest. A nearly constant phase (an
  intermittent series with 90 % zeros) ran, and its 95 % intervals scored worse than
  those of `SplitConformal` (1.09). Use `SplitConformal` there.
- `MeanScale`, `Deseasonalize`, `LogRatio` and chains of transforms were not tried. The
  scales are on the original `y`, like the errors.
- Panels: each series has its own scales from its own rows before the common cutoff. A
  series with fewer rows than the rule needs refuses the whole fit, and the message names
  it; leave that series out or use `SplitConformal`. Panels were not simulated.
- Coverage of whole paths and of sums over steps is not claimed. `with_history` is
  refused, as for `SplitConformal`.

# Example
```julia
using MachineLearningForecast, Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor
dates = collect(Date(2021, 1, 1):Day(1):Date(2022, 12, 31))        # 730 days
df = (ds=dates, y=[20 + 3 * sin(2pi * i / 7) +
                   (mod(i, 7) == 0 ? 3.0 : 0.5) * sin(i^2) for i in eachindex(dates)])

fc = Forecaster(DecisionTreeRegressor(max_depth=4);
                features=FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek)), freq=Day(1),
                intervals=SeasonalConformal(holdout=100, period=7))
fitted = fit(fc, df)                       # 630 rows before the holdout, at least 147
forecast(fitted, 7; levels=(80, 95))       # wider on the noisy weekday
forecast_samples(fitted, 7)                # 94 rescaled error paths of 7 steps
```
"""
struct SeasonalConformal <: HoldoutIntervals
    holdout::Int
    period::Int
    function SeasonalConformal(; holdout=nothing, period=nothing)
        eg = "SeasonalConformal(holdout=140, period=7)"
        (holdout === nothing || period === nothing) && throw(ArgumentError(
            "SeasonalConformal needs holdout, the number of last rows of each series " *
            "that measure forecast errors, and period, the season length in steps of " *
            "freq. Neither has a default. Pass e.g. $eg."))
        fix = "Pass e.g. $eg."
        _whole(holdout, "SeasonalConformal holdout", fix)
        _whole(period, "SeasonalConformal period", fix)
        holdout >= 9 || throw(ArgumentError(
            "SeasonalConformal holdout must be a whole number >= 9 (the last rows of " *
            "each series that measure forecast errors), got $holdout. $fix"))
        period >= 1 || throw(ArgumentError(
            "SeasonalConformal period must be a whole number >= 1 (the season length " *
            "in steps of freq; 1 for no season, which equals SplitConformal), got " *
            "$period. $fix"))
        return new(Int(holdout), Int(period))
    end
end

SeasonalConformal(x, rest...) = throw(ArgumentError(
    "SeasonalConformal takes the keywords holdout and period, got the positional " *
    "arguments $(join(repr.((x, rest...)), ", ")). " *
    "Pass e.g. SeasonalConformal(holdout=140, period=7)."))

Base.show(io::IO, iv::SeasonalConformal) =
    print(io, "SeasonalConformal(holdout=", iv.holdout, ", period=", iv.period, ")")

# Our rule, from a simulation: 20 differences in every phase.
const _DIFFS_PER_PHASE = 20
_head_need(iv::SeasonalConformal) =
    iv.period == 1 ? 0 : (_DIFFS_PER_PHASE + 1) * iv.period

function _check_phase_rows(iv::SeasonalConformal, fc, usable, rs, cutoff)
    need, c = _head_need(iv), iv.holdout
    sc = "use SplitConformal(holdout=$c), which needs no scale."
    for (p, r) in zip(usable, rs)
        r >= need && continue
        who = fc.id === nothing ? "" : "series $(fc.id)=$(repr(p.id)): "
        if fc.id === nothing
            low = r + c - need
            fix = "Provide at least $(need + c) rows, " *
                  (low >= 9 ? "lower holdout to $low or less, " : "") * "or $sc"
        else
            fix = "Provide more rows before $cutoff in this series, leave this series " *
                  "out, lower holdout, or $sc"
        end
        throw(ArgumentError(
            "$(who)intervals=$iv divides the errors by the mean absolute seasonal " *
            "difference of each phase, which needs $_DIFFS_PER_PHASE differences per " *
            "phase, $need rows before the holdout, but the series has $r. " *
            fix))
    end
    return nothing
end

# Fold 1 is the smallest, so it fails first.
function _check_fold_phase(iv::SeasonalConformal, fc, r, o, t_all)
    need = _head_need(iv)
    r >= need && return nothing
    low = o - need
    lower = low >= 9 ? " lower holdout to $low or less," : ""
    throw(ArgumentError(
        "backtest fold 1 (origin $(t_all[o])): intervals=$iv needs $need rows before " *
        "its holdout ($_DIFFS_PER_PHASE seasonal differences in each of $(iv.period) " *
        "phases), but the fold trains on $o, $r before the holdout. $_MOVE_FOLD,$lower " *
        "or use SplitConformal(holdout=$(iv.holdout)), which needs no scale."))
end

# One scale per phase, from the rows before the holdout only.
function _phase_scales(iv::SeasonalConformal, fc, p, r)
    m = iv.period
    m == 1 && return [1.0]
    s, k = zeros(m), zeros(Int, m)
    for t in (m + 1):r
        q = mod1(t, m)
        s[q] += abs(p.yraw[t] - p.yraw[t - m])
        k[q] += 1
    end
    s ./= k
    top = maximum(s)
    for q in 1:m
        isfinite(s[q]) && s[q] > 1e-9 * top && continue
        who = fc.id === nothing ? "" : "series $(fc.id)=$(repr(p.id)): "
        throw(ArgumentError(
            "$(who)intervals=$iv divides the errors by the mean absolute seasonal " *
            "difference |y[t] - y[t - $m]| of each phase, but phase $q (rows $q, " *
            "$(q + m), $(q + 2m), ... of the series, the first at $(p.t[q])) has " *
            "$(s[q]) against $top in the largest phase, so it cannot be a divisor. A " *
            "constant or nearly constant phase (a closed day, intermittent demand) " *
            "needs SplitConformal(holdout=$(iv.holdout)), which uses no scale."))
    end
    return s
end

_scales(iv::SeasonalConformal, fc, usable, rs) =
    [_phase_scales(iv, fc, p, r) for (p, r) in zip(usable, rs)]

# The forecast always starts at row n, so rescale now.
function _scaled(iv::SeasonalConformal, E, usable, scales)
    c, m = iv.holdout, iv.period
    return map(eachindex(usable)) do k
        p, s, U = usable[k], scales[k], copy(E[k])
        n = length(p.t)
        for j in axes(U, 2), i in 1:c
            U[i, j] = U[i, j] / s[mod1(_origin_row(c, p, i) + j, m)] * s[mod1(n + j, m)]
        end
        return U
    end
end
