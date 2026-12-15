"""
Column names used by `forecast`/`backtest` result tables; the time column may
not shadow them.
"""
const RESERVED_OUTPUT_NAMES = (:origin, :step, :y, :y_hat, :sample, :fold)

"""
    Forecaster(model; features, strategy=Recursive(), freq, target=:y, time=:ds, id=nothing,
               transform=NoTransform(), intervals=nothing, weights=EqualWeights(),
               max_rows=nothing)

Immutable forecasting specification.

- `model`: any MLJ `Deterministic` regressor instance (EvoTrees, DecisionTree,
  XGBoost, linear models, or anything implementing the MLJ model interface),
  or a `Probabilistic` one, whose predicted mean is the forecast. Used as a
  prototype; `fit` never mutates it.
- `features`: a [`FeatureSet`](@ref) describing the design matrix.
- `strategy`: a [`ForecastStrategy`](@ref): [`Recursive`](@ref) (default) or
  [`Direct`](@ref).
- `freq`: the series frequency: a positive `Dates.Period`, e.g. `Day(1)` or `Month(1)`
  (a sum such as `Day(1) + Hour(1)` is not accepted), or a positive
  [`MonthEnd`](@ref)`(k)` for month-end data (the last day of every month, whatever its
  length).
- `target`: name of the target column (default `:y`).
- `time`: name of the time column (default `:ds`), of a type supporting
  `+` with `freq` (`Date`, `DateTime`). With `MonthEnd` the first timestamp of every
  series must be a month end.
- `id`: name of the series-id column for **panel (multi-series) data**, or
  `nothing` (the default) for a single series. When set, `data` is a long-format
  panel: one row per (series, timestamp). Features are materialised *within*
  each series (a lag never reaches across a series boundary) and the rows of
  every series are then pooled to fit **one global model**, so short or noisy
  series borrow strength from the rest. Series may be ragged (different start
  dates, end dates and lengths); each forecasts forward from its own last
  timestamp. `forecast` then returns an id column alongside the timestamps.
- `transform`: a [`TargetTransform`](@ref) applied to each series' target
  before features are built, e.g. [`LastScale`](@ref) or
  `TransformChain(LastScale(12), Deseasonalize(12), LogRatio(12))`. Its state is
  fitted per series on the training history only, and forecasts are mapped
  back to the original scale. The default [`NoTransform`](@ref) leaves the
  target as given.
- `intervals`: `nothing` (the default), or an interval method.
  [`SplitConformal`](@ref)`(holdout=60)` works with any model, features, strategy and
  transform; the forecast then comes from a model fitted without the last `holdout` rows,
  so `y_hat` differs from a forecaster without `intervals`.
  [`SeasonalConformal`](@ref)`(holdout=140, period=7)` is the same with the errors scaled
  by the season. `PoolIntervals` (public, not exported:
  `using MachineLearningForecast: PoolIntervals`) is Conformal Seasonal Pools around the
  seasonal naive forecast. It is accepted only with a [`SeasonalNaive`](@ref) model of the
  same period, exactly `FeatureSet(Lag(period))`, `Recursive()` and no transform;
  [`ConformalSeasonalPool`](@ref) builds that setup.
- `weights`: a [`WeightSpec`](@ref) that weights the training rows: [`EqualWeights`](@ref)
  (the default, no weights), [`Recency`](@ref)`(halflife)`, [`EqualPerSeries`](@ref)`()` or
  [`ColumnWeights`](@ref)`(:w)`. Any other spec needs a model that declares
  `MLJModelInterface.supports_weights` (for example `EvoTreeRegressor`), and is refused
  otherwise. With an interval method the weights shape the point model only (with
  [`SplitConformal`](@ref), the model fitted without the holdout); the interval's errors
  stay unweighted. `weights` is tunable.
- `max_rows`: `nothing` (the default, every row) or a whole number `>= 1`: each model
  trains on the last `max_rows` pairs of each series only, a hard window on the training
  rows (a series with fewer uses all of them). It is applied after the features were
  built from the whole history and, under [`Direct`](@ref), after the shift, so every
  horizon model keeps the pairs whose target is among the last `max_rows` rows of the
  series. The target transform's state, the lags and rolling windows, the step counter
  and `n_train` still describe the whole history. Weights are computed over the kept
  rows. With [`SplitConformal`](@ref) the cap shapes the model fitted without the
  holdout, so "the last rows" are the rows before the holdout; [`with_history`](@ref)
  trains nothing and ignores it, and [`SeasonalNaive`](@ref) ignores it too. Under
  [`backtest`](@ref) every fold refits, so each fold caps its own prefix. `max_rows` is
  tunable; for a gradual alternative see [`Recency`](@ref).

Fit with [`fit`](@ref), which returns a [`FittedForecaster`](@ref); the spec
itself is never mutated.

# Example
```julia
using MachineLearningForecast, Dates
fc = Forecaster(model;
                features=FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek)),
                strategy=Recursive(), freq=Day(1), target=:y, time=:ds)

# a panel of many series, fitted as one global model
panel = Forecaster(model;
                   features=FeatureSet(Lag(1), Lag(7)),
                   strategy=Recursive(), freq=Day(1),
                   target=:y, time=:ds, id=:unique_id)

# train each model on the last 730 rows of every series only
capped = Forecaster(model; features=FeatureSet(Lag(1), Lag(7)), freq=Day(1),
                    max_rows=730)

# choose the cap by backtesting
tune(capped, df; grid=(max_rows=[nothing, 365, 730],), horizon=14, initial=730)
```
"""
struct Forecaster{M,S<:ForecastStrategy,I<:Union{Nothing,Symbol},X<:TargetTransform,U,
                  W<:WeightSpec}
    model::M
    features::FeatureSet
    strategy::S
    freq::Frequency
    target::Symbol
    time::Symbol
    id::I
    transform::X
    intervals::U
    weights::W
    max_rows::Union{Nothing,Int}
    function Forecaster(model; features, strategy::ForecastStrategy=Recursive(), freq,
                        target::Symbol=:y, time::Symbol=:ds,
                        id::Union{Nothing,Symbol}=nothing,
                        transform::TargetTransform=NoTransform(), intervals=nothing,
                        weights=EqualWeights(), max_rows=nothing)
        weights isa WeightSpec || _notspec(weights)
        _check_max_rows(max_rows)
        features isa FeatureSet || throw(ArgumentError(
            "features must be a FeatureSet such as FeatureSet(Lag(1), Lag(7)), got " *
            "$(repr(features)). Wrap the features in FeatureSet(...)."))
        freq isa Frequency || throw(ArgumentError(
            "freq must be a Dates.Period such as Day(1) or Month(1), or MonthEnd(1), got " *
            "$(repr(freq)); a sum such as Day(1) + Hour(1) is not accepted. Pass e.g. " *
            "freq=Day(1) or freq=MonthEnd(1)."))
        _positive(freq) || throw(ArgumentError(
            "freq must be a positive period, got $freq. Pass e.g. freq=Day(1) or " *
            "freq=Month(1)."))
        model isa Type && model <: MLJModelInterface.Model && throw(ArgumentError(
            "model must be an MLJ model instance, got the type $(nameof(model)). Pass " *
            "an instance instead, e.g. $(nameof(model))()."))
        model isa MLJModelInterface.Model || throw(ArgumentError(
            "model must be an MLJ model instance (subtype of MLJModelInterface.Model), " *
            "got $(typeof(model)). Pass e.g. EvoTreeRegressor(), " *
            "DecisionTreeRegressor(), or any other MLJ regressor."))
        model isa Union{MLJModelInterface.Deterministic,
                        MLJModelInterface.Probabilistic} || @warn(
            "model $(typeof(model)) is neither an MLJModelInterface.Deterministic nor " *
            "a Probabilistic regressor; MachineLearningForecast expects point " *
            "predictions or predicted distributions and may fail at predict time.")
        ts = MLJModelInterface.target_scitype(model)
        if !(AbstractVector{MLJModelInterface.Continuous} <: ts)
            @warn "model $(typeof(model)) declares target_scitype $ts, which does " *
                  "not cover AbstractVector{Continuous}; forecasting a continuous " *
                  "target may fail or behave unexpectedly."
        end
        # Every feature table is Continuous; Unknown skips, as in MLJ.
        is = MLJModelInterface.input_scitype(model)
        if is !== MLJModelInterface.Unknown &&
           !(MLJModelInterface.Table{AbstractVector{MLJModelInterface.Continuous}} <: is)
            @warn "model $(typeof(model)) declares input_scitype $is, which does not " *
                  "cover a table of Continuous columns, the only input " *
                  "MachineLearningForecast passes; fitting may fail. Use a regressor " *
                  "that accepts Continuous features."
        end
        target == time && throw(ArgumentError(
            "target and time must be different columns, both were :$target. Pass the " *
            "names of your target and time columns, e.g. target=:y, time=:ds."))
        # A target-named feature is a silent, total leak.
        outs = outputnames(features)
        target in outs && throw(ArgumentError(
            "the feature set produces a column named :$target, which is the target " *
            "column. That would feed the target into its own design matrix (a total " *
            "leak: every backtest would score near-perfectly). Rename the exogenous/" *
            "custom column, or use a lag of the target, e.g. Lag(1)."))
        time in outs && throw(ArgumentError(
            "the feature set produces a column named :$time, which is the time " *
            "column. Timestamps cannot be used as a numeric feature directly: use " *
            "Calendar(...) or Fourier(...) for time-based features."))
        # forecast and backtest results use these column names.
        if time in RESERVED_OUTPUT_NAMES
            throw(ArgumentError(
                "time=:$time collides with a column name reserved by forecast()/" *
                "backtest() results " *
                "($(join(":" .* string.(RESERVED_OUTPUT_NAMES), ", "))). " *
                "Rename the time column in your data."))
        end
        if id !== nothing
            id == target && throw(ArgumentError(
                "id and target must be different columns, both were :$id. Pass the " *
                "name of your series-id column, e.g. id=:unique_id."))
            id == time && throw(ArgumentError(
                "id and time must be different columns, both were :$id. Pass the " *
                "name of your series-id column, e.g. id=:unique_id."))
            id in outs && throw(ArgumentError(
                "the feature set produces a column named :$id, which is the series id " *
                "column. Rename the feature's output column, or the id column."))
            id in RESERVED_OUTPUT_NAMES && throw(ArgumentError(
                "id=:$id collides with a column name reserved by forecast()/backtest() " *
                "results ($(join(":" .* string.(RESERVED_OUTPUT_NAMES), ", "))). " *
                "Rename the id column in your data."))
        end
        _check_weights(weights, model, id, target, time)
        _check_pairing(model, features, strategy, transform, intervals)
        return new{typeof(model),typeof(strategy),typeof(id),typeof(transform),
                   typeof(intervals),typeof(weights)}(model, features, strategy, freq,
                                                      target, time, id, transform,
                                                      intervals, weights, max_rows)
    end
end

_check_max_rows(::Nothing) = nothing
function _check_max_rows(max_rows)
    fix = "Pass the number of last training rows to keep, e.g. max_rows=365, or " *
          "nothing for no cap."
    _whole(max_rows, "max_rows", fix)
    max_rows ≥ 1 || throw(ArgumentError(
        "max_rows must be a whole number ≥ 1 or nothing, got $max_rows. $fix"))
    return nothing
end

"""
    minhistory(fc::Forecaster) -> Int

The number of rows a series must have more than for `fc` to train on it: the
feature set's [`minhistory`](@ref MachineLearningForecast.minhistory) plus the
rows the target transform [drops](@ref MachineLearningForecast.dropped_rows).
`fit` skips a panel series with this many rows or fewer, and a `backtest`
`initial` must exceed it.

# Example
```julia
import MachineLearningForecast: minhistory

fc = Forecaster(model; features=FeatureSet(Lag(1)), freq=Day(1),
                transform=TransformChain(Difference(12), LastScale(3)))
minhistory(fc)   # 13: one history row plus the 12 the transform drops
```
"""
minhistory(fc::Forecaster) = minhistory(fc.features) + dropped_rows(fc.transform)

# Both too-short errors say this the same way.
function _needs_clause(fc::Forecaster, what)
    mh, d = minhistory(fc.features), dropped_rows(fc.transform)
    d == 0 && return "the feature set needs $mh history rows before the first usable " *
                     what
    return "the feature set needs $mh history rows and the transform drops $d, so a " *
           "series needs at least $(mh + d + 1) rows"
end

_transform_hint(fc::Forecaster) = iszero(dropped_rows(fc.transform)) ? "" :
                                  " or the transform's lag/window"

_reduce_hint(fc::Forecaster) = "lags/windows" * _transform_hint(fc)

# Backtest texts must say what the transform adds.
function _history_name(fc::Forecaster)
    d = dropped_rows(fc.transform)
    return d == 0 ? "the feature set's minimum history" :
           "the feature set's minimum history plus the $d rows the transform drops"
end

_history_who(fc::Forecaster) = iszero(dropped_rows(fc.transform)) ?
                               "the feature set needs" :
                               "the feature set and transform need"

"""
Fields `reconstruct` (and so `tune`) may override: the model, the features, the
strategy, the transform and the training-set controls `weights` and `max_rows`. The
data-shape fields (`freq`, `target`, `time`, `id`) stay fixed: they describe the data,
not the model. `intervals` stays fixed too: a `SplitConformal` forecaster publishes a
model fitted without its last `holdout` rows, so changing it changes `y_hat`; compare
interval settings with `backtest`.
"""
const TUNABLE_FIELDS = (:model, :features, :strategy, :transform, :weights, :max_rows)

"""
Throw unless every key in `ks` is tunable. A name that is not a field is
unknown; a field outside `TUNABLE_FIELDS` describes the data.
"""
function _check_tunable(ks, lead, noun, subject)
    list(v) = join(":" .* string.(v), ", ")
    unknown = setdiff(ks, fieldnames(Forecaster))
    isempty(unknown) || throw(ArgumentError(
        "$lead unknown $noun$(length(unknown) == 1 ? "" : "s") $(list(unknown)); " *
        "valid $(noun)s are $(list(TUNABLE_FIELDS))."))
    :intervals in ks && throw(ArgumentError(
        "$lead the $noun :intervals, which cannot be tuned: tune ranks candidates by " *
        "the published point forecasts, and a SplitConformal forecaster publishes a " *
        "model fitted without its last holdout rows, so interval settings change " *
        "y_hat. Compare them with backtest(...; metrics=(crps, Coverage(95)))."))
    data = setdiff(ks, TUNABLE_FIELDS)
    isempty(data) || throw(ArgumentError(
        "$subject$(length(data) == 1 ? "" : "s") $(list(data)) " *
        "$(length(data) == 1 ? "describes" : "describe") the data and cannot be " *
        "tuned; tunable $(noun)s are $(list(TUNABLE_FIELDS))."))
    return nothing
end

# Loops fieldnames so a new field is never dropped.
function reconstruct(fc::Forecaster; kwargs...)
    _check_tunable(keys(kwargs), "cannot reconstruct Forecaster with", "field", "field")
    vals = (; (f => get(kwargs, f, getfield(fc, f)) for f in fieldnames(Forecaster))...)
    return Forecaster(vals.model; (f => v for (f, v) in pairs(vals) if f !== :model)...)
end

"Is this a panel (multi-series) specification?"
ispanel(::Forecaster{M,S,Nothing}) where {M,S} = false
ispanel(::Forecaster{M,S,Symbol}) where {M,S} = true

"""
    SeriesState

Everything `forecast` needs about one series: its id (`nothing` for a
single-series forecaster), the training target history that lag and rolling
features are computed from, the first and last training timestamps, and the
number of training rows. `z_history` is the history after the spec's
[`TargetTransform`](@ref), which lag and rolling features and the step index
use, and `transform_state` is what [`untransform`](@ref) needs; without a
transform, `z_history` is `y_history`. `step0` is the context's step index
(`ctx.step`, see [`FeatureContext`](@ref)) of the first `z_history` value, counted from the
forecaster's `origin`: the first (transformed) timestamp of the earliest usable series at
fit time. It is `0` for the series that starts there, and so for a single series after
[`fit`](@ref); after [`with_history`](@ref) it is `0` only for a history whose first
transformed value is at the origin. `n_train` is the length of the history: the rows
given to `fit`, or after [`with_history`](@ref) the rows of the new history, not the rows
the models trained on. With [`SplitConformal`](@ref) the model was fitted on fewer rows,
those before the holdout, and a `max_rows` cap trains the models on the last rows only
(see [`Forecaster`](@ref)); neither changes the history or `n_train`. `past` maps each user
column that a feature reads as a lagged covariate to its observed history, aligned with
`z_history` (the value at index `j` belongs to the row of `z_history[j]`, and the
covariate itself is not transformed); it is empty when no feature does. A
`SeriesState` built by hand with the eight leading arguments has an empty `past`.

Read them off a fitted panel forecaster via `f.series`; for a single-series
forecaster the same values are reachable directly as `f.y_history`, `f.t_last`,
`f.t_start` and `f.n_train`.

# Example
```julia
f = fit(panel_spec, panel)
for st in f.series
    println(st.id, ": ", st.n_train, " rows ending ", st.t_last)
end
```
"""
struct SeriesState
    id::Any
    y_history::Vector{Float64}
    t_last::Any
    t_start::Any
    n_train::Int
    z_history::Vector{Float64}
    transform_state::Any
    step0::Int
    past::Dict{Symbol,Vector{Float64}}
end
SeriesState(id, y_history, t_last, t_start, n_train, z_history, transform_state, step0) =
    SeriesState(id, y_history, t_last, t_start, n_train, z_history, transform_state, step0,
                Dict{Symbol,Vector{Float64}}())

"What fit builds per series: its state and its training rows."
struct SeriesFrame{D<:NamedTuple}
    state::SeriesState
    X::D
    y::Vector{Float64}
    w::Union{Nothing,Vector{Float64}}
end

"""
    TrainedModel{M,R}

One model trained by [`fit`](@ref): `model` is the copy of the spec's model that
was trained, and `fitresult` is what its `MLJModelInterface.fit` returned. Pass
both to MLJ's interface functions to inspect it, e.g.
`MLJModelInterface.fitted_params(t.model, t.fitresult)`.
"""
struct TrainedModel{M<:MLJModelInterface.Model,R}
    model::M
    fitresult::R
end

# The prototype is copied so fit never mutates it.
function _train(prototype::MLJModelInterface.Model, X, y, w=nothing)
    model = deepcopy(prototype)
    warning = MLJModelInterface.clean!(model)
    isempty(warning) || @warn warning
    data = w === nothing ? MLJModelInterface.reformat(model, X, y) :
           MLJModelInterface.reformat(model, X, y, w)
    fitresult, _, _ = MLJModelInterface.fit(model, 0, data...)
    return TrainedModel(model, fitresult)
end

# A comprehension costs ~50 ms of first-call compile.
function _collect(f, xs)
    out = [f(first(xs))]
    for i in 2:length(xs)
        out = _push_widen!(out, f(xs[i]))
    end
    return out
end

function _push_widen!(out, v)
    typeof(v) <: eltype(out) ||
        (out = Vector{Base.promote_typejoin(eltype(out), typeof(v))}(out))
    push!(out, v)
    return out
end

"What every model trains on: the series frames stacked, with their row counts."
struct TrainingFrame{D<:NamedTuple}
    X::D
    y::Vector{Float64}
    w::Union{Nothing,Vector{Float64}}
    lens::Vector{Int}
    anchors::Vector{Anchor}
end

# Recursive pairs are unshifted, so any anchor works.
_anchors(::Recursive, fs) =
    fill!(Vector{Anchor}(undef, length(outputnames(fs))), AtTarget())
_anchors(::Direct, fs) = anchors(fs)

# One series: its frame as is, no copy.
function _training_frame(fc::Forecaster{M,S,Nothing}, frames) where {M,S}
    fr = only(frames)
    return TrainingFrame(fr.X, fr.y, fr.w, [length(fr.y)],
                         _anchors(fc.strategy, fc.features))
end
function _training_frame(fc::Forecaster{M,S,Symbol}, frames) where {M,S}
    return TrainingFrame(_vcat_frames([fr.X for fr in frames]),
                         reduce(vcat, [fr.y for fr in frames]),
                         _stack_weights(frames),
                         _collect(fr -> length(fr.y), frames),
                         _anchors(fc.strategy, fc.features))
end

# Every series has weights or none has.
_stack_weights(frames) = first(frames).w === nothing ? nothing :
                         reduce(vcat, [fr.w for fr in frames])

_cap(::Nothing, c) = c
_cap(m::Int, c) = min(m, c)

# The last pairs (j, j+i-1); nothing means the frame as is.
function _pairs(fc::Forecaster{M,S,Nothing}, lens, i) where {M,S}
    n = only(lens)
    c = max(n - i + 1, 0)
    k = _cap(fc.max_rows, c)
    i == 1 && k == c && return (nothing, nothing, lens)
    return ((c - k + 1):c, (c - k + i):n, [k])
end
function _pairs(fc::Forecaster{M,S,Symbol}, lens, i) where {M,S}
    counts = map(n -> _cap(fc.max_rows, max(n - i + 1, 0)), lens)
    i == 1 && counts == lens && return (nothing, nothing, lens)
    m = sum(counts)
    from, to = Vector{Int}(undef, m), Vector{Int}(undef, m)
    k = o = 0
    for (n, c) in zip(lens, counts)
        c0 = max(n - i + 1, 0)
        for j in (c0 - c + 1):c0
            k += 1
            from[k], to[k] = o + j, o + j + i - 1
        end
        o += n
    end
    return from, to, counts
end

function _design(fc::Forecaster, tf::TrainingFrame, i)
    from, to, counts = _pairs(fc, tf.lens, i)
    w = _model_weights(fc.weights, tf.w, to, counts, _model_label(fc.strategy, i),
                       fc.max_rows)
    (from === nothing || to === nothing) && return (tf.X, tf.y, w)
    cols = Vector{Vector{Float64}}(undef, length(tf.X))
    for c in eachindex(cols)
        cols[c] = values(tf.X)[c][_gather_index(tf.anchors[c], from, to)]
    end
    return NamedTuple{keys(tf.X)}(Tuple(cols)), tf.y[to], w
end

_check_training(fc::Forecaster, ::Recursive, frames) = nothing
function _check_training(fc::Forecaster, s::Direct, frames)
    lens = _collect(fr -> length(fr.y), frames)
    nmax = maximum(lens)
    nmax ≥ s.max_horizon || throw(_direct_rows_error(fc, s, nmax))
    _warn_short_series(fc, s, frames, lens)
    return nothing
end

# A map, not a comprehension: it compiles faster.
function _train_models(fc::Forecaster, frames)
    _check_training(fc, fc.strategy, frames)
    tf = _training_frame(fc, frames)
    return map(i -> _train(fc.model, _design(fc, tf, i)...), 1:nmodels(fc.strategy))
end

# A single series cannot be short after the check above.
_warn_short_series(::Forecaster{M,S,Nothing}, s, frames, lens) where {M,S} = nothing
function _warn_short_series(fc::Forecaster{M,S,Symbol}, s, frames, lens) where {M,S}
    short = [(fr.state.id, n) for (fr, n) in zip(frames, lens) if n < s.max_horizon]
    isempty(short) && return nothing
    k = length(short)
    names = join((string(fc.id, "=", repr(id), " (", n, " training rows)")
                  for (id, n) in first(short, 5)), ", ")
    @warn "Direct($(s.max_horizon)): $k series with fewer than $(s.max_horizon) " *
          "training rows $(k == 1 ? "is" : "are") left out of the step models beyond " *
          "their row count: $names$(k > 5 ? ", …" : ""). Give each at least " *
          "$(s.max_horizon) training rows, drop them from the data, use Recursive(), " *
          "or use Direct(n) with n ≤ $(minimum(last, short))."
    return nothing
end

function _direct_rows_error(fc::Forecaster{M,S,Nothing}, s, nmax) where {M,S}
    d = dropped_rows(fc.transform)
    drop = d == 0 ? "" : "the transform's $d rows and "
    return ArgumentError(
        "not enough data for Direct($(s.max_horizon)): after dropping $(drop)the " *
        "feature set's $(minhistory(fc.features)) history rows, only $nmax training " *
        "rows remain, but the target must be shifted up to $(s.max_horizon - 1) " *
        "steps. Provide at least $(minhistory(fc) + s.max_horizon) rows, reduce " *
        "max_horizon, or reduce $(_reduce_hint(fc)).")
end
_direct_rows_error(fc::Forecaster{M,S,Symbol}, s, nmax) where {M,S} = ArgumentError(
    "not enough data for Direct($(s.max_horizon)): no series has enough rows to train " *
    "the step-$(nmax + 1) model. Shorten max_horizon, provide longer series, or reduce " *
    "$(_reduce_hint(fc)).")

_predict(t::TrainedModel, X) = MLJModelInterface.predict(
    t.model, t.fitresult, MLJModelInterface.reformat(t.model, X)...)

# A Probabilistic model's point forecast is its predicted mean.
_predict(t::TrainedModel{<:MLJModelInterface.Probabilistic}, X) =
    MLJModelInterface.predict_mean(t.model, t.fitresult,
                                   MLJModelInterface.reformat(t.model, X)...)

"""
    FittedForecaster

The result of [`fit`](@ref): the immutable spec plus everything needed to
forecast: the trained models (one for [`Recursive`](@ref), `max_horizon` for
[`Direct`](@ref)), the training target history (needed to compute lag features
at forecast time), the first/last training timestamps, the stable feature
column order, and the origin. Use with [`forecast`](@ref); [`with_history`](@ref)
returns another one with the same models and a newer history in `series`.

`fitted.models` holds the trained models, each with the trained copy of the
spec's model as `.model` and its MLJ fitresult as `.fitresult`.
`fitted.series` holds one [`SeriesState`](@ref) per series. `fitted.origin` is the
timestamp of the first transformed value (the first row the features can use) of the
earliest series at fit time, the zero of the step counter that `Fourier` and custom
features read; [`with_history`](@ref) keeps it. It is `nothing` for a forecaster built by
hand without one. For a single series, `fitted.y_history`, `fitted.t_last`,
`fitted.t_start` and `fitted.n_train` read its one state directly; on a panel they throw
an `ArgumentError` pointing at `fitted.series`.

# Example
```julia
fitted = fit(fc, df)
fitted.models        # the trained model(s)
fitted.series        # one SeriesState per series
fitted.origin        # the timestamp of the first transformed value
fitted.t_last        # single series only: the last training timestamp
forecast(fitted, 28)
```
"""
struct FittedForecaster{F<:Forecaster,T<:TrainedModel,O}
    spec::F
    models::Vector{T}
    series::Vector{SeriesState}
    feature_names::Vector{Symbol}
    calibration::Vector{Matrix{Float64}}
    origin::O
end

# Not defaults: a defaulted method recurses on bad types.
FittedForecaster(spec, models, series, feature_names) =
    FittedForecaster(spec, models, series, feature_names, Matrix{Float64}[], nothing)
FittedForecaster(spec, models, series, feature_names, calibration) =
    FittedForecaster(spec, models, series, feature_names, calibration, nothing)

# Panels have no single history; refuse, don't guess.
const _SERIES_PROPS = (:y_history, :t_last, :t_start, :n_train, :z_history,
                       :transform_state)

function Base.getproperty(f::FittedForecaster, name::Symbol)
    name in _SERIES_PROPS || return getfield(f, name)
    return _series_prop(getfield(f, :spec), f, name)
end

_series_prop(::Forecaster{M,S,Nothing}, f, name) where {M,S} =
    getfield(only(getfield(f, :series)), name)
_series_prop(::Forecaster{M,S,Symbol}, f, name) where {M,S} = throw(ArgumentError(
    "`fitted.$name` is single-series state, but this forecaster was fit on " *
    "$(nseries(f)) series. Use `fitted.series` for the per-series states, " *
    "each of which has .id, .y_history, .t_last, .t_start and .n_train."))

Base.propertynames(f::FittedForecaster, private::Bool=false) =
    private ? (fieldnames(FittedForecaster)..., _SERIES_PROPS...) :
    (filter(!=(:calibration), fieldnames(FittedForecaster))..., _SERIES_PROPS...)

"""
    nseries(f::FittedForecaster) -> Int

The number of series of the forecaster: `1` for a single series, or the number of
usable series in the panel. Series too short for the feature set are skipped at fit
time, so this can be smaller than the number of ids in the input. After
[`with_history`](@ref) it is the number of usable series of the history, whatever the
training panel held.

# Example
```julia
using Dates
f = fit(Forecaster(model; features=FeatureSet(Lag(1)), freq=Day(1), id=:unique_id),
        panel)
nseries(f)                       # e.g. 3
[s.id for s in f.series]         # the ids, in first-appearance order
```
"""
nseries(f::FittedForecaster) = length(getfield(f, :series))

"""
    fit(fc::Forecaster, data) -> FittedForecaster

Fit the forecaster on `data`, any Tables.jl-compatible table containing the
spec's time and target columns (plus any exogenous columns, and the id column
for a panel). For a single series the time column must be sorted,
duplicate-free, and gap-free with respect to `fc.freq`. For a panel, rows may
come in any order: `fit` sorts each series by time, and each series must be
duplicate-free and gap-free.

`fit` is a function owned by MachineLearningForecast (not an extension of `MLJBase.fit` or
`StatsAPI.fit`); qualify as `MachineLearningForecast.fit` when another `fit` is in scope.

# Example
```julia
fitted = fit(fc, df)
fcast  = forecast(fitted, 28)
```
"""
function fit(fc::Forecaster, data)
    tbl = normalize_table(data)
    return _fit_spec(fc, tbl)
end

"""
    with_history(f::FittedForecaster, data) -> FittedForecaster

Forecast from a newer history with the models of `f`, without training them again. `data`
is the full history of every series to forecast, not the rows to append: a Tables.jl
table with the spec's time and target columns and, for a panel, the id column. Other
columns are ignored, the [`Exogenous`](@ref) ones included (`forecast`'s `future` still
carries them for the steps after the new end), except the columns that features read as
lagged covariates, which `data` must carry. `data` must follow the rules of
[`fit`](@ref): sorted, gap-free and duplicate-free time per series.

The result has the type of `f`, so [`forecast`](@ref), [`forecast_samples`](@ref),
[`nseries`](@ref) and `show` work unchanged. It shares `f.models`, `f.spec`,
`f.feature_names` and `f.origin` with `f` and changes neither `f` nor `data`. Each series
is rebuilt from `data`: its history, its last and first timestamps, its row count and its
[`TargetTransform`](@ref), which is fitted again on the history given
(as `fit` fits it per series). `f.origin` stays the zero of the step counter that
`Fourier` and custom features read, so the models see the steps they were trained on.
A series must start, at its first transformed value, on or after `f.origin`; the error
names the earliest allowed first row, which is `f.origin` minus the rows the transform
drops times `freq`. A later start (a rolling window) is fine.

A panel needs no match with the training ids. An id of `data` that `f` never saw forecasts
from its own history and its own transform state (a cold start: the global model
extrapolates as it would at `fit`); an id of `f` that `data` lacks is dropped, and
`nseries` counts the series of `data`. A series with at most as many rows as the
feature set and transform need is skipped with a warning, as in `fit`; if none is long
enough the call throws. The models are fixed, so the error then asks for a longer
history, not for fewer lags.

With [`ConformalSeasonalPool`](@ref), `forecast` and `forecast_samples` give exactly what
they give after `fit(f.spec, data)`. A [`SplitConformal`](@ref) or
[`SeasonalConformal`](@ref) forecaster is refused: its errors measure the head model on
the holdout of the data it was fitted on, which a new history does not change; refit
with `fit(f.spec, data)`.

# Hazards

- The models do not learn from the new rows. Refit when the series has drifted. A
  `max_rows` cap of the spec has no effect here: nothing is trained.
- The transform state is fitted on the history you pass, while the models learned the
  scale of the old one. Pass the full history. [`Deseasonalize`](@ref) adjusts nothing
  below three seasons, and its seasonality test can change on any new history, so a model
  trained on adjusted values can lose or gain the adjustment. [`MeanScale`](@ref) over
  few rows is noisy.
- A history that ends before the training end gives forecasts from models that already
  saw the later rows, which is not out-of-sample. [`backtest`](@ref) gives honest scores;
  `with_history` is not a backtest.
- `show` reports the rows of the new history, and `n_train` is that count, not the number
  of rows the models trained on.
- A `Month(1)` history must lie on the same grid as the training data; `MonthEnd(1)`
  always does for month-end data.

# Example
```julia
fitted = fit(fc, df_until_june)
g = with_history(fitted, df_until_july)   # same models, the July history
forecast(g, 28)                           # 28 steps after the end of df_until_july
```
"""
function with_history(f::FittedForecaster, data)
    fc = f.spec
    tbl = normalize_table(data)
    f.origin === nothing && throw(ArgumentError(
        "with_history needs the training origin, but this FittedForecaster has " *
        "`origin === nothing` because it was built by hand without one. Fit it with " *
        "`fit`, or pass the origin as the sixth argument of FittedForecaster."))
    _check_history(fc.intervals, f)
    groups = _series_groups(fc, tbl)
    states = _in_history() do
        usable, short = _prepare_all(fc, groups; fix=_HISTORY_FIX)
        _warn_short(fc, short)
        return SeriesState[_history_state(f, p) for p in usable]
    end
    return FittedForecaster(fc, f.models, states, f.feature_names, Matrix{Float64}[],
                            f.origin)
end

const _HISTORY_FIX = "Provide a longer history: the trained models fix the feature set."

# Prefix only: the inner error keeps its own fix.
function _in_history(f)
    try
        return f()
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("with_history: " * err.msg))
    end
end

# Steps count from the kept origin, not the new first row.
function _history_state(f::FittedForecaster, p)
    fc = f.spec
    return _in_series(fc, p.id) do
        t1 = p.tz[fc.time][1]
        typeof(t1) == typeof(f.origin) || throw(ArgumentError(
            "the time column :$(fc.time) has element type $(typeof(t1)), but the " *
            "models were trained on $(typeof(f.origin)) timestamps (origin " *
            "$(f.origin)). Convert it (e.g. `Date.(col)` / `DateTime.(col)`) so " *
            "timestamps compare equal."))
        if t1 < f.origin
            d = dropped_rows(fc.transform)
            x = f.origin - d * fc.freq
            throw(ArgumentError(
                "the first transformed value is at $t1 (the series starts at " *
                "$(p.t[1])), before the training origin $(f.origin), so the step " *
                "counter would go negative. The earliest allowed first row is $x " *
                "(the origin minus the $d rows the transform drops): drop the rows " *
                "before $x, or refit with `fit(f.spec, data)`."))
        end
        return _series_state(p, _steps_between(f.origin, t1, fc.freq))
    end
end

# One series: strict, one group, no copy.
function _series_groups(fc::Forecaster{M,S,Nothing}, tbl::NamedTuple,
                        base=1:nrows(tbl)) where {M,S}
    t = require_column(tbl, fc.time, "time")
    validate_time_column(t, fc.time, fc.freq, base)
    return [(nothing, tbl, base)]
end

_in_series(f, ::Nothing, key) = f()
_in_series(f, fc::Forecaster, key) = _in_series(f, fc.id, key)

function _prepare_series(fc::Forecaster, id, sub::NamedTuple, rows)
    return _in_series(fc, id) do
        yraw = target_vector(sub, fc.target, rows)
        tz, z, state = _transform_table(fc, sub, yraw)
        past = _past_history(fc.features, tz, tz[fc.time])
        return (; id, t=sub[fc.time], rows, yraw, tz, z, state, past)
    end
end

# with_history cannot cut lags: it passes its own fix.
_fix_or(fix, default) = fix === nothing ? default : fix

# Raw length before a transform can fail, then after it.
function _prepare_all(fc::Forecaster{M,S,Nothing}, groups; fix=nothing) where {M,S}
    id, sub, rows = only(groups)
    n = nrows(sub)
    if n ≤ minhistory(fc)
        # Report a bad target first, as before.
        target_vector(sub, fc.target, rows)
        throw(ArgumentError(
            "not enough data: $(_needs_clause(fc, "training row")), but the data has " *
            "only $n rows. " *
            _fix_or(fix, "Provide at least $(minhistory(fc) + 1) rows or reduce " *
                         "$(_reduce_hint(fc)).")))
    end
    p = _prepare_series(fc, id, sub, rows)
    nz, mh = nrows(p.tz), minhistory(fc.features)
    nz ≤ mh && throw(ArgumentError(
        "not enough data: the feature set needs $mh history rows before the first " *
        "usable training row, but the data has only $nz rows after the transform, " *
        "which dropped $(n - nz) of the $n rows and declares " *
        "$(dropped_rows(fc.transform)) in `dropped_rows`. " *
        _fix_or(fix, "Provide at least $(n - nz + mh + 1) rows (if the transform " *
                     "always drops $(n - nz)), reduce lags/windows, or make " *
                     "`dropped_rows` return the rows the transform drops.")))
    return [p], Tuple{Any,Int}[]
end

_fit_origin(fc::Forecaster{M,S,Nothing}, usable) where {M,S} =
    only(usable).tz[fc.time][1]
_step0(fc, tz, origin) = _steps_between(origin, tz[fc.time][1], fc.freq)

_series_state(p, step0) =
    SeriesState(p.id, p.yraw, p.t[end], p.t[1], length(p.t), p.z, p.state, step0, p.past)

function _fit_series(fc::Forecaster, p, origin)
    step0 = _step0(fc, p.tz, origin)
    X, y, _ = _in_series(fc, p.id) do
        build_training_frame(fc.features, p.tz, fc.target, fc.time,
                             p.rows[(length(p.yraw) - nrows(p.tz) + 1):end]; step0)
    end
    return SeriesFrame(_series_state(p, step0), X, y,
                       _row_weights(fc.weights, fc, p, length(y)))
end

# An interval method may fit more than the point model.
_fit_spec(fc::Forecaster, tbl::NamedTuple, base=1:nrows(tbl)) =
    _fit_spec(fc.intervals, fc, tbl, base)
_fit_spec(iv, fc, tbl, base) = _fit_point(fc, tbl, base)
_fit_fold(iv, fc, tbl, base) = _fit_point(fc, tbl, base)

# No-ops unless an interval method limits levels or rows.
_check_support(iv, f, lv, h, who) = nothing
_check_calibratable(iv, fc, tbl) = nothing
_check_history(iv, f) = nothing
_check_fold_rows(iv, fc, origins, t_all) = nothing
_fold_train_rows(iv, fc, groups, cut, train_rows, k, origin) = train_rows

function _fit_point(fc::Forecaster, tbl::NamedTuple, base)
    groups = _series_groups(fc, tbl, base)
    usable, short = _prepare_all(fc, groups)
    _warn_short(fc, short)
    origin = _fit_origin(fc, usable)
    frames = _collect(p -> _fit_series(fc, p, origin), usable)
    models = _train_models(fc, frames)
    states = SeriesState[]
    for fr in frames
        push!(states, fr.state)
    end
    return FittedForecaster(fc, models, states, outputnames(fc.features),
                            Matrix{Float64}[], origin)
end

"""
    forecast(f::FittedForecaster, h::Integer; future=nothing, levels=nothing) -> NamedTuple

Forecast `h` steps past the end of the training data. Returns a columntable
(NamedTuple of vectors) with the spec's time column (the future timestamps
`t_last + freq, ..., t_last + h*freq`) and `:y_hat` (the point forecasts).
Being a columntable, the result is Tables.jl-compatible; pass it to
`DataFrame`, `CSV.write`, etc. as-is.

If the feature set contains any [`Exogenous`](@ref) feature, `future` is
required: a table with the time column and every exogenous column, covering
all `h` future timestamps (extra rows are ignored). Without exogenous
features, `future` must be omitted (it is ignored with a warning otherwise).

For a panel forecaster (one with `id` set), the result also has the id column,
before the time column: `h` rows per series, each series forecast from its own
last training timestamp. `future` must then carry the id column too and cover
every series at each of its `h` future timestamps.

With `levels`, percentages in (1, 100) such as `(80, 95)`, and a forecaster with an interval
method ([`SplitConformal`](@ref) or [`ConformalSeasonalPool`](@ref)), the table gains
the columns `lo_<L>` and `hi_<L>` after `:y_hat`, in the order the levels are given
(`lo_80`, `hi_80`, `lo_95`, `hi_95`; a level of 99.5 gives `lo_99_5`): the central `L` %
interval of the predictive samples, with Hyndman and Fan type 6 sample quantiles (our
choice). `:y_hat` stays the point forecast, not a sample median. The intervals are
empirical and have no coverage guarantee. [`SplitConformal`](@ref) refuses a level that
its errors cannot support and a horizon that leaves too few errors; its samples are
error paths and use no rng, and with it `y_hat` comes from the model fitted without the
last `holdout` rows. For `PoolIntervals`, a level above `100 (samples - 1) /
(samples + 1)`, about 98 for the default 100 samples, gives the sample minimum and
maximum, and the intervals come from draws seeded by the method's `rng`: each series
draws from its own copy of it, so every series starts from the same random numbers (with
the default `Xoshiro` they almost always stay aligned), repeated calls agree on the same
Julia version (use `StableRNGs.StableRNG` for draws that also reproduce across versions),
and a series' draws do not depend on which other series are fitted or on their order.
Draws of different series are therefore dependent: do not combine them by sample number
(e.g. to sum a panel). See [`forecast_samples`](@ref) for the draws.

# Example
```julia
fcast = forecast(fitted, 28)
fcast = forecast(fitted, 28; future=future_exog)   # with Exogenous features
fcast = forecast(fitted, 28; levels=(80, 95))      # with an interval method
fcast.y_hat                                        # the point forecasts
```
"""
function forecast(f::FittedForecaster, h::Integer; future=nothing, levels=nothing)
    _check_h(h)
    hs = fill(Int(h), nseries(f))
    levels === nothing && return _forecast(f, hs, future)
    lv = _check_levels(levels)
    _require_intervals(f.spec, "forecast with levels")
    _check_support(f.spec.intervals, f, lv, Int(h), "forecast horizon")
    out, draws = _forecast_samples(f, hs, future)
    cols = _interval_columns(reduce(vcat, draws), lv)
    return merge(out, _level_table(keys(out), lv, cols))
end

function _check_h(h)
    _nobool(h, "forecast horizon h", "Pass the number of steps to forecast, e.g. " *
            "forecast(fitted, 28).")
    h ≥ 1 || throw(ArgumentError(
        "forecast horizon h must be ≥ 1, got $h. Pass the number of steps to " *
        "forecast, e.g. forecast(fitted, 28)."))
    return nothing
end

# hs[k] is series k's horizon, which backtest may shorten.
function _forecast_core(f::FittedForecaster, hs::Vector{Int}, future)
    spec = f.spec
    states = getfield(f, :series)
    grids = _grids(states, spec.freq, hs)
    exog_rows = _exogenous_rows(spec, states, grids, future, hs)
    return states, grids, _forecast_states(f, states, hs, grids, exog_rows)
end

function _forecast(f::FittedForecaster, hs::Vector{Int}, future)
    states, grids, preds = _forecast_core(f, hs, future)
    return _output_table(f.spec, states, grids, preds)
end

# Apart so the closure does not carry the model type.
_grids(states, freq, hs) = _collect(
    k -> future_grid(states[k].t_start, freq, states[k].n_train, hs[k]),
    eachindex(states))

_output_table(spec::Forecaster{M,S,Nothing}, states, grids, preds) where {M,S} =
    NamedTuple{(spec.time, :y_hat)}((only(grids), only(preds)))

function _check_horizon(f::FittedForecaster, h::Integer)
    s, fs = f.spec.strategy, f.spec.features
    h ≤ horizon_limit(s, fs) || throw(ArgumentError(_fitted_limit_text(s, fs, h)))
    return nothing
end

function _check_horizon(fc::Forecaster, h::Integer)
    s, fs = fc.strategy, fc.features
    h ≤ horizon_limit(s, fs) || throw(ArgumentError(_spec_limit_text(s, fs, h)))
    return nothing
end

_fitted_limit_text(s::Direct, fs, h) =
    "strategy=Direct($(s.max_horizon)) was fit with max_horizon=$(s.max_horizon) but " *
    "forecast(h=$h) was requested. Refit with Direct($h) or use Recursive()."
_fitted_limit_text(::Recursive, fs, h) = _recursive_limit_text(fs, h, "forecast(h=$h)")

_spec_limit_text(s::Direct, fs, h) =
    "backtest horizon=$h exceeds the Direct strategy's max_horizon=$(s.max_horizon). " *
    "Use Direct($h) or reduce horizon."
_spec_limit_text(::Recursive, fs, h) = _recursive_limit_text(fs, h, "backtest horizon=$h")

function _recursive_limit_text(fs::FeatureSet, h, what)
    f = argmin(_recursive_limit, fs.features)
    k = _recursive_limit(f)
    return "$f limits Recursive forecasts to $k step$(k == 1 ? "" : "s"), but $what " *
           "was requested. Use Direct($h), a lag of at least $h, or Exogenous with " *
           "the values known in the future, passed in future."
end

# A step loop's state; it holds no model type.
struct _StepRun{S<:ForecastStrategy,G,E,P}
    features::FeatureSet
    strategy::S
    states::Vector{SeriesState}
    hs::Vector{Int}
    grids::G
    exog_rows::E
    pasts::P
    histories::Vector{Vector{Float64}}
    scratch::Vector{Vector{Float64}}
    cols::Vector{Vector{Float64}}
    bufs::Vector{Vector{Float64}}
    active::Vector{Int}
    preds::Vector{Vector{Float64}}
end

function _StepRun(features::FeatureSet, strategy, names::Vector{Symbol}, states, hs, grids,
                  exog_rows, pasts)
    n = length(states)
    scratch = Vector{Vector{Float64}}(undef, length(names))
    cols = Vector{Vector{Float64}}(undef, length(names))
    for j in eachindex(names)
        scratch[j] = Vector{Float64}(undef, 1)
        cols[j] = Vector{Float64}(undef, n)
    end
    preds = Vector{Vector{Float64}}(undef, n)
    active = Vector{Int}(undef, n)
    for k in 1:n
        preds[k] = Vector{Float64}(undef, hs[k])
        active[k] = k
    end
    return _StepRun(features, strategy, states, hs, grids, exog_rows, pasts,
                    _histories(strategy, states, hs), scratch, cols,
                    _feature_buffers(features), active, preds)
end

# One row per series still being forecast.
function _fill_step!(run::_StepRun, s::Int, id::Union{Nothing,Symbol})
    active, hs = run.active, run.hs
    m = 0
    for k in active
        hs[k] ≥ s || continue
        m += 1
        active[m] = k
    end
    changed = m != length(active)
    resize!(active, m)
    if changed
        # New columns on a shrink: a model may have shared them.
        for j in eachindex(run.cols)
            run.cols[j] = Vector{Float64}(undef, m)
        end
    end
    for r in 1:m
        k = active[r]
        ex = run.exog_rows === nothing ? nothing : run.exog_rows[k][s]
        pa = run.pasts === nothing ? nothing : run.pasts[k]
        ctx = _context(run.states[k], run.histories[k], run.grids[k][s], s, ex, pa)
        # A closure here would allocate on every row.
        try
            _fill_row!(run.scratch, run.bufs, run.features, ctx)
        catch err
            _rethrow_in(id, err, run.states[k].id)
        end
        for j in eachindex(run.cols)
            run.cols[j][r] = run.scratch[j][1]
        end
    end
    return changed
end

function _store_step!(run::_StepRun, s::Int, ŷ, @nospecialize(trained))
    active = run.active
    length(ŷ) == length(active) || throw(ArgumentError(
        "model $(nameof(typeof(trained.model))) returned $(length(ŷ)) predictions for " *
        "$(length(active)) forecast row(s) at step $s; a model must return one " *
        "prediction per row."))
    for r in eachindex(active)
        k = active[r]
        v = Float64(ŷ[r])
        run.preds[k][s] = v
        _feeds_back(run.strategy) && push!(run.histories[k], v)
    end
    return nothing
end

function _forecast_states(f::FittedForecaster, states, hs::Vector{Int}, grids, exog_rows)
    spec = f.spec
    strategy = spec.strategy
    hmax = maximum(hs)
    _check_horizon(f, hmax)
    pasts = _past_rows(spec.features, states)
    run = _StepRun(spec.features, strategy, f.feature_names, states, hs, grids, exog_rows,
                   pasts)
    # Reused across steps: a model must not keep Xnew.
    row = NamedTuple{Tuple(f.feature_names)}(Tuple(run.cols))
    for s in 1:hmax
        if _fill_step!(run, s, spec.id)
            row = NamedTuple{Tuple(f.feature_names)}(Tuple(run.cols))
        end
        trained = _model_at(f.models, strategy, s)
        _store_step!(run, s, _predict(trained, row), trained)
    end
    return _untransform_all(spec.transform, run.preds, states)
end

# Apart: user transforms extend untransform.
function _untransform_all(transform, preds, states)
    out = Vector{Vector{Float64}}(undef, length(states))
    for k in eachindex(states)
        out[k] = untransform(transform, preds[k], states[k].transform_state)
    end
    return out
end

function _exogenous_rows(spec::Forecaster{M,S,Nothing}, states, grids, future,
                         hs) where {M,S}
    grid = only(grids)
    exogcols = exogenous_columns(spec.features)
    if isempty(exogcols)
        if future !== nothing
            @warn "`future` was passed but the feature set has no Exogenous " *
                  "features; it will be ignored."
        end
        return nothing
    end
    future === nothing && throw(ArgumentError(
        "features contain Exogenous($(join(":" .* string.(exogcols), ", "))) but " *
        "forecast() was called without `future`. Pass a table with columns " *
        "(:$(spec.time), $(join(":" .* string.(exogcols), ", "))) covering " *
        "$(first(grid)) … $(last(grid))."))
    nd = normalize_table(future)
    needed = [spec.time; exogcols]
    absent = [c for c in needed if !haskey(nd, c)]
    isempty(absent) || throw(ArgumentError(
        "`future` is missing column$(length(absent) == 1 ? "" : "s") " *
        "$(join(":" .* string.(absent), ", ")); it must contain the time column " *
        ":$(spec.time) and the exogenous column$(length(exogcols) == 1 ? "" : "s") " *
        "$(join(":" .* string.(exogcols), ", "))."))
    tcol = nd[spec.time]
    lookup = Dict{eltype(grid),Int}()
    for i in eachindex(tcol)
        v = _new_time(tcol[i], eltype(grid), spec.time, i)
        haskey(lookup, v) && throw(ArgumentError(
            "`future` has duplicate timestamps in column :$(spec.time); first " *
            "duplicate at $v. Deduplicate `future`; otherwise which row " *
            "supplies each forecast step is arbitrary."))
        lookup[v] = i
    end
    absent_t = [t for t in grid if !haskey(lookup, t)]
    isempty(absent_t) || throw(ArgumentError(
        "`future` is missing $(length(absent_t)) of the $(length(grid)) timestamps " *
        "required for the forecast grid $(first(grid)) … $(last(grid)); first " *
        "missing: $(first(absent_t)). Provide exogenous values for every future step."))
    names = Tuple(exogcols)
    rows = Vector{NamedTuple}(undef, length(grid))
    for (s, t) in enumerate(grid)
        i = lookup[t]
        row = NamedTuple{names}(Tuple(nd[c][i] for c in exogcols))
        for c in exogcols
            ismissing(row[c]) && throw(ArgumentError(
                "`future` has a missing value in exogenous column :$c at time $t. " *
                "Provide complete exogenous values for every future step."))
        end
        rows[s] = row
    end
    return [rows]
end

function _new_time(v, T::Type, time::Symbol, i::Integer)
    ismissing(v) && throw(ArgumentError(
        "`future`'s time column :$time has a missing value at row $i. Every " *
        "`future` row needs a timestamp; drop or fill that row."))
    # Name the eltype mismatch, not an obscure Dict key error.
    v isa T || throw(ArgumentError(
        "`future`'s time column :$time has element type $(typeof(v)) at row $i, " *
        "but the training time column is $T. Convert it (e.g. `Date.(col)` / " *
        "`DateTime.(col)`) so timestamps compare equal."))
    return v
end

_context(st::SeriesState, y_hist::Vector{Float64}, t_next, s::Integer, exog_row,
         past=nothing) =
    FeatureContext(y_hist, t_next, st.step0 + length(st.z_history) - 1 + s, exog_row, past)

# The stored histories, one NamedTuple per series: no copy.
function _past_rows(features::FeatureSet, states)
    names = past_columns(features)
    isempty(names) && return nothing
    return [_past_row_of(st, names) for st in states]
end

function _past_row_of(st::SeriesState, names::Vector{Symbol})
    who = st.id === nothing ? "" : "of series $(repr(st.id)) "
    for c in names
        haskey(st.past, c) || throw(ArgumentError(
            "the SeriesState $(who)holds no history of column :$c, " *
            "which a feature reads. fit and with_history build it; a SeriesState made " *
            "by hand passes it as its ninth argument, a Dict(:$c => values)."))
    end
    return NamedTuple{Tuple(names)}(Tuple(st.past[c] for c in names))
end

function _fill_row!(colvecs::Vector{Vector{Float64}}, bufs::Vector{Vector{Float64}},
                    features::FeatureSet, ctx::FeatureContext)
    j = 1
    for (feat, buf) in zip(features, bufs)
        j = _fill_feature!(colvecs, j, buf, feat, ctx)::Int
    end
    return nothing
end

# Barrier: compiles per feature and context type.
function _fill_feature!(colvecs::Vector{Vector{Float64}}, j::Int, buf::Vector{Float64},
                        feat::AbstractFeature, ctx::FeatureContext)
    featurevalues!(buf, feat, ctx)
    for q in eachindex(buf)
        colvecs[j + q - 1][1] = buf[q]
    end
    return j + length(buf)
end

_feature_buffers(features::FeatureSet) =
    Vector{Float64}[Vector{Float64}(undef, length(outputnames(feat))) for feat in features]

function Base.show(io::IO, fc::Forecaster)
    print(io, "Forecaster(", nameof(typeof(fc.model)), ", ",
          length(fc.features), " features, ", fc.strategy, ", freq=", fc.freq,
          ", target=:", fc.target, ", time=:", fc.time,
          ispanel(fc) ? ", id=:$(fc.id)" : "",
          fc.transform isa NoTransform ? "" : ", transform=$(fc.transform)",
          fc.intervals === nothing ? "" : ", intervals=$(fc.intervals)",
          fc.weights isa EqualWeights ? "" : ", weights=$(fc.weights)",
          fc.max_rows === nothing ? "" : ", max_rows=$(fc.max_rows)", ")")
end

function Base.show(io::IO, f::FittedForecaster)
    spec = f.spec
    trained = ispanel(spec) ? "$(nseries(f)) series" :
              "$(f.n_train) rows ending $(f.t_last)"
    print(io, "FittedForecaster(", nameof(typeof(spec.model)), ", ",
          length(spec.features), " features, ", spec.strategy,
          ", freq=", spec.freq, ", trained on ", trained, ")")
end
