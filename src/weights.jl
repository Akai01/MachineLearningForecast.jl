"""
    WeightSpec

Abstract supertype of the observation-weight specifications of a
[`Forecaster`](@ref): [`EqualWeights`](@ref) (the default), [`Recency`](@ref),
[`EqualPerSeries`](@ref) and [`ColumnWeights`](@ref). It is the type of the `weights`
field, and tuning grids and dispatch can use it.

A weight multiplies one training pair's loss: the model minimises
`sum(w[k] * L(y[k], f(x[k])))`, the MLJ convention. Weights never touch features, the
target transform, the history or the forecasts directly, and they need a model that
declares `MLJModelInterface.supports_weights` (for example `EvoTreeRegressor`). The
`weight` keyword of [`ConformalSeasonalPool`](@ref) is a different thing: it mixes pools.

# Example
```julia
specs = [EqualWeights(), Recency(30), EqualPerSeries(), ColumnWeights(:w)]
all(s -> s isa WeightSpec, specs)   # true
```
"""
abstract type WeightSpec end

"""
    EqualWeights()

The default [`WeightSpec`](@ref): every training row counts the same. No weights are
passed to the model, so the fit is the same as one made without this package's weights, and
any model works.

# Example
```julia
Forecaster(model; features=FeatureSet(Lag(1)), freq=Day(1), weights=EqualWeights())
```
"""
struct EqualWeights <: WeightSpec end

"""
    Recency(halflife)

A [`WeightSpec`](@ref) that discounts old rows exponentially: the weight of a training
pair is `2^(-age / halflife)`, where `age` counts the steps of `freq` between the pair's
target row and the series' own last training row. The last row has weight 1 and the row
`halflife` steps earlier has weight 1/2. This is Brown's discounted least squares, the
weighting behind simple exponential smoothing in its regression form. `halflife` is a
positive finite number in steps of `freq`; choose it with [`backtest`](@ref) or
[`tune`](@ref), where `weights` is tunable.

The weights are scaled to mean 1 over the rows each model trains on, so that the model's
regularisation, which is measured in sums of weights, keeps the meaning it has without
weights. Under [`Direct`](@ref) the age is that of the *target* row, the observation whose
loss is weighted, so the same row has the same weight in every horizon model.

The age counts from each series' own last row, so a panel series that ended long before the
others still gives its last rows full weight; use [`ColumnWeights`](@ref) for a calendar
clock. With [`SplitConformal`](@ref), "the last row" is the last row before the holdout,
because the weights shape the model fitted without the holdout. Under [`backtest`](@ref)
every fold refits, so the age counts from each fold's last training row.

# Example
```julia
fc = Forecaster(EvoTreeRegressor(); features=FeatureSet(Lag(1), Lag(7)), freq=Day(1),
                weights=Recency(30))
f = fit(fc, df)

# choose the half-life by backtesting
tune(fc, df; grid=(weights=[EqualWeights(), Recency(30), Recency(90)],),
     horizon=14, initial=365)
```
"""
struct Recency <: WeightSpec
    halflife::Float64
    function Recency(halflife)
        fix = "Pass the half-life in steps of freq, e.g. Recency(30)."
        _nobool(halflife, "Recency halflife", fix; noun="number")
        (halflife isa Real && isfinite(halflife) && halflife > 0) || throw(ArgumentError(
            "Recency halflife must be a positive finite number, got " *
            "$(repr(halflife)). $fix"))
        return new(Float64(halflife))
    end
end

"""
    EqualPerSeries()

A [`WeightSpec`](@ref) for a panel (`id` set) that gives every series the same total
weight, so a long series stops dominating the pooled loss. The weights are `N / (S * c)`
for each row of a series with `c` training rows, where `N` is the number of rows the model
trains on and `S` the number of series it has rows of; they have mean 1. They are computed
for each model after the [`Direct`](@ref) shift, so a series too short for a horizon step
leaves that step's model and does not count in `S`. It is refused for a single series.
The idea is that of inverse cluster-size weighting (Williamson, Datta and Satten 2003).

# Example
```julia
fc = Forecaster(EvoTreeRegressor(); features=FeatureSet(Lag(1), Lag(7)), freq=Day(1),
                id=:unique_id, weights=EqualPerSeries())
```
"""
struct EqualPerSeries <: WeightSpec end

"""
    ColumnWeights(column)

A [`WeightSpec`](@ref) that reads each row's weight from the data column `column` (a
`Symbol`), as given: scale it yourself (divide by its mean to keep the regularisation of
an unweighted fit). The weights must be finite and `≥ 0`: zero removes a row from the loss
while it still feeds the lags of later rows, and a `Bool` mask works. They are checked on
every row the features leave for training, including rows `max_rows` cuts off, with an
error that names the row, and not on the rows the features consume. `column` may not be
the target, time or id column; it may be an exogenous input, but it is fed to the model
only if you add an [`Exogenous`](@ref) feature. The column
is not needed to `forecast`, `with_history` or in a `future` table, but it must not use
information after the row it weights. Under [`Direct`](@ref) the weight is that of the
target row. To combine weights, for example [`Recency`](@ref) times a business weight,
compute the product in a column.

# Example
```julia
# zero weight for known outliers, a double weight for promotions
df = merge(df, (w=[o ? 0.0 : p ? 2.0 : 1.0 for (o, p) in zip(df.outlier, df.promo)],))
fc = Forecaster(EvoTreeRegressor(); features=FeatureSet(Lag(1), Lag(7)), freq=Day(1),
                weights=ColumnWeights(:w))
```
"""
struct ColumnWeights <: WeightSpec
    column::Symbol
    function ColumnWeights(column)
        column isa Symbol || throw(ArgumentError(
            "ColumnWeights needs the column name as a Symbol, got $(repr(column)). " *
            "Pass e.g. ColumnWeights(:w)."))
        return new(column)
    end
end

_notspec(weights) = throw(ArgumentError(
    "weights must be a weight spec such as EqualWeights(), Recency(30), " *
    "EqualPerSeries() or ColumnWeights(:w), got $(repr(weights)). Pass e.g. " *
    "weights=Recency(30)."))

# The model, id and columns are known here.
_check_weights(::EqualWeights, model, id, target, time) = nothing
function _check_weights(spec::WeightSpec, model, id, target, time)
    _check_spec(spec, id, target, time)
    MLJModelInterface.supports_weights(model) === true && return nothing
    name = nameof(typeof(model))
    throw(ArgumentError(
        "weights=$spec needs a model that supports observation weights, but $name does " *
        "not declare MLJModelInterface.supports_weights. Use weights=EqualWeights(), " *
        "use a model that supports weights (e.g. EvoTreeRegressor), or, for your own " *
        "model, take the weights as the fifth argument of fit, fit(model, verbosity, " *
        "X, y, w), and declare MLJModelInterface.supports_weights(::Type{$name}) = " *
        "true."))
end

_check_spec(::Recency, id, target, time) = nothing
_check_spec(::EqualPerSeries, ::Symbol, target, time) = nothing
_check_spec(::EqualPerSeries, ::Nothing, target, time) = throw(ArgumentError(
    "EqualPerSeries() gives every series the same total weight, but this forecaster " *
    "has a single series (id=nothing). Pass id=:unique_id for a panel, or use " *
    "weights=EqualWeights()."))
function _check_spec(spec::ColumnWeights, id, target, time)
    c = spec.column
    c == target && throw(ArgumentError(
        "ColumnWeights(:$c) is the target column: a weight equal to the target leaks " *
        "it into the loss. Pass a separate weight column, e.g. ColumnWeights(:w)."))
    c == time && throw(ArgumentError(
        "ColumnWeights(:$c) is the time column, not a weight. Pass a numeric weight " *
        "column, e.g. ColumnWeights(:w)."))
    c == id && throw(ArgumentError(
        "ColumnWeights(:$c) is the series id column, not a weight. Pass a numeric " *
        "weight column, e.g. ColumnWeights(:w)."))
    return nothing
end

# One weight per frame row of a series, or nothing.
_row_weights(::Union{EqualWeights,EqualPerSeries}, fc, p, ny) = nothing
_row_weights(spec::Recency, fc, p, ny) = exp2.((1 - ny:0) ./ spec.halflife)
function _row_weights(spec::ColumnWeights, fc, p, ny)
    return _in_series(fc, p.id) do
        c = spec.column
        haskey(p.tz, c) || throw(ArgumentError(
            "ColumnWeights(:$c) needs a column :$c in the data, but the columns are " *
            "$(join(keys(p.tz), ", ")). Add the column, or use another weight spec " *
            "such as EqualWeights()."))
        col, t = p.tz[c], p.tz[fc.time]
        rows = p.rows[(end - ny + 1):end]
        w = Vector{Float64}(undef, ny)
        for k in 1:ny
            j = length(col) - ny + k
            w[k] = _weight_at(c, col[j], rows[k], t[j])
        end
        return w
    end
end

function _weight_at(c, v, row, time)
    at = "ColumnWeights(:$c): the weight at row $row (time $time) is "
    ismissing(v) && throw(ArgumentError(at * "missing. Impute it, or give it the " *
                                        "weight 0 to leave the row out of the loss."))
    v isa Real || throw(ArgumentError(
        at * "$(repr(v)), a $(typeof(v)); weights must be numbers. Convert the " *
        "column to numbers, e.g. Float64.(col)."))
    isfinite(v) || throw(ArgumentError(
        at * "$v, which is not finite. Replace it with a finite number."))
    v < 0 && throw(ArgumentError(
        at * "$v, which is negative. Weights must be ≥ 0; use 0 to leave a row out " *
        "of the loss."))
    return Float64(v)
end

_model_label(::Recursive, i) = "the model"
_model_label(::Direct, i) = "the step-$i model"

_raise(::Nothing, w) = ""
_raise(cap, w) = any(!iszero, w) ? "raise max_rows (now $cap), " : ""

# w[to] after the shift; w itself is never mutated.
_model_weights(::EqualWeights, w, to, counts, label, cap) = nothing
function _model_weights(::Recency, w, to, counts, label, cap)
    v = to === nothing ? copy(w) : w[to]
    v .*= length(v) / sum(v)
    return v
end
function _model_weights(spec::ColumnWeights, w, to, counts, label, cap)
    v = to === nothing ? w : w[to]
    all(iszero, v) && throw(ArgumentError(
        "ColumnWeights(:$(spec.column)): the weights of the rows $label trains on are " *
        "all zero, so it has nothing to learn from. Give some of those rows a positive " *
        "weight, $(_raise(cap, w))or use another weight spec."))
    return v
end

function _model_weights(::EqualPerSeries, w, to, counts, label, cap)
    N, S = sum(counts), count(>(0), counts)
    v = Vector{Float64}(undef, N)
    o = 0
    for c in counts
        c == 0 && continue
        v[(o + 1):(o + c)] .= N / (S * c)
        o += c
    end
    return v
end
