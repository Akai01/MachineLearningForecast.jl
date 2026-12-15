"""
    FeatureSet(features::AbstractFeature...)
    FeatureSet(features::AbstractVector{<:AbstractFeature})

An ordered collection of features. Order matters: it fixes the column order of
the design matrix fed to the model. Output column names must be unique across
the whole set.

# Example
```julia
FeatureSet(Lag(1), Lag(7), RollingMean(7), Calendar(:dayofweek), Fourier(365.25, 3))
```
"""
struct FeatureSet
    features::Vector{AbstractFeature}
    function FeatureSet(features::Vector{AbstractFeature})
        isempty(features) && throw(ArgumentError(
            "FeatureSet needs at least one feature, e.g. FeatureSet(Lag(1))."))
        names = reduce(vcat, outputnames.(features))
        if !allunique(names)
            dups = unique([n for n in names if count(==(n), names) > 1])
            throw(ArgumentError(
                "FeatureSet produces duplicate column " *
                "name$(length(dups) == 1 ? "" : "s") " *
                "$(join(repr.(dups), ", ")). Remove the duplicated feature(s) or rename " *
                "exogenous/custom columns."))
        end
        for f in features
            isempty(_pastcolumns(f)) && continue
            anchor(f) isa AtTarget && throw(ArgumentError(
                "feature $f reads covariate histories (pastcolumns = " *
                "$(repr(pastcolumns(f)))) but its anchor is AtTarget. An AtTarget " *
                "feature is served the history fixed at the forecast origin while " *
                "training gives it the history before the target row, so its " *
                "training and forecast values differ (a train/serve mismatch). " *
                "Define MachineLearningForecast.anchor(f::$(nameof(typeof(f)))) = " *
                "MachineLearningForecast.AtOrigin() and read the history as " *
                "p[length(ctx.y) + 1 - k]. If it also reads ctx.t, split it into a " *
                "TimeFeature and a history feature."))
        end
        new(copy(features))
    end
end
FeatureSet(fs::AbstractFeature...) = FeatureSet(collect(AbstractFeature, fs))
# Arrays are invariant: accept Vector{Lag} and similar.
FeatureSet(fs::AbstractVector{<:AbstractFeature}) = FeatureSet(collect(AbstractFeature, fs))

Base.iterate(fs::FeatureSet, s...) = iterate(fs.features, s...)
Base.length(fs::FeatureSet) = length(fs.features)
Base.eltype(::Type{FeatureSet}) = AbstractFeature
Base.:(==)(a::FeatureSet, b::FeatureSet) = a.features == b.features
Base.hash(fs::FeatureSet, h::UInt) = hash(fs.features, hash(FeatureSet, h))
Base.show(io::IO, fs::FeatureSet) =
    print(io, "FeatureSet(", join(string.(fs.features), ", "), ")")

"""
    outputnames(fs::FeatureSet) -> Vector{Symbol}

All output column names produced by the set, in stable order (feature order,
then each feature's own column order).
"""
outputnames(fs::FeatureSet) = reduce(vcat, outputnames.(fs.features))

"""
    minhistory(fs::FeatureSet) -> Int

The number of leading rows for which at least one feature is undefined; these
rows are dropped from the training frame.
"""
minhistory(fs::FeatureSet) = maximum(minhistory.(fs.features); init=0)

"""
    anchors(fs::FeatureSet) -> Vector{Anchor}

The [`anchor`](@ref) of every column of [`outputnames`](@ref)`(fs)`, in the same
order: [`AtOrigin`](@ref) columns describe the target's own history and belong to
the *feature* row, [`AtTarget`](@ref) columns (time, exogenous) belong to the *target*
row. `Direct` fitting shifts the two groups independently, see `_pairs` and
`_design` in `src/forecaster.jl`.

# Example
```julia
anchors(FeatureSet(Lag(1), Calendar(:month, :year)))
# Anchor[AtOrigin(), AtTarget(), AtTarget()]
```
"""
function anchors(fs::FeatureSet)
    out = Anchor[]
    for f in fs
        a = anchor(f)
        for _ in outputnames(f)
            push!(out, a)
        end
    end
    return out
end

"The user columns the features read, from `inputcolumns` (empty if none)."
function exogenous_columns(fs::FeatureSet)
    cols = Symbol[]
    for f in fs.features
        append!(cols, inputcolumns(f))
    end
    return cols
end

"The user columns whose history features read: `pastcolumns`, unique, in order."
function past_columns(fs::FeatureSet)
    cols = Symbol[]
    for f in fs.features, c in pastcolumns(f)
        c in cols || push!(cols, c)
    end
    return cols
end

function _past_history(fs::FeatureSet, tbl::NamedTuple, t)
    past = Dict{Symbol,Vector{Float64}}()
    for f in fs.features, c in pastcolumns(f)
        if haskey(past, c)
            _check_past(f, past[c], c, t)
        else
            past[c] = _past_column(tbl, c, f, t)
        end
    end
    return past
end

"""
    build_training_frame(fs, tbl, target, time, rows=1:nrows(tbl); step0=0) -> (X, y, keep)

Materialize every feature over the training columntable `tbl` and assemble the
design matrix. Returns `X` (a columntable of the feature columns only, all
`Float64`, in stable order), `y::Vector{Float64}` (the target for the kept
rows), and `keep::BitVector` (the kept-row mask over the original rows). The
first `minhistory(fs)` rows are dropped because at least one target feature is
undefined there. Errors report row `i` of `tbl` as row `rows[i]` of the user's
table. `step0` is the step index (`ctx.step`, see [`FeatureContext`](@ref)) of the
first row of `tbl`: row `i` has step `step0 + i - 1`. A panel passes it so that every
series shares one calendar.
"""
function build_training_frame(fs::FeatureSet, tbl::NamedTuple, target::Symbol,
                              time::Symbol, rows=1:nrows(tbl); step0::Integer=0)
    y = target_vector(tbl, target, rows)
    t = require_column(tbl, time, "time")
    out = ColumnAccumulator()
    series = TrainingSeries(y, t, tbl, Int(step0))
    for f in fs
        materialize!(out, f, series)
    end
    mh = minhistory(fs)
    n = length(y)
    n > mh || throw(ArgumentError(
        "not enough data: the feature set needs $mh history rows before the first " *
        "usable training row, but the data has only $n rows. Provide at least " *
        "$(mh + 1) rows or reduce lags/windows."))
    keep = falses(n)
    keep[(mh + 1):n] .= true
    # Missing inputs are stored as missing, so check here.
    for (name, col) in out
        for i in (mh + 1):n
            ismissing(col[i]) && throw(ArgumentError(
                "feature column :$name has a missing value at row $(rows[i]) " *
                "(time $(t[i])). Missing values in exogenous columns are not " *
                "supported; impute or drop them before fitting."))
        end
    end
    X = NamedTuple{Tuple(first.(out))}(
        Tuple(convert(Vector{Float64}, col[(mh + 1):n]) for (_, col) in out))
    return X, y[keep], keep
end
