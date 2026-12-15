"""
    normalize_table(data) -> NamedTuple

Normalize any Tables.jl-compatible source (NamedTuple of vectors, vector of
NamedTuples, DataFrame, CSV.File, ...) to a columntable, a `NamedTuple` of
column vectors. Throws an `ArgumentError` if `data` does not satisfy the
Tables.jl interface. Columns are never mutated by MachineLearningForecast.
"""
function normalize_table(data)
    Tables.istable(data) || throw(ArgumentError(
        "expected a Tables.jl-compatible table (NamedTuple of vectors, DataFrame, " *
        "CSV.File, ...), got $(typeof(data)). Convert your data to a table first."))
    tbl = Tables.columntable(data)
    if !isempty(tbl)
        lens = map(length, values(tbl))
        if !allequal(lens)
            pairs_ = join((":$k has $(length(v)) row$(length(v) == 1 ? "" : "s")"
                           for (k, v) in pairs(tbl)), ", ")
            throw(ArgumentError(
                "table columns have unequal lengths ($pairs_). Every column must " *
                "have the same number of rows; check how the table was built."))
        end
    end
    return tbl
end

# A Bool is an Integer; a wider Integer may overflow Int.
function _nobool(x, what::AbstractString, fix::AbstractString; noun="whole number")
    x isa Bool && throw(ArgumentError(
        "$what must be a $noun, not the Bool $x. $fix"))
    if x isa Integer && !(typemin(Int) ≤ x ≤ typemax(Int)) && noun == "whole number"
        throw(ArgumentError(
            "$what must be a whole number between $(typemin(Int)) and " *
            "$(typemax(Int)), got $x. $fix"))
    end
    return nothing
end

# Callers get an ArgumentError, not a MethodError.
function _whole(x, what::AbstractString, fix::AbstractString)
    x isa Integer || throw(ArgumentError(
        "$what must be a whole number, got $(repr(x)). $fix"))
    _nobool(x, what, fix)
end

"""
    MonthEnd(k=1)

A frequency for month-end data: a step of `k` calendar months that lands on the last day
of the month. Pass it as `freq` to [`Forecaster`](@ref) when the series is Jan 31, Feb 28
(or 29), Mar 31, Apr 30, ... `MonthEnd(3)` steps by quarters and `MonthEnd(12)` by years:
from a Mar 31 start they give quarter ends, from a Dec 31 start year ends. Every series
must start at a month end, else `fit` throws an `ArgumentError`. For a `DateTime` the date
part is checked and every row keeps the time of day of the first timestamp: a different
time of day is off the grid.

`Month(1)` keeps the day of the month of the first timestamp, clamped to the month's
length, so it follows month ends only from a start on the 31st of a 31-day month (Jan,
Mar, May, Jul, Aug, Oct, Dec); from Feb 28 it gives Mar 28 and from Apr 30 it gives May
30, and `fit` then reports an off-grid timestamp. `MonthEnd(1)` gives the month ends from
any month-end start, and the same grid as `Month(1)` from a 31st. It is not a
`Dates.Period`: it works with `+` and `-` on a `Date` or `DateTime` and with an integer
factor on the left (`3 * MonthEnd(1)`), and a non-positive `k` is refused by `Forecaster`,
like `Month(0)`.

# Examples
```julia
Date(2021, 2, 28) + MonthEnd(1)                  # 2021-03-31 (Month(1) gives 2021-03-28)
Date(2021, 1, 31) + 3 * MonthEnd(1)              # 2021-04-30
DateTime(2021, 1, 31, 13, 30) + MonthEnd(1)      # 2021-02-28T13:30:00

ds = [Date(2021, 2, 28) + g * MonthEnd(1) for g in 0:35]   # 36 month ends
fc = Forecaster(EvoTreeRegressor(); features=FeatureSet(Lag(1), Lag(12)),
                freq=MonthEnd(1))
forecast(fit(fc, (ds=ds, y=rand(36))), 3).ds     # 2024-02-29, 2024-03-31, 2024-04-30
qfc = Forecaster(EvoTreeRegressor(); features=FeatureSet(Lag(1)), freq=MonthEnd(3))
```
"""
struct MonthEnd
    k::Int
    function MonthEnd(k::Integer=1)
        _nobool(k, "MonthEnd k", "Pass e.g. MonthEnd(1).")
        return new(k)
    end
end

Base.show(io::IO, m::MonthEnd) = print(io, "MonthEnd(", m.k, ")")
Base.broadcastable(m::MonthEnd) = Ref(m)
Base.:*(n::Integer, m::MonthEnd) = MonthEnd(n * m.k)

# Not lastdayofmonth: it drops the time of a DateTime.
_monthend(t) = t + Day(daysinmonth(t) - day(t))
Base.:+(t::Union{Date,DateTime}, m::MonthEnd) = _monthend(t + Month(m.k))
Base.:-(t::Union{Date,DateTime}, m::MonthEnd) = _monthend(t - Month(m.k))

"The frequencies a series can have: a `Dates.Period` or a `MonthEnd`."
const Frequency = Union{Dates.Period,MonthEnd}

_positive(f::Dates.Period) = f > zero(f)
_positive(m::MonthEnd) = m.k > 0

# Only MonthEnd needs the first timestamp on its anchor.
_check_start(t, time::Symbol, freq) = nothing
function _check_start(t, time::Symbol, freq::MonthEnd)
    day(t) == daysinmonth(t) || throw(ArgumentError(
        "time column :$time starts at $t, which is not a month end, but " *
        "freq=$freq steps from month end to month end. Start the series at a " *
        "month end, or use freq=Month($(freq.k)) to step from the same day of each " *
        "month."))
end

# Month(k) misses month ends from Feb or a 30-day month.
_monthend_hint(t, freq) = ""
function _monthend_hint(t, freq::Month)
    day(t) == daysinmonth(t) || return ""
    return " If the data are month ends, use freq=MonthEnd($(freq.value))."
end

"Number of rows of a columntable."
nrows(tbl::NamedTuple) = isempty(tbl) ? 0 : length(first(tbl))

"Rows `r` of a columntable, as a columntable (columns are copied slices)."
row_subset(tbl::NamedTuple, r) = map(v -> v[r], tbl)

function require_column(tbl::NamedTuple, col::Symbol, what::AbstractString)
    haskey(tbl, col) || throw(ArgumentError(
        "$what column :$col not found in the data. Available columns: " *
        "$(isempty(tbl) ? "none, the table has no columns" : join(keys(tbl), ", ")). " *
        "Pass $what= with the name of your $what column, or rename it to :$col."))
    return tbl[col]
end

"""
    validate_time_column(t, time, freq, rows=eachindex(t))

Validate that the time column `t` (named `time`, for error messages) is sorted,
free of duplicates, and gap-free with respect to the step `freq`. Throws an
`ArgumentError` describing the first offending timestamp otherwise, reporting
element `i` of `t` as row `rows[i]` of the user's table.
"""
function validate_time_column(t::AbstractVector, time::Symbol, freq, rows=eachindex(t))
    n = length(t)
    n ≥ 1 || throw(ArgumentError("time column :$time is empty. Provide at least one row."))
    if any(ismissing, t)
        i = findfirst(ismissing, t)
        throw(ArgumentError(
            "time column :$time contains missing values (first at row $(rows[i])). " *
            "Every row must carry a timestamp; drop or fill those rows before fitting."))
    end
    applicable(+, t[1], freq) || throw(ArgumentError(
        "time column :$time has element type $(eltype(t)), which does not support " *
        "`+ $freq`. The time column must be a Date/DateTime (or another type " *
        "supporting `+` with $(typeof(freq))). If these are strings, parse them " *
        "first, e.g. `Date.(col, dateformat\"yyyy-mm-dd\")`."))
    t[1] + freq > t[1] || throw(ArgumentError(
        "freq=$freq does not advance the time column; the frequency must be a " *
        "positive period, e.g. Day(1) or Month(1)."))
    _check_start(t[1], time, freq)
    issorted(t) || begin
        i = findfirst(i -> t[i] < t[i-1], 2:n) + 1
        throw(ArgumentError(
            "time column :$time is not sorted; row $(rows[i]) ($(t[i])) comes after " *
            "$(t[i-1]). Sort your data by :$time before fitting."))
    end
    ndup = 0
    firstdup = nothing
    ngap = 0
    firstgap = nothing
    # Anchor at t[1] so month-end series stay on the grid.
    g = 0
    for i in 2:n
        if t[i] == t[i-1]
            ndup += 1
            firstdup === nothing && (firstdup = t[i])
            continue
        end
        gprev = g
        g += 1
        while t[1] + g * freq < t[i]
            g += 1
        end
        t[1] + g * freq == t[i] || throw(ArgumentError(
            "time column :$time has the timestamp $(t[i]) at row $(rows[i]), which " *
            "does not lie on the freq=$freq grid starting at $(t[1]). Resample your " *
            "data onto a regular grid, or pass the freq the data actually uses." *
            _monthend_hint(t[1], freq)))
        # Count discontinuities, not rows after a gap.
        if g > gprev + 1
            ngap += 1
            firstgap === nothing && (firstgap = t[i-1])
        end
    end
    ndup == 0 || throw(ArgumentError(
        "time column :$time has $ndup duplicate timestamp$(ndup == 1 ? "" : "s"); " *
        "first duplicate at $firstdup. Aggregate or deduplicate your data before fitting."))
    ngap == 0 || throw(ArgumentError(
        "time column :$time has $ngap gap$(ngap == 1 ? "" : "s") for freq=$freq; " *
        "first gap after $firstgap. Reindex your data or resample before fitting."))
    return nothing
end

"""
    future_grid(t_start, freq, n_train, h) -> Vector

The `h` timestamps continuing a training series of `n_train` rows that began at
`t_start`: `t_start + (n_train - 1 + s) * freq` for `s in 1:h`.

Anchored at `t_start` rather than stepping from the last timestamp, so that
Month/Year steps behave consistently with [`validate_time_column`](@ref): a
month-end series (Jan 31, Feb 29, Mar 31, ...) continues to Apr 30, May 31
instead of drifting to the 29th/30th. For Day/Week/Hour steps the two are
identical.
"""
future_grid(t_start, freq, n_train::Integer, h::Integer) =
    [t_start + (n_train - 1 + s) * freq for s in 1:h]

"""
    _steps_between(a, b, freq) -> Int

The number of whole `freq` steps from `a` to `b ≥ a` on the grid anchored at
`a`, as in [`validate_time_column`](@ref), rounded down when `b` is off it.
"""
function _steps_between(a, b, freq)
    hi = 1
    while a + hi * freq ≤ b
        hi *= 2
    end
    # Invariant: a + lo * freq ≤ b < a + hi * freq.
    lo = hi ÷ 2
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        a + mid * freq ≤ b ? (lo = mid) : (hi = mid)
    end
    return lo
end

"""
    target_vector(tbl, target, rows=1:nrows(tbl)) -> Vector{Float64}

Extract and validate the target column: must exist, contain no `missing`
values, and be convertible to `Float64`. Row `i` of `tbl` is reported as row
`rows[i]` of the user's table.
"""
function target_vector(tbl::NamedTuple, target::Symbol, rows=1:nrows(tbl))
    col = require_column(tbl, target, "target")
    if any(ismissing, col)
        i = findfirst(ismissing, col)
        throw(ArgumentError(
            "target column :$target contains missing values (first at row $(rows[i])). " *
            "Impute or drop missing targets before fitting."))
    end
    eltype(col) <: Union{Real,Missing} || throw(ArgumentError(
        "target column :$target has element type $(eltype(col)); expected a Real " *
        "(numeric) target. Convert it to numbers before fitting, e.g. " *
        "parse.(Float64, col) for strings or Float64.(col) for a Vector{Any} of " *
        "numbers."))
    vals = Float64.(col)
    j = findfirst(!isfinite, vals)
    j === nothing || throw(ArgumentError(
        "target column :$target contains the non-finite value $(vals[j]) at row " *
        "$(rows[j]). Impute, drop, or clip non-finite targets before fitting; they " *
        "propagate silently through lag features into every forecast."))
    return vals
end
