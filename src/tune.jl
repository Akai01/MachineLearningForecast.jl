"""
    TuningStrategy

Abstract supertype of tuning search strategies for [`tune`](@ref). Shipped
strategies: [`GridSearch`](@ref) and [`RandomSearch`](@ref).

`tune` is an ask!/tell! loop: it asks the strategy for the next candidate,
scores it with [`backtest`](@ref) and tells the strategy the score. The batch
strategies serve a precomputed candidate list through this loop; a sequential
strategy, such as a Bayesian optimizer defined outside this package, drives it
directly.

# Extending with your own (sequential) strategy

Subtype `TuningStrategy` and implement two methods; `tune` will drive them in
an ask!/tell! loop. The two functions are public but not exported, so import
them first: `import MachineLearningForecast: ask!, tell!`.

- [`ask!`](@ref)`(s::MyStrategy) -> Union{NamedTuple,Nothing}`: return the next
  candidate: a NamedTuple of `Forecaster` field overrides (keys among `:model`,
  `:features`, `:strategy`, `:transform`, `:weights`, `:max_rows`), drawn from your
  search space. Return `nothing` to signal termination.
- [`tell!`](@ref)`(s::MyStrategy, candidate, score)`: receive the result of
  evaluating `candidate`: a `Float64` backtest score (lower is better), or
  `missing` if the candidate failed to evaluate.

Termination is signalled either by `ask!` returning `nothing`, or by the
`max_evals` budget enforced by `tune`. Your strategy owns its search-space
representation (construct it with whatever space description it needs).

# Example
```julia
import MachineLearningForecast: ask!, tell!

mutable struct FirstK <: TuningStrategy
    candidates::Vector{NamedTuple}
    i::Int
end
ask!(s::FirstK) = s.i > length(s.candidates) ? nothing :
                  (c = s.candidates[s.i]; s.i += 1; c)
tell!(s::FirstK, candidate, score) = nothing
```
"""
abstract type TuningStrategy end

"""
    GridSearch()

Exhaustive search over the Cartesian product of the `grid` values passed to
[`tune`](@ref). Deterministic candidate order (first grid key varies fastest);
ties in score are broken by first-seen order.

# Example
```julia
tune(fc, df; grid=(model=[m1, m2], strategy=[Recursive(), Direct(28)]),
     tuner=GridSearch(), horizon=28, initial=730)
```
"""
struct GridSearch <: TuningStrategy end

"""
    RandomSearch(n; rng=Random.default_rng())

Random search: `n` candidates drawn from the `grid` passed to [`tune`](@ref),
sampling each grid key independently and uniformly (with replacement, so
duplicates are possible). Pass an explicit `rng` for reproducibility.

# Example
```julia
using Random
tune(fc, df; grid=(model=models, features=featuresets),
     tuner=RandomSearch(10; rng=Xoshiro(1)), horizon=28, initial=730)
```
"""
struct RandomSearch{R<:Random.AbstractRNG} <: TuningStrategy
    n::Int
    rng::R
    function RandomSearch(n::Integer, rng::Random.AbstractRNG)
        _nobool(n, "RandomSearch n", "Pass the number of candidates to draw, e.g. " *
                "RandomSearch(10).")
        n ≥ 1 || throw(ArgumentError(
            "RandomSearch n must be ≥ 1, got $n. Pass the number of candidates to " *
            "draw, e.g. RandomSearch(10)."))
        new{typeof(rng)}(Int(n), rng)
    end
end
RandomSearch(n::Integer; rng::Random.AbstractRNG=Random.default_rng()) =
    RandomSearch(n, rng)

"""
    ask!(strategy) -> Union{NamedTuple, Nothing}

Ask a [`TuningStrategy`](@ref) for its next candidate: a NamedTuple of
[`Forecaster`](@ref) field overrides (keys among `:model`, `:features`,
`:strategy`, `:transform`, `:weights`, `:max_rows`). Return `nothing` to signal that the
search is finished. The name ends in `!` because a strategy advances its own state on each
call. Part of the public tuning-extension API: implement it for your own strategy
subtypes; see [`TuningStrategy`](@ref) for the full contract. It is not
exported, so import it: `import MachineLearningForecast: ask!`.

# Example
```julia
import MachineLearningForecast: ask!

mutable struct FirstK <: TuningStrategy
    candidates::Vector{NamedTuple}
    i::Int
end
ask!(s::FirstK) = s.i > length(s.candidates) ? nothing :
                  (c = s.candidates[s.i]; s.i += 1; c)

s = FirstK([(strategy=Recursive(),), (strategy=Direct(28),)], 1)
ask!(s)   # (strategy = Recursive(),)
ask!(s)   # (strategy = Direct(28),)
ask!(s)   # nothing: the search is finished
```
"""
function ask! end

"""
    tell!(strategy, candidate, score)

Report an evaluation result back to a [`TuningStrategy`](@ref): `candidate` is
the NamedTuple previously returned by [`ask!`](@ref), and `score` is the
`Float64` mean backtest metric (lower is better) or `missing` if the candidate
failed to evaluate. Part of the public tuning-extension API: implement it for
your own strategy subtypes; see [`TuningStrategy`](@ref) for the full contract.
It is not exported, so import it: `import MachineLearningForecast: ask!, tell!`.

# Example
```julia
import MachineLearningForecast: ask!, tell!

mutable struct Logged <: TuningStrategy
    candidates::Vector{NamedTuple}
    scores::Vector{Union{Missing,Float64}}
end
ask!(s::Logged) = length(s.scores) < length(s.candidates) ?
                  s.candidates[length(s.scores) + 1] : nothing
tell!(s::Logged, candidate, score) = push!(s.scores, score)

s = Logged([(strategy=Recursive(),), (strategy=Direct(28),)], [])
tune(fc, df; tuner=s, horizon=28, initial=730)
s.scores   # each candidate's mean backtest score, or missing if it failed
```
"""
function tell! end

function _validate_grid(grid)
    grid isa NamedTuple || throw(ArgumentError(
        "grid must be a NamedTuple of Forecaster field names to candidate value " *
        "lists, got $(typeof(grid)). Use e.g. grid=(model=[m1, m2], " *
        "strategy=[Recursive(), Direct(28)])."))
    _check_tunable(keys(grid), "grid has", "key", "grid key")
    for (k, v) in pairs(grid)
        (v isa Union{AbstractVector,Tuple}) && !isempty(v) || throw(ArgumentError(
            "grid key :$k must map to a nonempty vector or tuple of candidate " *
            "values, got $(repr(v))."))
    end
    return nothing
end

"Candidates proposed by a batch strategy over a declared grid, in order."
function candidates(::GridSearch, grid::NamedTuple)
    _validate_grid(grid)
    ks = keys(grid)
    combos = vec(collect(Iterators.product(values(grid)...)))
    return [NamedTuple{ks}(combo) for combo in combos]
end

function candidates(t::RandomSearch, grid::NamedTuple)
    _validate_grid(grid)
    ks = keys(grid)
    return [NamedTuple{ks}(map(v -> rand(t.rng, v), values(grid))) for _ in 1:t.n]
end

mutable struct CandidateQueue
    candidates::Vector{NamedTuple}
    i::Int
end
CandidateQueue(cands::Vector{<:NamedTuple}) = CandidateQueue(collect(NamedTuple, cands), 1)

ask!(q::CandidateQueue) = q.i > length(q.candidates) ? nothing :
                          (c = q.candidates[q.i]; q.i += 1; c)
tell!(::CandidateQueue, candidate, score) = nothing

_sequence(t::TuningStrategy, grid) = t
function _sequence(t::Union{GridSearch,RandomSearch}, grid)
    grid === nothing && throw(ArgumentError(
        "$(nameof(typeof(t)))() requires the grid keyword: pass " *
        "grid=(model=[...], features=[...], ...) to tune."))
    _validate_grid(grid)
    return CandidateQueue(candidates(t, grid))
end

"""
    TuneResult

Result of [`tune`](@ref):

- `table`: a columntable (NamedTuple of vectors) with one row per evaluated
  candidate: the overridden parameters (one column per key), `:mean_score`
  and `:std_score` (the mean and standard deviation of the metric across
  backtest folds; `std_score` is `missing` with a single fold), and `:error`
  (the error message if the candidate failed, `missing` otherwise). Failed
  candidates are excluded from ranking.
- `best::Forecaster`: the best candidate spec (NOT fitted).
- `best_fitted::FittedForecaster`: the best spec fitted on all of the data (for a
  `SplitConformal` forecaster the head, fitted on the rows before the cutoff and
  calibrated on the rest).

# Example
```julia
result = tune(fc, df; grid=(strategy=[Recursive(), Direct(28)],),
              horizon=28, initial=730)
result.table.mean_score             # one score per candidate
result.best                         # the winning spec
forecast(result.best_fitted, 28)
```
"""
struct TuneResult
    table::NamedTuple
    best::Forecaster
    best_fitted::FittedForecaster
end

# Keys reusing these would duplicate a column.
const SCORE_COLUMNS = (:mean_score, :std_score, :error)

_ncandidates(r::TuneResult) = length(r.table.mean_score)

# Show only changed hyperparameters, so rows differ.
function _short(x)
    x isa MLJModelInterface.Model || return string(x)
    T = typeof(x)
    fs = collect(fieldnames(T))
    proto = try T() catch; nothing end
    changed = proto === nothing ? fs :
              [f for f in fs if !isequal(getfield(x, f), getfield(proto, f))]
    isempty(changed) && (changed = fs)
    shown = first(changed, 3)
    body = join(("$f=$(getfield(x, f))" for f in shown), ", ")
    return string(nameof(T), "(", body, length(changed) > length(shown) ? ", …)" : ")")
end

function Base.show(io::IO, ::MIME"text/plain", r::TuneResult)
    tbl = r.table
    n = _ncandidates(r)
    nfail = count(!ismissing, tbl.error)
    println(io, "TuneResult: $n candidate$(n == 1 ? "" : "s") evaluated" *
                (nfail > 0 ? " ($nfail failed)" : ""))
    paramkeys = [k for k in keys(tbl) if k ∉ SCORE_COLUMNS]
    okidx = findall(ismissing, tbl.error)
    order = okidx[sortperm(collect(Float64, tbl.mean_score[okidx]))]
    println(io, "Top $(min(5, length(order))) candidates (lower is better):")
    for (rank, i) in enumerate(order[1:min(5, end)])
        params = join(["$k=$(_short(tbl[k][i]))" for k in paramkeys], ", ")
        println(io, "  $rank. $params → ", round(tbl.mean_score[i]; sigdigits=5))
    end
    print(io, "Best spec: ", r.best)
end

Base.show(io::IO, r::TuneResult) =
    print(io, "TuneResult(", _ncandidates(r), " candidates)")

"""
    tune(fc::Forecaster, data; grid=nothing, tuner=GridSearch(), max_evals=nothing,
         horizon, initial=nothing, windows=nothing, step=horizon,
         metric=smape) -> TuneResult

Tune the whole forecasting pipeline on backtest score. Each candidate is a
NamedTuple of [`Forecaster`](@ref) field overrides (e.g. `model`, `features`,
`strategy`); the candidate spec is rebuilt from `fc` with those overrides,
backtested with [`backtest`](@ref)`(spec, data; horizon, initial, step,
metrics=(score=metric,))`, or with `windows` in place of `initial`, and scored by the
mean of `metric` across folds (lower is better). `metric` is one point or scaled metric
([`metric_inputs`](@ref)), e.g. `smape` or `Mase(7)`, checked before any fit. A metric
that scores samples ([`crps`](@ref), [`Coverage`](@ref)) is refused. Pass
exactly one of `initial` and `windows`; `windows` counts each series' folds back from
its own end (see [`backtest`](@ref) for the caveat when the series are not aligned in
calendar time).

- `grid`: NamedTuple mapping `Forecaster` field names (`model`, `features`,
  `strategy`, `transform`, `weights`, `max_rows`) to candidate value lists.
  Required for the batch strategies ([`GridSearch`](@ref), the Cartesian
  product; [`RandomSearch`](@ref), `n` uniform draws). A sequential
  user-defined [`TuningStrategy`](@ref) owns its own space and may ignore it.
  Before any fit, `tune` throws an `ArgumentError` if a batch candidate it
  will evaluate has a `:strategy` that is not a strategy, such as `:recursive`.
- `max_evals`: optional evaluation budget; the loop stops after this many
  candidates even if the strategy proposes more.
- Candidate failures never abort the search: the error is caught, the score
  recorded as `missing` (and reported to the strategy via [`tell!`](@ref)),
  the message stored in the result table's `:error` column, and the candidate
  excluded from ranking. A non-finite mean score (`NaN` or `Inf`) counts as a
  failure. If every candidate fails, `tune` throws an `ArgumentError` listing
  the first five candidates with their overrides, the first error in full and
  the first line of each other error, then the number left out.

Returns a [`TuneResult`](@ref) with the score table, the best spec, and the
best spec fitted on all of `data`. Ties are broken by first-seen order.

With [`SplitConformal`](@ref) candidates are ranked by the published (head) forecasts,
and the best spec is fitted as `fit` does, so `best_fitted` is the calibrated head. A
candidate whose rows `fit` would refuse (too few rows, a `Direct` head too short for its
`max_horizon`, a missing exogenous value, a transform that fails on the head rows or a
calibration prefix) is recorded as failed before any fit. An error that only fitting or
forecasting the model finds, such as a non-finite calibration forecast or a model error on
the head rows, still stops `tune` when the best spec is fitted. Choosing candidates on
rows that include the holdout uses the calibration data, so the chosen forecaster is no
longer provably calibrated (Vovk et al. 2020, Algorithm 3).

# Example
```julia
using EvoTrees
result = tune(fc, df;
    grid = (model    = [EvoTreeRegressor(eta=0.05), EvoTreeRegressor(eta=0.1)],
            features = [FeatureSet(Lag(1), Lag(7)),
                        FeatureSet(Lag(1), Lag(7), Fourier(365.25, 3))]),
    horizon=28, initial=730, step=28, metric=smape)
result.best_fitted   # ready to forecast
```
"""
function tune(fc::Forecaster, data; grid=nothing, tuner::TuningStrategy=GridSearch(),
              max_evals::Union{Nothing,Integer}=nothing,
              horizon::Integer, initial::Union{Nothing,Integer}=nothing,
              windows::Union{Nothing,Integer}=nothing, step::Integer=horizon,
              metric=smape)
    _nobool(max_evals, "max_evals", "Pass the number of candidates to fit, e.g. " *
            "max_evals=10, or nothing for no budget.")
    _nobool(horizon, "tune horizon", "Pass the number of steps each fold forecasts, " *
            "e.g. horizon=28.")
    _nobool(step, "tune step", "Pass how many steps each fold moves the origin, " *
            "e.g. step=$horizon, which equals horizon (the default).")
    max_evals === nothing || max_evals ≥ 1 || throw(ArgumentError(
        "max_evals must be ≥ 1 (or nothing for no budget), got $max_evals."))
    # Check before _warn_fit_count's range sees step=0.
    horizon ≥ 1 || throw(ArgumentError(
        "tune horizon must be ≥ 1, got $horizon. Pass the number of steps each " *
        "fold forecasts, e.g. horizon=28."))
    scheme = _fold_scheme("tune", initial, windows, step)
    step ≥ 1 || throw(ArgumentError(
        "tune step must be ≥ 1, got $step. Pass how many steps each fold moves " *
        "the origin, e.g. step=$horizon, which equals horizon (the default)."))
    _iscallable(metric) || throw(ArgumentError(
        "tune metric must be one metric function, got $(repr(metric)). Pass e.g. " *
        "metric=smape; tune ranks candidates by a single metric."))
    metric_inputs(metric) isa Samples && throw(ArgumentError(
        "tune ranks candidates by a point-forecast metric, but $(repr(metric)) scores " *
        "sampled forecasts, which tune does not produce. Pass a point metric such as " *
        "smape or Mase(12), and compare interval settings with backtest(...; " *
        "metrics=(crps, Coverage(95)))."))
    _check_metric("tune metric", metric)
    tbl = normalize_table(data)
    seq = _sequence(tuner, grid)
    # max_evals truncates the queue: warn only for real fits.
    if seq isa CandidateQueue
        planned = max_evals === nothing ? seq.candidates :
                  seq.candidates[1:min(length(seq.candidates), max_evals)]
        _warn_fit_count(fc, planned, tbl, horizon, scheme)
    end

    cands = NamedTuple[]
    means = Union{Missing,Float64}[]
    stds = Union{Missing,Float64}[]
    errors = Union{Missing,String}[]
    while max_evals === nothing || length(cands) < max_evals
        cand = ask!(seq)
        cand === nothing && break
        cand isa NamedTuple || throw(ArgumentError(
            "ask!($(nameof(typeof(tuner)))) returned $(repr(cand)); the ask!/tell! " *
            "contract requires a NamedTuple of Forecaster field overrides, or " *
            "nothing to stop."))
        m, sd, err = _evaluate_candidate(fc, cand, tbl, horizon, scheme, metric)
        tell!(seq, cand, m)
        push!(cands, cand); push!(means, m); push!(stds, sd); push!(errors, err)
    end
    isempty(cands) && throw(ArgumentError(
        "the tuning strategy proposed no candidates ($(nameof(typeof(tuner)))): ask! " *
        "returned nothing on its first call, so there is nothing to tune. Make ask! " *
        "return at least one NamedTuple of Forecaster field overrides before nothing."))

    table = _tune_table(cands, means, stds, errors)
    ok = findall(!ismissing, means)
    isempty(ok) && throw(ArgumentError(_all_failed_message(cands, errors)))
    best_idx = ok[argmin([means[i] for i in ok])]
    best = reconstruct(fc; cands[best_idx]...)
    best_fitted = fit(best, tbl)
    return TuneResult(table, best, best_fitted)
end

# Capped so a large grid does not bury the first errors.
const MAX_LISTED_FAILURES = 5

function _all_failed_message(cands, errors)
    n = length(cands)
    lines = String[]
    for i in 1:min(n, MAX_LISTED_FAILURES)
        overrides = join(("$k=$(_short(v))" for (k, v) in pairs(cands[i])), ", ")
        err = split(strip(errors[i]), '\n')
        push!(lines, "  candidate $i ($overrides): " * err[1])
        i == 1 && append!(lines, "    " .* err[2:end])
    end
    n > MAX_LISTED_FAILURES && push!(lines, "  ... and $(n - MAX_LISTED_FAILURES) more")
    return "all $n tuning candidates failed to evaluate, so there is nothing to " *
           "rank. Fix the first error listed below, or check horizon, initial and " *
           "the grid (or the tuner's candidates) against the data. Candidates:\n" *
           join(lines, "\n")
end

function _evaluate_candidate(fc, cand, tbl, horizon, scheme, metric)
    try
        cfc = reconstruct(fc; cand...)
        _check_calibratable(cfc.intervals, cfc, tbl)
        res = backtest(cfc, tbl; horizon, _scheme_kwargs(scheme)...,
                       metrics=(score=metric,))
        s = summarize(res)
        m = only(s.mean)
        isfinite(m) || return missing, missing,
            "the metric returned a non-finite mean score ($m) over the backtest " *
            "folds, so this candidate cannot be ranked. The model likely predicts " *
            "NaN or Inf; check its hyperparameters and the training data."
        sd = only(s.nfolds) > 1 ? only(s.std) : missing
        return m, sd, missing
    catch e
        e isa InterruptException && rethrow()
        return missing, missing, sprint(showerror, e)
    end
end

function _tune_table(cands, means, stds, errors)
    ks = Symbol[]
    for c in cands, k in keys(c)
        k in ks || k in SCORE_COLUMNS || push!(ks, k)
    end
    names = Tuple(vcat(ks, collect(SCORE_COLUMNS)))
    cols = Any[[haskey(c, k) ? c[k] : missing for c in cands] for k in ks]
    push!(cols, means); push!(cols, stds); push!(cols, errors)
    return NamedTuple{names}(Tuple(cols))
end

_nfolds(s::FromEnd, fc, tbl, horizon) = s.windows

function _nfolds(s::FromStart, fc, tbl, horizon)
    # Panel folds are cut on distinct timestamps, not on rows.
    span = ispanel(fc) ? length(unique(require_column(tbl, fc.time, "time"))) :
           nrows(tbl)
    return length(s.initial:s.step:(span - horizon))
end

function _warn_fit_count(fc, cands, tbl, horizon, scheme)
    nfolds = _nfolds(scheme, fc, tbl, horizon)
    total = 0
    for (i, c) in enumerate(cands)
        s = get(c, :strategy, fc.strategy)
        s isa ForecastStrategy || throw(ArgumentError(
            "grid key :strategy must hold values such as Recursive() or Direct(28), " *
            "but candidate $i is $(repr(s))."))
        total += nfolds * nmodels(s)
    end
    total > 500 && @warn(
        "tune is about to run $total model fits ($(length(cands)) candidates × " *
        "$nfolds backtest folds × models per fit). This may take a while; " *
        "reduce the grid, increase step, or lower max_evals to shrink it.")
    return nothing
end
