# Leakage and conventions

This page states what the package guarantees against leakage, the conventions
you need to know to read a forecast or a backtest score correctly, how to
choose between [`Recursive`](@ref) and [`Direct`](@ref), and recipes for
evaluation. The recipes for [features](howto/features.md) and
[covariates](howto/covariates.md) have their own pages.
The code blocks here are plain Julia: they show the pattern and are not
run when the documentation is built.

## What the package guarantees

Every target-history feature
([`TargetFeature`](@ref MachineLearningForecast.TargetFeature)) uses only the
target values strictly before the current row's target, so rolling windows and
differences require `lag ≥ 1` and [`Lag`](@ref) requires `k ≥ 1`. A test
compares every built-in feature's training columns with its forecast-time
values and rewrites the target from a row onward to check that earlier rows do
not change. `backtest` fits each fold, including its target transform, on the
rows up to the fold's origin only. The pools and samples of
[`ConformalSeasonalPool`](@ref) are built from the fitted training window only, so a
`backtest` fold's intervals and sample scores never see its actuals; a test changes the
values after fold 1's test window and checks that nothing in fold 1 moves. With
[`SplitConformal`](@ref) a fold fits its head model and calibrates it on the fold's own
rows, and the head sees nothing after the earliest holdout start of any series it
calibrates, so it never sees the rows that measure its errors; the same test runs for it.

[`ExogenousLag`](@ref) reads a covariate only strictly before the row's target, and the
rewrite test covers it: a change to the covariate from a row onward leaves that row and
the earlier rows alone.

Two cases are yours to keep. A [`CustomFeature`](@ref) function must read only
the history it is given. A function that reads a captured series or
`parent(h)` bypasses the guarantee. When the forecaster has a target
transform, the history is the transformed target. A [`ColumnWeights`](@ref)
column must not use information after the row it weights.

## Conventions

**`Lag` under `Direct`.** Under [`Direct`](@ref), `Lag(k)` counts back from the
forecast origin, so at horizon `h` it is `y[t0-k+1]` (`t0` is the index of the
last observed value), not `y[target-k]`; `Lag(m)` is in phase with the target
only when `h = 1 (mod m)`; use `Lag.(1:m)`, which holds an in-phase lag at every
`h`, or [`Recursive`](@ref). The rule is derived in
[What the strategies compute](methods/strategies.md#The-Lag-phase-rule).

**`Exogenous` and `backtest`.** A backtest uses the realised values of the
covariates, so it scores ex-post forecasts (Hyndman & Athanasopoulos 2021,
§7.6). For covariates not known at the origin (a competitor's price, the
weather) this typically understates the error of the real, ex-ante forecast,
which also carries the error of forecasting the covariate. For covariates known
in advance (calendar effects, planned promotions, prices you set) ex-ante and
ex-post agree. A covariate observed only up to the origin belongs in
[`ExogenousLag`](@ref), whose backtest is ex-ante: each fold reads the covariate up
to its origin and no further
([the recipe](howto/covariates.md#Forecast-with-a-covariate-you-know-only-up-to-now)).
With `Exogenous`, supply in the held-out rows the covariate values that were available at
the origin (a forecast, or a column shifted by at least the horizon, as in
[the covariate recipes](howto/covariates.md#Shift-a-covariate-by-at-least-the-horizon)).

**Panel `backtest`.** A fold does not score a series that has no rows up to the
fold's origin, too few of them to train on (it is skipped with a warning), or
no actuals after it, so the set of scored series can change from fold to fold.
With `windows`, each series is cut at its own end, as in the M competitions. If
the series are not aligned in calendar time, the training set of a fold can
contain values from after another series' cutoff, a known pitfall of global
models (Hewamalage, Ackermann & Bergmeir 2023). With `initial`, all series are
cut at the same timestamp, which avoids it.

**Gaps and missing values.** The package refuses a time column with gaps,
duplicates or missing timestamps, and a target with `missing` or non-finite
values. Fill them causally (forward fill, or the mean of past values) before
fitting, because a fill that uses later values, such as interpolation, leaks.
`Exogenous` columns may hold `NaN`, which reaches the model as a missing marker,
but not `missing` or `±Inf`.

**Aggregation of metrics.** Unscaled metrics pool the fold's rows; scaled
metrics are per series, weighted by scored points; [`summarize`](@ref) gives the
unweighted mean over folds. Scaled metrics are those whose
[`metric_inputs`](@ref MachineLearningForecast.metric_inputs) is `Scaled()`, such as
[`mase`](@ref) and [`rmsse`](@ref), or their callable forms [`Mase`](@ref) and
[`Rmsse`](@ref). Scaled metrics follow Hyndman & Koehler
(2006): each series' errors are divided by that series' own training-window
naive error, then averaged over series (here weighted by scored points, our
choice). One series with a constant training window has a zero scale, which
makes that fold's score, and so its mean over folds in [`summarize`](@ref), `Inf`.
Unscaled metrics are pooled across series, so on a panel they are dominated by the
large-scale series; use a scaled metric to compare series of different scale.
On intermittent series (many zeros), MAE-based measures, including MASE, can
favour forecasts close to zero; the M5 competition used a squared-error scaled
measure (RMSSE) for this reason (Makridakis, Spiliotis & Assimakopoulos 2022);
use [`rmsse`](@ref) for such series. Both take the scale from the whole training
window; for the M5 rule, which starts it at the first non-zero value, see the recipe
below.

**Tuning base models with MLJ.** If you tune the base model with MLJ's
`TunedModel`, prefer `TimeSeriesCV` to `CV()`. Plain K-fold CV trains on rows
that come after some of its test rows. For a stationary series, pure lag
features and a model whose one-step residuals are not autocorrelated, this does
not bias the estimate (Bergmeir, Hyndman & Koo 2018); it does for a trending or
otherwise non-stationary series (Cerqueira, Torgo & Mozetič 2020) or when the
model underfits and its residuals are autocorrelated. The result does not cover
covariates or multi-step targets. `TimeSeriesCV` never trains on rows after its
test rows on a single series, so it avoids these problems there. On a panel the
pooled frame is ordered by series, not by time, so score on a validation window
or use `tune` instead. [Tuning the models](tuning.md) scores on a validation
window that comes after the training window.

## Choosing a strategy

[`Recursive`](@ref) fits one model on one-step-ahead rows and runs it on its own earlier
predictions; [`Direct`](@ref) fits one model per step `1..max_horizon` and feeds nothing
back. Neither is better in general: compare both with [`backtest`](@ref), or let
[`tune`](@ref) search over `strategy`. [What the strategies compute](methods/strategies.md)
has the training pairs, the `Lag` rule and the trade-off, with the sources.

## Probabilistic forecasts

[`SplitConformal`](@ref) (intervals around any model) and [`ConformalSeasonalPool`](@ref)
(the seasonal naive forecast) with the `levels` keyword of [`forecast`](@ref) and
[`backtest`](@ref) give intervals and predictive samples. Levels are percentages in (1,
100), never fractions; `y_hat` stays the point forecast; the draws are reproducible on the
same Julia version, and every series (and fold) starts from a copy of the same generator
(`SplitConformal` has no generator: its samples are deterministic error paths);
sample scores pool the rows of a fold; neither method has a coverage guarantee.
[Probabilistic forecasts](probabilistic.md) gives the details, a worked example and the
choices that are ours.

## Recipes

The recipes for features and covariates run when the documentation is built, and live on
their own pages:

- [Add your own features and transforms](howto/features.md): a holiday feature, the
  median, a weighted mean and zero counts of the history, and a target transform of your own.
- [Work with covariates](howto/covariates.md): which feature a covariate needs, a
  covariate known only up to now, a constant per series, a parent total, and a covariate
  shifted by at least the horizon.

The recipes for evaluation follow. Each assumes `df` is a daily series with the time column
`:ds` and the target `:y`. The recipes were run on small synthetic series before
they were written down. These blocks are plain Julia and are not run by the documentation
build.

### Scaling from the first non-zero value (the M5 rule)

[`mase`](@ref) and [`rmsse`](@ref) take the scale from the whole training window
(Hyndman & Koehler 2006; Hyndman & Athanasopoulos 2021, §5.8). The M5 competition
computed it only from the first non-zero value on, because products there launch
late and the leading zeros mean "not yet launched" (Makridakis, Spiliotis &
Assimakopoulos 2022; M Open Forecasting Center 2020). To score that way, trim
`y_train` to start at its first non-zero value, that value included, and delegate:

```julia
using MachineLearningForecast
import MachineLearningForecast: metric_inputs, Scaled

function from_first_nonzero(y_train)
    i = findfirst(!iszero, y_train)
    return i === nothing ? y_train : y_train[i:end]
end

rmsse_m5(y, ŷ; y_train, m = 1) = rmsse(y, ŷ; y_train = from_first_nonzero(y_train), m)
mase_m5(y, ŷ; y_train, m = 1) = mase(y, ŷ; y_train = from_first_nonzero(y_train), m)
metric_inputs(::typeof(rmsse_m5)) = Scaled()
metric_inputs(::typeof(mase_m5)) = Scaled()

rmsse_m5([2.0, 3.0], [2.0, 2.0]; y_train = [0.0, 0.0, 0.0, 4.0, 6.0, 5.0, 7.0])
```

Pass `rmsse_m5` or `mase_m5` to [`backtest`](@ref) or [`tune`](@ref) like any
metric. A metric with a fixed `m`, such as `Mase(12)`, is a plain `const` (see
`mase12` in [Models](models.md)).

Trim only when leading zeros mean "not yet launched". Where they are genuine zero
demand, they belong to the series and trimming discards them. An all-zero window has
nothing to trim, so it is passed on unchanged: the scale is zero, and the metric warns
and returns `Inf`, as `rmsse` and `mase` do for any constant window; the same happens
when the values from the first non-zero on are constant. A window with `m` or fewer
values from its first non-zero value on is too short for the scale, so `rmsse` and
`mase` throw their usual `ArgumentError` (`length(y_train) > m`), and a `backtest`
over such a series fails.

### Scores per horizon step and per series

`BacktestResult.forecasts` has one row per fold, step and series with `:step`,
`:y` and `:y_hat` (and the id column for a panel), so any score is a few lines.
This one scores `panel_fc`, `train` and `H` from the recipe
[Use a parent total as a covariate](howto/covariates.md#Use-a-parent-total-as-a-covariate):

```julia
using Statistics
r = backtest(panel_fc, train; horizon = H, windows = 3)
f = r.forecasts
err = abs.(f.y .- f.y_hat)
by_step = [mean(err[f.step .== s]) for s in sort(unique(f.step))]
by_series = Dict(id => mean(err[f.id .== id]) for id in unique(f.id))
```

### A naive forecaster as a baseline

A model that returns `y_lag_1` is a naive forecaster: under `Recursive` every
step repeats the last observed value. Backtesting it gives the score to beat.

`NaiveLast` is an MLJ model, so it needs MLJModelInterface (for `MMI`) and
Tables.jl in your own environment.

```julia
using Tables
import MLJModelInterface as MMI

mutable struct NaiveLast <: MMI.Deterministic end
MMI.fit(::NaiveLast, verbosity, X, y) = (nothing, nothing, NamedTuple())
MMI.predict(::NaiveLast, fitresult, Xnew) =
    collect(Float64, Tables.getcolumn(Xnew, :y_lag_1))
MMI.input_scitype(::Type{NaiveLast}) = MMI.Table(MMI.Continuous)
MMI.target_scitype(::Type{NaiveLast}) = AbstractVector{MMI.Continuous}

naive = Forecaster(NaiveLast(); features = FeatureSet(Lag(1)), freq = Day(1))
summarize(backtest(naive, df; horizon = 7, windows = 3, metrics = (mae, smape)))
```

A base model must not keep the table `predict` receives. `forecast` reuses its
columns at later steps, so a model that stores `Xnew`, or a column of it, can see it
change afterwards. Copy what you need, as `collect(Float64, ...)` does above.

### A seasonal naive forecaster as a baseline

Naive and seasonal naive forecasts are the standard benchmarks (Hyndman &
Athanasopoulos 2021, §5.2). When the data are seasonal with period `m`, backtest
[`SeasonalNaive`](@ref)`(m)`: a model that returns `y_lag_m`, with `Lag(m)` as the
only feature, under `Recursive`. For a horizon above `m` the fed-back
predictions equal the lagged values, so each step repeats the value one or more
seasons earlier, which is the seasonal naive forecast. Under `Direct` it does
not: `Lag(m)` is then `y[t0-m+1]` at every step, as explained above.

```julia
m = 7
snaive = Forecaster(SeasonalNaive(m); features = FeatureSet(Lag(m)), freq = Day(1))
summarize(backtest(snaive, df; horizon = 14, windows = 3, metrics = (mae, smape)))
```

The sources cited on these pages are listed under [References](references.md).
