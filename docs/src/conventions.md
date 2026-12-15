# Leakage and conventions

This page states what the package guarantees against leakage, the conventions
you need to know to read a forecast or a backtest score correctly, and how to
choose between [`Recursive`](@ref) and [`Direct`](@ref). The few code blocks run when the
documentation is built, and the sentences that quote their output are checked by assertions
that the page hides. The [recipes](#Recipes) have their own pages.

## What the package guarantees

Every target-history feature
([`TargetFeature`](@ref MachineLearningForecast.TargetFeature)) uses only the
target values strictly before the current row's target, so rolling windows and
differences require `lag ≥ 1` and [`Lag`](@ref) requires `k ≥ 1`; a feature that
would read the current row is refused when it is built:

```@example conv
using MachineLearningForecast, Dates
using MLJDecisionTreeInterface: DecisionTreeRegressor

errmsg(f) = try f(); "(no error)" catch e
    e isa ArgumentError ? e.msg : rethrow()
end

m_lag, m_roll = errmsg(() -> Lag(0)), errmsg(() -> RollingMean(7; lag = 0))
@assert occursin("must be ≥ 1", m_lag) && occursin("leak", m_lag) # hide
@assert occursin("must be ≥ 1", m_roll) && occursin("leakage", m_roll) # hide
println(m_lag)
println(m_roll)
```

A test also
compares every built-in feature's training columns with its forecast-time
values and rewrites the target from a row onward to check that earlier rows do
not change. `backtest` fits each fold, including its target transform, on the
rows up to the fold's origin only (on a panel with `windows`, see **Panel `backtest`**
below). The pools and samples of
[`ConformalSeasonalPool`](@ref) are built from the fitted training window only, so a
`backtest` fold's intervals and sample scores never see its actuals; a test changes the
values after fold 1's test window and checks that nothing in fold 1 moves. With
[`SplitConformal`](@ref) a fold fits its head model and calibrates it on the fold's own
rows, and the head sees nothing after the earliest holdout start of any series it
calibrates, so it never sees the rows that measure its errors; the same test runs for it.

[`ExogenousLag`](@ref) reads a covariate only strictly before the row's target, and the
rewrite test covers it: a change to the covariate from a row onward leaves that row and
the earlier rows alone. [`StaticCovariate`](@ref) reads the constant of a series from the
rows before the row, and the constant cannot change within a series, so the feature
itself cannot leak. How you computed the constant is yours to keep: a constant from the
whole series, such as its mean or a target encoding, contains the future of every
`backtest` fold.

Two cases are yours to keep. A [`CustomFeature`](@ref) function must read only
the history it is given. A function that reads a captured series or
`parent(h)` bypasses the guarantee. When the forecaster has a target
transform, the history is the transformed target. A [`ColumnWeights`](@ref)
column must not use information after the row it weights.

## Conventions

**`Lag` under `Direct`.** Under [`Direct`](@ref), `Lag(k)` reads `y[T+1-k]` at every
horizon (`T` is the last observed row), not `y[T+h-k]`, so `Lag(m)` is in phase only when
`h = 1 (mod m)`; use `Lag.(1:m)` or [`Recursive`](@ref). The rule is derived in
[the `Lag` phase rule](methods/strategies.md#The-Lag-phase-rule).

**`Exogenous` and `backtest`.** A backtest uses the realised values of the covariates, so it
scores ex-post forecasts, optimistic for a covariate not known at the origin
([ex-ante and ex-post](methods/evaluation.md#Ex-ante-and-ex-post)). A covariate observed only
up to the origin belongs in [`ExogenousLag`](@ref), whose backtest is ex-ante
([the recipe](howto/covariates.md#Forecast-with-a-covariate-you-know-only-up-to-now)). With
`Exogenous`, a column shifted by at least the horizon is known at every fold origin, so its
backtest is ex-ante as well
([the covariate recipes](howto/covariates.md#Shift-a-covariate-by-at-least-the-horizon));
with several folds, a forecast of the covariate made at each origin cannot be held in the
one table that `backtest` reads.

**Panel `backtest`.** With `windows`, each series is cut at its own end, as in the M
competitions. If the series are not aligned in calendar time, the training set of a fold can
contain values from after another series' cutoff, a known pitfall of global models
(Hewamalage, Ackermann and Bergmeir 2023). With `initial`, all series are cut at the same
timestamp, which avoids it. A fold skips a series that has too few rows to train on, with a
warning, so the set of scored series can change from fold to fold
([the folds](methods/evaluation.md#The-folds)).

**Month-end data.** `freq = Month(1)` keeps the day of the month of the first timestamp, so
it follows month ends only from a start on the 31st of a 31-day month; a month-end series
that starts on Feb 28 or on a 30th is refused as off the grid, with a pointer to the fix.
Use [`MonthEnd`](@ref)`(k)` for data stamped with the last day of each month: `MonthEnd(1)`
steps from any month end to the next (Feb 28, Mar 31, Apr 30, ...) and gives the same grid
as `Month(1)` from a 31st; `MonthEnd(3)` steps by quarters and `MonthEnd(12)` by years.
Every series must start at a month end (the date part of a `DateTime`, whose time of day is
kept), else `fit` refuses it.

**Gaps and missing values.** The package refuses a time column with gaps,
duplicates or missing timestamps, and a target with `missing` or non-finite
values. Fill them causally (forward fill, or the mean of past values) before
fitting, because a fill that uses later values, such as interpolation, leaks.
`Exogenous` columns may hold `NaN`, which is passed to the model unchanged (whether the
model reads it as missing depends on the model), but not `missing` or `±Inf`.

The refusals and the causal fill, on a daily series of 90 rows (the blocks of this page share
the imports and `errmsg` of the first). The message of each refusal names what was wrong:

```@example conv
t = collect(Date(2022, 1, 1):Day(1):Date(2022, 3, 31))
y = [10 + 2 * sin(2π * i / 7) + 0.1 * cos(i^2) for i in 1:90]
x = [i % 7 == 0 ? 1.0 : 0.0 for i in 1:90]
f = Forecaster(DecisionTreeRegressor(max_depth = 3, rng = 1);
               features = FeatureSet(Lag(1), Lag(7), Exogenous(:x)), freq = Day(1))

keep = [1:40; 42:90]
x_nan = [x[1:9]; NaN; x[11:90]]
x_missing = Union{Missing,Float64}[x[1:9]; missing; x[11:90]]
x_inf = [x[1:9]; Inf; x[11:90]]
y_missing = Union{Missing,Float64}[y[1:39]; missing; y[41:90]]
refusals = (
    gap = errmsg(() -> fit(f, (ds = t[keep], y = y[keep], x = x[keep]))),
    duplicate = errmsg(() -> fit(f, (ds = [t[1:39]; t[39]; t[41:90]], y = y, x = x))),
    missing_target = errmsg(() -> fit(f, (ds = t, y = y_missing, x = x))),
    nan_target = errmsg(() -> fit(f, (ds = t, y = [y[1:39]; NaN; y[41:90]], x = x))),
    missing_covariate = errmsg(() -> fit(f, (ds = t, y = y, x = x_missing))),
    inf_covariate = errmsg(() -> fit(f, (ds = t, y = y, x = x_inf))),
    missing_time = errmsg(() -> fit(f, (ds = Union{Missing,Date}[missing; t[2:90]],
                                        y = y, x = x))),
)
@assert occursin("gap", refusals.gap) && occursin("duplicate", refusals.duplicate) # hide
@assert occursin("missing", refusals.missing_target) && occursin("NaN", refusals.nan_target) # hide
@assert occursin("missing", refusals.missing_covariate) && occursin("Inf", refusals.inf_covariate) # hide
@assert refusals.missing_time != "(no error)" && occursin("missing", refusals.missing_time) # hide
foreach(println, values(refusals))
```

A `NaN` in an `Exogenous` column is accepted. You fill a hole in the target, which the
package refuses, with the last value before it, which uses nothing from the future, and
then the series fits and forecasts:

```@example conv
future = (ds = t[end] .+ Day.(1:3), x = [1.0, 0.0, 0.0])
fit_nan = fit(f, (ds = t, y = y, x = x_nan))

y_hole = [y[1:39]; NaN; y[41:90]]
y_filled = accumulate((prev, v) -> isnan(v) ? prev : v, y_hole)
@assert y_filled[40] == y[39] && y_filled[41:end] == y[41:end] # hide
@assert length(forecast(fit_nan, 3; future).y_hat) == 3 # hide
fc_nan = forecast(fit_nan, 3; future).y_hat
fc_filled = forecast(fit(f, (ds = t, y = y_filled, x = x)), 3; future).y_hat
@assert all(isfinite, fc_nan) && all(isfinite, fc_filled) # hide
@assert all(abs.(fc_filled .- y[end]) .< 5) # hide
(nan_covariate = round.(fc_nan; digits = 1), filled_target = round.(fc_filled; digits = 1))
```

**Aggregation of metrics.** Unscaled metrics pool the fold's rows, so on a panel the
large-scale series dominate. Scaled metrics, those whose
[`metric_inputs`](@ref MachineLearningForecast.metric_inputs) is `Scaled()` such as
[`mase`](@ref) and [`rmsse`](@ref) (or their callable forms [`Mase`](@ref) and
[`Rmsse`](@ref)), are computed per series on its own training window
(Hyndman and Koehler 2006) and weighted by scored points (our choice); [`summarize`](@ref)
gives the unweighted mean over folds. A series with a constant training window has a zero
scale, which makes that fold's score, and so its mean over folds, `Inf`. On intermittent
series MAE-based measures, `mase` included, can favour forecasts close to zero, and the M5
competition used a squared-error scaled measure for this reason (Makridakis, Spiliotis and
Assimakopoulos 2022): use `rmsse` there. The rules are in
[From errors to one number](methods/evaluation.md#From-errors-to-one-number) and
[Why scaled errors for a panel](methods/evaluation.md#Why-scaled-errors-for-a-panel); for
the M5 rule, which starts the scale at the first non-zero value, see
[the recipe](howto/evaluation.md#Scale-a-late-starting-series-the-M5-way).

**Tuning base models with MLJ.** If you tune the base model with MLJ's
`TunedModel`, prefer `TimeSeriesCV` to `CV()`. Plain K-fold CV trains on rows
that come after some of its test rows. For a stationary series, pure lag
features and a model whose one-step residuals are not autocorrelated, this does
not bias the estimate (Bergmeir, Hyndman and Koo 2018); it does for a trending or
otherwise non-stationary series (Cerqueira, Torgo and Mozetič 2020) or when the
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
(the seasonal naive forecast) give intervals and predictive samples with the `levels` keyword
of [`forecast`](@ref) and [`backtest`](@ref). Levels are percentages in (1, 100), never
fractions, `y_hat` stays the point forecast, samples of different series must never be
combined by sample number (CSP draws them from copies of one generator, `SplitConformal`
reads them from error paths), and neither method has a coverage guarantee.
[Probabilistic forecasts](probabilistic.md) shows the calls and the choices that are ours;
[what the interval methods compute](methods/conformal.md) has the formulas and the limits.

## Recipes

The recipes run when the documentation is built, and live on their own pages:

- [Add your own features and transforms](howto/features.md): a holiday feature, the
  median, a weighted mean and zero counts of the history, a feature of a covariate's history,
  and a target transform of your own.
- [Work with covariates](howto/covariates.md): which feature a covariate needs, a
  covariate known only up to now, a constant per series, a parent total, and a covariate
  shifted by at least the horizon.
- [Evaluate a forecaster](howto/evaluation.md): a naive and a seasonal naive baseline,
  scores per horizon step and per series, a metric of your own, and the M5 scaling.
- [Update a forecaster and choose what it learns from](howto/updating.md): forecast from
  newer data without refitting, and the training-set controls `weights=` and `max_rows=`.

The sources cited on these pages are listed under [References](references.md).
