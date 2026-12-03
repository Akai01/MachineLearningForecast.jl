# Leakage and conventions

This page states what the package guarantees against leakage, the conventions
you need to know to read a forecast or a backtest score correctly, and how to
choose between [`Recursive`](@ref) and [`Direct`](@ref). The [recipes](#Recipes)
have their own pages.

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
window; for the M5 rule, which starts it at the first non-zero value, see
[the recipe](howto/evaluation.md#Scale-a-late-starting-series-the-M5-way).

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

The recipes run when the documentation is built, and live on their own pages:

- [Add your own features and transforms](howto/features.md): a holiday feature, the
  median, a weighted mean and zero counts of the history, and a target transform of your own.
- [Work with covariates](howto/covariates.md): which feature a covariate needs, a
  covariate known only up to now, a constant per series, a parent total, and a covariate
  shifted by at least the horizon.
- [Evaluate a forecaster](howto/evaluation.md): a naive and a seasonal naive baseline,
  scores per horizon step and per series, a metric of your own, and the M5 scaling.
- [Update a forecaster and choose what it learns from](howto/updating.md): forecast from
  newer data without refitting, and the training-set controls `weights=` and `max_rows=`.

The sources cited on these pages are listed under [References](references.md).
