# Changelog

All notable changes to MachineLearningForecast.jl are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `StaticCovariate(cols...)` (exported): a column that is constant within each series (a
  store size, an encoded region) as a feature, with no `future` table: `forecast` reads the
  constant of the series' own rows, and a series first seen in `with_history` brings its
  own. It reads the history through `pastcolumns`, is `AtOrigin`, needs one history row
  (as `Lag(1)` does) and sets no `Recursive` horizon limit. `fit`, `with_history` and the
  calibration of `SplitConformal` and `SeasonalConformal` refuse a column that changes
  within a series, with an `ArgumentError` naming the series and two differing values
  (`NaN` against a number counts as a change, a constant `NaN` passes); `backtest` checks
  the rows each fold trains on, so a fold whose training rows are constant is accepted
  whatever follows its origin. `missing`, infinite and non-numeric values are errors as
  for `ExogenousLag`; encode categories as numbers first. It replaces the recipe that
  passed such a column through `Exogenous` and repeated it in `future`; the docs warn that
  a constant computed from the whole series (a mean, a target encoding) leaks the future
  into every backtest fold.
- `MonthEnd(k)` (exported): a frequency for month-end data, `freq=MonthEnd(1)`. A step of
  `k` calendar months that lands on the last day of the month, so Feb 28, Mar 31, Apr 30
  stay on the grid from any month-end start; `Month(1)` follows month ends only from a
  Jan, Mar, May, Jul, Aug, Oct or Dec 31 start, and `MonthEnd(1)` equals it there.
  `MonthEnd(3)` is quarter end and `MonthEnd(12)` year end. It is a standalone type (not a
  `Dates.Period`) that adds to a `Date` or `DateTime` (the time of day is kept), and every
  series must start at a month end (else an `ArgumentError` with the fix). `fit`,
  `forecast`, `with_history`, `backtest`, `SplitConformal` and panels accept it. The error
  for a `Month` freq whose data are off the grid now suggests `MonthEnd` when the first
  timestamp is a month end.
- `pastcolumns(f)` is now public (not exported: `import MachineLearningForecast:
  pastcolumns`): a feature of your own can read the observed history of user columns
  through `ctx.past`, as `ExogenousLag` does. It must return a `Vector{Symbol}` (else an
  `ArgumentError`), the feature must be `AtOrigin`, and the value `k` rows back from the
  row's own position is `p[length(ctx.y) + 1 - k]`, never `p[end]` (that reads `x_T` at
  every `Recursive` step while training read `x_{i-1}`). The docstring, the feature
  guide in `CONTRIBUTING.md` and a recipe in "Add your own features and transforms"
  state the contract; a test pins it with a third-party feature under `Recursive` and
  `Direct`.
- `SeasonalConformal(; holdout, period)` (exported): `SplitConformal` for a series whose
  error scale depends on the season. The head model and the error triangle are those of
  `SplitConformal`; the errors are divided by the mean absolute seasonal difference
  `|y_t - y_{t-period}|` of their target's phase, measured on the rows before the holdout
  only, read with one type 6 quantile per step and multiplied back by the scale of the
  forecast's phase. `forecast`, `forecast_samples`, `backtest` and `tune` work as with
  `SplitConformal`. It needs at least 20 seasonal differences in every phase (`21 *
  period` rows before the holdout) and a non-zero scale in every phase, and refuses
  otherwise with a pointer to `SplitConformal`; `period = 1` equals `SplitConformal`. No
  coverage guarantee. The error message for an `intervals` value of another type now lists
  `SeasonalConformal`. The methods page has its maths and a checked example, and the
  probabilistic page a recipe.
- `ExogenousLag(col, k)` (exported): the covariate `col` `k >= 1` steps before the row being
  forecast, `x_{t-k}` (`k = 1` is the latest value, at the origin), column
  `<col>_lag_<k>`. For a covariate known only up to the origin (a competitor's price,
  the weather): it needs no `future`, the data of `fit` and `with_history` must carry
  the column (complete: `missing` and `Inf` are errors, `NaN`
  reaches the model), and a `backtest` of such a set is ex-ante. Under `Direct(h)` any
  horizon works (the value is `x[T+1-k]`, as `Lag(k)` counts from the origin). Under
  `Recursive` the horizon may not exceed the smallest `k` of the set: `forecast`,
  `backtest` and `tune` throw an `ArgumentError` naming the feature before any model is
  fitted or called, and `SplitConformal` calibrates only that many steps deep. Several
  lags: `ExogenousLag.(:price, 1:7)`.
- `EWM(alpha; lag=1)` (exported): the exponentially weighted mean of the target, the
  simple-exponential-smoothing level `l_1 = y_1`, `l_j = alpha*y_j + (1-alpha)*l_{j-1}`
  over the whole history ending `lag` steps before the current row (`0 < alpha <= 1`),
  column `y_ewm_<alpha>_lag_<l>`. One column per object: `EWM.([0.1, 0.5])` gives several.
  The first row with a value holds `y_1`. A `NaN` in the history gives `NaN`. A fit costs
  `O(n)`; a forecast step costs `O(history)`.
- `RollingMedian(window; lag=1)` and `RollingQuantile(window, q; lag=1)` (both exported):
  the median and the `q`-quantile (`0 <= q <= 1`, Hyndman and Fan type 7, as
  `Statistics.quantile`) of the `window` target values ending `lag` steps before the
  current row, columns `y_rollmedian_<w>_lag_<l>` and `y_rollquantile_<w>_<q>_lag_<l>`.
  One column per object: `RollingQuantile.(28, [0.1, 0.9])` gives several. A `NaN`
  in the window gives `NaN`, as for the other rolling statistics.
- Observation weights. `Forecaster` takes `weights=`, a `WeightSpec` (all exported):
  `EqualWeights()` (the default: no weights are passed, results unchanged),
  `Recency(halflife)` (weight `2^(-age/halflife)`, the age counted in steps of `freq` from
  each series' own last training row), `EqualPerSeries()` (every series of a panel carries
  the same total weight) and `ColumnWeights(:w)` (weights read from a data column). Weights
  of the first two are scaled to mean 1 per model. Under `Direct` the weight of a pair is
  that of its target row. A spec other than `EqualWeights()` needs a model that declares
  `MLJModelInterface.supports_weights` (for example `EvoTreeRegressor`) and is refused at
  construction otherwise; `SeasonalNaive` accepts any spec and ignores it. With
  `SplitConformal` the weights shape the head model only; `backtest` and `tune` refit with
  them per fold.
- `Forecaster` takes `max_rows=` (`nothing`, the default, or a whole number `>= 1`): each
  model trains on the last `max_rows` pairs of each series, a hard window on the training
  rows. The cap is applied after the features were built from the whole history and, under
  `Direct`, after the shift, so every horizon model keeps the pairs whose target is among
  the last `max_rows` rows of the series; a series with fewer pairs uses all of them. The
  target transform's state, the lags, the step counter and `n_train` still describe the
  whole history, and weights are computed over the kept rows. With `SplitConformal` the
  cap shapes the head model only; `SeasonalNaive` and `with_history` ignore it;
  `backtest` and `tune` refit with it per fold. An all-zero `ColumnWeights` error suggests
  raising `max_rows` when a cap is set and some rows have positive weight.
- Documentation for `RollingMedian`, `RollingQuantile`, `EWM` and `ExogenousLag`: the
  conventions recipes use the built-in median and `EWM`, and new sections "Choosing a
  covariate feature", "Observed covariates" and "Per-series constants" (with the leakage
  warning for constants computed from the whole series). The README's no-leakage
  paragraph now separates the ex-post `Exogenous` backtest from the ex-ante `ExogenousLag`
  one.
- README section and an index-page section "Training-set controls" for `weights` and
  `max_rows`, with examples run by the docs build, and the sources in the conventions
  page's references.
- README section and an index-page recipe "Forecast from newer data without refitting"
  for `with_history`, with a single-series and a panel cold-start example run by the
  docs build.
- `with_history(f, data)` (exported): forecast from a newer history with the models of a
  fitted forecaster, without training them again. `data` is the full history of every
  series; each series is rebuilt from it (history, timestamps, target transform fitted
  again) while the models, the spec and the origin are shared with `f`. A panel may bring
  ids the models never saw (they start cold, on their own transform state) and may drop
  ids of `f`; `nseries` counts the series of `data`. A series must start, at its first
  transformed value, on or after `origin`, and the error names the earliest allowed first
  row. With `ConformalSeasonalPool`, `forecast` and `forecast_samples` give exactly what
  they give after `fit(f.spec, data)`; `SplitConformal` is refused. The docstring lists
  the hazards (the models do not learn from the new rows, the transform state is
  refitted, a history that ends before the training end is not out-of-sample).
- `FittedForecaster` has a public `origin` field: the timestamp of the first transformed
  value of the earliest series at fit time, for a single series and a panel alike (`nothing`
  for a forecaster built by hand without one).
- Usage guide "Intervals for any model" in the "Probabilistic forecasts" page: thirteen
  recipes for `SplitConformal` (choosing `holdout`, levels, horizons, the refusals and their
  fixes, panels, `Direct`, a target transform, exogenous inputs, samples, `backtest`, `tune`
  and the choice against `ConformalSeasonalPool`), a reference table and a section on what
  is not promised, with output that the documentation build produces. Simulation numbers
  are marked as ours in the `SplitConformal` docstring and the page. The README gains a
  `SplitConformal` paragraph and our measured coverage of `ConformalSeasonalPool` on three
  public datasets, "Leakage and conventions" names `SplitConformal`, and the references
  gain five entries.
- `tune` accepts a `SplitConformal` forecaster. Candidates are ranked by the published
  (head) forecasts and `best_fitted` is the calibrated head. A candidate whose rows `fit`
  would refuse (too few rows, a `Direct` head too short for its `max_horizon`, a missing
  exogenous value, a transform that fails on the head rows or a calibration prefix) is
  recorded as failed before any fit. An error that only fitting or forecasting the model
  finds, such as a non-finite calibration forecast or a model error on the head rows,
  still stops `tune` when the best spec is fitted. Choosing candidates on rows that
  include the holdout uses the calibration data, so the chosen forecaster is no longer
  provably calibrated.
- `backtest` accepts a `SplitConformal` forecaster. Every fold fits and calibrates the
  published head on the fold's own rows, with or without `levels`, so `y_hat` does not
  depend on `levels`; a fold costs the model fits of a plain fit, and `levels` or a samples
  metric adds the error triangle. A single series whose first fold has too few rows is
  refused before any fit, naming fold 1; on a panel, a fold leaves out a series too short
  to calibrate, with a warning naming the fold and the series, and trains on the others.
- `SplitConformal(holdout=c)` (exported): intervals and samples for any MLJ model. The
  last `holdout` rows of each series measure the model's own forecast errors, and the
  forecast comes from the model fitted without them, so `y_hat` differs from a forecaster
  without `intervals`. `fit` costs the model fits of a plain fit (1 under `Recursive`,
  `max_horizon` under `Direct`) plus the error triangle. The method has no coverage
  guarantee: measure it with `Coverage` in a `backtest`.
- Documentation of probabilistic forecasts: a page "Probabilistic forecasts" (a worked
  example, how Conformal Seasonal Pools work, levels and columns, the draws and the random
  generator, the scores, panels, the settings and what is not promised), a README section,
  a paragraph in "Leakage and conventions", and seven references.
- `ConformalSeasonalPool(period; freq, ...)` (exported): the training-free probabilistic
  forecaster of Manokhin (2026), "Training-Free Probabilistic Time-Series Forecasting
  with Conformal Seasonal Pools", arXiv:2605.03789. It returns a `Forecaster` with a
  `SeasonalNaive(period)` model, `Lag(period)`, `Recursive()`, no transform and the
  interval method `PoolIntervals`; `AdaptiveWeight()` (CSP-Adaptive, the default) and
  `FixedWeight(w)` (CSP-Fixed at 0.5) set the mixture (all three public, not exported).
  The method has no coverage guarantee: measure it with `Coverage` in a `backtest`.
- `forecast(f, h; levels=(80, 95))` adds `lo_<L>`/`hi_<L>` columns after `:y_hat`, in the
  order the levels are given, for a forecaster with an interval method: the central `L` %
  interval of the predictive samples, from Hyndman and Fan type 6 sample quantiles (levels
  are percentages in (1, 100); `0.95` is an error). `y_hat` stays the point forecast.
  `forecast_samples(f, h)` (exported) returns the draws as a long columntable `([id,] time,
  :sample, :y_hat)`. Each series draws from its own copy of the method's `rng`, so every
  series starts from the same random numbers (they almost always stay aligned with the
  default `Xoshiro`, not with a `StableRNG` once pool sizes differ); draws are reproducible
  on the same Julia version (use `StableRNG` for draws that also reproduce across versions),
  and a series' draws do not depend on which other series are fitted or on their order.
  Series are therefore dependent: do not combine their draws by sample number (e.g. to sum a
  panel). The method copies its `rng` when built, so advancing the generator passed in does
  not change later forecasts.
- `SeasonalNaive(period)` (exported): an MLJ model that needs no training and predicts
  its `y_lag_<period>` input. With `FeatureSet(Lag(period))` and `Recursive()` it is
  the seasonal naive forecast at every horizon, a baseline for `backtest`. The recipe
  in "Leakage and conventions" now uses it instead of a user-defined model.
- Scores for sampled forecasts, all exported: `crps(y, S)` (the CRPS of each row's
  empirical distribution, the plug-in estimator), `fair_crps(y, S)` (the same with the
  spread term over the `B (B - 1)` pairs of distinct samples, for comparing different
  numbers of samples; needs `B >= 2`), `pinball_loss(y, S; quantiles=0.1:0.1:0.9)`,
  `Coverage(level)` and `IntervalWidth(level)`, where row `i` of the matrix `S` holds
  the samples for `y[i]`. Sample quantiles are Hyndman and Fan type 6. Levels are
  percentages in (1, 100). Non-numeric `y` or `S` is an `ArgumentError`. They declare
  the new metric input kind `Samples()` (`metric_inputs`, public, not exported); `tune`
  refuses such a metric, `backtest` scores it.
- `backtest` takes `levels=(80, 95)` and adds `lo_<L>`/`hi_<L>` columns to `forecasts`
  (after `:y_hat`) for a forecaster with an interval method. It also scores metrics whose
  `metric_inputs` is `Samples()`: `crps`, `fair_crps`, `pinball_loss`, `Coverage(level)`,
  `IntervalWidth(level)` and your own `metric(y, S)`, with the fold's samples, pooled over
  its rows. A fold's samples come from its training window only, drawn from a fresh copy
  of the method's `rng`, so every fold starts from the same random numbers. Without levels
  or such a metric nothing is sampled and the results are unchanged. `summarize` works
  unchanged.
  An empty residual pool in a fold is an error that names the fold (and the series).
- `summarize(r)` (exported): one row per metric of a `BacktestResult`, with the
  `:mean`, the sample `:std` over folds (`NaN` with one fold) and `:nfolds`. Its mean
  is the number the `fold = 0` rows held.
- `Mase(m=1)` and `Rmsse(m=1)` (exported): `mase` and `rmsse` as callable objects with
  the season length set, for `backtest` and `tune` (`metrics=(mae, Mase(12))`). They
  are named `:mase` / `:rmsse` for `m=1` and `:mase_12` / `:rmsse_7` otherwise.
- The metric protocol, public but not exported (`import MachineLearningForecast:
  metric_inputs, metric_name, Scaled`): `metric_inputs(metric)` returns `Point()` (the
  default, `metric(y, ŷ)`) or `Scaled()` (`metric(y, ŷ; y_train)`, per series with that
  series' own training window), and `metric_name(metric)` gives the name in the
  `metrics` table (`Symbol(metric)` by default). `MetricInput`, `Point` and `Scaled`
  are public too.
- `backtest` accepts a NamedTuple of metrics whose keys name them,
  `metrics=(error=mae, scaled=Mase(12))`, so two closures from one factory can run in
  one backtest.
- `dropped_rows(t)`, an optional public trait of a `TargetTransform` (not
  exported, like `fit_transform` and `untransform`): the number of rows the
  transform removes from the start of a series, `0` by default. `Difference(l)`
  drops `l`, `LogRatio(w)` drops `w`, a `TransformChain` the sum of its parts.
  A custom transform that shortens the series declares it.
- `minhistory(fc)` for a `Forecaster`: the feature set's `minhistory` plus
  `dropped_rows(fc.transform)`: a series needs more rows than this. `fit`,
  `backtest` and the `Direct` row checks use it.
- `rmsse(y, ŷ; y_train, m=1)`: the root mean squared scaled error, the RMSE
  divided by the root of the in-sample mean squared (seasonal) naive error
  (M5's RMSSE, except that M5 computes the scale only from the first non-zero
  value on, while `rmsse` uses the whole training window). It declares
  `metric_inputs` `Scaled()`, so `backtest` and `tune` score it per series like
  `mase`; zero scale warns and returns `Inf`.
- A documentation page, "Leakage and conventions": what the package guarantees
  against leakage; the conventions behind forecasts and backtest scores (`Lag`
  under `Direct`, realised covariates in a backtest, the series scored in a
  panel backtest, gaps and missing values, how metrics aggregate, MLJ's `CV()`
  on time series, intermittent series); how to choose between `Recursive` and
  `Direct`; and recipes
  for a rolling median, an exponentially weighted mean, the share of zeros and
  the time since the last non-zero value as `CustomFeature`s, a holiday
  `TimeFeature`, a parent aggregate or a covariate shifted by at least the
  horizon passed through `Exogenous`, per-step and per-series scores from
  `BacktestResult.folds`, naive and seasonal naive baselines, and `mase` and
  `rmsse` scaled from the first non-zero value (the M5 rule) by trimming
  `y_train`.
- `Probabilistic` MLJ models work as base models: the forecast is the mean of
  the predicted distribution (`predict_mean`), so a model such as EvoTrees'
  `EvoTreeGaussian` fits, forecasts, backtests and tunes like a
  `Deterministic` one; before, forecasting failed with a `MethodError`. Such a
  model no longer warns when the `Forecaster` is built, while one that is
  neither `Deterministic` nor `Probabilistic` still does.
- **Backtest folds counted from each series' end.** `backtest` and `tune` take
  `windows` as an alternative to `initial`: the last `windows` folds, `step`
  apart, with the final fold ending at the end of the data. On a panel each
  series is cut at its own end, as the M competitions hold out each series'
  last values, so panels whose series span different years can be backtested
  and tuned; `windows=1` is the M3 holdout.
- **Target transforms.** `Forecaster` takes a `transform` keyword: a
  `TargetTransform` applied to each series' target before features are built,
  with its state fitted on that series' own training history, refitted in every
  `backtest` fold, and searchable as a `tune` grid key. Forecasts are mapped
  back to the original scale. Built-ins: `NoTransform` (the default, unchanged
  results), `MeanScale`, `LastScale(k)`, `Deseasonalize(period)` (M4
  seasonality test, classical multiplicative indices), `LogRatio(window)`,
  `Difference(lag)` and `TransformChain`; new ones implement `fit_transform`
  and `untransform`. On the 1399 M3 monthly series (18-month holdout, default
  hyperparameters, lags 1-12, a 12-month rolling mean and the month),
  `TransformChain(LastScale(12), Deseasonalize(12), LogRatio(12))` lowered
  sMAPE from 16.26 to 13.67 for EvoTrees, 15.69 to 13.66 for a random forest
  and 15.74 to 13.71 for LightGBM against no transform. `SeriesState` gains
  `z_history` and `transform_state`; `y_history` stays the untransformed target.
- **Panel (multi-series) forecasting.** `Forecaster` takes an `id` keyword; with
  it set, `fit` groups a long-format table by series, materialises features
  within each series, and pools the rows to train **one global model**.
  `forecast` returns an id column and forecasts each series from its own last
  timestamp, so ragged panels are supported. Exogenous covariates join on
  `(id, time)`; `backtest` cuts folds on the global timestamp grid and scores by
  joining on `(id, time)`; `tune` works on panels unchanged. Adds `nseries` and
  `SeriesState`, and `FittedForecaster` now exposes per-series state as
  `.series`.
- The documentation site shows the package logo: the hex logo in the sidebar
  and the wide logo with its tagline on the home page, each in a light and a
  dark variant. The README opens with a banner, light or dark to match the
  reader's system theme; each has its own background, so it reads on either
  page colour. The logo and banner files live in `docs/src/assets/`.
- A documentation page, "Using different models", fits six MLJ learners
  (EvoTrees, a DecisionTree random forest, MLJLinearModels, XGBoost, LightGBM
  and NearestNeighborModels) to the M3 monthly series, each as one global
  model with the same features, strategy and default hyperparameters. Each
  series is seasonally adjusted (the M4 seasonality test and classical
  multiplicative indices) and modelled as the log ratio to its previous 12
  months, with the built-in
  `TransformChain(LastScale(12), Deseasonalize(12), LogRatio(12))`. The page
  scores the learners with `backtest(...; windows = 1)`, which holds out each
  series' last 18 months, against seasonal-naive and Naive2 baselines, and
  compares them with published M3 results.
  XGBoost is given `base_score = 0.0`, the centre of the log-ratio target:
  MLJ's default of 0.5 is an offset every XGBoost model would first have to
  unlearn, while LightGBM and EvoTrees start from the target's mean.
- A documentation page, "Tuning the models", continues "Using different
  models": it gives each of the six learners the same budget of 30
  hyperparameter configurations (its defaults and 29 drawn at random with a
  fixed seed, or the whole space where it has 30 points), picks the one with
  the lowest sMAPE on the 18 months before the holdout, scored with
  `backtest(...; windows = 1)` on the panel without its holdout, and scores it
  once on the M3 holdout next to the defaults. Its XGBoost candidates get
  `base_score = 0.0` too, and a short check shows what the default 0.5 costs
  candidates with a small learning rate and few rounds. An optional section,
  "How much tuning can gain here", scores every configuration of the four tree
  ensembles on the holdout and on a second, earlier validation window, for
  diagnosis only: it reports the gain the best configuration would have given
  in hindsight and how well each validation score ranks the configurations.
- A panel `Direct` fit warns when a series has fewer training rows than
  `max_horizon`; such a series is left out of the later step models, which
  before happened silently. The warning names the fixes: give each short series at least
  `max_horizon` training rows, drop it from the data, use `Recursive()`, or use a
  `Direct(n)` with `n` at most the fewest training rows among them.
- Documentation: the mathematics of the features (`methods/features.md`), with checks the
  docs build runs.
- Documentation: the mathematics of the strategies (`methods/strategies.md`: training pairs,
  the forecast step by step, `Direct` anchors, the `Lag` phase rule, `ExogenousLag` limit) and of
  the target transforms (`methods/transforms.md`), with checks the docs build runs.
- Documentation: the mathematics of the metrics and the backtest (`methods/evaluation.md`:
  the error measures, why `smape` is discouraged, the scaled errors worked by hand, the
  folds of `initial` and `windows`, the aggregation over series and folds) and the section
  "How the training frame is built" of `methods/strategies.md` (one global model on a panel,
  `Recency`, `EqualPerSeries`, the weight of a `Direct` pair, `max_rows`), with checks the
  docs build runs.
- Documentation: the mathematics of the interval methods and the scores of samples
  (`methods/conformal.md`: the type 6 quantile rule, split conformal with its errors, samples
  and `need(L)`, Conformal Seasonal Pools as five steps with formulas, what each method does not
  promise, and `crps`, `fair_crps`, `pinball_loss`, `Coverage` and `IntervalWidth`), with checks
  the docs build runs.
- Documentation: the forecaster's guide, a tutorial for newcomers (`guide/index.md`, with
  chapter 1 `guide/first.md`, a first forecast with `Forecaster`, `fit` and `forecast`, and what
  leakage means, chapter 2 `guide/accuracy.md`, `SeasonalNaive` and naive baselines,
  `backtest` with `initial` and `windows`, `mae`, `rmse`, `Mase` and `summarize`, chapter 3
  `guide/features.md`, a gallery of the feature families and four feature sets scored with
  `backtest`, chapter 4 `guide/horizons.md`, `Recursive` against `Direct`, scores per step,
  the `Lag` phase rule and the `Direct` horizon limit, chapter 5 `guide/transforms.md`, the
  tree that cannot follow a trend and the transforms that could fix it, scored in a backtest,
  chapter 6 `guide/covariates-panels.md`, `Exogenous` with `future`, `ExogenousLag` under
  `Direct` and its `Recursive` limit, ex-ante against ex-post, and a panel with `id` and
  `MeanScale()`, chapter 7 `guide/uncertainty.md`, `SplitConformal` intervals, their refusal
  for a holdout that is too small, `Coverage` and `IntervalWidth` in a `backtest`, the
  absence of a coverage guarantee, `forecast_samples` and `ConformalSeasonalPool` as a
  training-free baseline, and chapter 8 `guide/improving.md`, `tune` with `GridSearch` and
  `RandomSearch` and the optimism of its best score, `Recency` and `max_rows`, and
  `with_history`), with examples the docs build runs.

### Changed

- Panel `backtest` selects each fold's training and held-out rows per series (a binary
  search in each series' sorted times) instead of comparing every row's id and time with
  the cut. Row selection is several times faster, more so with `String` ids. The fit
  dominates a fold, so a whole `backtest` is a few percent faster with a trivial model
  and about 1% faster with a real learner. The rows, their order and the forecasts are
  unchanged.
- The `freq` error of `Forecaster` for a value that is not a period now reads "freq must
  be a Dates.Period such as Day(1) or Month(1), or MonthEnd(1), got ..." and suggests
  `freq=MonthEnd(1)`; `Forecaster.freq` is typed `Union{Dates.Period,MonthEnd}`.
- `FeatureSet` refuses a feature that declares `pastcolumns` with an `AtTarget` anchor, with
  an `ArgumentError` that names the feature: under `Direct`, and under `Recursive` once the
  history stops growing, its training value would come from the target row and its forecast
  value from the origin. Define `anchor(f) = AtOrigin()`. A feature that declares
  `pastcolumns` and no `anchor` now fails at `FeatureSet` (with the "has no anchor"
  error), not only when `Direct` fits.
- Documentation corrections after an end-to-end check of the new pages: the season length
  `m = 7` of the scaled metrics is for daily data with a weekly cycle, not for weekly data;
  the README no longer ties iterated forecasts to stationary data (Marcellino, Stock and
  Watson 2006 found them often at least as accurate on US monthly macroeconomic series);
  the origin rule says that on a panel backtest with `windows` each series has its own
  origin; the advice for `Exogenous` in a backtest is to shift the column by at least the
  horizon, since with several folds one backtest table cannot hold a forecast of the
  covariate made at each origin; the README links the built documentation; the ex-ante and ex-post rule has one
  explanation (`methods/evaluation.md`) and the other pages link to it; the `Lag` rule under
  `Direct` is written `y[T+1-k]`; the guide chapters link to the next chapter; the
  references page gains three entries cited on the models page. No heading that a link
  targets was renamed or removed.
- `FeatureContext` gains a last field `past` (`nothing`, or a `NamedTuple` of covariate
  histories) and a type parameter, `FeatureContext{Y,T,E,P}`; the four-argument
  constructor stays and gives `past = nothing`, and no existing feature reads it. An
  `AtOrigin` feature may now read `ctx.past` as well as `ctx.y`. `SeriesState` gains a
  last field `past::Dict{Symbol,Vector{Float64}}` (the histories of the columns that
  lagged-covariate features read, aligned with `z_history`; empty for every feature set
  that exists today); the eight-argument constructor stays and gives an empty `past`.
  Code that matches all fields of either type must add the new one.
  No forecast, fit or backtest changes.
- `weights` and `max_rows` are tunable `Forecaster` fields: `tune` grids and `reconstruct`
  accept them, and their error messages list `:model, :features, :strategy, :transform,
  :weights, :max_rows` as the tunable fields.
- `Forecaster` gains a type parameter for the weight spec, `Forecaster{M,S,I,X,U,W}`, and
  the last fields `weights` and `max_rows`; code that spells the parameters or the field
  order must follow.
- The "no series has enough rows to train on" error of a panel now names the series, the
  rows its transform dropped and the rows the transform declares in `dropped_rows`, when
  the transform dropped rows it did not declare and every series is left too short (the
  wording of the single-series "not enough data" error). Other too-short messages are
  unchanged.
- A single series whose transform drops rows it did not declare in `dropped_rows` and is
  left too short now fails with the "not enough data" message at the point where a panel
  series is skipped, before the training frame is built. The text names the rows the
  transform dropped, the rows it declares and the rows to provide.
- The API reference moves from the home page to one page per topic under "API reference"
  (Forecasting, Features, Target transforms, Backtesting and metrics, Intervals and scores,
  Tuning), so the home page stays well under Documenter's page-size limit.
- Three error messages now point to `intervals=SplitConformal(holdout=60)` for any
  model, not only to `ConformalSeasonalPool`: the refusal of any `intervals` value other
  than `nothing`, a `SplitConformal` or a `PoolIntervals`; the "needs an interval method"
  message of `forecast(...; levels)`, `forecast_samples` and `backtest`; and the refusal
  of a `PoolIntervals` around a model other than `SeasonalNaive`. The message of
  `tune` and `reconstruct` for the `:intervals` field no longer says that interval
  settings leave `y_hat` unchanged: a `SplitConformal` forecaster publishes a model
  fitted without its last `holdout` rows.
- Three error messages no longer use an em dash: the duplicate-timestamp message for
  `future` ("Deduplicate `future`; otherwise ..."), the non-finite target message
  ("... before fitting; they propagate ..."), and the message for a time column that
  does not support `+` with `freq` ("... with T). If these are strings, ..."). The README,
  CONTRIBUTING.md, the documentation and the docstrings no longer use em dashes either.
- The precompile workload now also runs `ConformalSeasonalPool` interval forecasts
  (`forecast` with `levels`, `forecast_samples`, and `backtest` with sample
  metrics, for a single series and a panel). On our machine (Julia 1.12.5), in a
  fresh session, the first interval `forecast` plus `backtest` take 0.06 s instead
  of 3.7 s, a first panel interval `forecast` plus `backtest` 0.03 s instead of
  2.1 s, and a cold plain `SeasonalNaive` fit, forecast and backtest 0.9 s instead
  of 1.2 s. Loading is unchanged (+0.01 s). Precompiling the package, once per
  install or update, takes about 7 s longer (48 s instead of 41 s on a loaded
  machine with two cores).
- The precompile workload now also runs `SplitConformal` (`fit`, `forecast` with `levels`,
  `forecast_samples` and `backtest` with `levels`, for a single series and a panel). On
  our machine (Julia 1.12.5), in a fresh session, the first `fit`, interval `forecast`,
  `forecast_samples` and `backtest` together take 0.3 to 0.5 s instead of 6.9 to 7.0 s,
  depending on whether the features match the workload. Loading is about the same
  (+0.04 s). Precompiling the package, once per install or update, takes about 10 s
  longer (56 s instead of 47 s, both measured again on the same two-core machine).
- The error for a metric whose `metric_inputs` is not a known kind now names all three,
  `Point()`, `Scaled()` and `Samples()`.
- `:sample` joins the column names a time or id column may not use (`forecast_samples`
  has a `:sample` column).
- `Forecaster` has a field and keyword `intervals` (default `nothing`) and a fifth type
  parameter for it. `PoolIntervals` is accepted only with the setup the paper defines
  (`SeasonalNaive(m)`, exactly `FeatureSet(Lag(m))`, `Recursive()`, no transform); other
  combinations throw an `ArgumentError` naming the fix. `intervals` is not tunable:
  `tune` and `reconstruct` refuse it with a message of its own.
- Breaking: `BacktestResult` has the fields `forecasts` and `scores` (were `folds` and
  `metrics`) and is parametric in their types. The `scores` table no longer has the
  `fold = 0` summary rows: use `summarize(r)`, which adds `std` and `nfolds`. `tune`
  reads its score through `summarize`. No score changes.
- Breaking: the keys of a NamedTuple passed as `backtest` `metrics` now name the
  metrics (`metrics=(a=mae,)` gives rows named `:a`; before they were named `:mae`
  and the key was ignored). The duplicate-name `ArgumentError` now advises naming the
  metrics with NamedTuple keys, and `backtest` and `tune` refuse a type given as a
  metric (`metrics=(Mase,)`) and a `metric_inputs` that is neither `Point()` nor
  `Scaled()`; `tune` checks its metric before any fit. No score changes.
- Breaking: `Exogenous` rejects `±Inf` in the training data (every row the
  transform keeps, including rows the feature set's `minhistory` drops), in
  `future` and in the held-out rows of a backtest, with an `ArgumentError` naming
  the column, the value and the time (the series id in a panel). `NaN` is kept
  and passes through to the model as a missing marker; the `Exogenous` docstring
  says which learners handle it.
  Before, `±Inf` also passed through.
- Breaking: a `CustomFeature` whose `f` returns `NaN` or `±Inf` throws an
  `ArgumentError` naming the feature, the time and the history length, at every row
  where it is computed, in `fit` and in `Recursive` forecasting. Before, the value went
  into the model.
- In a panel, an `ArgumentError` raised while `forecast` or `backtest` builds a
  forecast row (a bad `future` value, a `CustomFeature` result) names the series, as
  `fit` already did.
- The "too short" errors and the panel skip warning count the rows you gave, not
  the rows left after the transform, and say how many rows the transform drops:
  `fit` ("not enough data", "no series has enough rows to train on",
  "skipping ... series with fewer than ... rows"), `backtest` (`initial` and
  `windows`, single series and panel) and the single-series `Direct` row check.
  Without a row-dropping transform the texts are unchanged.
- A single series is fitted through the same code as a panel of one series; fits
  are unchanged. A panel `Direct` fit that has too few rows to train every step
  model now throws before it trains any of them (the message is unchanged).
- A single series is forecast through the same code as a panel of one series;
  forecasts are unchanged. A model that returns the wrong number of predictions
  for a forecast step now fails with an `ArgumentError` on panels too.
- A base model must not keep the `Xnew` table after `predict` returns: forecasting
  reuses its columns between steps.
- **Breaking: the `forecast` keyword `new_data` is now `future`.**
  `forecast(fitted, h; future=table)` takes the future-known covariates;
  `new_data=` is no longer accepted (no alias, no deprecation). The
  `ArgumentError` and warning texts that named the keyword now say `future`.
  Forecast values are unchanged.
- **Breaking: when every `tune` candidate fails, `tune` throws an `ArgumentError`**
  (it was an `ErrorException`). The message lists "candidate i (overrides): error"
  for the first five candidates, with the first error in full and the first line
  of each other error, then "... and N more", and says to fix the first error
  or check `horizon`, `initial`, the grid and the tuner's candidates. Partial
  failures are unchanged: errors are recorded in the table's `:error` column.
- **Breaking: `ask` is now `ask!`, and four names are no longer exported.** The
  tuning-strategy function that returns the next candidate is `ask!`, since it
  advances the strategy's state; there is no `ask` any more. `ask!`, `tell!`,
  `fit_transform` and `untransform` stay public API but are no longer exported:
  extend them with `import MachineLearningForecast: ask!, tell!` (tuning
  strategies) or `import MachineLearningForecast: fit_transform, untransform`
  (target transforms), so that a method you define extends the package's
  function instead of creating a new one. `TargetFeature`, `TimeFeature` and
  `ExogenousFeature`, the abstract types to subtype for a new feature, and
  `ForecastStrategy`, for dispatch and `isa` checks, are now exported and have
  docstrings with examples.
  The error `tune` raises when a strategy's `ask!` returns something other than
  a `NamedTuple` or `nothing`, or nothing at its first call, now says `ask!`.
- Documentation follows the forecasting literature (references on the
  conventions page). The README and the docs no longer call `CV()` unsafe in
  every case, and say when `TimeSeriesCV` helps, including its limit on a
  panel. The `Exogenous` and `backtest` docstrings and the README say that a
  backtest scores ex-post forecasts. The `mase` docstring says that its scale is
  the in-sample one-step (lag-`m`) naive error, and that MAE-based measures can
  favour near-zero forecasts on intermittent series. The `backtest` docstring
  and the README explain how scaled and unscaled metrics aggregate over a panel
  and the cross-series cutoff caveat of `windows`. The `Recursive` and `Direct`
  docstrings and the README compare the two strategies in both directions.
- **`Forecaster` has one constructor, `Forecaster(model; features, freq, ...)`.**
  The eight-argument positional constructor is gone. `features` that is not a
  `FeatureSet`, and a `freq` that is not a positive `Dates.Period`, now throw an
  `ArgumentError` when the `Forecaster` is built (before, a wrong `features`
  or `freq` type was a `TypeError` and a non-positive `freq` failed only at
  `fit`). `tune` rebuilds candidates through the same constructor and accepts
  only the keys `:model`, `:features`, `:strategy` and `:transform`. The
  data-shape fields `:freq`, `:target`, `:time` and `:id` are no longer valid
  grid keys or candidate overrides: a grid with one of them throws, and an
  `ask!` candidate with one fails that candidate, with a message saying the
  field describes the data and cannot be tuned (a name that is not a field is
  still reported as unknown). The `FeatureSet` error text for a bad
  `:features` candidate no longer starts with "tune candidate key".
- Documentation wording. The `Direct` docstring and the README no longer call
  the origin-anchored target history a "v1 simplification", and say what it
  means for `Lag` (`y[t0-k+1]`, not `y[target-k]`, at horizon `h`). The
  `Exogenous` and `backtest` docstrings say that a backtest feeds realised
  covariates, so it scores ex-post forecasts; `backtest` also says how metrics
  aggregate, and that a fold does not score a series that has no rows up to the
  fold's origin, too few of them to train on (it is skipped with a warning), or
  no actuals after it, so the set of scored series can change from fold to fold.
  The module docstring lists the target transforms, the `forecast`
  docstring gives `h::Integer`, as the method does, the `Difference` example no
  longer names another package, and the README roadmap promises prediction
  intervals without naming a method.
- The error for a feature that produces the time column no longer suggests a
  `CustomFeature` for a trend index, which only sees the length of a series'
  history and not a time index shared by all series; it points to `Calendar`
  and `Fourier`. The error for a non-numeric `Exogenous` value no longer says
  "In v1".
- The package precompiles a workload with PrecompileTools, a new dependency:
  single-series and panel `fit`, `forecast` and `backtest` with both
  strategies, with and without a transform. In a fresh session, loading the
  package and EvoTrees, then a first panel fit and forecast, a panel backtest
  and a single-series `Direct` fit and forecast took 9.0 s instead of 14.8 s
  on Julia 1.12.5 and 7.1 s instead of 10.2 s on Julia 1.10.12. Precompiling
  the package, once per install or update, takes 13 s instead of 2 s on Julia
  1.12.5 and 8 s instead of 2 s on Julia 1.10.12.
- A panel `Direct` fit builds each step's training table with one gather per
  column from the stacked series, instead of slicing every series and stacking
  the slices again. On the 1399 M3 monthly series, the package's own share of
  a `Direct(18)` fit allocates 429 MiB instead of 707 MiB, with identical
  results.
- On a panel, `Fourier` counts steps from the earliest series' first training
  timestamp, not from each series' own, so series that start on different
  dates have the same Fourier values on the same date and one global model
  learns one season instead of one per start phase. A single series is
  unchanged. On five panels of 100 daily series with a weekly season and
  start dates spread over 300 days, the mean absolute error of a 14-day
  forecast fell from 2.24 to 1.42 with `Fourier(7, 2)` alone and from 0.98
  to 0.94 with lags 1 to 7 added, for EvoTrees and the random forest alike.
  `SeriesState` gains `step0`, the Fourier step index of its first value.
- `BacktestResult.folds` gained a first column `:fold`, the fold number of each
  row, and the fold count shown by `show` now comes from it. A fold's `:origin`
  in `metrics` is `missing` when its series start their forecasts at different
  timestamps, as with `windows` on a ragged panel.
- **Models are trained without MLJ machines.** They are trained and queried
  through `MLJModelInterface` directly (`clean!`, `reformat`, `fit`,
  `predict`), which is what MLJBase's machines did for this package; forecasts
  are identical. MLJBase stays a dependency only because loading it gives
  models MLJModelInterface's full data interface: XGBoost, LightGBM,
  MLJLinearModels and NearestNeighborModels call `MLJModelInterface.matrix`,
  which fails without it. Skipping the machine layer shortened a fresh
  session's load plus first fit and forecast with `XGBoostRegressor` from about
  10.8 s to 8.0 s. Any MLJ model works, including `TunedModel` and other MLJ
  composites when their packages are loaded.
- `FittedForecaster.machines` (MLJ machines) is now `FittedForecaster.models`,
  a vector of `TrainedModel`s, each holding the trained copy of the model as
  `.model` and its MLJ fitresult as `.fitresult`; pass both to MLJ's interface
  functions, e.g. `fitted_params(t.model, t.fitresult)`, to inspect them.
- A model whose declared `input_scitype` does not cover a table of `Continuous`
  columns now warns when the `Forecaster` is built, instead of when MLJBase's
  machine was built at every fit. Models declaring no input scitype are not
  checked, as before.
- `Forecaster` gained a third type parameter (`Nothing` or `Symbol`) so panel
  and single-series fitting are selected by dispatch rather than a runtime flag.
- `FittedForecaster` stores `series::Vector{SeriesState}`. For a single series
  `f.y_history`, `f.t_last`, `f.t_start` and `f.n_train` still work; on a panel
  they raise an error pointing at `f.series`.
- `Lag(1.5)`, `Lag("a")` and `Lag(missing)` throw an `ArgumentError` with an
  example instead of an `InexactError`, `MethodError` or `TypeError`
  respectively; a whole float such as `Lag(7.0)` is still accepted.
- `backtest` checks `metrics`, and `tune` checks `metric`, before fitting
  anything. A bare function (`metrics=mae`), symbols or strings throw an
  `ArgumentError` with an example (`metrics=(mae, rmse)`, `metric=smape`)
  instead of a `MethodError` after the first fold's fit, or in `tune` an "all
  candidates failed" error. `metrics` still accepts any iterable of metric
  functions: a tuple, vector, `NamedTuple`, `Set` or generator. A one-shot
  iterator such as `Iterators.Stateful` is collected once, so every fold is
  scored; it used to score only the first fold.
- `tune` checks the `:strategy` of each candidate it will evaluate (every grid
  candidate, the first `max_evals`, or the `RandomSearch` draws) before any
  fit. A value that is not a strategy (`strategy=[:recursive]`) throws an
  `ArgumentError` naming the candidate instead of a `MethodError`. A
  `:features` value that is not a `FeatureSet` (`features=[Lag(1)]`) still
  fails only its own candidate, but its `:error` entry is now an
  `ArgumentError` saying to wrap it in `FeatureSet(...)` instead of a
  `MethodError`.
- `tune` on a panel whose data lacks the time column throws the same
  `ArgumentError` as `backtest` instead of a `FieldError` (an `ErrorException`
  on Julia 1.10).
- A `CustomFeature` whose function indexes past its history (its `minhistory`
  is too small) or returns something that is not a number throws an
  `ArgumentError` naming the feature, the timestamp, the history length and
  the fix, instead of a bare `BoundsError` or `MethodError`. Any other error
  from the function, such as a `BoundsError` on a vector it captured, passes
  through unchanged. Valid custom features produce the same values as before.
- **Feature contract.** A feature computes one row through
  `featurevalues!(out, f, ctx)`, where `ctx` is a `FeatureContext` (the history
  before the target row, its time, its step index and its exogenous values); the
  training columns are derived from it, so by default (unless a feature
  overrides `materialize!`) the batch and the single-row path cannot disagree.
  The old `featurevalues(f, y_hist, t_next, exog_row)` and the vectorised
  `materialize!(out, f, y, t, data)` are gone (a feature that still defines them
  throws an `ArgumentError` saying what to implement); `materialize!(out, f,
  s::TrainingSeries)` is an optional fast path. `Fourier` no longer needs
  special handling anywhere. The user columns a feature declares through
  `inputcolumns` are read from the training data too, so they must be present
  there: `fit` throws otherwise. Forecasts and training matrices are unchanged.
- Features declare the user columns they read through `inputcolumns(f)`
  instead of a `cols` field or property: `Exogenous` returns its columns,
  every other built-in returns none, and a third-party `ExogenousFeature`
  without an `inputcolumns` method throws an `ArgumentError` at `fit`, `forecast`
  and `backtest` saying what to define. A `cols` property no longer works.
- Which row a feature's columns belong to under `Direct` is a trait,
  `anchor(f)`, instead of an `isa TargetFeature` test: `TargetFeature` defaults
  to `AtOrigin`, `TimeFeature` and `ExogenousFeature` to `AtTarget`, a feature
  of any other kind must define it or `Direct` throws an `ArgumentError`.
  `targetcolumnmask` is replaced by `anchors`. Results are unchanged.
- Panel errors about one series' data name the series and give the row of the
  table passed to `fit` or `backtest`. A missing or non-finite target and a
  missing exogenous value were reported without the series and at a row
  counted within it, and a missing or off-grid timestamp at a row of the
  series after sorting it by time.
- More `ArgumentError` messages name the offending value and the fix: those of
  the feature constructors (`Lag`, the rolling statistics, `Diff`, `Fourier`,
  `CustomFeature`), `Direct`, `Forecaster`, `forecast`, `backtest`,
  `RandomSearch`, `tune` and the metrics, of a missing time, target, id or
  `Exogenous` column, of a non-numeric target, and of panel data with a
  missing id, no rows, or a missing exogenous value in `future`. Passing a
  model type instead of an instance (`Forecaster(DecisionTreeRegressor; ...)`)
  names the type and the instance to pass, instead of reporting
  `got DataType`. A panel `backtest` fold with nothing to score says that no
  series trained up to its origin has data after it, instead of suggesting a
  `freq` grid mismatch.
- Forecasting allocates less per step: each feature fills the forecast row
  through a function barrier, and `Calendar` returns a concretely typed tuple.
  `Exogenous` converts its columns in a type-stable loop, so building the
  training frame from a table with many column types (for example a `String`
  id, a `Date`, and `Bool` and `Int` covariates) is several times faster.
  Forecasts are unchanged.
- `CustomFeature` is parametric in its function (`CustomFeature{F}`), so the
  call to it is statically dispatched; behaviour, equality and the printed form
  are unchanged.
- Documentation: a references page and the notation of the mathematics. The
  references moved there from the "Leakage and conventions" page, so the anchor
  `conventions/#References` is gone; link to `references/` instead.
- Documentation: the comparison of `Recursive` and `Direct` moved from "Leakage and
  conventions" to `methods/strategies.md`; the section "Choosing a strategy" keeps three lines
  and a link.
- Documentation: the sections "How the method works", "What is not promised" (Conformal
  Seasonal Pools) and "What `SplitConformal` does not promise" moved from "Probabilistic
  forecasts" to `methods/conformal.md`, which gives the formulas and the finite-sample
  guarantee of the literature with its exchangeability condition; the page keeps a short
  summary and a link for each. The simulation results of the `SplitConformal` limits stay
  in its docstring, and the paragraph on a refit on all rows is on `methods/conformal.md`.
- Documentation: the recipes for custom features and for covariates moved from "Leakage
  and conventions" to two how-to pages, "Add your own features and transforms"
  (`howto/features.md`, with a new recipe for a custom target transform) and "Work with
  covariates" (`howto/covariates.md`), and now run when the docs are built. The anchors
  `conventions/#Rolling-median,-exponentially-weighted-mean,-zeros`, `#A-holiday-feature`,
  `#Choosing-a-covariate-feature`, `#Observed-covariates`, `#Per-series-constants`,
  `#A-parent-aggregate-as-a-covariate` and `#A-covariate-shifted-by-at-least-the-horizon`
  are gone; the recipes are renamed by task. The text on `ExogenousLag` is
  corrected: it counts back from the origin, as `Lag` does, under `Direct` only.
- Documentation: the recipes for evaluation moved from "Leakage and conventions" to a how-to
  page, "Evaluate a forecaster" (`howto/evaluation.md`), and the sections "Forecast from newer
  data without refitting" and "Training-set controls" moved from the home page to "Update a
  forecaster and choose what it learns from" (`howto/updating.md`). The recipes now run when
  the docs are built, and the pages add a metric of your own, the M5 scaling run in a backtest,
  and the weights and `max_rows` with other halflives and a decision tree. The anchors
  `index/#Forecast-from-newer-data-without-refitting`, `index/#Training-set-controls` and
  its subsections (`#Recency-and-max_rows`, `#A-panel-with-a-dominant-series`,
  `#Your-own-weights`, `#Direct,-intervals-and-transforms`) and, in `conventions/`,
  `#Scaling-from-the-first-non-zero-value-(the-M5-rule)`,
  `#Scores-per-horizon-step-and-per-series`, `#A-naive-forecaster-as-a-baseline` and
  `#A-seasonal-naive-forecaster-as-a-baseline` are gone; the recipes are renamed by task.
- Documentation: every code block of "Probabilistic forecasts" now runs when the docs are
  built, with the outputs printed instead of quoted in comments, and the page gains the
  variants of the parameters (`Direct(D)` for several `D`, intervals with `Difference(1)` and
  on a panel, the daily coverage of `SeasonalConformal` by weekday, `FixedWeight(0.5)`,
  `recency`, `calibration` and `samples` of the pools, `pinball_loss` with other quantiles,
  `period = 1` and `period = 7`). The sections "Scores" and "What is not promised" keep only
  what is not on `methods/conformal.md`. "Leakage and conventions" runs its refusals for
  leaky lags, gaps and missing values, and condenses the panel `backtest` and metric
  aggregation conventions into links to `methods/evaluation.md`. The seasonality test in
  "The transform" of `models.md` uses the notation of `methods/transforms.md` (`acf`, `T`).
  No anchor is removed.
- Documentation: the home page is a short landing page: what the package is, how to install
  it, a quick start that runs when the docs are built (with a decision tree in place of
  EvoTrees), the warning about `TimeSeriesCV` and `CV()` when you tune a base model with
  MLJ, and a list of where to go by need (learn, do, understand, look up). The anchor
  `index/#API-reference` is gone; the six API pages are linked under "Choose your path". The
  how-to pages link their sources to the references page, and `tuning.md` links its sources
  there instead of to "Leakage and conventions". The README links "What the strategies
  compute" for the strategy comparison and the conformal methods page for the formulas, and
  its Roadmap no longer lists the exponentially weighted mean, rolling quantiles, lags of
  exogenous columns and split-conformal intervals, which exist.

### Removed

- Breaking: `needs_ytrain`. Define `metric_inputs(::typeof(f)) = Scaled()` instead (see
  the metric protocol under Added).

### Fixed

- A whole-number argument outside the `Int` range (a `BigInt`, an `Int128`, a `UInt64`
  above `typemax(Int)`, or for `Lag` a float such as `2.0^70`) now throws an `ArgumentError`
  with the value and the fix, not an `InexactError`, in every constructor and in `forecast`,
  `forecast_samples`, `backtest` and `tune`.
- Corrected docstrings: `SplitConformal` (theory of Chernozhukov, Wüthrich and Zhu 2018 and
  of Vovk et al. 2020), `LastScale` (benefit stated for panels and models that are not
  scale-free), `LogRatio`, `Direct` (Marcellino, Stock and Watson 2006), `mase` and
  `rmsse` (lag-`m` seasonal naive scale; ranking claim narrowed to one training window),
  `Fourier` (real column names), `ExogenousLag`, `with_history` (also refuses
  `SeasonalConformal`), and `backtest` and `Exogenous` (ex-ante covariates over several
  folds). The README, the strategies page and the horizons guide now say Marcellino,
  Stock and Watson (2006) found iterated forecasts usually more accurate, more so at
  longer horizons. The covariates how-to calls `ExogenousLag(col, k)` the covariate lagged
  by `k`, not `k` steps before the row being forecast, which under `Direct` holds only at
  the first step. The evaluation page gives the (seasonal) naive scale of MASE and RMSSE:
  one step back for `m = 1`, `m` steps back for `m > 1`. `LastScale` and the two
  transforms pages state that a tree matches `NoTransform` only when the model and the
  transform are fitted on the same rows. The refusal of an infinite covariate value no
  longer says NaN is a missing marker: NaN is passed to the model unchanged, and whether
  it counts as missing depends on the model.
- `backtest` named the fold only for some refusals. An `ArgumentError` raised while fitting
  a fold (such as a phase with a zero scale under `SeasonalConformal`) now starts with
  `backtest fold k (origin ...):`, for a single series and a panel, with and without
  `levels`.
- A candidate from a user-defined `TuningStrategy`'s `ask!` with the key `:mean_score`,
  `:std_score` or `:error` crashed `tune` with "duplicate field name in NamedTuple" after
  the search; it is now recorded as failed, like any other unknown key.
- A Float32 interval level such as `levels=Float32(99.9)` named its columns and
  metrics `lo_99_9000015258789`, `coverage_99_9000015258789` and so on, because
  widening to Float64 exposed the binary noise. A non-Float64 floating-point level
  (Float32, Float16, BigFloat) is now read through its shortest decimal string, so
  it is named and used as 99.9; for `Float32(99.9)` the level moves by 1.5e-6.
  Integer, Float64 and Rational levels are unchanged. `forecast`, `backtest`,
  `Coverage` and `IntervalWidth` agree because they share one check.
- A time column or an id column named `:fold` crashed `backtest` with
  "duplicate field name in NamedTuple", because `:fold` is a column of the
  results but was missing from the reserved names. `Forecaster` now refuses it
  with the usual "collides with a column name reserved by forecast()/backtest()
  results" error, which lists `:fold` after `:sample`. The list is shared, so
  `forecast` and `fit` also refuse a `:fold` time or id column, although
  `forecast` alone would not collide: rename the column.
- A panel with a series too short for a row-dropping transform (for example
  `TransformChain(Difference(12), LastScale(3))` and a 10-row series) aborted
  the whole fit with a `NaN` scale error. The series is now skipped with the
  usual warning, because `fit` checks the length you gave against
  `minhistory(fc)` before it calls `fit_transform`. A single series of 12 or 13
  rows gets the "not enough data" error, not the `NaN` or "only 1 rows" one. A
  custom transform that drops rows without declaring `dropped_rows` is checked
  after the transform, as before. For the same reason a transform that would
  throw on a short series (`MeanScale` on a zero-mean series, `LogRatio` on
  non-positive values) no longer aborts a panel fit when that series is skipped.
- `fitted.y_history`, `.t_last`, `.t_start`, `.n_train`, `.z_history` and
  `.transform_state` throw on every panel `FittedForecaster`, including a panel
  fitted with `id=` on a single series, as the `FittedForecaster` docstring says;
  read `fitted.series`.
- A missing exogenous value in a single series with a row-consuming transform
  (`Difference`, `LogRatio`, chains) is reported at the right row of your
  table, not shifted by the rows the transform consumed.
- Displaying a `TuneResult` no longer throws for a model with a `missing`
  hyperparameter, and a `NaN` hyperparameter left at its default is no longer
  shown as changed.
- `Lag(true)` built `Lag(1)` (a `Bool` is an integer to Julia). `Lag` now
  refuses a `Bool` with the whole-number `ArgumentError`.
  The other step counts and orders did the same and now refuse a `Bool` too:
  the `Diff` and rolling-feature arguments, `Fourier`'s period and order,
  `CustomFeature`'s `minhistory`, `Direct`, the target transforms,
  `RandomSearch`, `forecast`'s `h`, `mase`'s `m`, and the `horizon`,
  `initial`, `windows` and `step` of `backtest` and `tune` (and `max_evals`).
- `backtest` merged metrics with the same name (for example closures from
  one factory, or `(mae, mae)`): their per-fold rows were indistinguishable
  and every overall score came out as the mean of the metrics sharing the
  name. `backtest`, on a single series or a panel, now throws an
  `ArgumentError` naming the duplicated metric and asking you to remove the
  repeat or give each metric its own named function. `tune` takes one metric
  and is unaffected.
- `Fourier` values drifted as the step index grew: computing
  `sin(2πkn/period)` directly rounds more as `n` grows, so a phase took a
  slightly different value in every period (at phase 0, -2.4e-16 after one
  period and -2.7e-14 after 25). Tree learners split on these differences as
  if they were a time index, and histogram learners such as EvoTrees could put
  a forecast row in another phase's bin: on a year of daily data with a pure
  weekly season, EvoTrees missed by up to 3.6 on an amplitude of 5. `Fourier`
  now reduces `k * n` modulo the period first, so a phase has the same value in
  every period. On 200 noisy daily series with a weekly season, forecasting 14
  days with `Fourier(7, 2)` alone, the mean absolute error fell from 1.22 to
  1.08 for EvoTrees and the random forest; with lags 1 to 7 added it changed
  by less than 0.03.
- Panel `backtest` scored `mase`, and any metric declaring `needs_ytrain`, with
  one training vector pooled from every series in table order, so its scale
  mixed series and changed with row order. Two series climbing 1 and 10 a day
  under a naive forecast scored 0.014 instead of 3.0. Such metrics are now
  computed per series, with each series' own training values, and averaged
  with each series weighted by its scored points; other metrics are unchanged.
- Fitting a panel took time and memory quadratic in the number of series,
  because the series' training rows were stacked one pair at a time. They are
  now stacked in one pass, with identical results. On the 1399 M3 monthly
  series, the package's own share of a `Recursive` fit fell from about 1.2 s
  and 11 GB allocated to 0.06 s and 107 MB, and of a `Direct(18)` fit from
  16 s and 169 GB to 0.3 s and 711 MB; `backtest` and `tune` on panels gain
  the same way.
- Panel `backtest` found each forecast row's `step` by rescanning every earlier
  row of the fold, quadratic in the rows per fold. It now counts in one pass,
  with identical results. Three folds over the 1399 M3 monthly series on one
  shared calendar fell from 3.0 s to 0.3 s of the package's own time.
- `Recursive` fits, single-series and panel, now copy the model prototype
  before training, as `Direct` already did. A model holding an RNG object (e.g.
  `DecisionTreeRegressor(rng=StableRNG(1))`) no longer has its RNG advanced by
  `fit`, so refits, `backtest` folds and `tune` candidates are reproducible.
- Displaying a forecaster fitted on a panel (REPL echo, `show`, `repr`) no
  longer throws; it reads "trained on N series". A panel `Forecaster` now shows
  its `id` column.
- `tune` no longer picks a candidate whose mean score is `NaN` as the best (for
  example a model that predicts `NaN`). A non-finite mean score now marks the
  candidate as failed, with the reason in the `:error` column, and excludes it
  from ranking.
- `FeatureSet`, `Calendar` and `Exogenous` store a copy of the vector passed
  in. Mutating that vector after construction could get around their checks,
  including the `Forecaster` guard against a feature that emits the target
  column.
- A panel `backtest` with an `Exogenous` feature no longer throws when a
  series' rows end before or inside a fold's forecast window, or when series
  sit on different phases of the `freq` grid (e.g. weekly on Mondays and on
  Thursdays). Each series now takes exogenous values from its own rows and is
  forecast only over the steps it has data for, so a fold scores the same
  `(id, time)` rows as it would without the exogenous feature.
- A time column typed `Union{Missing,Date}` or `Any` (for example after
  `allowmissing`) whose values are all `Date`s now works with `Exogenous`
  features. `fit` accepted it, but `backtest` and `tune` rejected the
  held-out exogenous rows they slice from it, single-series and panel, and
  `forecast` rejected such a `future`. The check now reads the values: a missing
  timestamp in `future` throws an `ArgumentError` naming the row, and a
  `Date` vs `DateTime` mismatch is still rejected.
- `Calendar(:hour)` and `Calendar(:minute)` check the time values instead of
  the element type, so a `DateTime` column typed `Union{Missing,DateTime}` or
  `Any` is accepted. A `Date` column is still rejected with the same message.
- The `FittedForecaster`, `BacktestResult`, `ask!`, `tell!` and `TuneResult`
  docstrings have examples. `FittedForecaster`'s describes `fitted.series`,
  and `BacktestResult`'s lists the id column a panel backtest adds to `folds`.
- The `AbstractFeature`, `Direct` and `TuningStrategy` docstrings now state the
  four-method feature contract, `Direct`'s column anchoring and the ask!/tell!
  loop.
- The `forecast` docstring describes a panel forecast: the id column in the
  result, and the id column and per-series timestamps `future` needs. The
  `Forecaster` signature shows `id=nothing`, and the `TuningStrategy` and `ask!`
  docstrings list `:id` among the candidate keys.
- The `fit` docstring said the time column must be sorted. That holds for a
  single series; a panel's rows may come in any order, since `fit` sorts each
  series by time.
- Docstring examples: `smape([10.0, 20.0], [11.0, 18.0])` is ≈ 0.1003, not
  0.1002, and the examples load what they use (`Statistics` for `mean`,
  `Random` for `Xoshiro` in place of the test-only `StableRNG`, `Dates` for
  `Day`, `EvoTrees` for `EvoTreeRegressor`).
- The README says that a non-finite mean score counts as a tuning failure.
- The docs site's leakage warning now matches the README's and links the
  README. The README's `SeriesState`
  link is fixed, and it calls Tables.jl the only table dependency rather than
  the only dependency.

## [0.1.0]

Initial release.

### Added

- `Forecaster` / `FittedForecaster` with a functional `fit` / `forecast` pair;
  any MLJ `Deterministic` regressor works as the base model.
- Declarative features: `Lag`, `RollingMean`, `RollingStd`, `RollingMin`,
  `RollingMax`, `Diff`, `Calendar`, `Fourier`, `Exogenous`, `CustomFeature`,
  composed with `FeatureSet`.
- Forecasting strategies `Recursive` and `Direct`, selected by dispatch.
- Future-known exogenous covariates, joined to the forecast horizon by
  timestamp.
- `backtest` for expanding-window time-series cross-validation, and the metrics
  `mae`, `rmse`, `mape`, `smape` and `mase` (the latter via the `needs_ytrain`
  trait so scaled metrics receive each fold's training window).
- `tune` for pipeline-level tuning on backtest score, with `GridSearch` and
  `RandomSearch`, and a documented public ask/tell `TuningStrategy` interface so
  search strategies can be implemented outside the package.
- Tables.jl-native I/O throughout: any Tables.jl source is accepted and all
  tabular results are columntables. No DataFrames.jl dependency.
