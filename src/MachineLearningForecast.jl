"""
    MachineLearningForecast

A generic, composable time-series forecasting package built on the MLJ model
interface: any MLJ `Deterministic` regressor is a valid base model, and a
`Probabilistic` one forecasts its predicted mean.

- Declarative feature engineering: [`FeatureSet`](@ref), [`Lag`](@ref),
  [`RollingMean`](@ref), [`RollingStd`](@ref), [`RollingMin`](@ref),
  [`RollingMax`](@ref), [`RollingMedian`](@ref), [`RollingQuantile`](@ref), [`EWM`](@ref),
  [`Diff`](@ref), [`Calendar`](@ref), [`Fourier`](@ref), [`Exogenous`](@ref),
  [`ExogenousLag`](@ref), [`StaticCovariate`](@ref), [`CustomFeature`](@ref).
- Month-end data: `freq=`[`MonthEnd`](@ref)`(k)` steps from month end to month end.
- Pluggable strategies: [`Recursive`](@ref), [`Direct`](@ref).
- Observation weights for models that support them: [`EqualWeights`](@ref) (the default),
  [`Recency`](@ref), [`EqualPerSeries`](@ref), [`ColumnWeights`](@ref); see
  [`WeightSpec`](@ref).
- Target transforms, fitted per series and undone on the forecasts:
  [`NoTransform`](@ref), [`MeanScale`](@ref), [`LastScale`](@ref),
  [`Deseasonalize`](@ref), [`LogRatio`](@ref), [`Difference`](@ref),
  [`TransformChain`](@ref); your own subtype [`TargetTransform`](@ref) implements
  [`fit_transform`](@ref), [`untransform`](@ref) and, if it shortens the series,
  [`dropped_rows`](@ref) (public, not exported:
  `import MachineLearningForecast: fit_transform, untransform, dropped_rows`).
- Panel (multi-series) forecasting: set `id` on [`Forecaster`](@ref) to fit
  one global model across many series ([`nseries`](@ref), [`SeriesState`](@ref)).
- Probabilistic forecasts: `intervals=`[`SplitConformal`](@ref)`(holdout=60)` gives
  intervals and error paths for any model, from a model fitted without the last
  `holdout` rows; [`ConformalSeasonalPool`](@ref) builds the training-free forecaster of
  Conformal Seasonal Pools around [`SeasonalNaive`](@ref);
  `forecast(f, h; levels=(80, 95))` adds interval columns and
  [`forecast_samples`](@ref) returns the draws; [`crps`](@ref), [`Coverage`](@ref) and
  the other scores measure them.
- [`fit`](@ref) / [`forecast`](@ref) as a functional pair, and [`with_history`](@ref) to
  forecast from a newer history with the models already trained; [`backtest`](@ref)
  for expanding-window cross-validation, [`summarize`](@ref) for its scores;
  [`tune`](@ref) for pipeline tuning with an extensible ask!/tell!
  [`TuningStrategy`](@ref) interface.
- Metrics: [`mae`](@ref), [`rmse`](@ref), [`mape`](@ref), [`smape`](@ref),
  [`mase`](@ref), [`rmsse`](@ref), and their callable forms [`Mase`](@ref) and
  [`Rmsse`](@ref); the probabilistic scores [`crps`](@ref), [`fair_crps`](@ref),
  [`pinball_loss`](@ref), [`Coverage`](@ref) and [`IntervalWidth`](@ref); your own
  metric implements `metric_inputs` and, to be named, `metric_name` (public, not
  exported: `import MachineLearningForecast: metric_inputs, metric_name`).
"""
module MachineLearningForecast

using Dates
# Loading it gives models MLJModelInterface's full interface.
import MLJBase
import MLJModelInterface
import PrecompileTools
import Random
import Statistics
import Tables

export Forecaster, FittedForecaster, MonthEnd, fit, with_history, forecast,
       forecast_samples, backtest, BacktestResult, summarize,
       FeatureSet, Lag, RollingMean, RollingStd, RollingMin, RollingMax,
       RollingMedian, RollingQuantile, EWM, Diff, Calendar, Fourier, Exogenous,
       ExogenousLag, StaticCovariate, CustomFeature, TargetFeature, TimeFeature,
       ExogenousFeature, ForecastStrategy, Recursive, Direct,
       WeightSpec, EqualWeights, Recency, EqualPerSeries, ColumnWeights,
       mae, rmse, mape, smape, mase, rmsse, Mase, Rmsse,
       crps, fair_crps, pinball_loss, Coverage, IntervalWidth,
       SeasonalNaive, ConformalSeasonalPool, SplitConformal, SeasonalConformal,
       tune, TuneResult, TuningStrategy, GridSearch, RandomSearch,
       SeriesState, nseries,
       TargetTransform, NoTransform, MeanScale, LastScale,
       Deseasonalize, LogRatio, Difference, TransformChain

include("utils.jl")
include("features.jl")
include("featureset.jl")
include("strategies.jl")
include("weights.jl")
include("transforms.jl")
include("metrics.jl")
include("seasonalnaive.jl")
include("forecaster.jl")
include("backtest.jl")
include("panel.jl")
include("conformal.jl")
include("splitconformal.jl")
include("tune.jl")
include("precompile.jl")

end
