# The mathematics

The pages in this section write down what the package computes: the features, the
strategies, the target transforms, the scores and the interval methods. Each page gives the
formula, a small numeric example and a check. The check is code that runs when the
documentation is built, so a page cannot say one thing while the package does another.

This page fixes the notation. Every page of the section uses it, and says so when it
adds a symbol. Our own choices, where the literature has no single rule, are marked "our
choice" once, at the formula. For the letters we follow Hyndman and Athanasopoulos (2021)
where they have one; the sources are listed under [References](../references.md).

The pages of the section:

- [Features](features.md): what the model sees at a row, for each feature.
- [Strategies](strategies.md): the training pairs of `Recursive` and `Direct`, the forecast
  step by step, the `Lag` rule, the trade-off between them, and how the training frame is
  built (one model on a panel, weights, `max_rows`).
- [Transforms](transforms.md): what each target transform removes, why a tree needs them and
  how forecasts are mapped back.
- [Metrics and backtest](evaluation.md): the error measures and why `smape` is discouraged,
  the scaled errors, the folds of `initial` and `windows`, and how the errors of a panel and
  of the folds become one number.
- [Conformal methods and scores](conformal.md): the quantile rule of the intervals, split
  conformal, seasonal conformal and Conformal Seasonal Pools step by step, what each does
  not promise, and the scores of sampled forecasts (`crps`, `fair_crps`, `pinball_loss`,
  `Coverage`, `IntervalWidth`).

## Notation

| Symbol | Meaning | In the code |
|---|---|---|
| ``y_1, \dots, y_T`` | the observed target. ``T`` is its length and the forecast origin, the last observed row (for a transform, the length of its input) | `y_history`, `length(y)` |
| ``h``, ``H`` | the horizon step; ``H`` is the `max_horizon` of `Direct` | `Direct.max_horizon` |
| ``\hat y_{T+h \mid T}`` | the forecast of row ``T+h`` made at ``T`` | `y_hat` |
| ``e_t = y_t - \hat y_t`` | the error: actual minus forecast, signed | the calibration errors of `SplitConformal` |
| ``z_t`` | the target after the transform; ``\hat z`` is its forecast (with no transform, ``z = y``) | the output of `fit_transform` |
| row ``t`` | a training row; the features that read the target see only ``z_1, \dots, z_{t-1}`` (see the rules below) | `ctx.y`, a view of ``z_{1..t-1}`` |
| ``w``, ``\ell`` | the window length and the `lag` of a rolling feature | `.window`, `.lag` |
| ``q``, ``\alpha``, ``v_j`` | a quantile level; the smoothing of `EWM`; the `EWM` level at position ``j`` | `RollingQuantile.q`, `EWM.alpha` |
| ``m``, ``P`` | the season length in steps; the number of `Fourier` harmonics (Hyndman and Athanasopoulos write ``K``, which is taken here by the conformal errors) | `period`, `order` |
| ``n`` | the step index of a row, used only by `Fourier`: 0 at the first transformed training timestamp, in a panel at that of the earliest usable series; `with_history` keeps this origin, so a new history need not start at 0 | `ctx.step` |
| ``c``, ``K`` | the `holdout` of `SplitConformal`; ``K = c - h + 1`` error paths for a call of horizon ``h``, the same ``K`` at every step ``1, \dots, h`` | `SplitConformal.holdout` |
| ``L`` | the interval level, a percentage in ``(1, 100)`` | `levels` |
| ``B``, ``\rho``, ``\lambda``, ``w_h`` | the number of draws; the calibration share; the recency rate; the mixture weight of a Conformal Seasonal Pool. ``B`` is also the number of samples of a step in general, which is ``K`` for `SplitConformal` | `PoolIntervals` fields |
| ``\tau`` | the halflife of `Recency` | `Recency.halflife` |

## Two rules about the past

Leakage is a feature that uses information you would not have when the forecast is made.
The package rules it out at two levels.

- **Row level.** A feature that reads the target sees, at row ``t``, the transformed target
  up to ``z_{t-1}``, never ``z_t`` itself. A `lag` below 1 is refused. Under `Direct` this
  history stops at the origin for every step of the forecast.
- **Origin level.** A fit, and each fold of a backtest, sees no target value after its
  origin: the model, the transform state and the target features come from the rows up to
  it. On a panel backtest with `windows`, each series has its own origin, and the one model
  can also train on rows of other series from after it ([the folds](evaluation.md#The-folds));
  `initial` cuts every series at one origin.

Two cases need a closer look. The transform state is fitted on the whole training window:
`MeanScale` divides every row by the mean of all training rows, so ``z_{t-1}`` carries a
little of the rows after ``t``. It is the same state at training and at forecast time, and
it holds nothing after the origin, so it is not leakage. The second case is `Exogenous`: a
backtest takes its covariate from the realised held-out rows, which is ex-post and not
leakage of the target ([ex-ante and ex-post](evaluation.md#Ex-ante-and-ex-post)).

## How to read a check

After a formula, a page often shows a block introduced by the bold label **Check it.**
The block does three things, always in this order.

1. It computes the formula in plain Julia, written from the page and not from the source
   code of the package.
2. It computes the same quantity with the package.
3. It ends with an `@assert` that the two agree, then prints the result.

An `@assert` that fails stops the documentation build. A printed `false` would not, which
is why every check asserts. Here is the pattern on the smallest example, the mean absolute
error of three forecasts.

**Check it.**

```@example check
using MachineLearningForecast

y    = [3.0, 5.0, 4.0]
yhat = [2.0, 5.0, 6.0]

by_hand = (abs(3 - 2) + abs(5 - 5) + abs(4 - 6)) / 3
@assert by_hand ≈ mae(y, yhat)
by_hand
```

Where a formula needs a name that the package does not export, the block uses it from the
package by name. These names are part of the extension interface: `FeatureContext`,
`featurevalues!`, `fit_transform`, `untransform`, `dropped_rows` and `metric_inputs`.
