# The forecaster's guide

This guide teaches you to forecast a time series with a machine learning model in Julia. It
is for you if you know some Julia (vectors, tuples, installing a package) and have met
regression, and if you have not forecast before. It assumes no forecasting theory.

You need three things: Julia 1.10 or later, this package, and one package that provides a
model. The package is not registered yet, so you add it by its address. The guide uses
a decision tree, because it is small and fast.

```julia
using Pkg
Pkg.add(url = "https://github.com/Akai01/MachineLearningForecast.jl")
Pkg.add("MLJDecisionTreeInterface")
```

Any model that follows MLJ, the common interface for machine learning models in Julia, works
in place of the tree. Chapter 1 shows where
you swap it.

## The path

Read the chapters in order. Each one builds on the one before it and ends with a short list
of changes to try.

1. [Your first forecast](first.md): fit one model, forecast a week, and read the table.
2. [Is the forecast any good?](accuracy.md): compare the model with two simple baselines on
   several past origins.
3. [Teaching the model about time](features.md): choose the features that carry the weekly
   rhythm.
4. [One step or many](horizons.md): let one model feed on its own forecasts, or fit one model
   per step.
5. [Trends and seasons](transforms.md): remove a trend before the model sees it.
6. [Covariates and many series](covariates-panels.md): use outside variables, and fit one model
   to a panel.
7. [How sure are we?](uncertainty.md): put an interval around each forecast, and check how
   often it holds.
8. [Improving and maintaining](improving.md): tune the pipeline, make it forget old rows and
   update it with new data.

## The data

Every code block of a chapter runs when the documentation is built, so the output you see is the output
the package gives. Each chapter defines its own data at the top. You can start a chapter
without the earlier ones, and you can copy its blocks into a Julia session in order.

The series are synthetic and deterministic. Pseudo-noise such as `cos(i^2)` replaces random
numbers, so you get the same numbers on every run.

- **Daily.** One year of days, with a weekly pattern and a little noise. Chapters 1 to 4, 7
  and 8 use it. Chapter 8 also adds a jump in the level.
- **Monthly.** Ten years of months, with a trend and a yearly season. Chapter 5 uses it to show
  what a tree cannot do alone.
- **Covariates and a panel.** A series that follows an outside variable, and four series
  fitted by one model, in chapter 6.

## Recipes for a task

When you know what you want to do, the how-to recipes show it step by step: [add your own
features and transforms](../howto/features.md), [work with covariates](../howto/covariates.md),
[evaluate a forecaster](../howto/evaluation.md), and [update a forecaster and choose what it
learns from](../howto/updating.md).

## Where the reasons are

The guide shows what to do and what you see. It does not derive anything. Each chapter
links to the pages that do:

- [The mathematics](../methods/index.md) states, for each feature, strategy, transform and
  score, the formula and a check that runs in the build.
- [Leakage and conventions](../conventions.md) lists what the package guarantees and the
  conventions behind a forecast.
- The [API reference](../api/forecasting.md) lists every function with its keywords.
