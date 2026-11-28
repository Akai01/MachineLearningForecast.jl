# Probabilistic forecasts

This page shows how to get prediction intervals and predictive samples from
[`SplitConformal`](@ref) and [`ConformalSeasonalPool`](@ref), how the methods work, and how
to score the result. It marks our own choices as ours. The code blocks are plain Julia and
are not run when the documentation is built, except in [Intervals for any model](@ref),
where all but one are run. Their output was produced with Julia 1.12.5, and the random draws
can differ on other Julia versions (see [The draws and the random generator](@ref)).
Sources are listed under [References](conventions.md#References).

The package gives probabilistic forecasts in two shapes. Conformal Seasonal Pools (CSP;
Manokhin 2026) work around the seasonal naive forecast and train nothing. The next section
shows [`SplitConformal`](@ref), which gives intervals around any model; the rest of this
page covers CSP.

## Intervals for any model

The code blocks in this section are run when the documentation is built, and the output
shown is what they print; the one plain block is marked. Any model can be the base model of
a [`Forecaster`](@ref). The recipes build on each other: read them in order, or run the
first block and the common case before the one you need. The series is monthly with 240
rows, a yearly cycle and some noise (no randomness is involved in building it); the model is
a small decision tree. `msg` runs a call that is expected to be refused and prints the
message of the `ArgumentError`; `spec(c; kw...)` is the forecaster below with `holdout = c`:

```@example sc
using MachineLearningForecast, Dates, Random, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor

msg(f) = try f(); println("(no error)") catch e
    e isa ArgumentError ? println(e.msg) : rethrow()
end

t = collect(Date(2000, 1, 1):Month(1):Date(2019, 12, 1))
y = [50 + 10 * sin(2π * i / 12) + sin(i^2) for i in 1:240]
df = (ds = t, y = y)
model = DecisionTreeRegressor(max_depth = 4, rng = Random.Xoshiro(1))
features = FeatureSet(Lag(1), Lag(12))

# The forecaster of the common case, with holdout c and any other keyword.
spec(c = 60; kw...) = Forecaster(model; features, freq = Month(1),
                                 intervals = SplitConformal(holdout = c), kw...)
nothing
```

### The common case

Add `intervals=SplitConformal(holdout=60)` to get intervals from the errors of the model on
its last 60 rows:

```@example sc
f = Forecaster(model; features, freq = Month(1),
               intervals = SplitConformal(holdout = 60))
fitted = fit(f, df)
fcast = forecast(fitted, 12; levels = (80, 95))

keys(fcast)
```

```@example sc
r1(x) = round.(x[1:3]; digits = 1)
(lo_95 = r1(fcast.lo_95), y_hat = r1(fcast.y_hat), hi_95 = r1(fcast.hi_95))
```

`holdout = 60` did three things. The last 60 rows measured the errors of the model. The
forecast comes from the model fitted on the other 180 rows, so its `y_hat` differs from a
forecaster without `intervals`. A call of 12 steps has `K = 60 - 12 + 1 = 49` errors at
every step, and the interval at each level is read from them. The rest of this section
shows the arguments and the refusals; the limits of the method are in
[What `SplitConformal` does not promise](@ref).

### Choosing `holdout`

`holdout` sets how many errors there are, so it sets which levels and horizons you can ask
for. Each cell below is `ok`, or the highest central level that the `K` errors support
(asking for more is refused):

```@example sc
function cell(fit_c, L, h)
    try
        forecast(fit_c, h; levels = (L,))
        "ok"
    catch e
        e isa ArgumentError || rethrow()
        "<= " * match(r"up to ([0-9.]+)\.", e.msg).captures[1]
    end
end

println("holdout   h    K    80 %      95 %      99 %")
for c in (20, 60, 120)
    fc = Forecaster(model; features, freq = Month(1),
                    intervals = SplitConformal(holdout = c))
    fit_c = fit(fc, df)
    for h in (1, 12)
        cells = [rpad(cell(fit_c, L, h), 9) for L in (80, 95, 99)]
        println(lpad(c, 7), lpad(h, 4), lpad(c - h + 1, 5), "    ", join(cells, " "))
    end
end
```

The rows that a level and a horizon need are `need(L) + h - 1`, where `need(L)` is the
number of errors the level needs. The rule makes the interval computable, it does not make
it accurate: with `K` close to `need(L)` the interval is the sample minimum and maximum, and
the coverage of one fit is random given its calibration set, with a standard deviation that
falls slowly with `K` (our computation, printed below the table):

```@example sc
need(L) = round(Int, 2 / (1 - L / 100)) - 1    # exact for 80, 90 and 95

println("rows needed:    80 %  90 %  95 %")
for h in (1, 12, 24)
    println("h = ", lpad(h, 2), join([lpad(need(L) + h - 1, 10) for L in (80, 90, 95)]))
end

function spread(K, L)
    l = floor(Int, (1 - L) * (K + 1))
    a, b = K + 1 - l, l
    return sqrt(a * b / ((a + b)^2 * (a + b + 1)))
end
println("\nsd of the coverage of one 95 % interval:")
for K in (40, 100, 200)
    println("K = ", lpad(K, 3), ": ", round(spread(K, 0.95); digits = 3))
end
```

A larger `holdout` also fits the model on fewer rows, so the forecast it publishes can be
weaker. `backtest` scores the published forecast, so it measures the cost on your data. This
is the mean absolute error of one-step forecasts over 40 folds (the first has 200 training
rows), for three values of `holdout` and without `intervals`:

```@example sc
for c in (20, 60, 120)
    fc = Forecaster(model; features, freq = Month(1),
                    intervals = SplitConformal(holdout = c))
    bt = backtest(fc, df; horizon = 1, initial = 200, step = 1, metrics = (mae,))
    mae_c = round(only(summarize(bt).mean); digits = 2)
    println("holdout = ", lpad(c, 3), "  mae = ", mae_c)
end
plain = Forecaster(model; features, freq = Month(1))
r_plain = backtest(plain, df; horizon = 1, initial = 200, step = 1, metrics = (mae,))
println("no intervals   mae = ", round(only(summarize(r_plain).mean); digits = 2))
```

On this series the differences are small and within the noise of 40 one-step errors. In our
simulations the point error rose with the share (mean squared error about 5 to 10 % higher
at 50 % than at 25 to 33 %).

There is no default rule. Give each series at least `need(L) + h - 1` rows. For a start,
take 20 to 30 % of the series, never fewer rows than that. In our simulations (`n = 240`,
untuned trees, a short-memory series) that share gave a better interval score and a better
point forecast than 50 % or more; coverage did not change. A trending series is not helped
by any share: transform it first (see [A target transform](@ref)). The calibration costs
about `holdout^2 / 2` predict rows per series under `Recursive`.

### Several levels

`levels` takes any number of levels in (1, 100). The columns follow the order you give, a
level with a decimal part gets an underscore (`97.5` gives `lo_97_5`), and a fraction is
refused. If a level is refused the message names the largest one, the first to fail:

```@example sc
f120 = Forecaster(model; features, freq = Month(1),
                  intervals = SplitConformal(holdout = 120))
keys(forecast(fit(f120, df), 12; levels = (50, 80, 95, 97.5)))
```

```@example sc
msg(() -> forecast(fitted, 12; levels = (80, 95, 99)))
msg(() -> forecast(fitted, 12; levels = 0.95))
```

### Short and long horizons

A call of `h` steps uses the origins that have all `h` actuals, so a longer call uses fewer,
older errors at every step: the step-1 interval of `forecast(fitted, 12)` is not the one of
`forecast(fitted, 1)`.

```@example sc
short = forecast(fitted, 1; levels = (95,))
long = forecast(fitted, 12; levels = (95,))
(h1 = round.((short.lo_95[1], short.hi_95[1]); digits = 2),
 h12 = round.((long.lo_95[1], long.hi_95[1]); digits = 2))
```

The deepest horizon with intervals or samples is `holdout - 8` (9 errors at least). A plain
`forecast(fitted, h)` has no intervals and is never refused by this rule:

```@example sc
length(forecast(fitted, 60).y_hat)
```

```@example sc
msg(() -> forecast(fitted, 53; levels = (80,)))
msg(() -> forecast(fitted, 52; levels = (95,)))
```

### Each refusal and its fix

Every check throws an `ArgumentError` with the offending value and the fix. The messages
call the head model the calibration model. Each refusal below is followed by a call that
fixes it. The refusals in `fit` are raised before any model is fitted.

```@example sc
fixes = [
    ("holdout missing", () -> SplitConformal(), () -> SplitConformal(holdout = 60)),
    ("holdout positional", () -> SplitConformal(60), () -> SplitConformal(holdout = 60)),
    ("holdout not whole", () -> SplitConformal(holdout = 2.5),
     () -> SplitConformal(holdout = 60)),
    ("holdout below 9", () -> SplitConformal(holdout = 5),
     () -> SplitConformal(holdout = 60)),
    ("level too high", () -> forecast(fit(spec(40), df), 12; levels = (95,)),
     () -> keys(forecast(fit(spec(50), df), 12; levels = (95,)))),
    ("horizon too deep", () -> forecast_samples(fitted, 55),
     () -> "forecast_samples gives " *
           string(length(forecast_samples(fit(spec(63), df), 55).y_hat)) * " rows"),
    ("series too short", () -> fit(spec(90), (ds = t[1:100], y = y[1:100])),
     () -> keys(forecast(fit(spec(40), (ds = t[1:100], y = y[1:100])), 3))),
    ("Direct head too short",
     () -> fit(spec(60; strategy = Direct(48)), (ds = t[1:100], y = y[1:100])),
     () -> keys(forecast(fit(spec(60; strategy = Direct(24)),
                             (ds = t[1:100], y = y[1:100])), 3))),
]
for (what, bad, fix) in fixes
    println("--- ", what)
    msg(bad)
    println("fix: ", fix())
    println()
end
```

### Single series and panels

A panel has one head model for all series and one pool of errors per series. The head
trains on the rows before the earliest holdout start of any series, so every series keeps
its own `holdout` last rows for errors and the head sees nothing from them. An aligned panel
(every series ends at the same time) is the simple case:

```@example sc
pf = Forecaster(model; features, freq = Month(1), id = :id,
                intervals = SplitConformal(holdout = 60))
aligned = (id = repeat(["A", "B", "C"], inner = 240), ds = repeat(t, 3),
           y = vcat(y, y .+ 10, y .+ 20))
out = forecast(fit(pf, aligned), 12; levels = (80, 95))

(keys(out), length(out.y_hat))
```

If the series end at different times, the cutoff is the earliest holdout start. The forecast
of a series that ends later then comes from a model that has not seen its last rows, and it
moves when a series with an earlier end is added:

```@example sc
ragged = (id = vcat(fill("A", 240), fill("B", 234), fill("C", 228)),
          ds = vcat(t, t[1:234], t[1:228]),
          y = vcat(y, (y .+ 10)[1:234], (y .+ 20)[1:228]))
a_aligned = forecast(fit(pf, aligned), 12).y_hat[1:3]
a_ragged = forecast(fit(pf, ragged), 12).y_hat[1:3]

(aligned = round.(a_aligned; digits = 2), ragged = round.(a_ragged; digits = 2))
```

A series that ended long ago pulls the cutoff back for every series. Leave out the series
that ends earliest, or lower `holdout`; trimming the later series does not help. A series
with too few rows to be calibrated is refused by name; the call without it is the aligned
panel above:

```@example sc
with_short = (id = vcat(aligned.id, fill("D", 60)), ds = vcat(aligned.ds, t[181:240]),
              y = vcat(aligned.y, y[181:240]))
msg(() -> fit(pf, with_short))
```

### `Recursive` and `Direct`

The same forecaster works under both strategies. Under `Direct(12)` the interval reaches at
most 12 steps, and a longer call gets the existing `Direct` refusal:

```@example sc
f_direct = spec(60; strategy = Direct(12))
fitted_direct = fit(f_direct, df)

keys(forecast(fitted_direct, 12; levels = (95,)))
```

```@example sc
msg(() -> forecast(fitted_direct, 24; levels = (80,)))
```

In our simulations the intervals under the two strategies covered alike (within 1 point) on
a short-memory series for trees and a correctly specified linear model; a linear model that
cannot represent the season covered better under `Direct` (0.935 against 0.903 at 12
steps). On a random walk a `Direct` head covered 0 to 7 points less at 12 steps. `fit`
under `Recursive` costs about `holdout^2 / 2` predict rows per series; under `Direct` the
cost does not grow with `holdout`.

### A target transform

A tree does not extrapolate, so on a series with a trend its errors in the holdout are not
the errors of the forecast. The series of this section has no trend on purpose; this one
has. Without a transform the errors in the holdout are large and one-sided, so the interval
is wide and still misses. `Difference(1)` fixes it. The rows below are backtest folds,
scored on the 95 % level:

```@example sc
yt = [50 + 0.5i + 10 * sin(2π * i / 12) + sin(i^2) for i in 1:240]
trend = (ds = t, y = yt)

for (name, fc) in (("no transform", spec(60)),
                   ("Difference(1)", spec(60; transform = Difference(1))))
    bt = backtest(fc, trend; horizon = 12, initial = 120, step = 12, levels = (95,),
                  metrics = (Coverage(95), IntervalWidth(95)))
    sm = summarize(bt)
    println(rpad(name, 14), "coverage ", round(sm.mean[1]; digits = 2),
            "  width ", round(sm.mean[2]; digits = 1))
end
```

In our simulations (known generating processes, no real-data check) a tree without a
transform on a trend or a random walk with drift, with a holdout of half the series (`n` =
240), covered 0.62 to 0.81 at the 95 % level at 1 to 12 steps, and 0.46 to 0.56 at 24
steps (a random walk, `n` = 400, holdouts 63 and 183). Shorter holdouts covered more, and
coverage fell as the holdout grew. With `Difference(1)` or `LastScale(12)` at the
half-series holdout they covered 0.94 to 0.95 at one step and 0.89 to 0.96 at 12. The lower
bound can fall below zero for positive data: the errors are added on the original scale, so
clamp at zero yourself if that matters. A level shift in the holdout is not followed
(measured without a transform).

### Exogenous inputs

With an [`Exogenous`](@ref) feature `forecast` needs `future`, as it does without intervals.
The errors in the holdout use the realised values of the covariates, so for covariates that
are not known in advance the intervals are too narrow by the error of forecasting them:

```@example sc
x = [i % 6 == 0 ? 1.0 : 0.0 for i in 1:240]
with_x = (ds = t, y = y .+ 8 .* x, x = x)
fx = Forecaster(model; features = FeatureSet(Lag(1), Lag(12), Exogenous(:x)),
                freq = Month(1), intervals = SplitConformal(holdout = 60))
fitted_x = fit(fx, with_x)

future = (ds = collect(Date(2020, 1, 1):Month(1):Date(2020, 12, 1)),
          x = [i % 6 == 0 ? 1.0 : 0.0 for i in 241:252])
out_x = forecast(fitted_x, 12; future, levels = (95,))

(keys(out_x), round.(out_x.y_hat[1:3]; digits = 1))
```

```@example sc
msg(() -> forecast(fitted_x, 12; levels = (95,)))
```

### Samples

`forecast_samples` returns the error paths in long format. Sample `i` is the point forecast
plus the errors of calibration origin `i` (1 is the oldest) at every step, so a sample is a
path. There is no rng: the same call gives the same table.

```@example sc
paths = forecast_samples(fitted, 12)

(keys(paths), length(paths.y_hat), extrema(paths.sample))
```

A sum over steps, such as a yearly total, comes from adding the steps of each path:

```@example sc
totals = [sum(paths.y_hat[paths.sample .== i]) for i in 1:49]
total_95 = quantile(totals, [0.025, 0.975]; alpha = 0, beta = 0)

(point = round(sum(forecast(fitted, 12).y_hat); digits = 1),
 interval_95 = round.(total_95; digits = 1))
```

This is the least reliable use: the interval of a sum needs `K` well above `need(L)`. In our
simulations the 12-step sums from the paths covered about 0.90 at the 95 % level for a
short-memory series and for AR(0.9) with `K = 109` (0.84 for a linear model on a random
walk, 0.56 to 0.60 for trees), against 0.50 to 0.83 for sums that treat the errors as
independent. Use the paths, keep `K` high, and never add samples of different series by
sample number: in a panel whose series end at different times, origin `i` is not the same
timestamp in every series.

### `backtest` with sample scores

`backtest` scores the published forecast of every fold: `levels` adds the interval columns,
and the sample metrics are computed on the fold's error paths. Pass the level in `levels`
too: `Coverage(95)` alone does not check that the errors support it.

```@example sc
r = backtest(f, df; horizon = 12, initial = 120, step = 3, levels = (95,),
             metrics = (mae, crps, fair_crps, pinball_loss, Coverage(95),
                        IntervalWidth(95)))
s = summarize(r)
(metric = s.metric, mean = round.(s.mean; digits = 2))
```

`crps` on the `K` atoms is biased upward by a factor of about `(K + 1) / K`: compare
different `K` with `fair_crps`. Coverage by step comes from `r.forecasts`. Origins three
months apart overlap, so these shares are noisy, and 37 overlapping origins are too few
to tell a shortfall of a few points from noise:

```@example sc
rows = r.forecasts
for step in (1, 6, 12)
    g = rows.step .== step
    inside = mean(rows.lo_95[g] .<= rows.y[g] .<= rows.hi_95[g])
    println("step ", lpad(step, 2), ": ", round(inside; digits = 2), " of ", count(g))
end
```

A level the errors cannot support is refused before any fold is fitted:

```@example sc
f40 = spec(40)
msg(() -> backtest(f40, df; horizon = 12, initial = 140, step = 12, levels = (95,),
                   metrics = (Coverage(95),)))
```

### Tuning

`tune` ranks candidates by the published (head) forecasts, and `best_fitted` is the
calibrated head of the best one. The candidates are scored on rows that include the
holdout, which the calibration also uses, so the chosen forecaster is no longer provably
calibrated (Vovk et al. 2020, Algorithm 3):

```@example sc
grid = (model = [DecisionTreeRegressor(max_depth = d, rng = Random.Xoshiro(1))
                 for d in (2, 4, 6)],)
res = tune(f, df; grid, horizon = 12, initial = 120, step = 12, metric = mae)

(max_depth = [m.max_depth for m in res.table.model],
 mean_mae = round.(res.table.mean_score; digits = 2),
 best = res.best.model.max_depth)
```

```@example sc
keys(forecast(res.best_fitted, 12; levels = (80, 95)))
```

### Choosing between `SplitConformal` and `ConformalSeasonalPool`

The two methods differ in what they need and what they return, not in a guarantee: neither
has one.

| | `SplitConformal` | [`ConformalSeasonalPool`](@ref) |
|---|---|---|
| Base model | any MLJ regressor | none: the seasonal naive forecast |
| Fitted model | yes, fitted without the last `holdout` rows | none: `fit` keeps the history |
| Errors | one error path per origin, stored per step | one pool of seasonal differences for all steps |
| Small samples | refuses a level the errors cannot support | follows the paper and does not refuse a small pool |
| Samples | the error paths: deterministic, no rng | `samples` draws per step, from a copy of the rng |
| Draws across steps | paths over the steps | independent at each step |
| `y_hat` | the head model's forecast, which changes with `holdout` | the seasonal naive forecast |
| Setting | `holdout` | `period`, `weight`, `calibration`, `recency`, `samples`, `rng` |
| Coverage | no guarantee | no guarantee |

Use CSP for strongly seasonal data when training a model is not wanted. Use `SplitConformal`
when a model forecasts better than the seasonal naive one. To compare them on your data, run
the same `backtest` for both and read the scores with `summarize` (plain block, not run):

```julia
csp = ConformalSeasonalPool(12; freq = Month(1))
for fc in (f, csp)
    r = backtest(fc, df; horizon = 12, initial = 120, step = 12, levels = (95,),
                 metrics = (crps, Coverage(95), IntervalWidth(95)))
    println(summarize(r))
end
```

### Reference: what each call does

| Call | With `SplitConformal` |
|---|---|
| `fit(f, data)` | Fits the head model on the rows before the holdout (a panel: before the earliest holdout start), forecasts from every origin in the holdout and stores the errors. There is no second fit on all rows. |
| `forecast(f, h)` | `y_hat` is the head model's forecast from the full history, and it differs from that of the same forecaster without `intervals`. Never refused by the holdout rule (a `Direct` forecaster still refuses `h` beyond its `max_horizon`). |
| `forecast(f, h; levels)` | Checks that the `K = holdout - h + 1` errors support the largest level, then reads type 6 quantiles of the error paths. |
| `forecast_samples(f, h)` | `h * K` rows per series; `:sample = i` is calibration origin `i`. Refused if `h > holdout - 8`. |
| `backtest(...)` | Every fold fits its own head on its own rows, so `y_hat` does not depend on `levels`. Levels, depth and row counts are checked before any fold is fitted. |
| `tune(...)` | Candidates are ranked by head forecasts; `best_fitted` is the calibrated head of the best. A candidate that `fit` would refuse is recorded as failed. |

The refusal messages are shown in [Each refusal and its fix](@ref); they are printed by the
build, so they are the text the package throws. The arguments, the refusals and the limits
are also in the docstring of [`SplitConformal`](@ref).

### What `SplitConformal` does not promise

The method has no coverage guarantee. The intervals are empirical prediction intervals, the
family introduced by Williams and Goodman (1971) and analysed by Lee and Scholtes (2014):
per step, the central `L` % range of past out-of-sample errors. Ours differs from both. The
errors come from one head model fitted without the last `holdout` rows, not from a model
refitted at every origin, and they are signed. The quantile is Hyndman and Fan (1996) type
6, which is our choice.

Coverage is about `L` when the calibration errors and the error of the published forecast
are exchangeable and come from one model (as here, the head): for example one step ahead
from a well specified model with independent shocks on a long series (the split conformal
setting of Lei et al. 2018). Time series are in general not exchangeable. Theory for
overlapping scores exists only as asymptotic results (Lee and Scholtes 2014; Chernozhukov,
Wüthrich and Zhu 2018), and none gives a finite-sample guarantee for a head model. The
samples are the atoms of the split conformal predictive distribution of Vovk et al. (2020);
pairing the errors of a step into paths is our design. Measure coverage by step with
`backtest`.

Every number below is from our simulations: known generating processes, `n` = 240 and 400,
200 replications per cell (960 for the seasonal error scale). There is no real-data check,
and no comparison with CSP.

- On a short-memory series (AR(0.5) errors) with at least 100 errors, the 95 % interval one
  step ahead covered 0.94 to 0.95 for gradient-boosted trees, single trees and a correctly
  specified linear model; 80 % intervals covered 0.79 to 0.81. A linear model that cannot
  represent the season (its feature set had the month as one number) covered 0.96 and 0.82.
  At 12 steps coverage at 95 % was 0.93 to 0.96 for the same models. A linear model
  that cannot represent the season covered 0.90 at 12 steps, with a wide spread between
  fits.
- A random walk or a trend without a transform breaks a tree (see
  [A target transform](@ref)).
- At long horizons coverage falls short for persistent series. For a fitted linear model on
  a random walk with drift, 95 % coverage at 12 steps was 0.80 to 0.84 for `K` = 40 to 52,
  0.86 at 80, 0.82 to 0.85 at 109 and 0.88 at 160 to 172: a shortfall of about
  `0.5 (h - 1) / K` (our own fit) up to `K` = 50, and about twice that at `K` of 100 or
  more. For AR(0.9), 0.83 to 0.89 at `K` = 40, 0.88 to 0.92 at 80, 0.92 to 0.94 at 160.
  There is no warning at run time.
- An error scale that depends on the season gave 95 % coverage between 0.89 and 0.995
  by calendar month while the average was 0.95 (80 %: 0.68 to 0.94).
- A level shift in the holdout reduced 80 % coverage to 0.57 to 0.69 and 95 % coverage to
  0.88 to 0.93 at 3 and 12 steps.
- Panels: with the common cutoff, coverage by series was within about 1 point of the
  aligned case when the series ends differed by up to 24 steps with `holdout` 60 and 120
  (trees). Larger spreads were not tested.
- `fit` with `holdout = 100` on 100 series of 300 rows took about 0.4 to 0.8 s under
  `Recursive` (0.06 to 0.1 s without intervals) and stayed under 0.9 GB; the cost grows
  like `holdout^2` (1.8 to 3.5 s at 200). These times come from a shared two-core machine,
  not a promise.

A type that publishes a refit on all rows, instead of the head, is not built, because our
simulations gave no clear case for it. On short-memory series it changed nothing for linear
models, and for trees at one step it gave about 5 % better interval scores and about 13 %
lower mean squared error. On AR(0.9) at 12 steps the refit was worse (coverage 0.9 to 2.4
points lower, interval score 5 to 13 % higher), and on trending or shifted series its
coverage was mixed. It is a possible later type.

## A worked example

A synthetic monthly series, eight years long, with a yearly cycle, a trend and some noise
(no randomness is involved in building it):

```julia
using MachineLearningForecast, Dates, Statistics

t = collect(Date(2012, 1, 1):Month(1):Date(2019, 12, 1))
y = [50 + 10 * sin(2π * i / 12) + 0.2i + sin(i^2) for i in 1:96]
df = (ds = t, y = y)
```

`ConformalSeasonalPool(12; freq=Month(1))` builds a [`Forecaster`](@ref) whose season is 12
steps long. `fit` trains nothing: it keeps each series' history. `forecast` with `levels`
adds the interval columns:

```julia
csp = ConformalSeasonalPool(12; freq = Month(1))
fitted = fit(csp, df)
fcast = forecast(fitted, 12; levels = (80, 95))

keys(fcast)                          # (:ds, :y_hat, :lo_80, :hi_80, :lo_95, :hi_95)
fcast.ds[1:3]                        # 2020-01-01, 2020-02-01, 2020-03-01
round.(fcast.y_hat[1:3]; digits = 1) # [71.4, 76.5, 76.6]
round.(fcast.lo_95[1:3]; digits = 1) # [56.0, 60.5, 61.0]
round.(fcast.hi_95[1:3]; digits = 1) # [75.7, 80.5, 80.6]
```

`y_hat` is the seasonal naive forecast: each step repeats the value one season earlier. It
is not the median of the draws. The interval columns come from 100 draws per step, which
[`forecast_samples`](@ref) returns in long format, one row per step and draw:

```julia
draws = forecast_samples(fitted, 12)

keys(draws)                          # (:ds, :sample, :y_hat)
length(draws.y_hat)                  # 1200 = 12 steps * 100 draws
draws.sample[1:3]                    # [1, 2, 3]
round.(draws.y_hat[1:3]; digits = 1) # [72.4, 70.4, 73.7], draws 1 to 3 of step 1
```

`backtest` scores forecasts of held-out windows. The metrics [`crps`](@ref),
[`Coverage`](@ref) and [`IntervalWidth`](@ref) are scored on the fold's draws, and
`levels` adds the interval columns to `forecasts`:

```julia
r = backtest(csp, df; horizon = 12, windows = 3, levels = (95,),
             metrics = (mae, crps, Coverage(95), IntervalWidth(95)))

keys(r.forecasts)   # (:fold, :origin, :step, :ds, :y, :y_hat, :lo_95, :hi_95)
s = summarize(r)
s.metric            # [:mae, :crps, :coverage_95, :interval_width_95]
round.(s.mean; digits = 2)   # [2.3, 1.7, 0.89, 16.45]
round.(s.std; digits = 2)    # [0.53, 0.29, 0.19, 2.6]
```

The three folds of 12 steps give 36 held-out values: far too few to judge coverage. They
only show how the calls fit together.

## How the method works

For one series `y[1:T]`, season length `m`, and each horizon `h = 1, ..., H`, CSP draws
`B` values (`samples`, 100 by default) from a mixture of two pools. The steps follow
Algorithm 1 of the paper.

1. **The centre.** `mu_h` is the seasonal naive forecast, `y[T + h - m * ceil(h / m)]`:
   the latest value at the same position in the season.
2. **The residual pool `R`.** The signed seasonal differences `y[t] - y[t - m]` over the
   last `calibration` share (0.5) of the series, `t > m`. With 96 values and the default
   share, `R` holds 48 differences. Signed means a difference keeps its sign, so the pool
   can be asymmetric. It is one pool for all horizons.
3. **The seasonal pool `S_h`.** The past values at the same position in the season as
   `T + h`, weighted by recency: the value at time `t` has weight `exp(-recency * (T - t))`
   with `recency = 0.01`.
4. **The mixture weight `w_h`.** With the default
   [`MachineLearningForecast.AdaptiveWeight`](@ref): 0 when `m = 1` (no seasonality),
   0.3 when `S_h` holds one or two values, 0.5 from three on.
5. **Each draw.** Draw `u` uniformly from (0, 1). If `u < w_h`, take a weighted draw from
   `S_h`. Otherwise take `mu_h + r` with `r` drawn uniformly from `R`. Repeat `B` times.

The newest value of `S_h` is the centre itself, so a share of the draws equals `y_hat`
exactly. The intervals are read from the `B` draws of each step (see
[Levels and columns](@ref)).

Some choices are ours, because the paper leaves them open:

- **The unit of `recency`.** We count `T - t` in time steps of `freq`, so the weights
  fall by `exp(-recency * m)` per season (0.887 per season for `m = 12`). The paper gives
  the rate "in normalized time-index units" (p. 13), which is ambiguous. Per step is our
  reading. `recency = 0` weighs the pool equally.
- **The sample quantile.** See the next section.
- **The random generator and how series use it.** See [The draws and the random
  generator](@ref).

The paper's own choices are the defaults.

## Levels and columns

A level is a percentage in (1, 100): `levels=(80, 95)`. A fraction such as `0.95` is an
`ArgumentError` that names the fix, so it is never read as a 0.95 % interval. A single
number (`levels=95`) is allowed; repeating a level is an error.

```julia
forecast(fitted, 12; levels = 0.95)
# ArgumentError: an interval level is a percentage in (1, 100), got 0.95. Pass e.g. 95
# for a 95% interval, not 0.95.
```

`forecast` and `backtest` add `lo_<L>` and `hi_<L>` after `y_hat`, in the order the levels
are given: `lo_80`, `hi_80`, `lo_95`, `hi_95`. A level with a decimal part uses an
underscore: `99.5` gives `lo_99_5` and `hi_99_5`. A Float32 level counts as it prints
(`Float32(99.9)` is 99.9). A level that would give the name of an existing column (for
example a time column called `lo_95`) is an error.

The interval is the central one: the sample quantiles of the step's `B` draws at
`(100 - L) / 200` and `(100 + L) / 200`. The quantile is Hyndman & Fan (1996) type 6, which
is our choice (the paper names none). Type 6 puts the `k`-th smallest of `B` draws at
probability `k / (B + 1)`, so, for draws without ties, a new draw from the same
distribution falls below it with that probability on average. For 100 draws and `L = 95`
the bounds are at positions 2.525 and 98.475 of the sorted draws. A level above
`100 (B - 1) / (B + 1)`, about 98 for 100 draws, gives the smallest and largest draw:

```julia
f84 = fit(csp, (ds = t[1:84], y = y[1:84]))
fc99 = forecast(f84, 12; levels = 99)
keys(fc99)                  # (:ds, :y_hat, :lo_99, :hi_99)
```

Here `fc99.lo_99` equals the minimum of the step's 100 draws, and `fc99.hi_99` the maximum.

## The draws and the random generator

`ConformalSeasonalPool` and `PoolIntervals` take `rng=Random.Xoshiro(42)`. The seed 42 is
the paper's, but our draws are not the paper's random stream. The method copies the
generator when it is built, and again for every series at every call. So:

- repeated calls give the same draws, and the generator you passed in, or the method's
  own, is never advanced;
- the draws are reproducible on the same Julia version. For draws that also reproduce
  across versions, pass a `StableRNGs.StableRNG`;
- a series' draws do not depend on which other series are fitted with it, or on the order
  of the rows.

```julia
forecast_samples(f84, 12).y_hat == forecast_samples(f84, 12).y_hat   # true
```

Because every series (and every backtest fold) starts from its own copy of the same
generator, they start from the same random numbers on different histories. With the default
`Xoshiro` the numbers almost always stay aligned; with a `StableRNG` they do not, because a
draw from the residual pool can use more than one number, how many depending on the pool's
size. Sharing a generator has two consequences:

- the draws of different series are dependent. Never combine them by sample number, for
  example to sum a panel: the sum of the first draw of each series is not a draw of the
  sum, and its spread is wrong;
- with the default `Xoshiro`, the Monte Carlo errors of the folds are correlated, so they
  do not average out over folds as they would with independent draws. To see their size,
  run the backtest with several seeds:

```julia
using Random
for seed in (1, 2, 3, 4, 5, 42)
    c = ConformalSeasonalPool(12; freq = Month(1), rng = Xoshiro(seed))
    rs = backtest(c, df; horizon = 12, windows = 3, metrics = (Coverage(95),))
    println(seed, " ", round(only(summarize(rs).mean); digits = 3))
end
# 1 0.917, 2 0.889, 3 0.917, 4 0.917, 5 0.917, 42 0.889
```

Horizons are drawn independently. The draws of step 1 and of step 2 with the same sample
number are not parts of one path, so the samples cannot give the distribution of a sum
over steps. The paper states the same limit (p. 12).

## Scores

All of these take the actuals `y` and a matrix `S` whose row `i` holds the draws for
`y[i]`. The long table of [`forecast_samples`](@ref) lists the draws of a step one after
the other, so a matrix with a row per step is a reshape and a transpose. Here the first 84
months are the training data and the last 12 months are held out:

```julia
actual = y[85:96]
d = forecast_samples(f84, 12)
S = permutedims(reshape(d.y_hat, 100, 12))   # 12 rows (steps), 100 columns (draws)

round(crps(actual, S); digits = 2)             # 1.67
round(fair_crps(actual, S); digits = 2)        # 1.64
round(pinball_loss(actual, S); digits = 2)     # 0.94
Coverage(95)(actual, S)                        # 1.0
round(IntervalWidth(95)(actual, S); digits = 1) # 19.2
```

- [`crps`](@ref) is the CRPS (Gneiting & Raftery 2007) of the empirical distribution of
  the draws, averaged over the rows. This plug-in form scores the `B` draws as issued, so
  it is the one for verifying the forecast you give out (Zamo & Naveau 2018).
- [`fair_crps`](@ref) uses the spread term over the `B (B - 1)` pairs of distinct draws
  (Ferro, Richardson & Weigel 2008). Use it to compare forecasts with different numbers
  of draws, or to score the distribution the draws come from. It needs `B >= 2`.
  The plug-in `crps` is higher by about `E|X - X'| / (2B)`.
- [`pinball_loss`](@ref) is the plain mean of the pinball loss over the quantiles
  0.1, 0.2, ..., 0.9, the quantiles the paper reports (p. 8). It is not normalised: that
  is our choice.
- [`Coverage`](@ref) is the share of actuals inside the central interval. A calibrated
  forecast scores near `level / 100`; higher is not better.
- [`IntervalWidth`](@ref) is the mean width of the same interval. Compare widths only
  between forecasts with similar coverage (Gneiting & Katzfuss 2014: calibration first,
  then sharpness).

Lower is better for `crps`, `fair_crps` and `pinball_loss`; a lower `IntervalWidth` is
better only at similar coverage. These are
the same numbers `backtest` computes. The `crps` above equals the one of the last fold in
`r.scores`, because that fold trains on the same 84 months and draws from the same copy of
the generator.

In `backtest`, each sample score is computed on a fold's draws, pooled over all series of
the fold. [`tune`](@ref) refuses these metrics. [`summarize`](@ref) reports the
unweighted mean of the per-fold values. For `Coverage` and `IntervalWidth` that is not
the same as the share or the mean over all rows of `forecasts` when folds have different
numbers of rows, as in a ragged panel (next section). The pooled form is:

```julia
f = r.forecasts
mean(f.lo_95 .<= f.y .<= f.hi_95)    # share of all rows inside the interval
mean(f.hi_95 .- f.lo_95)             # mean width over all rows
```

For the single series above both agree with `summarize`, since each fold has 12 rows.

## Panels

With `id`, every series has its own pools and its own centre; no model is shared (the
seasonal naive model has nothing to learn). Series may differ in length:

```julia
yb = y .+ 100
yc = [20 + 5 * cos(2π * i / 12) + 0.1i + cos(i^2) for i in 1:60]
panel = (id = vcat(fill("A", 96), fill("B", 96), fill("C", 60)),
         ds = vcat(t, t, t[1:60]), y = vcat(y, yb, yc))

cp = ConformalSeasonalPool(12; freq = Month(1), id = :id)
fp = fit(cp, panel)

out = forecast(fp, 12; levels = 95)
keys(out)                       # (:id, :ds, :y_hat, :lo_95, :hi_95)
length(out.y_hat)               # 36 = 3 series * 12 steps
dp = forecast_samples(fp, 12)
keys(dp)                        # (:id, :ds, :sample, :y_hat)
length(dp.y_hat)                # 3600 = 3 series * 12 steps * 100 draws
```

Series `B` is series `A` plus 100, and both have 96 values. They use the same random
numbers, so their draws differ by 100, sample by sample (up to rounding). Series `A`
also gets the draws it gets when fitted alone:

```julia
a = dp.y_hat[dp.id .== "A"]
b = dp.y_hat[dp.id .== "B"]
b ≈ a .+ 100                                  # true
a == forecast_samples(fitted, 12).y_hat       # true
```

This is the dependence described above. Do not sum `a` and `b` by sample number.

A panel `backtest` pools the sample scores over all series of a fold, as it does for an
unscaled point metric, so the series with large values dominate. If you need one score
per series, coverage and width follow from `forecasts` (with `f` below,
`g = f.id .== "C"; mean(f.lo_95[g] .<= f.y[g] .<= f.hi_95[g])`). A series backtested alone
with the same fold origins gets the same draws as in the panel. With `initial`
the folds are cut on the global time grid. Series `C` ends 36 months before the others,
so it has fewer actuals in the folds:

```julia
rp = backtest(cp, panel; horizon = 12, initial = 54, levels = 95,
              metrics = (Coverage(95), IntervalWidth(95)))
f = rp.forecasts
[count(==(k), f.fold) for k in unique(f.fold)]   # [30, 24, 24] rows per fold
round.(summarize(rp).mean; digits = 3)           # [0.883, 14.739]
round(mean(f.lo_95 .<= f.y .<= f.hi_95); digits = 3)   # 0.885
round(mean(f.hi_95 .- f.lo_95); digits = 2)            # 14.48
```

The unweighted mean of the fold values (0.883 and 14.739) differs from the pooled values
(0.885 and 14.48).

## Settings

| Keyword | Default | Meaning |
|---|---|---|
| `period` | required | season length in steps of `freq`; 1 for none |
| `weight` | `AdaptiveWeight()` | the seasonal-pool weight; `FixedWeight(w)` is a constant, `FixedWeight(0.5)` is the paper's CSP-Fixed |
| `calibration` | 0.5 | the share of each series' end that forms the residual pool, in (0, 1] |
| `recency` | 0.01 | decay per step of the seasonal-pool weights; 0 weighs equally |
| `samples` | 100 | draws per series and step |
| `rng` | `Xoshiro(42)` | the generator, copied as described above |

`AdaptiveWeight` and `FixedWeight` are public but not exported:
`using MachineLearningForecast: FixedWeight`. The defaults are the paper's.

**Choosing `period`.** It is the number of steps of `freq` in one cycle: 12 for monthly
data with a yearly cycle, 7 for daily data with a weekly cycle, 24 for hourly data with a
daily cycle, 52 for weekly data with a yearly cycle. `period = 1` means no seasonality: the
centre is the last value, the residual pool holds first differences, and the seasonal pool
is not used (`w = 0` with the default weight). A series needs at least `period + 1`
rows; with fewer, `fit` throws an `ArgumentError` that asks for at least `period + 1`
rows. A panel skips such a series with a warning, so it gets no forecast and no intervals.

A series also needs enough values for the residual pool: with the default share, the pool
holds `min(floor(T / 2), T - m)` differences (1 for `T = m + 1`, 8 for `T = 20` and
`m = 12`). If the share is so small that `floor(calibration * T)` is 0, the forecast is an
`ArgumentError` that names the step and the fix:

```julia
cs = ConformalSeasonalPool(12; freq = Month(1), calibration = 0.01)
forecast(fit(cs, df), 3; levels = 95)
# ArgumentError: the residual pool for step 1 is empty: the last calibration=0.01 of the
# 96 training values hold no seasonal difference y[t] - y[t - 12]. Raise calibration or
# provide a longer series.
```

A [`Forecaster`](@ref) built by hand accepts
[`PoolIntervals`](@ref MachineLearningForecast.PoolIntervals) only in the setup
`ConformalSeasonalPool` builds: a [`SeasonalNaive`](@ref) model, `FeatureSet(Lag(period))`,
`Recursive()` and no target transform. Other setups are refused with an error that names
what to change; for any other model use [`SplitConformal`](@ref).

## What is not promised

The method has no coverage guarantee. Its residual pool is motivated by split-conformal
calibration (Papadopoulos et al. 2002), whose finite-sample guarantee needs exchangeable
data; serially dependent or non-stationary series are not. The paper makes no formal
coverage claim, for the residual pool alone or for the mixture, and reports coverage as an
empirical property: a mean of 0.89 at the nominal 0.95 on its benchmark (Table 1, p. 7).
That is the paper's result on its data, not ours.

Other limits:

- The residual pool is uniform over the calibration window and is not scaled by the
  series, so the intervals may be too wide or too narrow where the spread changes. The
  paper names scale normalisation as an untested extension (p. 12).
- The draws at steps `h` and `h + m` come from the same distribution, so the intervals
  repeat with the season and do not widen with the horizon. The error of a seasonal naive
  forecast usually grows with each season ahead (for a seasonal random walk, `k` seasons
  ahead it is a sum of `k` seasonal differences), so beyond the first season the intervals
  can be too narrow. With `FixedWeight(0.0)` the 95 % interval of the example series has the
  same width, about 3.5, at each of 24 steps (2000 draws).
- The seasonal pool holds old values. On a trending series such as the example it pulls
  draws toward past levels and widens the interval: about 20 with the default weight,
  against about 3.5 with `FixedWeight(0.0)` (2000 draws). Whether that is right for your
  series is for a backtest to show.
- The draws are not paths (see above).
- The recency rate, the calibration share and the number of draws are the paper's values,
  and it ran no sensitivity analysis for them (p. 12). The weights were fixed before it
  saw test scores and not tuned per dataset (p. 13).
- Coverage and sharpness depend on the series. Measure coverage on your data with
  `Coverage(95)` in a `backtest`, over many origins and series, and with several seeds.
