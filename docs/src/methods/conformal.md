# What the interval methods and the scores of samples compute

A point forecast gives one number for each future row. An interval says how far the actual
may lie from it, and a set of samples describes the whole distribution. The package has three
ways to produce them. `SplitConformal` measures the errors of any model on rows the model
did not see and adds them to its forecast; `SeasonalConformal` does the same for a
series whose error scale follows the season. `ConformalSeasonalPool` (CSP) trains nothing and
draws around the seasonal naive forecast. All end with a set of samples for each step,
all read an interval from the samples with one quantile rule, and the scores of sampled
forecasts (`crps`, `fair_crps`, `pinball_loss`, `Coverage`, `IntervalWidth`) read the same
samples. This page writes down the rule, the methods and the scores. The
[probabilistic page](../probabilistic.md) shows how to call them.

None of the methods has a coverage guarantee. A guarantee exists in the literature for a
related procedure, under a condition that time series in general do not meet, and it is not a
property
of these methods: [What the split conformal intervals do not guarantee](@ref sc-limits),
[What `SeasonalConformal` does not promise](@ref seasonal-limits) and
[What Conformal Seasonal Pools do not promise](@ref csp-limits) say what is known and what
is not. Each section cites its sources, which are listed under
[References](../references.md). The symbols are those of the [notation](index.md#Notation),
with these additions:

- ``B``, the number of samples of one step, whatever their source: the ``K`` error paths of
  `SplitConformal`, or the ``B`` draws of CSP. ``X_1, \dots, X_B`` are the samples of a step,
  ``X_{(1)} \le \dots \le X_{(B)}`` the same values sorted, and ``y`` the actual.
- ``q``, a quantile level in ``(0, 1)``, and ``X_{[q]}`` the sample quantile of level ``q``.
  The position ``r``, the index ``j`` and the weight ``g`` of the quantile are those of the
  [rolling quantiles](features.md#Rolling-quantiles).
- For `SplitConformal`, ``i = 1, \dots, c`` is a calibration origin (1 is the oldest; the
  letter ``i`` is local to this page, where it is not a series index),
  ``o_i = T - c + i - 1`` its row, ``s`` a step after an origin, and ``e_{i,s}`` the error
  of origin ``i`` at step ``s``.
- For CSP, ``\mu_h`` is the centre, ``R`` the residual pool, ``S_h`` the seasonal pool of
  step ``h``, ``\varepsilon`` a value drawn from ``R`` and ``U`` a uniform random number.

## [Reading an interval from samples](@id interval-quantile)

The interval of level ``L`` (a percentage) for a step runs from the sample quantile at
``q = (100 - L)/200`` to the one at ``q = (100 + L)/200``. The package uses the quantile of
type 6 in the taxonomy of Hyndman and Fan (1996), which has nine. In the notation of the rolling quantiles
its position is ``r = q\,(B+1)``, and with ``j = \lfloor r \rfloor`` and ``g = r - j``,

```math
X_{[q]} =
\begin{cases}
X_{(1)} & r < 1, \\
X_{(j)} + g\,\bigl(X_{(j+1)} - X_{(j)}\bigr) & 1 \le r < B, \\
X_{(B)} & r \ge B.
\end{cases}
```

Type 6 puts the ``k``-th smallest of ``B`` samples at probability ``k/(B+1)``. The reason
is a rank argument: if the samples and a new value are exchangeable (for example
independent draws from one distribution) and there are no ties, the rank of the new value
among the ``B+1`` values is uniform, so it falls below ``X_{(k)}`` with probability
``k/(B+1)``, over the samples and the new value together. The rolling quantile feature uses type 7,
the default of `Statistics.quantile`, which suits a window of data and not a set of samples
from a predictive distribution. Using two types for two purposes is our choice.

A level that is too high for ``B`` samples has ``r < 1`` at the lower end and ``r > B`` at
the upper end, and the interval is the sample range. This happens when
``(B+1)(100-L)/200 < 1``, that is above the level ``100\,(B-1)/(B+1)``. The first block
writes the rule out and compares it with the interval width of the package, for seven
samples and three levels, and then for the samples ``1, 2, \dots, 100``, where the
``k``-th smallest is ``k`` and a quantile equals its position. At ``B = 100`` and
``L = 95`` the positions are 2.525 and 98.475.

**Check it.**

```@example conf
using MachineLearningForecast, Dates, Statistics

function type6(x, q)
    u = sort(x); B = length(u)
    r = q * (B + 1)
    r <= 1 && return u[1]
    r >= B && return u[B]
    j = floor(Int, r)
    return u[j] + (r - j) * (u[j + 1] - u[j])
end

width(L, x) = IntervalWidth(L)([0.0], reshape(x, 1, :))      # the actual is not used here
x7 = [4.1, 2.3, 9.0, 5.5, 3.2, 7.4, 6.1]
for L in (50, 60, 80)
    @assert width(L, x7) ≈ type6(x7, (100 + L) / 200) - type6(x7, (100 - L) / 200)
end
@assert !(quantile(x7, 0.2) ≈ type6(x7, 0.2))                # type 7 differs at this level
round.([width(L, x7) for L in (50, 60, 80)]; digits = 2)
```

```@example conf
B = 100
x100 = collect(1.0:100.0)
position(L) = ((100 - L) / 200 * (B + 1), (100 + L) / 200 * (B + 1))
@assert all(position(95) .≈ (2.525, 98.475))
@assert width(95, x100) ≈ 98.475 - 2.525
clamp_level = 100 * (B - 1) / (B + 1)
@assert 98 < clamp_level < 99
@assert width(98, x100) ≈ 98.98                              # positions 1.01 and 99.99
@assert width(99, x100) == 99.0                              # clamped to the sample range
(position_95 = round.(position(95); digits = 3), clamp_level = round(clamp_level; digits = 2),
 width_95 = round(width(95, x100); digits = 3), width_99 = width(99, x100))
```

The comparison on seven samples fails for any other quantile type; the assertion before the
printed line shows it for type 7, which gives other values at the same level. The block of
``1, \dots, 100`` fails for a position taken as ``q\,B`` or ``q\,(B-1)+1``, and for an
interval that is not clamped: past the clamp level the unclamped position would leave the
sample, and the package returns the minimum and the maximum.

## [Split conformal](@id split-conformal-errors)

The idea of split conformal prediction (Papadopoulos et al. 2002; Lei et al. 2018) is to
measure how wrong the model is on rows it did not see, and to assume the forecast will be
wrong in the same way. The model cannot measure its own errors on rows it
was fitted to, because those are too small. So a share of the series is held back.

### The errors and the samples

The series has ``T`` rows and the `holdout` is ``c``. The head model is fitted on the rows
``1, \dots, T - c``; on a panel, on the rows before the earliest holdout start of any
series, and each series then keeps its own last ``c`` rows. Origin ``i`` is the row
``o_i = T - c + i - 1``: origin 1 is the last row the head model has seen, and origin ``c``
is row ``T - 1``. From each origin the head forecasts the rows that follow, as far as an
actual exists, which is ``s = 1, \dots, c - i + 1``, and no deeper than the depth limit
below. The error is

```math
e_{i,s} = y_{o_i + s} - \hat y_{o_i + s \mid o_i}.
```

It is signed, actual minus forecast, and on the original scale of the target, because the
transform is undone first. The errors form a triangle, drawn here for ``c = 6``, which is
for the drawing only (the package refuses ``c < 9``):

```text
          step s
          1  2  3  4  5  6
origin 1  e  e  e  e  e  e
origin 2  e  e  e  e  e
origin 3  e  e  e  e
origin 4  e  e  e
origin 5  e  e
origin 6  e
```

The published forecast ``\hat y_{T+s \mid T}`` comes from the same head model, forecasting
from all ``T`` rows. There is no second fit on all rows, so the errors measured are the
errors of the model that forecasts. A call of horizon ``h`` uses the origins that have all
``h`` actuals, which are those with ``c - i + 1 \ge h``. That is the oldest
``K = c - h + 1`` origins, the rows of the triangle that reach column ``h``, and the same
``K`` at every step ``1, \dots, h``. Sample ``i`` of step ``s`` is the forecast plus the
error of origin ``i``,

```math
X_{i,s} = \hat y_{T+s \mid T} + e_{i,s}, \qquad i = 1, \dots, K,
```

so sample ``i`` is one path over the steps, the error path of one origin. The pairing of
the errors of a step into paths is our design. The interval of level ``L`` at step ``s`` is
the type 6 interval of the ``K`` samples ``X_{1,s}, \dots, X_{K,s}``. The blocks below
set up a series of 120 rows with ``c = 48`` and ``h = 6``, so ``K = 43``, rebuild the head
model with the public functions, and compare. The head is fitted on rows 1 to 72;
`with_history` gives the forecast of that head from any origin without fitting again.

```@example conf
using MLJDecisionTreeInterface: DecisionTreeRegressor

msg(f) = try f(); println("(no error)") catch e
    e isa ArgumentError ? println(e.msg) : rethrow()
end

n, c, h = 120, 48, 6
K = c - h + 1
dates = collect(Date(2010, 1, 1):Month(1):Date(2019, 12, 1))
y = [50 + 10sin(2π * i / 12) + sin(i^2) for i in 1:n]
data = (ds = dates, y = y)
model = DecisionTreeRegressor(max_depth = 4, rng = 1)
features = FeatureSet(Lag(1), Lag(12))
spec(holdout) = Forecaster(model; features, freq = Month(1),
                           intervals = SplitConformal(holdout = holdout))
fitted = fit(spec(c), data)
nothing # hide
```

**Check it.**

```@example conf
plain = Forecaster(model; features, freq = Month(1))
head = fit(plain, (ds = dates[1:n - c], y = y[1:n - c]))      # rows 1, ..., T - c
from(rows, steps) =
    forecast(with_history(head, (ds = dates[1:rows], y = y[1:rows])), steps).y_hat

point = from(n, h)
@assert forecast(fitted, h).y_hat ≈ point        # the head forecasts from all T rows
paths = forecast_samples(fitted, h)
X = reshape(paths.y_hat, K, h)                   # X[i, s] is sample i at step s
@assert size(X) == (K, h) && extrema(paths.sample) == (1, K)
for i in 1:K
    o = n - c + i - 1                            # the row of origin i
    fo = from(o, h)
    for s in 1:h
        @assert X[i, s] ≈ point[s] + (y[o + s] - fo[s])
    end
end
round.(X[1:3, 1]; digits = 2)
```

The assertions fail for the usual slips. A sign taken the other way (forecast minus actual)
moves every sample to the other side of the point forecast. An origin counted one row
early or late changes the history the head sees. The ``K`` youngest origins instead of the
oldest would pair ``X_{i,s}`` with the wrong actuals, and a model refitted on all rows would
not equal the head of rows 1 to 72.

The intervals are read from the same samples, so for each step they are the type 6
quantiles of the column of ``X``. The `type6` of the first block is used again:

```@example conf
fc = forecast(fitted, h; levels = (80, 95))
for s in 1:h, L in (80, 95)
    @assert fc[Symbol("lo_", L)][s] ≈ type6(X[:, s], (100 - L) / 200)
    @assert fc[Symbol("hi_", L)][s] ≈ type6(X[:, s], (100 + L) / 200)
end
(y_hat = round.(fc.y_hat[1:3]; digits = 1), lo_95 = round.(fc.lo_95[1:3]; digits = 1),
 hi_95 = round.(fc.hi_95[1:3]; digits = 1))
```

**A target transform** adds one detail, which the docstring of `SplitConformal` lists under
its limits. The head model is trained with the transform fitted on rows ``1, \dots,
T - c``, the error of origin ``i`` is measured with the transform fitted on the rows up to
``o_i``, and the published forecast uses the transform fitted on all ``T`` rows. The errors
include the change of the transform state. A `backtest` repeats the construction in every
fold (the errors only when `levels` or a score of samples asks for them): the fold's origin
plays the part of ``T``, so the head is fitted on the fold's rows up to ``T - c``, and not
up to ``T`` as for a forecaster without `intervals`.

Two more rules follow from the triangle. The package asks for at least 9 errors at every
step, the number an 80 % interval needs (our choice), so ``K \ge 9`` and the deepest horizon
of `forecast_samples` and of `levels` is ``c - 8``. It is lower when the strategy limits the
horizon: ``H`` for `Direct(H)`, and the smallest lag ``k`` of the `ExogenousLag` features
under `Recursive`. A plain `forecast(f, h)` has no interval and is never refused by this
rule. The calibration predicts one row for each live origin and step, about ``c^2/2`` rows
per series under `Recursive` (the cost grows like ``c^2``) and about ``c\,H`` under
`Direct(H)`, which is linear in ``c``.

### How many errors a level needs

The lower bound of the interval is the type 6 quantile at ``q = (1 - L/100)/2``. It is not
clamped to the sample minimum if its position is at least 1, that is if
``(K+1)(1 - L/100)/2 \ge 1`` (at exactly 1 the bound is ``X_{(1)}``, the minimum itself, but
as a quantile and not as a clamp). Solving for ``K`` and rounding up,

```math
K \ge \operatorname{need}(L) = \left\lceil \frac{2}{1 - L/100} \right\rceil - 1.
```

The upper bound is symmetric. So 80 % needs 9 errors, 90 % needs 19, 95 % needs 39 and
99 % needs 199. The rows a call needs are ``\operatorname{need}(L) + h - 1``, because
``K = c - h + 1``. A call with fewer errors is refused, and the message names the largest
level that ``K`` errors support, ``100\,(K-1)/(K+1)`` rounded down to two decimals. The rule
makes the interval computable. It does not make it accurate: with ``K`` close to
``\operatorname{need}(L)`` the bound is the sample minimum or maximum or close to it, and
the coverage of
one fit is random given its calibration set.

**Check it.** The block computes ``\operatorname{need}(L)`` for 80, 90, 95 and 99 with
integer arithmetic (``2/(1 - L/100) = 200/(100 - L)``), because the floating-point quotient
of 2 by ``1 - 0.8`` is not exactly 10. It then reads the number from the refusal of a
forecaster with the smallest holdout, 9, and, for 85 and 95, tests the edge: ``k`` errors
work and ``k - 1`` do not. At 85 the exact value is 13.33, rounded up to 14, minus one is
13. A rounding to the nearest integer would give 12 and accept a level that 12 errors do
not support.

```@example conf
need_by_formula(L) = cld(200, 100 - L) - 1
function need_stated(L)                              # the number the refusal prints
    try
        forecast(fit(spec(9), data), 1; levels = (L,))
        return 9
    catch e
        e isa ArgumentError || rethrow()
        return parse(Int, match(r"needs at least (\d+) calibration", e.msg).captures[1])
    end
end
accepted(k, L) = try forecast(fit(spec(k), data), 1; levels = (L,)); true
                 catch e; e isa ArgumentError ? false : rethrow() end

levels = (80, 90, 95, 99)
@assert [need_by_formula(L) for L in levels] == [9, 19, 39, 199]
@assert [need_stated(L) for L in levels] == [9, 19, 39, 199]
for L in (85, 95)
    k = need_by_formula(L)
    @assert accepted(k, L) && !accepted(k - 1, L)
end
(level = levels, need = [need_by_formula(L) for L in levels])
```

The refusal itself, for a holdout of 20 and a 95 % interval:

```@example conf
msg(() -> forecast(fit(spec(20), data), 1; levels = (95,)))
```

### [What the split conformal intervals do not guarantee](@id sc-limits)

The method has no coverage guarantee. The intervals are empirical prediction intervals, the
family introduced by Williams and Goodman (1971) and analysed by Lee and Scholtes (2014):
per step, the central ``L`` % range of past out-of-sample errors. Ours differs from both.
The errors come from one head model fitted without the last `holdout` rows, not from a
model refitted at every origin, and they are signed. The quantile is of type 6, which is
our choice.

**What the literature proves.** In split conformal prediction (Papadopoulos et al. 2002;
Lei et al. 2018) a model is fitted on one part of the data and its absolute errors are
measured on a separate calibration part. Take ``K`` calibration errors and one new point. If
the ``K`` calibration points and the new point are exchangeable, the interval around the
forecast with half-width the ``\lceil (K+1)L/100 \rceil``-th smallest absolute error
contains the new actual with probability at least ``L/100``. The probability is over the
calibration set and the new point together, not for the calibration set in hand, and it
needs exchangeability.

**Why it does not carry over.** Our intervals are not that interval. They read the two tails
of the signed errors by type 6 with interpolation, so even under exchangeability they cover
about ``L``, not at least ``L``. The ``K`` errors of one step forecast neighbouring rows
``o_i + s`` from nearly the same history, and the same row appears in the errors of several
origins at different steps, so they are dependent. And time series are in general not
exchangeable. The theory for dependent data covers other procedures. Lee and Scholtes
(2014) give conditions under which empirical prediction intervals are valid
asymptotically, for a forecaster refitted on a fixed window at every origin. Chernozhukov,
Wüthrich and Zhu (2018) permute blocks of observations: their method is exactly valid under
exchangeability, and for stationary strongly mixing series approximately valid, with an
error bound that is small only when the series is long and the model accurate. None of these
results is about the errors of one head model, and none gives it a finite-sample
guarantee.

Coverage is about ``L`` when the calibration errors and the error of the published forecast
are exchangeable and come from one model (as here, the head): for example one step ahead
from a well specified model with independent shocks on a long series, which is the split
conformal setting of Lei et al. (2018). The samples are the atoms of the crisp split
conformal predictive distribution of Vovk et al. (2020, eq. 17). The paper proves validity
for the randomized version of this construction when the data are IID (Section 3); its
crisp form (17), which our samples follow, does not have that guarantee, and neither this
head model nor the pairing into paths is covered by it.
Measure coverage by step with `backtest` and `Coverage`.

The cases where it fails are known, and none of them gives a warning at run time. The
numbers behind them are from our simulations: known generating processes, ``n`` = 240 and
400, 200 replications per cell (960 for the seasonal error scale). There is no real-data
check, and no comparison with CSP. They are in the docstring of [`SplitConformal`](@ref)
(its sections on what the method promises, on choosing `holdout` and on its limits), not
here.

- A trend or a random walk without a transform breaks a tree, which does not extrapolate:
  the errors in the holdout are large and one-sided, and the interval is wide and still
  misses. `Difference(1)` or `LastScale(12)` repairs it. A level shift in the holdout is
  not followed.
- At long horizons coverage falls short for persistent series, and a larger `holdout`
  repairs it only slowly.
- An error scale that depends on the season gives uneven coverage by calendar month, though
  the average is near ``L``.
- Intervals of sums over steps, such as annual totals, are the least reliable use. They need
  ``K`` well above ``\operatorname{need}(L)``.
- On a panel the head trains on the rows before the earliest holdout start, coverage is
  correlated across series, and a series that ended long ago pulls the cutoff back for all.
- The errors use the realised values of `Exogenous` columns, so for covariates that are not
  known in advance the intervals are too narrow by the error of forecasting them.
- `tune` chooses candidates on rows that include the holdout, so the chosen forecaster is no
  longer provably calibrated (Vovk et al. 2020, Algorithm 3).
- The lower bound can fall below zero for positive data: the errors are added on the
  original scale.

A type that publishes a refit on all rows, instead of the head, is not built, because our
simulations gave no clear case for it. On short-memory series it changed nothing for linear
models, and for trees at one step it gave about 5 % better interval scores and about 13 %
lower mean squared error. On AR(0.9) at 12 steps the refit was worse (coverage 0.9 to 2.4
points lower, interval score 5 to 13 % higher), and on trending or shifted series its
coverage was mixed. It is a possible later type. These are simulation results, with the
limits stated above, and not a property of the package.

## [Seasonal conformal](@id seasonal-conformal)

`SeasonalConformal(holdout = c, period = m)` keeps the head model and the error triangle of
split conformal. It changes one thing: it divides each error by a scale that depends on
the position in the season of the row the error forecasts. Where a series is noisy on
one weekday and quiet on the others, `SplitConformal` gives every weekday the same
interval width. This method gives the noisy weekday a wide interval and the others
narrow ones.

### The scale and the samples

The series has ``T`` rows, the `holdout` is ``c`` and the season length is ``m``. The head
model is trained on the rows before the holdout, ``1, \dots, T_0`` with ``T_0 = T - c``
(a panel: before the common cutoff). The phase of row ``t`` is
``\pi(t) = ((t-1) \bmod m) + 1``, its position in the season counted from the first row of
the series. The scale of phase ``p`` is the mean absolute seasonal difference of the rows
of that phase,

```math
s_p = \frac{1}{k_p} \sum_{\substack{m < t \le T_0 \\ \pi(t) = p}} \lvert y_t - y_{t-m} \rvert ,
```

where ``k_p`` is the number of those rows. The scale is read from the original ``y``,
whatever the transform, and uses no row of the holdout. The errors ``e_{i,s}`` and the
origins ``o_i`` are those of [split conformal](@ref split-conformal-errors). The error is
standardised by the scale of the phase of the row it forecasts,

```math
u_{i,s} = \frac{e_{i,s}}{s_{\pi(o_i + s)}}, \qquad
X_{i,s} = \hat y_{T+s \mid T} + s_{\pi(T+s)}\, u_{i,s}, \qquad i = 1, \dots, K.
```

Sample ``i`` is still one path over the steps, now rescaled to the phase of each step. The
interval of level ``L`` is the type 6 interval of the ``K`` samples of the step, as in
[Reading an interval from samples](@ref interval-quantile). Because ``s_{\pi(T+s)} > 0``,
this is the forecast plus ``s_{\pi(T+s)}`` times the type 6 quantile of
``u_{1,s}, \dots, u_{K,s}``. With ``m = 1`` there is one phase and the scale is set to 1, so
the method equals `SplitConformal` exactly, also for a constant series.

The block below builds a daily series with a quiet weekly pattern and one noisy weekday,
Thursday, and fits both methods with the same model and ``c = 100``. It prints the 80 %
widths of the seven forecast days, which start on a Sunday:

```@example seas
using MachineLearningForecast, Dates, Random, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor

msg(f) = try f(); println("(no error)") catch e
    e isa ArgumentError ? println(e.msg) : rethrow()
end

days = collect(Date(2021, 1, 1):Day(1):Date(2022, 12, 31))
y = [20 + 3 * sin(2π * i / 7) + (mod(i, 7) == 0 ? 3.0 : 0.5) * sin(i^2) for i in eachindex(days)]
data = (ds = days, y = y)
T, c, m = length(y), 100, 7
model = DecisionTreeRegressor(max_depth = 4, rng = Random.Xoshiro(1))
spec(iv) = Forecaster(model; features = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek)),
                      freq = Day(1), intervals = iv)

plain = fit(spec(SplitConformal(holdout = c)), data)
seasonal = fit(spec(SeasonalConformal(holdout = c, period = m)), data)
fp = forecast(plain, 7; levels = (80,))
fs = forecast(seasonal, 7; levels = (80,))
wp, ws = fp.hi_80 .- fp.lo_80, fs.hi_80 .- fs.lo_80
@assert fp.y_hat ≈ fs.y_hat                             # the same head model
@assert dayname(fs.ds[5]) == "Thursday" && argmax(ws) == 5
@assert maximum(wp) / minimum(wp) < 1.1                 # one width for every weekday
@assert maximum(ws) / minimum(ws) > 5                   # Thursday is five times as wide
@assert ws[5] > maximum(wp)                             # and wider than any plain width
@assert all(ws[[1, 2, 3, 4, 6, 7]] .< wp[[1, 2, 3, 4, 6, 7]])   # the other days narrower
@assert dayname(fs.ds[1]) == "Sunday"
(weekday = dayname.(fs.ds), split = round.(wp; digits = 2), seasonal = round.(ws; digits = 2))
```

`SplitConformal` gives every weekday nearly the same width, because it pools the errors of
all weekdays. `SeasonalConformal` gives Thursday an interval more than five times as wide as
the narrowest, and the quiet days narrower than before. Both use the same head model, so the
forecasts `y_hat` are equal.

**Check it.** The block recomputes the scales from the first ``T_0`` rows with the formula,
rescales the error paths of `SplitConformal` by hand, and compares them with the samples
and the intervals of the package:

```@example seas
T0 = T - c
phase(t) = mod1(t, m)
s = [mean(abs(y[t] - y[t - m]) for t in m+1:T0 if phase(t) == p) for p in 1:m]

K = c - 7 + 1
Xp = reshape(forecast_samples(plain, 7).y_hat, K, 7)        # X[i, s] of split conformal
Xs = reshape(forecast_samples(seasonal, 7).y_hat, K, 7)
for step in 1:7, i in 1:K
    o = T0 + i - 1                                          # the row of origin i
    e = Xp[i, step] - fp.y_hat[step]
    u = e / s[phase(o + step)]
    @assert Xs[i, step] ≈ fp.y_hat[step] + s[phase(T + step)] * u
end
for step in 1:7
    @assert fs.lo_80[step] ≈ quantile(Xs[:, step], 0.1; alpha = 0, beta = 0)
    @assert fs.hi_80[step] ≈ quantile(Xs[:, step], 0.9; alpha = 0, beta = 0)
end
@assert argmax(s) == 7 && s[7] > 5 * maximum(s[1:6])        # Thursday's scale
round.(s; digits = 2)
```

The assertions fail for the usual slips. One is a scale taken from the wrong phase. Another
is an error multiplied back by the scale of its own origin and not of the forecast row.
A third is a scale that reads a row of the holdout, or a quantile of another type. The last
line shows that the noisy phase has more than five times the scale of each other phase.

### What is sourced and what is ours

**What is sourced.** Dividing the held-out errors by an estimate of their spread, fitted on
data the errors do not use, and multiplying the quantile back at the new point, is the
locally weighted residual of Lei et al. (2018, Section 5.2). Their spread is fitted on the
training split. Ours is also fixed before the errors exist: it reads only rows before the
holdout.

**What is our own.** The spread estimate is the mean absolute seasonal difference of the
phase, a model-free proxy, and not Lei et al.'s fit to the model's residuals. The signed
two-sided type 6 read of the standardised errors is ours, where Lei et al. use absolute
errors and a symmetric band. So are the use at every step of a multi-step forecast and the
rescaling of the error paths at fit. So are the refusal of a scale at or below ``10^{-9}``
of the largest and the rule of 20 differences per phase below. One pool of ``K`` errors
serves all phases at each step.

**The alternative we did not take.** Conditioning on the phase instead keeps, at each step,
only the errors of origins whose target has the phase of the forecast row. That is a
Mondrian conformal predictor with the phase as the category. Shafer and Vovk (2008,
Section 5.3.1) state the Mondrian model for online conformal prediction, so its split,
per-step use here is our reading. It needs ``\operatorname{need}(L)`` errors in every phase,
so a holdout of at least ``m \cdot \operatorname{need}(L)`` rows. In our simulations it was
refused in a third (80 %) to two thirds (95 %) of the daily cells, and in three quarters
to all of the monthly ones. The scale keeps all ``K`` errors, so it needs no more holdout
rows than `SplitConformal` for a level.

### How many rows it needs

The scale of a phase is a mean of ``k_p`` differences, so a short series gives a noisy
scale, and a noisy scale widens the intervals where the error scale is even. The package
refuses a fit with fewer than 20 seasonal differences in any phase. That is
``T_0 \ge 21m`` rows before the holdout, so a series of ``21m + c`` rows at least. The rule
is ours and guards efficiency, not coverage. In our simulations the mean coverage stayed
within 0.015 of ``L`` with 5, 10, 20 and 40 differences, measured at ``m = 12`` only. For
``m = 7`` the rule needs 147 rows before the holdout, 247 in all with ``c = 100``. The
refusal names the numbers and the fix:

```@example seas
short = (ds = days[1:200], y = y[1:200])
refused = try fit(spec(SeasonalConformal(holdout = c, period = m)), short); false catch e; e isa ArgumentError && occursin("has 100", e.msg) end # hide
@assert refused # hide
msg(() -> fit(spec(SeasonalConformal(holdout = c, period = m)), short))
```

A phase whose scale is zero (a closed day, a constant series) is refused too, naming the
phase. Monthly series seldom qualify: ``m = 12`` needs 252 rows before the holdout.
For ``m = 1`` the rule does not apply.

### [What `SeasonalConformal` does not promise](@id seasonal-limits)

The method has no coverage guarantee, in the words of
[What the split conformal intervals do not guarantee](@ref sc-limits). Coverage is about
``L`` in each phase only when the standardised errors of the calibration origins and the
standardised error of the forecast are exchangeable. Time series are in general not
exchangeable, and the intervals are empirical, so none of the guarantees of the literature
carries over. Every limit of split conformal remains. In particular it does not repair:

- A drift in the seasonal differences, such as a random-walk level. It enters every phase
  alike and flattens the ratio of the scales.
- A multiplicative season with growth and constant noise, under `LastScale`. The unevenness
  then comes from the transform. The scale reads the original ``y``, so it follows the growth
  and not the noise, and the coverage stays as uneven as with `SplitConformal` (spread 0.33
  against 0.35 in our run).
- A phase that the model represents badly while the noise is even. The intervals then look
  like those of `SplitConformal`.
- An outlier among the rows before the holdout, which inflates the scale of its phase for good.
- A nearly constant phase, such as an intermittent series with 90 % zeros. Use
  `SplitConformal` there.
- Intervals of whole paths and of sums over steps; `with_history` is refused, as for
  `SplitConformal`.

The numbers are from our simulations (known generating processes, `DecisionTreeRegressor`
and EvoTrees, no real-data check), and the block above does not pin them. Take ``m = 7`` and
80 %, with an error scale that depends on the weekday. The spread of coverage between the
best and the worst weekday fell from 0.42 for `SplitConformal` to 0.02. The mean interval
score was 0.89 times that of `SplitConformal`. Where the errors are the same in every phase it
cost up to 4 % of interval score at ``m = 7`` (95 %). At ``m = 12`` with 20 differences per
phase, the spread at 80 % fell from 0.32 to 0.38 down to 0.03 to 0.08. The interval score was
0.82 to 1.01 times that of `SplitConformal`, and up to 9 % worse where the errors are even.
With 40 differences per phase the interval score went down to 0.76 in the best case. The
docstring of [`SeasonalConformal`](@ref) has the rest, including `Difference` and
`LastScale`. Panels were not simulated.

## [Conformal Seasonal Pools](@id csp-algorithm)

CSP (Manokhin 2026) needs no model. For one series ``y_1, \dots, y_T``, a season length
``m`` and each step ``h`` of the forecast, it draws ``B`` values (`samples`, 100 by default)
from a mixture of two pools. The numbered steps follow Algorithm 1 of the paper, with the
`PoolIntervals` names in brackets.

1. **The centre.** ``\mu_h`` is the seasonal naive forecast, the latest value at the same
   position in the season:

   ```math
   \mu_h = y_{T + h - m\lceil h/m \rceil}.
   ```

2. **The residual pool** ``R``. The signed seasonal differences over the last ``\lfloor \rho T
   \rfloor`` rows, where ``\rho`` is `calibration` (0.5), kept only for ``t > m``:

   ```math
   R = \{\, y_t - y_{t-m} : t = T - \lvert R \rvert + 1, \dots, T \,\},
   \qquad \lvert R \rvert = \min\bigl(\lfloor \rho T \rfloor,\; T - m\bigr).
   ```

   It is one pool for all steps. Signed means that a difference keeps its sign, so the
   pool can be asymmetric.
3. **The seasonal pool** ``S_h``. The past values at the same position in the season as
   ``T + h``, with recency weights:

   ```math
   S_h = \{\, y_t : t \le T,\; t \equiv T + h \pmod m \,\}, \qquad
   \Pr(\text{value } y_t) \propto e^{-\lambda\,(T - t)},
   ```

   where ``\lambda`` is `recency` (0.01) and ``T - t`` counts steps of `freq`.
4. **The mixture weight** ``w_h``. With
   [`AdaptiveWeight()`](@ref MachineLearningForecast.AdaptiveWeight), the default, ``w_h = 0`` when
   ``m = 1`` (no seasonality), 0.3 when ``S_h`` holds one or two values and 0.5 from three
   on. With `FixedWeight(w)` it is ``w``. When ``S_h`` is empty it is 0 for both rules (our
   choice, the paper does not define it; a series has at least ``m + 1`` rows, so it does
   not happen in a fitted forecaster).
5. **Each draw.** Draw ``U`` uniformly from ``(0, 1)``. If ``U < w_h``, take a value of
   ``S_h`` with the probabilities of step 3. Otherwise take ``\mu_h + \varepsilon``, with
   ``\varepsilon`` drawn uniformly from ``R``. Repeat ``B`` times. The ``B`` draws of a step
   are its samples ``X_1, \dots, X_B``, and the interval is read from them as above.

The newest value of ``S_h`` is the centre itself, so a share of the draws equals ``\hat y``
exactly. The package multiplies the weights of step 3 by a constant so that the newest
value has weight 1, which gives the same probabilities and keeps a large ``\lambda`` from
rounding every weight to 0.

Some choices are ours, because the paper leaves them open. **The unit of `recency`.** We
count ``T - t`` in steps of `freq`, so the weights fall by ``e^{-\lambda m}`` per season.
The paper gives the rate "in normalized time-index units" (p. 13), which is ambiguous; per
step is our reading, and ``\lambda = 0`` weighs the pool equally. **The sample quantile** is
type 6, which the paper does not name. **The random generator** and how the series share it
are in [The draws and the random generator](@ref). The paper's own choices are the defaults.

If ``\lfloor \rho T \rfloor`` is 0 the pool ``R`` is empty, and the forecast is refused
unless every step has ``w_h = 1``. The pool holds ``\lvert R \rvert = 48`` differences for
``T = 96`` and ``m = 12``, and 8 for ``T = 20``, where the start ``t = T - \lfloor \rho T
\rfloor + 1 = 11`` would fall before ``m + 1 = 13`` and the pool is clipped at
``T - m = 8``.

**Check it.** The first block builds a series with 96 monthly values, asks for 30 steps, and
compares the point forecast with the centre formula, for steps beyond the first season as
well. Then it recovers ``R`` through the public route: with `FixedWeight(0.0)` every draw
is ``\mu_1 + \varepsilon``, so the distinct values of the draws minus the centre are the
pool, for ``T = 96`` and for ``T = 20``.

```@example conf
using MachineLearningForecast: FixedWeight, AdaptiveWeight

T, m, ρ = 96, 12, 0.5
y96 = [50 + 10sin(2π * i / 12) + 0.2i + sin(i^2) for i in 1:T]
d96 = (ds = collect(Date(2012, 1, 1):Month(1):Date(2019, 12, 1)), y = y96)
csp(; kw...) = ConformalSeasonalPool(m; freq = Month(1), kw...)

centre = forecast(fit(csp(), d96), 30).y_hat
@assert centre == [y96[T + k - m * cld(k, m)] for k in 1:30]

size_R(len) = min(floor(Int, ρ * len), len - m)
R_by_hand(v) = [v[t] - v[t - m] for t in (length(v) - size_R(length(v)) + 1):length(v)]
function R_from_draws(v, dts)
    f = fit(csp(weight = FixedWeight(0.0), samples = 2000), (ds = dts, y = v))
    return sort(unique(forecast_samples(f, 1).y_hat .- forecast(f, 1).y_hat[1]))
end
for len in (96, 20)
    seen = R_from_draws(y96[1:len], d96.ds[1:len])
    @assert length(seen) == size_R(len)
    @assert seen ≈ sort(R_by_hand(y96[1:len]))
end
@assert (size_R(96), size_R(20)) == (48, 8)
(R_96 = size_R(96), R_20 = size_R(20), centre_1_to_3 = round.(centre[1:3]; digits = 1))
```

The assertions fail for a centre that repeats the last value, for ``\lfloor h/m \rfloor``
instead of ``\lceil h/m \rceil`` (wrong at ``h = 12`` and ``h = 24``), and for a pool taken
from the first rows instead of the last, with the opposite sign, over all rows, or with a
share other than ``\rho``. The size ``8`` at ``T = 20`` fails for a pool that is not
clipped at ``T - m``.

The second block checks the seasonal pool and the mixture weight. With `FixedWeight(1.0)`
every draw is a value of ``S_1``, which for ``T = 96`` is ``y_1, y_{13}, \dots, y_{85}``,
and the share of each value must be its normalised weight ``e^{-\lambda(85-t)}``. With the
default `AdaptiveWeight()` a draw is either ``\mu_1 + \varepsilon`` or a value of ``S_1``,
and the first never equals a value of ``S_1`` on these data, so the share of draws that lie
in ``S_1`` estimates ``w_1``: 0.5 for ``T = 96`` and ``T = 36``, where ``S_1`` has eight and
three values, 0.3 for ``T = 24`` and ``T = 20``, where it has two and one, and 0 for
``m = 1``.

```@example conf
function step1(v, dts, period; kw...)
    f = fit(ConformalSeasonalPool(period; freq = Month(1), kw...), (ds = dts, y = v))
    return forecast_samples(f, 1).y_hat
end

S1 = y96[1:12:85]
only_season = step1(y96, d96.ds, 12; weight = FixedWeight(1.0), samples = 40000)
@assert sort(unique(only_season)) ≈ sort(S1) && S1[end] == centre[1]
@assert length(S1) == 8 && length(y96[mod1(21, 12):12:20]) == 1       # |S_1| at T = 96, 20
w = exp.(-0.01 .* (85 .- (1:12:85))); w ./= sum(w)
share_of(v) = count(==(v), only_season) / length(only_season)
@assert maximum(abs.(share_of.(S1) .- w)) < 0.01

in_S1(v, period) = in(Set(v[mod1(length(v) + 1, period):period:end]))
mixture_share(v, dts, period) =
    mean(in_S1(v, period), step1(v, dts, period; samples = 20000))
share_at(len) = mixture_share(y96[1:len], d96.ds[1:len], 12)
shares = (T96 = share_at(96), T36 = share_at(36), T24 = share_at(24), T20 = share_at(20),
          m1 = mixture_share(y96, d96.ds, 1))
@assert [length(y96[mod1(len + 1, 12):12:len]) for len in (96, 36, 24, 20)] == [8, 3, 2, 1]
@assert all(isapprox.(values(shares)[1:2], 0.5; atol = 0.02))
@assert all(isapprox.(values(shares)[3:4], 0.3; atol = 0.02))
@assert shares.m1 == 0
(shares = map(x -> round(x; digits = 2), shares),
 per_season = round(exp(-0.01 * m); digits = 3))
```

The first assertion group fails for weights in the wrong unit (per season instead of per
step makes the pool almost uniform), for weights that favour the oldest value, and for a
pool that is not the same position in the season. The second fails for an adaptive rule
with other thresholds, or with ``< 2`` or ``\le 3`` in place of ``< 3``: the sizes 2 and 3
sit on the two edges. The factor printed last is the fall of the weights per season.

### [What Conformal Seasonal Pools do not promise](@id csp-limits)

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
- The draws at steps ``h`` and ``h + m`` come from the same distribution, so the intervals
  repeat with the season and do not widen with the horizon. The error of a seasonal naive
  forecast usually grows with each season ahead (for a seasonal random walk, ``k`` seasons
  ahead it is a sum of ``k`` seasonal differences), so beyond the first season the
  intervals can be too narrow.
- The seasonal pool holds old values. On a trending series such as the example it pulls
  draws toward past levels and widens the interval. Whether that is right for your series
  is for a backtest to show.
- The draws are not paths: horizons are drawn independently, so the samples cannot give the
  distribution of a sum over steps (the paper states the same limit, p. 12).
- The recency rate, the calibration share and the number of draws are the paper's values,
  and it ran no sensitivity analysis for them (p. 12). The weights were fixed before it saw
  test scores and not tuned per dataset (p. 13).
- Coverage and sharpness depend on the series. Measure coverage on your data with
  `Coverage(95)` in a `backtest`, over many origins and series, and with several seeds.

The block shows the second and third limits on the example series. It computes the width of
the 95 % interval at each of 24 steps, with 2000 draws, once with `FixedWeight(0.0)`, so
that only the residual pool is used, and once with the default weight. The first widths stay
within a narrow band and do not grow from the first season to the second. The default
widths are much larger, because the seasonal pool pulls the draws toward the lower values of
the past.

```@example conf
function widths(weight)
    f = fit(csp(; weight, samples = 2000), d96)
    fc = forecast(f, 24; levels = 95)
    return fc.hi_95 .- fc.lo_95
end
w_residual, w_default = widths(FixedWeight(0.0)), widths(AdaptiveWeight())
@assert maximum(w_residual) < 1.2 * minimum(w_residual)       # no growth with the step
@assert mean(w_residual[13:24]) < 1.1 * mean(w_residual[1:12])
@assert mean(w_default) > 3 * mean(w_residual)
(residual_only = round.(extrema(w_residual); digits = 1),
 default_weight = round.(extrema(w_default); digits = 1))
```

## [The scores of sampled forecasts](@id sample-scores)

The scores take the actuals and, for each of them, the samples of its step: each row of a
matrix holds the ``B`` samples ``X_1, \dots, X_B`` for one actual ``y``. Each score is first computed
for one row and then averaged over the rows. In `backtest` the matrix of a fold has one row
for each scored row, pooled over all the series of the fold like an unscaled point metric,
and `summarize` takes the unweighted mean of the fold values (see
[From errors to one number](evaluation.md#From-errors-to-one-number)). `tune` refuses
these metrics.

### The CRPS

The continuous ranked probability score of the empirical distribution of the samples, in
the kernel form of Gneiting and Raftery (2007), for one row is

```math
\text{CRPS} = \frac1B \sum_{k=1}^{B} \lvert X_k - y \rvert
  - \frac{1}{2B^2} \sum_{k=1}^{B} \sum_{l=1}^{B} \lvert X_k - X_l \rvert .
```

It is in the unit of ``y``, lower is better, and with one sample it is the absolute error.
The first term is the mean distance of the samples to the actual, and the second takes
away half of their mean distance to each other. The double sum has ``B^2`` terms, but one
sort is enough. In the sorted samples the ``k``-th smallest value is the larger one in
``k - 1`` pairs and the smaller one in ``B - k`` pairs, so it enters the sum over unordered
pairs with weight ``(k-1) - (B-k)``, and the ordered pairs double it:

```math
\sum_{k=1}^{B} \sum_{l=1}^{B} \lvert X_k - X_l \rvert
  = 2 \sum_{k=1}^{B} (2k - B - 1)\, X_{(k)} .
```

The package computes the spread term this way. `fair_crps` divides the double sum by
``2B(B-1)`` instead of ``2B^2``: the double sum has ``B(B-1)`` non-zero terms, the ordered
pairs of distinct samples, so the spread term becomes half their mean (Ferro et al. 2008). For samples drawn independently from the forecast distribution
it is unbiased for that distribution's CRPS, so it compares forecasts with different
numbers of samples. The plug-in `crps` is higher by exactly ``M/(2B)``, with ``M`` the mean
absolute difference over distinct pairs. It scores the ``B`` samples as issued, which is the
one to verify the forecast you give out (Zamo and Naveau 2018), and it needs only one
sample, where `fair_crps` needs two.

**Check it.** Five samples and an actual of 3. The block computes the double sum over all
25 ordered pairs, shows the identity with the sorted values, and shows that it fails for
the samples in their original order. It then computes `crps` and `fair_crps` from the
formulas, which give 0.48 and 0.2, and the difference ``M/(2B)``.

```@example conf
x5, y0 = [1.0, 3.0, 2.0, 7.0, 4.0], 3.0
B5 = length(x5)
xs = sort(x5)
double_sum = sum(abs(a - b) for a in x5, b in x5)            # all 25 ordered pairs
@assert double_sum == 56
@assert double_sum == 2 * sum((2k - B5 - 1) * xs[k] for k in 1:B5)
@assert double_sum != 2 * sum((2k - B5 - 1) * x5[k] for k in 1:B5)   # needs the sorted order
mean_dist = sum(abs.(x5 .- y0)) / B5
row = reshape(x5, 1, B5)
@assert crps([y0], row) ≈ mean_dist - double_sum / (2B5^2)
@assert fair_crps([y0], row) ≈ mean_dist - double_sum / (2B5 * (B5 - 1))
@assert crps([y0], row) ≈ 0.48 && fair_crps([y0], row) ≈ 0.2
@assert crps([y0], row) - fair_crps([y0], row) ≈ double_sum / (B5 * (B5 - 1)) / (2B5)
(crps = crps([y0], row), fair_crps = round(fair_crps([y0], row); digits = 2))
```

The identity fails for samples that are not sorted. The `crps` line fails for a spread term
without the factor ``1/2`` (the double sum divided by ``B^2``), and the two scores would be
swapped by a divisor ``B(B-1)`` in `crps`.

### Pinball loss

For a level ``q`` and ``u = y - X_{[q]}``, the pinball loss is ``u\,(q - \mathbb 1[u < 0])``:
``q\,u`` when the actual is above the quantile and ``(1-q)\,\lvert u \rvert`` when it is
below. `pinball_loss` is the plain mean over the rows and over the levels ``q = 0.1, 0.2,
\dots, 0.9``, the quantiles the paper reports (p. 8), with ``X_{[q]}`` of type 6. It is not
normalised, which is our choice. Other levels go in `quantiles=`, as a direct call.

**Check it.** Nine samples ``1, \dots, 9`` and an actual of 6, at ``q = 0.1, 0.5, 0.9``. The
positions ``q(B+1)`` are 1, 5 and 9, so the quantiles are 1, 5 and 9 and the errors
``u`` are 5, 1 and ``-3``.

```@example conf
levels_q = (0.1, 0.5, 0.9)
u = 6.0 .- [1.0, 5.0, 9.0]
by_hand = sum(u .* (collect(levels_q) .- (u .< 0))) / 3
@assert by_hand ≈ (5 * 0.1 + 1 * 0.5 + 3 * 0.1) / 3
@assert pinball_loss([6.0], reshape(collect(1.0:9.0), 1, 9); quantiles = levels_q) ≈ by_hand
round(by_hand; digits = 3)
```

The actual is not the middle of the samples on purpose. Swapping ``q`` and ``1 - q``, or
dropping the indicator, gives other numbers.

### Coverage and width

`Coverage(L)` is the share of actuals inside the closed central interval of their samples:
for one row it is

```math
\mathbb 1\bigl[\,X_{[q_{lo}]} \le y \le X_{[q_{hi}]}\,\bigr], \qquad
q_{lo} = \tfrac{100 - L}{200},\; q_{hi} = \tfrac{100 + L}{200},
```

and the score is its mean over the rows.

`IntervalWidth(L)` is the mean of ``X_{[q_{hi}]} - X_{[q_{lo}]}`` over the rows. A calibrated
forecast has a coverage near ``L/100``, and a higher coverage is not better. Compare widths
only between forecasts with similar coverage: calibration first, then sharpness (Gneiting
and Katzfuss 2014). The first block uses the samples ``1, \dots, 100``, whose 95 % interval is
[2.525, 98.475], and five actuals around its ends. The second uses the seven samples of
the first section at ``L = 50``, whose ends are the samples 3.2 and 7.4 exactly, and
actuals on and next to them.

**Check it.**

```@example conf
actuals = [2.6, 98.4, 2.4, 98.6, 50.0]
many = repeat(reshape(x100, 1, 100), 5)                      # five rows of the samples 1..100
@assert Coverage(95)(actuals, many) == 3 / 5                 # inside: 2.6, 98.4 and 50
@assert IntervalWidth(95)(actuals, many) ≈ 98.475 - 2.525
@assert quantile(x100, [0.025, 0.975]) ≈ [3.475, 97.525]    # the ends of type 7
(coverage = Coverage(95)(actuals, many),
 width = round(IntervalWidth(95)(actuals, many); digits = 3))
```

```@example conf
on_ends = [3.2, 7.4, 3.19, 7.41]                             # two on the ends, two just outside
rows7 = repeat(reshape(x7, 1, :), 4)
@assert (type6(x7, 0.25), type6(x7, 0.75)) == (3.2, 7.4)
@assert Coverage(50)(on_ends, rows7) == 2 / 4                # the interval is closed
Coverage(50)(on_ends, rows7)
```

The coverage fails for a quantile of another type (type 7 puts the ends at 3.475 and
97.525, so 2.6 and 98.4 fall outside) and for an interval that is not centred.
