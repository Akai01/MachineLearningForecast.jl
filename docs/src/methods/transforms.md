# What the transforms compute

A model sees the target only through its features, and a feature can only repeat what the
target has done. If the target climbs, a lag of it climbs, and a model that has never seen a
value as high as today's has nothing to say about it. A target transform changes the target
before the features read it, so that the model learns an easier series, and it maps the
forecasts back afterwards. The symbols are those of the [notation](index.md#Notation), with
the additions of each section.

The transform is fitted on the training rows of a series, up to the origin, and a
`backtest` fits it again in every fold. Its state (a mean, the last values, the seasonal
indices) is one number or a few per series. The model learns ``z``, the transformed series,
and the features read ``z``; the forecasts ``\hat z`` are mapped back to ``\hat y`` at the
end. The state is the same when training and when forecasting and holds nothing after the
origin; the [notation page](index.md#Two-rules-about-the-past) says why that is not leakage.
A transform that shortens the series drops its first rows, and `dropped_rows` tells how many.
``z_t`` keeps the row index ``t`` of ``y``, so after ``d`` dropped rows it starts at ``z_{d+1}``.

## What each transform removes

| Transform | ``z_t`` | Removes | Rows dropped | Needs |
|---|---|---|---|---|
| `NoTransform()` | ``y_t`` | nothing | 0 | |
| `MeanScale()` | ``y_t / \bar y`` | the level of the series, so series of different levels share a scale | 0 | a finite mean that is not 0 |
| `LastScale(k)` | ``y_t / \bar y_k`` | the level at the end of the series: ``z`` is near 1 at the origin | 0 | a finite mean of the last ``k`` that is not 0 |
| `Difference(δ)` | ``y_t - y_{t-\delta}`` | a trend (``\delta = 1``) or a season of period ``\delta = m`` | ``\delta`` | nothing |
| `LogRatio(w)` | ``\log\bigl(y_t / \text{mean}(y_{t-w}, \dots, y_{t-1})\bigr)`` | level and trend: ``z`` is a log growth against the last ``w`` values | ``w`` | positive values |
| `Deseasonalize(m)` | ``y_t / s_{\text{mod1}(t,\,m)}`` | a multiplicative season, when the series passes a test for one | 0 | ``m \ge 2``; positive values if applied |

`TransformChain` applies several in order. The rest of the page takes them in turn, after
the question that motivates them.

## Why a tree does not extrapolate

A regression tree predicts the mean of the training targets in a leaf, so every prediction
lies between the smallest and the largest target it was trained on. A forest averages trees
and stays in that range; a boosted sum of trees is piecewise constant too, with the pieces
fixed by the training rows. A feature value beyond the training values falls into the last
piece. Now let the series trend. The lags of its future values are larger than any lag in the
training pairs, so they fall into the last piece and the forecast goes flat: a tree or a
forest does not rise above the highest value of the training targets.

The block below puts it to the test on the monthly series of
[guide chapter 5](../guide/transforms.md): a trend of 0.2 per month, a yearly season of
amplitude 10 and pseudo-noise, 120 rows. A tree with `Lag(1)`, `Lag(12)` and the month
forecasts two years, and the forecast is compared with the true next 24 values of the series.
The transforms are none, `LastScale(12)`, `Difference(1)` and `Difference(12)`.

```@example trans
using MachineLearningForecast, Dates, Statistics
import MachineLearningForecast: fit_transform, untransform, dropped_rows
using MLJDecisionTreeInterface: DecisionTreeRegressor

M(i) = 50 + 10sin(2π * i / 12) + 0.2i + sin(i^2)
y = [M(i) for i in 1:120]
monthly = (ds = collect(Date(2012, 1, 1):Month(1):Date(2021, 12, 1)), y = y)
truth = [M(i) for i in 121:144]                    # the next two years
feats = FeatureSet(Lag(1), Lag(12), Calendar(:month))

fc(tr) = forecast(fit(Forecaster(DecisionTreeRegressor(max_depth = 5, rng = 1);
                      features = feats, freq = Month(1), transform = tr), monthly), 24).y_hat
runs = Dict(name => fc(tr) for (name, tr) in (("none", NoTransform()), ("LastScale(12)", LastScale(12)),
                                              ("Difference(1)", Difference(1)), ("Difference(12)", Difference(12))))
@assert maximum(runs["none"]) <= maximum(y)                  # a tree stays inside its targets
@assert runs["LastScale(12)"] ≈ runs["none"]                 # a scale does not move a tree
@assert maximum(runs["Difference(1)"]) > maximum(y)          # the sum of changes goes beyond
@assert mean(abs.(runs["Difference(1)"] .- truth)) < mean(abs.(runs["none"] .- truth))
[(transform = k, highest = round(maximum(v); digits = 1), mae = round(mean(abs.(v .- truth)); digits = 2))
 for (k, v) in sort(collect(runs))]
```

The highest value in the training series is `maximum(y)`, and the first assertion says that the
forecast without a transform stays at or below it, which is what the argument predicts: the
second year of forecasts has no way to climb further. `Difference(1)` replaces the target by
its monthly change, which has no trend, and rebuilds the level as the last value plus the sum
of the forecast changes, so the forecast may leave the old range. `Difference(12)` removes the
trend and the yearly season together. Scaling does nothing for a tree on one series when the
model and the transform are fitted on the same rows. A split is chosen by the order of the
feature values and by the reduction in the variance of the target, and a common positive
scale multiplies every reduction by the same constant, so the same splits win (up to ties
and rounding); the forecasts above agree to rounding. Scaling matters when one model
learns series of different levels (`MeanScale()` on a panel), and for models that are not
scale-free.

## Scaling

`MeanScale()` and `LastScale(k)` divide the series by a mean of its training rows, and the
forecasts are multiplied by it again:

```math
z_t = \frac{y_t}{\bar y}, \quad \bar y = \frac1T \sum_{t=1}^{T} y_t;
\qquad
z_t = \frac{y_t}{\bar y_k}, \quad \bar y_k = \frac1{k'} \sum_{t=T-k'+1}^{T} y_t, \;\; k' = \min(k, T);
\qquad
\hat y = \bar y \,\hat z.
```

`LastScale` takes the mean of the last ``k`` rows (fewer if the series is shorter), so it
follows the end of a trending series where `MeanScale` averages the whole history. Both
refuse a series whose mean is 0 or not finite.

For the four values ``(2, 4, 6, 8)`` we have ``\bar y = 5``, and `LastScale(2)` divides by
``(6 + 8)/2 = 7``. The next sections reuse these values, `v` in the code.

**Check it.**

```@example trans
v = [2.0, 4.0, 6.0, 8.0]
by_hand = (mean_scale = v ./ 5, last_scale_2 = v ./ 7)
@assert fit_transform(MeanScale(), v)[1] ≈ by_hand.mean_scale
@assert fit_transform(LastScale(2), v)[1] ≈ by_hand.last_scale_2
map(x -> round.(x; digits = 2), by_hand)
```

## Differencing

`Difference(δ)` models each value's change from ``\delta`` rows before (``\delta`` is the `lag`
of the transform), and the forecasts are rebuilt by adding the changes back, starting from the
last ``\delta`` training values:

```math
z_t = y_t - y_{t-\delta}, \quad t = \delta + 1, \dots, T;
\qquad
\hat y_{T+h} = \hat z_{T+h} + \hat y_{T+h-\delta},
```

where ``\hat y_{T+h-\delta}`` is the observed ``y`` while ``h \le \delta``, and an earlier
rebuilt value after that. The series loses its first ``\delta`` rows. `Difference(1)` removes
a trend, `Difference(m)` a season of period ``m``. The rebuilt forecast is a sum of ``\hat z``
over the steps, so a bias in ``\hat z`` grows into a drift. For ``(2, 4, 6, 8)``, `Difference(1)` gives
``(2, 2, 2)``, and forecasts of changes ``(2, 2)`` rebuild to ``(10, 12)``.

## Log ratios

`LogRatio(w)` models the log of the ratio of each value to the mean of the ``w`` values
before it. It is scale-free, and a steady growth rate (geometric growth) becomes a constant:

```math
z_t = \log\frac{y_t}{\frac1w \sum_{i=1}^{w} y_{t-i}}, \quad t = w + 1, \dots, T;
\qquad
\hat y_{T+h} = e^{\hat z_{T+h}} \cdot \frac1w \sum_{i=1}^{w} \hat y_{T+h-i}.
```

The forecasts are rebuilt one step at a time from the last ``w`` training values, each step
using the rebuilt values before it. It drops the first ``w`` rows and needs positive
values. For ``(2, 4, 6, 8)`` and ``w = 2``, the two values are ``\log(6/3)`` and ``\log(8/5)``.

**Check it.** The numbers of ``(2, 4, 6, 8)``, for the two transforms above.

```@example trans
z1, st1 = fit_transform(Difference(1), v)
@assert z1 == [2.0, 2.0, 2.0]
@assert untransform(Difference(1), [2.0, 2.0], st1) == [10.0, 12.0]
@assert fit_transform(LogRatio(2), v)[1] ≈ [log(6 / 3), log(8 / 5)]
(difference = z1, log_ratio = round.(fit_transform(LogRatio(2), v)[1]; digits = 2))
```

**Check it.** The identity that makes a transform correct is that the forecasts of the next
rows, rebuilt from the changes the page's formula gives, return the rows themselves. The
block fits each transform on the first 100 rows of the monthly series, writes ``z_t`` from
the formulas of this page (as a function of the row ``t``), and asserts three things: the
package's ``z`` is the formula's, the number of dropped rows is ``\delta``, ``w`` or 0, and
`untransform` of the formula's ``z`` for rows 101 to 120, with the fitted state, returns those rows.

```@example trans
T0 = 100
train, rest = y[1:T0], y[(T0 + 1):end]
mean_all = sum(train) / T0
mean_last12 = sum(train[(end - 11):end]) / 12

cases = [("MeanScale()",    MeanScale(),    t -> y[t] / mean_all, 0),
         ("LastScale(12)",  LastScale(12),  t -> y[t] / mean_last12, 0),
         ("Difference(1)",  Difference(1),  t -> y[t] - y[t - 1], 1),
         ("Difference(12)", Difference(12), t -> y[t] - y[t - 12], 12),
         ("LogRatio(12)",   LogRatio(12),   t -> log(y[t] / (sum(y[(t - 12):(t - 1)]) / 12)), 12)]

errors = map(cases) do (name, tr, zt, dropped)
    z, state = fit_transform(tr, train)
    @assert z ≈ [zt(t) for t in (dropped + 1):T0]
    @assert length(train) - length(z) == dropped == dropped_rows(tr)
    back = untransform(tr, [zt(t) for t in (T0 + 1):120], state)
    @assert back ≈ rest
    (transform = name, max_error = maximum(abs.(back .- rest)))
end
errors
```

## Seasonal adjustment

`Deseasonalize(m)` is the classical multiplicative adjustment, applied only when the series
passes a test for a season. The test comes first. The series needs ``T \ge 3m`` values, and
with ``\mathrm{acf}_k`` the sample autocorrelation at lag ``k``,

```math
\mathrm{acf}_k = \frac{\sum_{t=k+1}^{T} (y_t - \bar y)(y_{t-k} - \bar y)}{\sum_{t=1}^{T} (y_t - \bar y)^2},
\qquad
|\mathrm{acf}_m| > 1.645 \sqrt{\frac{1 + 2\sum_{k=1}^{m-1} \mathrm{acf}_k^2}{T}}.
```

The right side is 1.645 times the large-sample standard error of ``\mathrm{acf}_m`` from Bartlett's
formula. That formula holds under the null that the autocorrelations beyond lag ``m - 1``
are zero, so the series is called seasonal when ``\mathrm{acf}_m`` is too large for that null at the
two-sided 90% level. This is the seasonality test of the M4 competition benchmarks. If the
test fails, the transform is the identity and its indices are all 1. If it passes, the seasonal
indices are built from a centred moving average (Hyndman and Athanasopoulos 2021, section 3.4,
listed under [References](../references.md)). Let ``\kappa = \lfloor m/2 \rfloor``. Then

```math
\text{MA}_t = \frac1m \sum_{i=-\kappa}^{\kappa} y_{t+i} \;\; (m \text{ odd}), \qquad
\text{MA}_t = \frac1m \Bigl(\tfrac12 y_{t-\kappa} + \sum_{i=-\kappa+1}^{\kappa-1} y_{t+i} + \tfrac12 y_{t+\kappa}\Bigr)
\;\; (m \text{ even}),
```

for ``t = \kappa + 1, \dots, T - \kappa``. Let ``p = 1, \dots, m`` be a position in the season. The
ratios ``y_t / \text{MA}_t`` are averaged by position, ``\tilde s_p`` over the ``t`` with
``\text{mod1}(t, m) = p``, and the average is divided by the mean of the ``\tilde s_p``, so the
indices have mean 1. (Hyndman and Athanasopoulos scale them to sum ``m``, which is the same
thing.) The series is divided by its index and the forecasts are multiplied by theirs:

```math
s_p = \frac{\tilde s_p}{\frac1m \sum_{p'} \tilde s_{p'}}, \qquad
z_t = \frac{y_t}{s_{\text{mod1}(t,\,m)}}, \qquad
\hat y_{T+h} = \hat z_{T+h}\; s_{\text{mod1}(T+h,\,m)}.
```

Here ``\text{mod1}(t, m)`` is the position of row ``t`` in the season, from 1 to ``m``. Position
1 is the first value of the series that this transform receives, so the indices are not tied
to the calendar: a monthly series that starts in March has its March index at position 1. In a
`TransformChain` the series is the output of the transform before it, and ``T`` is its
length. The adjustment divides, so it needs positive values, but only when it is applied.

**Check it.** The first block writes the test from the formula and compares its decision with
the package's, for four series of 72 values and period 12. Two of them sit just either side
of the bound: a sine of amplitude 2.5 (`above`) or 2.2 (`below`) plus pseudo-noise of
amplitude 2. The block prints ``\mathrm{acf}_{12}``, the bound and their ratio, asserts that the ratios
are within about 10% of 1 and that the package adjusts `above` and not `below`, and
that the decision for `above` flips if the constant 1.645 is replaced by 1.96. So the
constant is pinned to a narrow range, not just to "large against small".

```@example trans
acf(x, k) = (d = x .- mean(x); sum(d[(k + 1):end] .* d[1:(end - k)]) / sum(d .^ 2))

function acf_and_bound(x, m; crit = 1.645)
    bound = crit * sqrt((1 + 2 * sum(acf(x, k)^2 for k in 1:(m - 1))) / length(x))
    return abs(acf(x, m)), bound
end
function seasonal_hand(x, m; crit = 1.645)
    ac, bound = acf_and_bound(x, m; crit)
    return length(x) >= 3m && ac > bound
end
adjusted(x, m) = !all(isone, fit_transform(Deseasonalize(m), x)[2].index)

mix(a, n) = [20 + a * sin(2π * i / 12) + 2sin(i^2) for i in 1:n]
sine  = [20 + 4sin(2π * i / 12) + 0.3sin(i^2) for i in 1:72]
series = (strong = sine, above = mix(2.5, 72), below = mix(2.2, 72),
          noise = [20 + sin(i^2) for i in 1:72])

rows = map(collect(pairs(series))) do (name, x)
    ac, bound = acf_and_bound(x, 12)
    @assert seasonal_hand(x, 12) == adjusted(x, 12)
    (series = name, acf_12 = round(ac; digits = 3), bound = round(bound; digits = 3),
     ratio = round(ac / bound; digits = 2), adjusted = adjusted(x, 12) ? "yes" : "no")
end
ratio(x) = (rb = acf_and_bound(x, 12); rb[1] / rb[2])
@assert 1.0 < ratio(series.above) < 1.1 && 0.9 < ratio(series.below) < 1.0
@assert [row.adjusted for row in rows] == ["yes", "yes", "no", "no"]
@assert !seasonal_hand(series.above, 12; crit = 1.96)       # 1.96 would not adjust it
rows
```

The second block is the rule ``T \ge 3m``. A series with one spike per year has an
``\mathrm{acf}_{12}`` that passes the test already at ``T = 35``, one row short of ``3m = 36``. The package
leaves it unadjusted at 35 rows and adjusts the same kind of series at 36.

```@example trans
spike(n) = [10 + 5 * (mod(i, 12) == 0) + 0.3sin(i^2) for i in 1:n]
for n in (35, 36)
    ac, bound = acf_and_bound(spike(n), 12)
    @assert ac > bound                         # the test alone is passed at both lengths
end
@assert !adjusted(spike(35), 12) && adjusted(spike(36), 12)
[(rows = n, acf_12 = round(acf_and_bound(spike(n), 12)[1]; digits = 2),
  bound = round(acf_and_bound(spike(n), 12)[2]; digits = 2),
  adjusted = adjusted(spike(n), 12) ? "yes" : "no") for n in (35, 36)]
```

The third block builds the indices by hand with the weights of the moving average, for an even
period (12) and an odd one (7), checks that their mean is 1 and that they agree with the
package, and rebuilds the rows that follow.

```@example trans
function index_hand(x, m)
    T, κ = length(x), m ÷ 2
    w = iseven(m) ? [0.5; ones(m - 1); 0.5] ./ m : ones(m) ./ m     # the weights of MA_t
    ts = (κ + 1):(T - κ)
    ratio = [x[t] / sum(w .* x[(t - κ):(t + κ)]) for t in ts]
    s = [mean(ratio[[mod(t - 1, m) + 1 == p for t in ts]]) for p in 1:m]
    return s ./ mean(s)
end

weekly = [20 + 4sin(2π * i / 7) + 0.3sin(i^2) for i in 1:70]
for (x, m) in ((sine, 12), (weekly, 7))
    z, state = fit_transform(Deseasonalize(m), x)
    @assert state.index ≈ index_hand(x, m)
    @assert mean(state.index) ≈ 1
    @assert z ≈ x ./ [state.index[mod(t - 1, m) + 1] for t in eachindex(x)]
end

# Fit on 60 rows, rebuild rows 61 to 72 and a flat forecast of 20.
z, state = fit_transform(Deseasonalize(12), sine[1:60])
s = index_hand(sine[1:60], 12)
@assert state.n == 60
zrest = [sine[t] / s[mod(t - 1, 12) + 1] for t in 61:72]
@assert untransform(Deseasonalize(12), zrest, state) ≈ sine[61:72]
flat = untransform(Deseasonalize(12), fill(20.0, 6), state)
@assert flat ≈ [20 * s[mod(60 + h - 1, 12) + 1] for h in 1:6]

# The adjustment divides, so it needs positive values, but only when applied.
function refusal(f)
    try f(); return "(no error)" catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
end
@assert occursin("needs positive values", refusal(() -> fit_transform(Deseasonalize(12), sine .- 21)))
@assert refusal(() -> fit_transform(Deseasonalize(12), series.noise .- 21)) == "(no error)"

# A weekly period gives seven indices, again with mean 1.
_, weekly_state = fit_transform(Deseasonalize(7), weekly)
@assert length(weekly_state.index) == 7 && mean(weekly_state.index) ≈ 1
(monthly = round.(s; digits = 3), weekly = round.(weekly_state.index; digits = 3))
```

## Chains of transforms

`TransformChain(θ_1, ..., θ_J)` applies the transforms in the order listed, each to the output of
the one before, and undoes them in the reverse order:

```math
z = \theta_J(\cdots \theta_2(\theta_1(y))), \qquad \hat y = \theta_1^{-1}\bigl(\cdots \theta_J^{-1}(\hat z)\bigr).
```

Each transform keeps its own state, and a transform sees the series that the one before it
produced, shortened if that one dropped rows, so the rows dropped add up:
`dropped_rows(TransformChain(Difference(1), Difference(12)))` is 13. The order matters,
because the transforms do not commute. Dividing the differences by their own recent mean
(`Difference(1)`, then `LastScale(12)`) is not the same as differencing the scaled series.

**Check it.** The chain `Difference(1)` then `LastScale(12)` on the first 100 rows of the
monthly series. Written by hand, ``z`` is the changes divided by the mean of the last 12 changes. The rows 101
to 120 are rebuilt by undoing the scale first and then the difference, which is only right in
reverse order, and the reversed chain gives a different series.

```@example trans
chain = TransformChain(Difference(1), LastScale(12))
zc, states = fit_transform(chain, train)

changes = train[2:end] .- train[1:(end - 1)]                 # step 1
scale = sum(changes[(end - 11):end]) / 12                    # step 2 uses the changes
@assert zc ≈ changes ./ scale
zrest = [(y[t] - y[t - 1]) / scale for t in (T0 + 1):120]
@assert untransform(chain, zrest, states) ≈ rest
@assert !(fit_transform(TransformChain(LastScale(12), Difference(1)), train)[1] ≈ zc)
@assert dropped_rows(TransformChain(Difference(1), Difference(12))) == 13
@assert dropped_rows(chain) == dropped_rows(Difference(1)) + dropped_rows(LastScale(12))
(dropped = dropped_rows(chain), z_first = round.(zc[1:3]; digits = 3))
```
