# What the features compute

A feature turns the past into numbers a model can read. For each row ``t``, the row whose
target the model must predict, one question decides everything: what does the model see?
This page answers it feature by feature. Each answer has a formula, a small numeric
example and a check that runs when the documentation is built. The symbols are those of
the [notation](index.md#Notation); the source for the Fourier terms and the smoothed level
is Hyndman and Athanasopoulos (2021), called FPP3 below, and for the quantile
Hyndman and Fan (1996), both listed under [References](../references.md).

Every feature that reads the target sees the history before row ``t`` and nothing else:
``z_1, \dots, z_{t-1}``, the target after the transform (``y`` itself when there is none).
In a `Recursive` forecast the values after the origin in that history are earlier
predictions ``\hat z``, never actuals. A `lag` below 1 is refused, as the first block below
shows. The rules for the transform state and for covariates are on the
[notation page](index.md#Two-rules-about-the-past).

Under `Direct` the row of the features and the row of the target differ. The model for
horizon ``h`` reads the features of row ``T + 1``, just after the origin ``T``, and predicts
row ``T + h`` (in training, row ``t`` and row ``t + h - 1``). The formulas below are written
for the feature row, and the covariates section works out what this does to a lag. The
features that read the timestamp or the covariate of the row (`Calendar`, `Fourier`,
`Exogenous`) are the exception: they are taken at the target row.

The first block sets up ten values, a helper that asks the package for a feature at
row ``t``, and a helper that prints a refusal. The helper builds exactly what the package
builds while it trains or forecasts: a `FeatureContext` holding the history before the
row, the row's timestamp and its step index.

```@example feat
using MachineLearningForecast, Dates, Statistics
import MachineLearningForecast: FeatureContext, featurevalues!, outputnames, minhistory

z = [12.0, 15.0, 11.0, 14.0, 18.0, 16.0, 20.0, 19.0, 23.0, 21.0]
date_at(t) = Date(2022, 1, 1) + Day(t - 1)

# What the package computes at row t, from z_1..z_{t-1} only.
function at_row(f, t; series = z, step = t - 1)
    ctx = FeatureContext(series[1:t-1], date_at(t), step, nothing)
    out = zeros(length(outputnames(f)))
    featurevalues!(out, f, ctx)
    return out
end

msg(f) = try f(); println("(no error)") catch e
    e isa ArgumentError ? println(e.msg) : rethrow()
end

msg(() -> Lag(0))
msg(() -> RollingMean(3; lag = 0))
msg(() -> ExogenousLag(:price, 0))
```

## The window at row t

A rolling feature looks at a window of ``w`` values that ends ``\ell`` steps before the
row. The default is ``\ell = 1``: the window ends at the last value you know. This is the
picture for ``w = 4`` and ``\ell = 2``.

```text
row index     t-6   t-5   t-4   t-3   t-2   t-1   t
              z     z     z     z     z     z     ?
                    [------ w = 4 ------]
                                        ^ the window ends at t - l = t - 2
              <--- ctx.y = z_1 ... z_{t-1} --->
                                                  ^ z_t and later: never passed
```

The table lists every feature of this page, the column it writes and the number of history
values ``\text{minhistory}`` it needs before it has a value. A row with less history has
none, and training starts at the first row where every feature of the set is defined.

| Feature | Column | Value at row ``t`` | `minhistory` |
|---|---|---|---|
| `Lag(k)` | `y_lag_k` | ``z_{t-k}`` | ``k`` |
| `Diff(k; lag=ℓ)` | `y_diff_k_lag_ℓ` | ``z_{t-\ell} - z_{t-\ell-k}`` | ``k + \ell`` |
| `RollingMean`, `RollingStd`, `RollingMin`, `RollingMax`, `RollingMedian` | `y_rollmean_w_lag_ℓ`, ... | a statistic of the window | ``w + \ell - 1`` |
| `RollingQuantile(w, q; lag=ℓ)` | `y_rollquantile_w_q_lag_ℓ` | the ``q``-quantile of the window | ``w + \ell - 1`` |
| `EWM(α; lag=ℓ)` | `y_ewm_α_lag_ℓ` | ``v_{t-\ell}`` | ``\ell`` |
| `Calendar(parts...)` | the part names | a function of the timestamp | 0 |
| `Fourier(m, P)` | `fourier_m_sin_k`, `fourier_m_cos_k` | sines and cosines of ``n`` | 0 |
| `Exogenous(cols...)` | the column names | ``x_t`` | 0 |
| `ExogenousLag(col, k)` | `col_lag_k` | ``x_{t-k}`` | ``k`` |
| `StaticCovariate(cols...)` | the column names | ``c``, the series' constant | 1 |

**Check it.** The names and the history needs of the table, as the package reports them.
In a column name a decimal point is written `_`, so `7.0` becomes `7_0`. The second part
asks for a row with exactly `minhistory` values behind it, which works, and for one with a
value fewer, which the package would never ask for and which fails.

```@example feat
features = (Lag(3), Diff(2; lag = 3), RollingMean(4; lag = 2),
            RollingQuantile(4, 0.9; lag = 2), EWM(0.3), Fourier(7, 1),
            Exogenous(:promo), ExogenousLag(:price, 5), StaticCovariate(:size))
expected = [:y_lag_3, :y_diff_2_lag_3, :y_rollmean_4_lag_2, :y_rollquantile_4_0_9_lag_2,
            :y_ewm_0_3_lag_1, :fourier_7_0_sin_1, :fourier_7_0_cos_1, :promo, :price_lag_5,
            :size]
@assert reduce(vcat, outputnames.(features)) == expected

@assert minhistory(Lag(3)) == 3
@assert minhistory(Diff(2; lag = 3)) == 2 + 3
@assert minhistory(RollingMean(4; lag = 2)) == 4 + 2 - 1
@assert minhistory(RollingQuantile(4, 0.9; lag = 2)) == 4 + 2 - 1
@assert minhistory(EWM(0.3; lag = 2)) == 2
@assert minhistory(ExogenousLag(:price, 5)) == 5
@assert minhistory(StaticCovariate(:size)) == 1
@assert all(minhistory(f) == 0 for f in (Calendar(:month), Fourier(7, 2), Exogenous(:promo)))

has_value(f, t) = try at_row(f, t); true catch e; e isa BoundsError ? false : rethrow() end
needs = (Lag(3), Diff(2; lag = 3), RollingMean(4; lag = 2), RollingMax(4; lag = 2),
         RollingQuantile(4, 0.9; lag = 2))
@assert all(has_value(f, minhistory(f) + 1) for f in needs)    # minhistory values behind row t
@assert !any(has_value(f, minhistory(f)) for f in needs)       # one value fewer

expected
```

## Lags and differences

`Lag(k)` is the value ``k`` steps back, and `Diff(k; lag=ℓ)` is the change over ``k`` steps,
measured ``\ell`` steps back:

```math
\varphi_t = z_{t-k}, \qquad \varphi_t = z_{t-\ell} - z_{t-\ell-k},
```

where ``\varphi_t`` is the value of the feature at row ``t``. `Lag(1)` is the value just
before the row, `Diff(1)` the last change you saw. A lag of seven on daily data is the same
weekday last week. Each costs ``O(1)`` per row (`Diff` reads two values).

**Check it.** At row ``t = 9`` the history is ``z_1, \dots, z_8``. The block reads the
values by their index, from the formulas, and compares them with the package.

```@example feat
t = 9
lag_hand  = [z[t - k] for k in 1:3]                    # Lag(1), Lag(2), Lag(3)
diff_hand = [z[t - 1] - z[t - 1 - 2],                  # Diff(2; lag=1)
             z[t - 3] - z[t - 3 - 1]]                  # Diff(1; lag=3)

lag_pkg  = [only(at_row(Lag(k), t)) for k in 1:3]
diff_pkg = [only(at_row(Diff(2), t)), only(at_row(Diff(1; lag = 3), t))]

@assert lag_hand == lag_pkg
@assert diff_hand == diff_pkg
(lags = lag_pkg, diffs = diff_pkg)
```

## Rolling statistics

The window at row ``t`` holds the ``w`` values that end ``\ell`` steps before it:

```math
W_t = \{ z_{t-\ell-w+1}, \dots, z_{t-\ell} \}.
```

The five features compute one number from ``W_t``. Write its sorted values as
``u_{(1)} \le \dots \le u_{(w)}``.

```math
\begin{aligned}
\text{mean} &= \frac1w \sum_{u \in W_t} u, \qquad
\text{std} = \sqrt{\frac{1}{w-1} \sum_{u \in W_t} (u - \text{mean})^2}, \\
\text{min} &= u_{(1)}, \qquad \text{max} = u_{(w)}, \\
\text{median} &= \begin{cases} u_{((w+1)/2)} & w \text{ odd}, \\
  \tfrac12 \bigl(u_{(w/2)} + u_{(w/2+1)}\bigr) & w \text{ even}. \end{cases}
\end{aligned}
```

The standard deviation divides by ``w - 1``, as `Statistics.std` does, so `RollingStd`
needs ``w \ge 2``. A `NaN` in the window gives `NaN` for every statistic. Since
``\ell \ge 1``, the window never reaches ``z_t``. A fit reads the window once per
row, which costs ``O(T w)`` for ``T`` rows.

**Check it.** The window is cut from ``z`` by the index formula, the five statistics are
written out, and the block repeats the comparison for an even and an odd window.

```@example feat
window(z, t, w, ℓ) = z[(t - ℓ - w + 1):(t - ℓ)]

function median_hand(W)
    u = sort(W); w = length(u)
    isodd(w) ? u[(w + 1) ÷ 2] : (u[w ÷ 2] + u[w ÷ 2 + 1]) / 2
end

function stats_hand(W)
    w = length(W)
    m = sum(W) / w
    [m, sqrt(sum((W .- m) .^ 2) / (w - 1)), minimum(W), maximum(W), median_hand(W)]
end

stats_pkg(w, ℓ, t) = [only(at_row(f, t))
    for f in (RollingMean(w; lag = ℓ), RollingStd(w; lag = ℓ), RollingMin(w; lag = ℓ),
              RollingMax(w; lag = ℓ), RollingMedian(w; lag = ℓ))]

@assert all(stats_hand(window(z, 9, w, ℓ)) ≈ stats_pkg(w, ℓ, 9) for (w, ℓ) in ((4, 2), (5, 1), (3, 3)))

zn = copy(z); zn[6] = NaN                     # z_6 lies inside the window of row 9
nan_features = (RollingMean(4; lag = 2), RollingStd(4; lag = 2), RollingMin(4; lag = 2),
                RollingMax(4; lag = 2), RollingMedian(4; lag = 2),
                RollingQuantile(4, 0.9; lag = 2), EWM(0.3))
@assert all(isnan(only(at_row(f, 9; series = zn))) for f in nan_features)

(window = window(z, 9, 4, 2), mean_std_min_max_median = round.(stats_pkg(4, 2, 9); digits = 2))
```

## Rolling quantiles

`RollingQuantile(w, q; lag=ℓ)` is the ``q``-quantile of the same window. The package uses
the type 7 estimate of Hyndman and Fan (1996), the one of `Statistics.quantile`. With the
window sorted as above,

```math
r = (w-1)\,q + 1, \qquad j = \lfloor r \rfloor, \qquad g = r - j, \qquad
u_{(j)} + g\,\bigl(u_{(j+1)} - u_{(j)}\bigr).
```

The value lies ``g`` of the way from ``u_{(j)}`` to the next order statistic. So ``q = 0``
is the minimum, ``q = 1`` the maximum (there ``j = w`` and ``g = 0``) and ``q = 0.5`` the
median. A `NaN` in the window gives `NaN`. Each row copies its window to select the order
statistics, so a fit costs ``O(T w)``, like the other rolling features.

**Check it.** The formula, written out, for an even window (4 values, lag 2) and an odd one
(5 values, lag 1). At ``w = 5`` and ``q = 0.25`` the position ``r = 2`` is a whole number
and ``g = 0``.

```@example feat
function quantile_hand(W, q)
    u = sort(W); w = length(u)
    r = (w - 1) * q + 1
    j = floor(Int, r); g = r - j
    j == w ? u[w] : u[j] + g * (u[j + 1] - u[j])
end

levels = (0.0, 0.1, 0.25, 0.5, 0.9, 1.0)
for (w, ℓ) in ((4, 2), (5, 1))
    win = window(z, 9, w, ℓ)
    q_hand = [quantile_hand(win, q) for q in levels]
    q_pkg  = [only(at_row(RollingQuantile(w, q; lag = ℓ), 9)) for q in levels]
    @assert q_hand ≈ q_pkg
    @assert q_pkg[1] == minimum(win) && q_pkg[end] == maximum(win)
    @assert q_pkg[4] ≈ median_hand(win)
end
W5 = window(z, 9, 5, 1)
@assert quantile_hand(W5, 0.25) == sort(W5)[2]                  # r = 2, g = 0

(q = levels, value = round.([only(at_row(RollingQuantile(4, q; lag = 2), 9)) for q in levels]; digits = 2))
```

## Exponentially weighted mean

`EWM(α; lag=ℓ)` is the level of simple exponential smoothing (FPP3, section 8.1). The
level ``v_j`` is a mix of the newest value and the level before it, with ``0 < \alpha \le 1``:

```math
v_1 = z_1, \qquad v_j = \alpha\, z_j + (1 - \alpha)\, v_{j-1} \quad (j \ge 2).
```

At row ``t`` the feature is ``v_{t-\ell}``, the level after the last value ``\ell`` steps back.
Unrolling the recursion for ``J = t - \ell`` gives the weight each value carries:

```math
v_J = \sum_{i=0}^{J-2} \alpha (1-\alpha)^i\, z_{J-i} \;+\; (1-\alpha)^{J-1} z_1 .
```

The weights fall geometrically with age, and they sum to 1. A larger ``\alpha`` forgets
faster, and ``\alpha = 1`` is `Lag(ℓ)` for finite values (after a `NaN` or infinite value
the level stays `NaN`, while `Lag` recovers).

The start ``v_1 = z_1`` is our choice. FPP3 treats the starting level as a parameter to
estimate, and other starts exist (an average of the first values, for instance). Ours has
no parameter and needs one value, but it means that the first rows are dominated by
``z_1``: ``z_1`` keeps the weight ``(1-\alpha)^{J-1}``. To skip them, add a feature with a
larger `minhistory`, such as `Lag(30)`. The level starts at the first value of the history
the forecaster holds, so after `with_history` it starts at the new history's first value. A
`NaN` in the history gives `NaN`. A fit makes one
pass over each series, ``O(T)``; a forecast step recomputes the level from the whole history,
``O(\text{history})``.

**Check it.** The block uses the unrolled form, not the recursion, as the formula. It
prints the weights for ``t = 9`` and ``\ell = 1`` (``J = 8``), the weights of ``z_8,
z_7, \dots, z_2`` then of ``z_1``.

```@example feat
function ewm_weights(α, J)
    [[α * (1 - α)^i for i in 0:(J - 2)]; (1 - α)^(J - 1)]   # z_J, ..., z_2, then z_1
end

function ewm_hand(z, t, α, ℓ)
    J = t - ℓ
    values = [[z[J - i] for i in 0:(J - 2)]; z[1]]
    sum(ewm_weights(α, J) .* values)
end

α = 0.3
@assert all(ewm_hand(z, 9, α, ℓ) ≈ only(at_row(EWM(α; lag = ℓ), 9)) for ℓ in (1, 2, 5))
@assert sum(ewm_weights(α, 8)) ≈ 1
@assert only(at_row(EWM(1.0; lag = 2), 9)) == only(at_row(Lag(2), 9))   # alpha = 1
@assert only(at_row(EWM(α; lag = 3), 4)) == z[1]                        # the first row with a value

round.(ewm_weights(α, 8); digits = 3)
```

## Calendar and Fourier terms

These features read the row's timestamp and no target value, so they never leak. They are
known for any future date.

`Calendar(parts...)` writes one column per part, each the `Dates` function of the timestamp
as a number:

| Part | Value | Part | Value |
|---|---|---|---|
| `:year` | the year | `:dayofweek` | 1 (Monday) to 7 |
| `:quarter` | 1 to 4 | `:dayofmonth` | 1 to 31 |
| `:month` | 1 to 12 | `:dayofyear` | 1 to 366 |
| `:weekofyear` | the ISO week, 1 to 53 | `:hour`, `:minute` | 0 to 23, 0 to 59 (a `DateTime` time column) |

`Fourier(m, P)` gives a smooth seasonal shape of period ``m`` steps with ``P`` harmonics
(FPP3 writes ``K`` for ``P``; here ``K`` is taken by the conformal errors). With ``n`` the step
index of the row:

```math
\sin\!\Bigl(\frac{2\pi k n}{m}\Bigr), \qquad \cos\!\Bigl(\frac{2\pi k n}{m}\Bigr),
\qquad k = 1, \dots, P.
```

The columns come sines first, then cosines, ``2P`` in all. The period may be fractional,
`365.25` for yearly data on daily rows. The step index ``n`` is 0 at the first timestamp of the
transformed training series and grows by one per step, past the end of the data into the
forecast, so the phase does not jump where the forecast starts. In a panel, ``n`` counts
from the earliest usable series, so every series has the same values on the same date.
`with_history` keeps that origin, so ``n`` need not be 0 at the first row of a new history.

To a linear model fitted by least squares it does not matter where ``n = 0`` sits. Shifting
``n`` turns each sine-cosine pair by a fixed angle, and the fitted coefficients turn with it.
A tree is different: a split is a threshold on one column, and a shift changes what that
column holds. This is why the series of a panel share one origin: one date gives one set of
values everywhere.

The code reduces ``k n`` modulo ``m`` before it takes the sine: mathematically the value is
the same, and whole periods repeat exactly. For a whole ``m``, the harmonic ``m - k`` has the
cosine of ``k`` and the opposite sine, and at ``k = m/2`` (even ``m``) the sine is 0 for
every ``n``. So use ``P \le m/2``, the bound of FPP3: a larger ``P`` only repeats columns,
up to sign.

**Check it.** The calendar values of 15 March 2022 are known by hand: a Tuesday, the 74th
day of the year (31 + 28 + 15), in the 11th week (Monday 14 March is ten weeks after
Monday 3 January, the first day of week 1). The Fourier terms are written from the
formula, without the modulo. A second block fits two small trees to see where ``n``
starts, as the forecaster reports it.

```@example feat
parts = (:year, :quarter, :month, :weekofyear, :dayofweek, :dayofmonth, :dayofyear)
known = [2022, 1, 3, 11, 2, 15, 74]
ctx = FeatureContext(Float64[], Date(2022, 3, 15), 0, nothing)
out = zeros(length(parts))
featurevalues!(out, Calendar(parts...), ctx)
@assert out == known

fourier_hand(m, P, n) = [[sin(2π * k * n / m) for k in 1:P]; [cos(2π * k * n / m) for k in 1:P]]

# A time feature reads no history, so the context carries none.
function fourier_pkg(m, P, n)
    out = zeros(2P)
    featurevalues!(out, Fourier(m, P), FeatureContext(Float64[], date_at(n + 1), n, nothing))
    return out
end

@assert fourier_hand(7, 2, 10) ≈ fourier_pkg(7, 2, 10)
@assert fourier_hand(365.25, 3, 400) ≈ fourier_pkg(365.25, 3, 400)
@assert fourier_pkg(7, 2, 3) ≈ fourier_pkg(7, 2, 10)             # one period apart
v = fourier_pkg(7, 4, 8)
@assert v[7] ≈ v[8]                                              # cos_3 = cos_4
v = fourier_pkg(7, 6, 8)                                         # sin_1..6, then cos_1..6
@assert all(v[k] ≈ -v[7 - k] && v[6 + k] ≈ v[6 + 7 - k] for k in 1:3)
@assert all(abs(fourier_pkg(4, 2, n)[2]) < 1e-12 for n in 0:7)   # m = 4: sin_2 is 0

(calendar = NamedTuple(zip(parts, out)), fourier_names = outputnames(Fourier(7, 2)))
```

**Check it.** Where ``n`` starts, as the fitted forecaster reports it: `origin` is the
timestamp where ``n = 0``, and `step0` the ``n`` of a series' first transformed value.
`Difference(1)` drops the first row, so ``n = 0`` is the second timestamp. A history that
starts four days later has ``n = 4`` at its first row, and in a panel the series that starts
ten days later has ``n = 10``.

```@example feat
using MLJDecisionTreeInterface: DecisionTreeRegressor

model = DecisionTreeRegressor(max_depth = 2, rng = 1)
spec = Forecaster(model; features = FeatureSet(Lag(1), Fourier(7, 1)),
                  transform = Difference(1), freq = Day(1))
ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 1, 30))
y = [0.5i + sin(i^2) for i in 1:30]

fitted = fit(spec, (ds = ds, y = y))
@assert fitted.origin == Date(2022, 1, 2)
@assert only(fitted.series).step0 == 0
later = with_history(fitted, (ds = ds[5:end], y = y[5:end]))       # first row 5 January
@assert later.origin == Date(2022, 1, 2)
@assert only(later.series).step0 == 4

panel = (id = [fill("A", 30); fill("B", 20)],
         ds = [ds; collect(Date(2022, 1, 11):Day(1):Date(2022, 1, 30))],
         y = [y; [10 + 0.5i + sin(i^2) for i in 1:20]])
pfit = fit(Forecaster(model; features = FeatureSet(Lag(1), Fourier(7, 1)),
                      transform = Difference(1), freq = Day(1), id = :id), panel)
offsets = Dict(st.id => st.step0 for st in pfit.series)
@assert pfit.origin == Date(2022, 1, 2)
@assert offsets == Dict("A" => 0, "B" => 10)
(single_with_history = only(later.series).step0, panel = offsets)
```

## Covariates

A covariate is a column of the data that is not the target. Two features read it, and they
differ in which row they read.

`Exogenous(col)` reads the covariate of the row being predicted, ``x_t``. Use it only when
``x_t`` is known in advance (a planned promotion, a price you set, a holiday).
`forecast` takes it from the `future` table you pass; `backtest` takes it from the
realised held-out rows, so its scores are ex-post and optimistic for a covariate you would not
know at the forecast origin ([ex-ante and ex-post](evaluation.md#Ex-ante-and-ex-post)).
`Exogenous` refuses `missing` and infinite values and passes `NaN` to the model.

`ExogenousLag(col, k)` reads the covariate ``k`` steps before the row, as `Lag(k)` reads the
target:

```math
\text{value at row } t = x_{t-k}, \qquad k \ge 1.
```

It needs no `future`, because it reads nothing after the origin, so its backtest is ex-ante.

Under `Direct` the history stops at the origin ``T`` for every horizon, so one
`ExogenousLag(:price, k)` reads ``x_{T+1-k}`` at every ``h``. The target is row ``T+h``, so
the covariate lies ``(T+h) - (T+1-k) = h + k - 1`` steps before it: the delay is ``k`` only
at ``h = 1``. `ExogenousLag.(:price, 1:H)` gives the model, at horizon ``h``, the covariate
at the delays ``h`` to ``h + H - 1``. `Lag(k)` behaves the same way under `Direct`.

Under `Recursive`, step ``h`` would need ``x_{T+h-k}``, which is known only for ``h \le k``,
so the horizon may not exceed the smallest ``k`` of the set. `backtest` refuses a longer one
before it fits anything, and `forecast` before it makes any prediction. The recipe
[Forecast with a covariate you know only up to now](../howto/covariates.md#Forecast-with-a-covariate-you-know-only-up-to-now)
shows the calls.

**Check it.** `Exogenous` returns the row's own value. `ExogenousLag` needs the history of
the covariate, which the five-argument `FeatureContext` carries as `past`. The covariate is
``x_i = 100 + i``, so a value tells its index. The last part builds the context that
`Direct` passes at every horizon, the history up to ``T = 8``, and prints the delays that
follow at ``h = 1, \dots, 4``.

```@example feat
promo = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
t = 7
ctx = FeatureContext(z[1:t-1], date_at(t), t - 1, (promo = promo[t],))
out = zeros(1)
featurevalues!(out, Exogenous(:promo), ctx)
@assert out[1] == promo[t]

x = collect(101.0:110.0)                          # x_i = 100 + i
k = 3
# Training: the row t reads x_{t-k}.
ctx = FeatureContext(z[1:t-1], date_at(t), t - 1, nothing, (price = x[1:t-1],))
featurevalues!(out, ExogenousLag(:price, k), ctx)
@assert out[1] == x[t - k]

# The context Direct passes at every horizon: the history up to T = 8.
T = 8
function lag_value(k)
    ctx = FeatureContext(z[1:T], date_at(T + 1), T, nothing, (price = x[1:T],))
    featurevalues!(out, ExogenousLag(:price, k), ctx)
    return out[1]
end
index(k) = Int(lag_value(k) - 100)
@assert all(index(k) == T + 1 - k for k in 1:3)
delays(h) = [(T + h) - index(k) for k in 1:3]     # ExogenousLag.(:price, 1:3) at horizon h
@assert all(delays(h) == collect(h:(h + 2)) for h in 1:4)
@assert [(T + h) - index(3) for h in 1:4] == [h + 3 - 1 for h in 1:4]
[delays(h) for h in 1:4]
```

Under `Recursive` the limit is the smallest ``k``. The call below asks for three steps with
`ExogenousLag(:price, 2)`, and `backtest` refuses it before it fits a model.

```@example feat
price = [5 + sin(2π * i / 30) for i in 1:30]
limited = Forecaster(DecisionTreeRegressor(max_depth = 2, rng = 1);
                     features = FeatureSet(Lag(1), ExogenousLag(:price, 2)),
                     strategy = Recursive(), freq = Day(1))
text = try
    backtest(limited, (ds = ds, y = y, price = price); horizon = 3, initial = 20)
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end
@assert occursin("limits Recursive forecasts to 2 steps", text)
println(text)
```

`StaticCovariate(cols...)` is for a column that is constant within each series, such as a
store size or a region code (Lim et al. 2021 call these static inputs, against the
known-future and observed-only inputs above). Its value at every row is the constant ``c``
of the series, read from the history strictly before the row, so it needs a history of one
row. It needs no `future`. `fit`, `with_history` and the calibration of
`SplitConformal` refuse a column that is not constant within a series, and `backtest` checks
the rows each fold trains on. The package sees the column, not how the constant was
computed: a constant computed from the whole series, such as its mean, already contains
the future of every fold.

**Check it.** The value is the same at every row, in training and at the origin.

```@example feat
size_column = fill(4.5, 10)
for t in 2:10
    past = (size = size_column[1:t-1],)
    row_ctx = FeatureContext(z[1:t-1], date_at(t), t - 1, nothing, past)
    featurevalues!(out, StaticCovariate(:size), row_ctx)
    @assert out[1] == 4.5
end
origin_ctx = FeatureContext(z[1:9], date_at(10), 9, nothing, (size = size_column,))
featurevalues!(out, StaticCovariate(:size), origin_ctx)
@assert out[1] == 4.5
out[1]
```
