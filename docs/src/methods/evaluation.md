# What the metrics and the backtest compute

A score means something only when it is computed on values the model did not see. To get
one you hold some rows back, forecast them from the rows before, and compare. This page
writes down what the package computes at each step: the error measures, the scaled measures
that let you compare series, the folds that `backtest` cuts, and the rules that turn many
errors into one number. The symbols are those of the [notation](index.md#Notation), with the
additions listed below. The
sources are Hyndman and Athanasopoulos (2021), called FPP3 below, and Hyndman and Koehler
(2006), both listed under [References](../references.md). The scores of interval forecasts
(`crps`, `fair_crps`, `pinball_loss`, `Coverage`, `IntervalWidth`) are not on this page; the
[conformal page](@ref sample-scores) writes them down.

Every metric compares the forecast with the actual on the original scale of the target: the
transform is undone before a metric sees the forecasts. A fold has an origin ``T``. The
transform, the features and the model are fitted on the rows up to ``T`` (a forecaster with
`SplitConformal` fits its model on the rows up to ``T - c`` only, see
[split conformal](@ref split-conformal-errors)), the forecaster forecasts the `horizon` rows
after it, and the scored points are the rows ``T+1, \dots, T+\text{horizon}`` for which an
actual exists. The error of step ``h`` is ``e_{T+h} = y_{T+h} - \hat
y_{T+h \mid T}``. In the formulas below, "mean" is the mean over the scored points. The page
adds these symbols:

- ``\text{horizon}``, the `horizon` of the backtest: the number of steps each fold
  forecasts. It is written out because ``H`` is the `max_horizon` of `Direct`, which must
  be at least as large.
- ``T_k`` and ``T_{\text{end}}``, the origin of fold ``k`` and the last row of the data.
- ``Q^{\text{abs}}_m`` and ``Q^{\text{sq}}_m``, the scales of the scaled errors, for the
  season length ``m`` of the naive method.
- ``\mathcal P_i`` and ``\text{score}_i``, the scored points and the score of series ``i``.

## The error measures

| Function | Formula | Notes |
|---|---|---|
| `mae` | ``\text{mean}\,\lvert e \rvert`` | the unit of the target |
| `rmse` | ``\sqrt{\text{mean}\,e^2}`` | the unit of the target; larger errors count more |
| `mape` | ``\text{mean}\,\lvert e / y \rvert`` | a fraction (0.1 is 10 %); `Inf` and a warning if any actual is 0 |
| `smape` | ``\text{mean}\,\dfrac{2\lvert e \rvert}{\lvert y \rvert + \lvert \hat y \rvert}`` | in ``[0, 2]``; a term with ``y = \hat y = 0`` is 0 |

The block takes four actuals and four forecasts, computes the four measures from the
formulas and compares them with the package. It also checks the two rules in the Notes column.

**Check it.**

```@example evalu
using MachineLearningForecast, Dates, Statistics, Logging
using MLJDecisionTreeInterface: DecisionTreeRegressor

quiet(f) = with_logger(f, NullLogger())          # only the returned value matters here

y    = [100.0, 80.0, 60.0, 120.0]
yhat = [90.0, 100.0, 66.0, 114.0]
e    = y .- yhat

by_hand = (mae   = sum(abs.(e)) / 4,
           rmse  = sqrt(sum(e .^ 2) / 4),
           mape  = sum(abs.(e ./ y)) / 4,
           smape = sum(2 .* abs.(e) ./ (abs.(y) .+ abs.(yhat))) / 4)
@assert by_hand.mae   ≈ mae(y, yhat)
@assert by_hand.rmse  ≈ rmse(y, yhat)
@assert by_hand.mape  ≈ mape(y, yhat)
@assert by_hand.smape ≈ smape(y, yhat)
@assert quiet(() -> mape([0.0, 5.0], [1.0, 5.0])) == Inf
@assert smape([0.0], [0.0]) == 0
map(x -> round(x; digits = 3), by_hand)
```

The first four assertions fail on the usual slips: a squared error without the root, a
percentage where a fraction is meant, a missing factor 2 in `smape`. The last two are the
rules of the table.

### Why `smape` is discouraged

`smape` is in the package because it is widely used, not because we recommend it. FPP3
says that its value can be negative and that Hyndman and Koehler (2006) recommend against
it. The package writes the formula with absolute values in the denominator, as a fraction
and not as FPP3's ``\text{mean}\,200 \lvert e \rvert / (y + \hat y)``, so it is never
negative. Two problems remain: the same absolute error scores differently depending on its
sign, and any forecast other than 0 for an actual of 0 scores the maximum.

```@example evalu
over  = smape([100.0], [150.0])       # 50 too high
under = smape([100.0], [50.0])        # 50 too low
@assert over < under                  # the same error, scored lower when too high
@assert smape([0.0], [0.001]) == smape([0.0], [1000.0]) == 2   # any miss of a 0 is the maximum
(too_high = round(over; digits = 2), too_low = round(under; digits = 2))
```

For comparing methods, use a scaled error (below). `mape` divides by the actual, so it is
undefined at 0 and large for small actuals.

## Scaled errors

A mean absolute error of 4 is large for a series that moves by 1 and small for one that moves
by 100. A scaled error divides the error by the error of a naive method on the data the
model was fitted on, so that 1 means "no better than the in-sample naive error" and the number does
not depend on the unit. FPP3 section 5.8 defines it, after Hyndman and Koehler (2006). For
a fold with origin ``T`` and a season length ``m``,

```math
Q^{\text{abs}}_m = \frac{1}{T-m} \sum_{t=m+1}^{T} \lvert y_t - y_{t-m} \rvert,
\qquad
Q^{\text{sq}}_m = \frac{1}{T-m} \sum_{t=m+1}^{T} (y_t - y_{t-m})^2,
```

```math
\text{MASE} = \frac{\text{MAE}}{Q^{\text{abs}}_m},
\qquad
\text{RMSSE} = \frac{\text{RMSE}}{\sqrt{Q^{\text{sq}}_m}}.
```

``Q^{\text{abs}}_m`` is the in-sample mean absolute error of the (seasonal) naive forecast
that repeats the value ``m`` rows earlier. The sums run over the fold's training rows
``y_1, \dots, y_T`` as they are in the data, not over the transformed target ``z``, and over
the whole window. Take ``m = 1`` for a series without a season, and the season length for one
with it (``m = 7`` for daily data with a weekly cycle, ``m = 12`` for monthly data with a
yearly one), which is what `Mase(7)` and `Rmsse(7)` are for. A value below 1 says the errors
are smaller than the (seasonal) naive method's errors in the window: one step back for
``m = 1``, ``m`` steps back for ``m > 1``. Forecasts several steps ahead make larger errors
than one-step ones, so compare a multi-step score with a naive baseline that you backtest at
the same horizon, not with 1. A training window that is
constant has a scale of 0, and the metric then returns `Inf` and a warning.

Here are six training values and two actuals with their forecasts. For ``m = 1`` the
changes are ``2, -3, 4, -2, 3``, so ``Q^{\text{abs}}_1 = 14/5`` and, from their squares
``4, 9, 16, 4, 9``, ``Q^{\text{sq}}_1 = 42/5``. For ``m = 2`` they are ``-1, 1, 2, 1``, so
``Q^{\text{abs}}_2 = 5/4`` and ``Q^{\text{sq}}_2 = 7/4``. The errors are ``2`` and ``-2``, so
MAE and RMSE are both 2, and for example ``\text{MASE} = 2 / (14/5)`` at ``m = 1`` and
``2 / (5/4)`` at ``m = 2``.

**Check it.** The block computes the two scales from the sums above, for ``m = 1`` and
``m = 2``, asserts the values worked out in the text, and compares `mase`, `rmsse` and
`Mase(2)` with them. The last assertion is the rule for a constant training window, whose
naive error is 0.

```@example evalu
y_train = [10.0, 12.0, 9.0, 13.0, 11.0, 14.0]
y_test  = [15.0, 12.0]
yhat_test = [13.0, 14.0]
T = length(y_train)

Q_abs(m) = sum(abs(y_train[t] - y_train[t - m]) for t in (m + 1):T) / (T - m)
Q_sq(m)  = sum((y_train[t] - y_train[t - m])^2 for t in (m + 1):T) / (T - m)

@assert (Q_abs(1), Q_sq(1)) == (14 / 5, 42 / 5)
@assert (Q_abs(2), Q_sq(2)) == (5 / 4, 7 / 4)
for m in (1, 2)
    @assert mase(y_test, yhat_test; y_train, m) ≈ mae(y_test, yhat_test) / Q_abs(m)
    @assert rmsse(y_test, yhat_test; y_train, m) ≈ rmse(y_test, yhat_test) / sqrt(Q_sq(m))
end
signed = sum(y_train[t] - y_train[t - 1] for t in 2:T) / (T - 1)       # the wrong scale
@assert signed == 4 / 5 && !(mase(y_test, yhat_test; y_train) ≈ mae(y_test, yhat_test) / signed)
@assert Mase(2)(y_test, yhat_test; y_train) == mase(y_test, yhat_test; y_train, m = 2)
@assert quiet(() -> mase(y_test, yhat_test; y_train = fill(5.0, 6))) == Inf
map(x -> round(x; digits = 2),
    (mase_1 = mase(y_test, yhat_test; y_train),
     mase_2 = mase(y_test, yhat_test; y_train, m = 2),
     rmsse_1 = rmsse(y_test, yhat_test; y_train)))
```

Each assertion fails for a different slip. Dividing by ``T`` instead of ``T-m`` changes
the scale; ignoring ``m`` makes the two values at ``m = 2`` equal those at ``m = 1``; a
signed change instead of an absolute one gives a scale of 4/5 here; the mean of the
absolute changes squared instead of the mean of the squares, or a missing root, breaks the
`rmsse` line; and a scale taken from the actuals instead of the training window moves every
number.

### Why scaled errors for a panel

On a panel the series have different scales, and a pooled `mae` or `rmse` is dominated by the
series with the largest values. `mape` removes the scale but not the zeros. A scaled error
puts every series in the same unit, "its own naive error", with a scale from its own
training window, so the scores of different series can be averaged and compared. This is the
reason that `backtest` scales per series (below) and does not pool a scaled metric.

The two scaled measures differ for series with many zeros. The absolute error is smallest
for the median of the data and the squared error for the mean, and a series that is zero
more often than not has median 0, so MAE-based measures, `mase` included, can favour a forecast
of zero. The M5 competition took a squared-error scaled measure for this reason
(Makridakis, Spiliotis and Assimakopoulos 2022). `rmsse` is that measure, with the scale
taken over the whole window where M5 starts it at the first non-zero value. The block uses
a series **Z**, which is zero on most days and counts on the others, forecasts the next 28
days with 0 and with the mean of the training days, and asserts that the two measures
order the forecasts differently.

```@example evalu
n = 128
Z = ifelse.(sin.((1:n) .^ 2) .> 0.6, ceil.(5 .* abs.(sin.(1:n))), 0.0)
z_train, z_test = Z[1:100], Z[101:end]
@assert count(iszero, z_train) > 50                         # zero is the median
zeros_fc, mean_fc = zeros(28), fill(mean(z_train), 28)

rounded(f, yh) = round(f(z_test, yh; y_train = z_train); digits = 2)
@assert mase(z_test, zeros_fc; y_train = z_train) < mase(z_test, mean_fc; y_train = z_train)
@assert rmsse(z_test, mean_fc; y_train = z_train) < rmsse(z_test, zeros_fc; y_train = z_train)
(zero_forecast = (mase = rounded(mase, zeros_fc), rmsse = rounded(rmsse, zeros_fc)),
 mean_forecast = (mase = rounded(mase, mean_fc), rmsse = rounded(rmsse, mean_fc)))
```

Neither is right for every purpose; which is the better forecast depends on the loss you
care about. On one series and one training window `rmsse` ranks methods as `rmse` does, because the
scale is one constant. It matters when you compare series, and when `summarize` averages
folds whose windows, and so whose scales, differ.

## The folds

`backtest` cuts the data into folds. For each fold it fits the forecaster again, on the rows
up to the fold's origin, forecasts `horizon` rows and scores them. You choose the cut with
one of two keywords. The data have ``T_{\text{end}}`` rows, and `step` is `horizon` unless
you say otherwise.

- `initial` trains the first fold on the first `initial` rows. Each fold moves the origin
  by `step` while a full horizon of actuals remains:

  ```math
  T_k = \text{initial} + (k-1)\,\text{step} \;\le\; T_{\text{end}} - \text{horizon}.
  ```

- `windows` holds out the last `windows` folds, the last one ending on the last row of the
  data. The first origin is ``T_{\text{end}} - \text{horizon} - (\text{windows} - 1)\,\text{step}``, and

  ```math
  T_k = T_{\text{end}} - \text{horizon} - (\text{windows} - k)\,\text{step}, \qquad k = 1, \dots, \text{windows}.
  ```

With ``T_{\text{end}} = 100``, ``\text{horizon} = 10`` and ``\text{step} = 25``, the two
schemes with two folds give different origins. `#` is the training data, `=` the scored rows
and `.` rows that no fold uses; one character is five rows.

```text
initial = 60                          windows = 2

fold 1  ############==......          fold 1  #############==.....
fold 2  #################==.          fold 2  ##################==
        |  |   |   |   |   |                  |  |   |   |   |   |
        1 20  40  60  80 100                  1 20  40  60  80 100
        origins 60, 85                        origins 65, 90
```

`initial` leaves the last five rows unused, because the next origin, 110, has no
full horizon. `windows` ends on the last row and lets the first origin move. Each fold is
fitted on its own rows only: the transform, the features, the weights, the model and, for
a scaled metric, the scale. The block below runs both schemes on a daily series of 100 rows, with
five metrics, and compares the origins with the two formulas.

**Check it.**

```@example evalu
T_end, horizon, step = 100, 10, 25
dates = Date(2022, 1, 1) .+ Day.(0:T_end - 1)
series = [10 + 2sin(2π * i / 7) + 0.1cos(i^2) for i in 1:T_end]
daily = (ds = dates, y = series)
spec = Forecaster(DecisionTreeRegressor(max_depth = 3, rng = 1);
                  features = FeatureSet(Lag(1), Lag(7)), freq = Day(1))

by_initial = backtest(spec, daily; horizon, initial = 60, step,
                      metrics = (mae, rmse, smape, Mase(7), Rmsse(7)))
by_windows = backtest(spec, daily; horizon, windows = 2, step,
                      metrics = (error = mae, scaled = Mase(7)))
nothing # hide
```

The origins are the rows that the dates of the `origin` column name. The block compares
them with the two formulas, and asserts that each fold forecasts exactly the `horizon`
rows after its origin and scores them against those rows.

```@example evalu
row_of(d) = Dates.value(d - dates[1]) + 1
origins(r) = [row_of(d) for d in unique(r.forecasts.origin)]

@assert origins(by_initial) == [60 + (k - 1) * step for k in 1:2]       # 60, 85
first_origin = T_end - horizon - (2 - 1) * step
@assert origins(by_windows) == [first_origin + (k - 1) * step for k in 1:2]   # 65, 90
@assert last(origins(by_initial)) + horizon < T_end  # initial leaves rows unused
@assert last(origins(by_windows)) + horizon == T_end # windows ends on the last row
for r in (by_initial, by_windows), (k, o) in enumerate(origins(r))
    rows = r.forecasts.fold .== k
    @assert r.forecasts.step[rows] == 1:horizon
    @assert r.forecasts.ds[rows] == dates[(o + 1):(o + horizon)]   # the rows after the origin
    @assert r.forecasts.y[rows] == series[(o + 1):(o + horizon)]  # scored against the actuals
end
(initial = origins(by_initial), windows = origins(by_windows),
 names = (unique(by_initial.scores.metric), unique(by_windows.scores.metric)))
```

The asserted origins would differ in an implementation with an off-by-one in the first
origin (61 and 86), one that starts `windows` from the `initial` grid (60 and 85 instead of
65 and 90), or one that drops the last fold that fits. The loop fails if a fold forecasts
other rows than the `horizon` rows after its origin. The names show that a metric is named by its
function, `mase_7` for `Mase(7)`, or by the key of a `NamedTuple`.

Each fold is also scored on its own rows and with its own scale. The next block recomputes
every fold's score from the fold's forecast rows, and the scale of `mase_7` and `rmsse_7`
from the series up to that fold's origin. A scale taken from the first fold's window, or
from the whole series, would not match in the second fold: the three scales differ.

```@example evalu
naive_abs(tr, m) = sum(abs(tr[t] - tr[t - m]) for t in (m + 1):length(tr)) / (length(tr) - m)
naive_sq(tr, m)  = sum((tr[t] - tr[t - m])^2 for t in (m + 1):length(tr)) / (length(tr) - m)
score_of(r, name, k) = only(r.scores.value[(r.scores.metric .== name) .& (r.scores.fold .== k)])

for (r, mae_name, mase_name) in ((by_initial, :mae, :mase_7), (by_windows, :error, :scaled))
    for (k, o) in enumerate(origins(r))
        rows = r.forecasts.fold .== k
        err = r.forecasts.y[rows] .- r.forecasts.y_hat[rows]
        @assert score_of(r, mae_name, k) ≈ mean(abs.(err))
        @assert score_of(r, mase_name, k) ≈ mean(abs.(err)) / naive_abs(series[1:o], 7)
        r === by_initial && @assert score_of(r, :rmse, k) ≈ sqrt(mean(err .^ 2))
        r === by_initial && @assert score_of(r, :rmsse_7, k) ≈
                                    sqrt(mean(err .^ 2) / naive_sq(series[1:o], 7))
    end
end
scales = [naive_abs(series[1:o], 7) for o in (60, 85, 100)]
@assert length(unique(scales)) == 3
round.(scales; digits = 3)
```

On a panel, `initial` counts distinct timestamps of the whole panel and cuts every series at
the same one. `windows` counts back from the end of each series, as the M competitions do
(``T_{\text{end}}`` is then the length of that series), so series that end on different dates are cut
on different dates and the `origin` of the fold's score is `missing`. The origin rule of the
[notation page](index.md#Two-rules-about-the-past) then holds for each series, not for the
panel: one global model also trains on rows of other series from after a series' cut, a
known pitfall of global models. `initial` does not have it, so use it when you need one global cut. A fold
leaves out a series that has no rows up to its origin, too few to train on, or no
actuals after it, so the set of scored series can change from fold to fold.

## From errors to one number

A fold gives one number per metric. The rules differ for the two kinds of metric.

- **Unscaled metrics** (`mae`, `rmse`, `mape`, `smape`) pool all the scored rows of the fold,
  of all series, and apply the formula once. On a panel the series with large values
  dominate.
- **Scaled metrics** (`mase`, `rmsse`, `Mase`, `Rmsse`) are computed per series, each with
  its own training window, and averaged over the series weighted by the number of scored points. For
  the series ``i``, ``\mathcal P_i`` is its set of scored points and ``\text{score}_i`` its score, then

```math
\text{fold score} = \frac{\sum_i \lvert \mathcal P_i \rvert \, \text{score}_i}{\sum_i \lvert \mathcal P_i \rvert}.
```

The scaling per series is Hyndman and Koehler's (2006). The weighting by scored points is
our choice. For `mase` it makes the fold score the mean over all scored points of
``\lvert e \rvert / Q^{\text{abs}}_m``, each divided by the scale of its own series, so a
point counts once whichever series it belongs to, and a series that is scored on 5 of the
10 steps counts half as much as one scored on all 10. An unweighted mean over series
would give a series of five points the weight of one of a hundred. It is also not the
dollar-weighted WRMSSE of M5: the weights here are counts of points, not sales. A series
with a constant training window has a scale of 0 and makes the fold score `Inf`.

`summarize` then reduces the fold scores of a metric to their unweighted mean and their
standard deviation, with a divisor of one less than the number of folds. With one fold the standard
deviation is `NaN`. The standard deviation describes how the score varies from origin to
origin. It is not a standard error of the mean. A standard error needs independent folds, and
these are not: the training windows share their rows, and when `step` is smaller than
`horizon` the scored rows overlap too. Dividing it by the square root of the number of
folds would claim more certainty than the folds hold.

**Check it.** The first part takes the two-fold run of the folds section and asserts the
mean and the standard deviation of `summarize` against the values of the fold scores. The
second part is a ragged panel of two series, `A` with 40 rows and `B` with 30 and a
larger scale, with `MeanScale()` as transform and one fold of horizon 10 cut at row 25.
`A` has actuals for all 10 steps and `B` for 5. The block rebuilds the scales of each series
from its own training window, as the formula says, scores each series on its scored points
and combines them with the weights ``\lvert \mathcal P_i \rvert``, for `Mase(1)` and for
`Rmsse(1)`.

```@example evalu
vals = by_initial.scores.value[by_initial.scores.metric .== :mae]
s = summarize(by_initial)
@assert s.mean[1] ≈ mean(vals)
@assert s.std[1] ≈ std(vals)                                  # divisor n - 1
@assert !(s.std[1] ≈ std(vals; corrected = false))
one_fold = backtest(spec, daily; horizon, initial = 90, metrics = (mae,))
@assert isnan(only(summarize(one_fold).std))                # one fold: no spread
```

```@example evalu
dates_of(n) = Date(2022, 1, 1) .+ Day.(0:n-1)
A = [10 + 2sin(2π * i / 7) + 0.5cos(i^2) for i in 1:40]
B = [50 + 8sin(2π * i / 7) + 3cos(i^2) + 0.4i for i in 1:30]
panel = (id = vcat(fill("A", 40), fill("B", 30)), ds = vcat(dates_of(40), dates_of(30)),
         y = vcat(A, B))
pspec = Forecaster(DecisionTreeRegressor(max_depth = 3, rng = 1);
                   features = FeatureSet(Lag(1), Lag(7)), freq = Day(1), id = :id,
                   transform = MeanScale())
pr = backtest(pspec, panel; horizon = 10, initial = 25, metrics = (mae, Mase(1), Rmsse(1)))
fold_score(name) = only(pr.scores.value[pr.scores.metric .== name])
fc = pr.forecasts
nothing # hide
```

```@example evalu
cut, series_of = 25, Dict("A" => A, "B" => B)
per_series = map(["A", "B"]) do id
    rows  = fc.id .== id
    err   = fc.y[rows] .- fc.y_hat[rows]
    train = series_of[id][1:cut]                              # the original target
    Q_abs = sum(abs(train[t] - train[t - 1]) for t in 2:cut) / (cut - 1)
    Q_sq  = sum((train[t] - train[t - 1])^2 for t in 2:cut) / (cut - 1)
    (id = id, points = count(rows), mae = mean(abs.(err)), mase = mean(abs.(err)) / Q_abs,
     rmsse = sqrt(mean(err .^ 2) / Q_sq))
end
combine(f) = sum(p.points * f(p) for p in per_series) / sum(p.points for p in per_series)
@assert [p.points for p in per_series] == [10, 5]
```

```@example evalu
@assert fold_score(:mase) ≈ combine(p -> p.mase)
@assert fold_score(:rmsse) ≈ combine(p -> p.rmsse)
@assert !(fold_score(:mase) ≈ mean(p.mase for p in per_series))     # not the mean over series
@assert !(fold_score(:rmsse) ≈ mean(p.rmsse for p in per_series))
@assert fold_score(:mae) ≈ mean(abs.(fc.y .- fc.y_hat))             # unscaled: pooled rows
@assert !(fold_score(:mae) ≈ mean(p.mae for p in per_series))
(points = [p.points for p in per_series], mase = round.([p.mase for p in per_series]; digits = 2),
 weighted = round(combine(p -> p.mase); digits = 2),
 unweighted = round(mean(p.mase for p in per_series); digits = 2))
```

The weighted scores match and the plain mean of the two series' scores does not, for either
metric: `B` has five scored points and `A` ten. The `mae` line asserts the pooled rule: the fold's
`mae` is that of all fifteen rows, which is not the mean of the two series' `mae`. A scale
taken from the transformed target (`MeanScale()` divides by the level of the series) or
from the pooled training rows of both series would miss the weighted value. Last, the
same panel with `windows = 1` cuts each series at its own end:

```@example evalu
pw = backtest(pspec, panel; horizon = 10, windows = 1, metrics = (mae,))
cuts = Dict(id => row_of(o) for (id, o) in unique(zip(pw.forecasts.id, pw.forecasts.origin)))
@assert cuts == Dict("A" => 40 - 10, "B" => 30 - 10)         # each series' end minus the horizon
@assert all(ismissing, pw.scores.origin)                     # no single origin for the fold
sort(collect(cuts))
```

## Ex-ante and ex-post

A forecast is ex-ante when it uses only what is known at its origin, and ex-post when it
uses information that arrives later, such as the realised value of a covariate (FPP3,
section 7.6). In a `backtest` the features that read the target see only the rows up to the
fold's origin. `Exogenous` reads the covariate of the row being forecast, and a backtest
takes it from the realised held-out rows, so its scores are ex-post, optimistic for a
covariate you would have to forecast yourself. For a covariate known in advance (calendar
effects, a planned promotion, a price you set) the two agree. `ExogenousLag` reads the
covariate only up to the origin, so a backtest of it is ex-ante. A column shifted by at
least the horizon is known at every fold origin, so an `Exogenous` on it is ex-ante as well
([the covariate recipes](../howto/covariates.md#Shift-a-covariate-by-at-least-the-horizon)).
With several folds, a forecast of the covariate made at each origin cannot be held in the
one table that `backtest` reads: a held-out row of one fold is a training row of the later
folds, which read its realised value. The
[notation page](index.md#Two-rules-about-the-past) states this with the two rules about the
past, and the [strategies page](strategies.md) shows what each strategy feeds to its
models.
