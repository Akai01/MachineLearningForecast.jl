# What the strategies compute

A model that predicts one row can forecast many rows in two ways. It can use its own
forecasts as if they were observations and step forward, or you can train one model for each
distance you want to reach. These are the two strategies, [`Recursive`](@ref) and
[`Direct`](@ref). The symbols are those of the [notation](index.md#Notation), with the
additions below.

Everything happens on the transformed scale: the models learn ``z``, the target after the
[transform](transforms.md), and the forecasts ``\hat z`` are mapped back to ``y`` at the end.
As on the transforms page, ``z`` is indexed by the row of ``y``. A transform that drops
``d`` rows (`Difference`, `LogRatio`; see `dropped_rows`) leaves ``z_{d+1}, \dots, z_T``, and
``T`` is still the origin. Without a transform ``d = 0`` and ``z = y``. The page adds these
symbols:

- ``\varphi_t``, the vector of feature values of row ``t``, in the order of the feature set,
  computed as on the [features page](features.md). `Calendar`, `Fourier` and `Exogenous`
  read row ``t`` itself. The target-history features read the history of ``z`` before it,
  ``z_{d+1}, \dots, z_{t-1}``, and `ExogenousLag` reads the covariate before it.
- ``t_{\text{first}}``, the first usable row: the row that follows the ``d`` dropped rows
  and the `minhistory` rows the features need, so ``t_{\text{first}} = d + \text{minhistory} + 1``.
- ``f``, the model that the base learner fits to a set of pairs ``\mathcal D``. Under
  `Direct` the model of step ``h`` is ``f_h``.

The first block sets up what the checks below need. It defines a probe, an MLJ model that
learns nothing. It records the training pairs it is given, and when asked to predict it
returns one of the feature columns unchanged. What a probe forecasts is therefore exactly
what the strategy feeds the model. The data are the values ``z_i = i`` on twelve days of
January, and a covariate ``x_i = 100 + i``, so every value tells you its row.

```@example strat
using MachineLearningForecast, Dates
const MMI = MachineLearningForecast.MLJModelInterface

const SEEN = Any[]                       # the training pairs of every fit, in order
mutable struct Probe <: MMI.Deterministic
    col::Symbol
end
function MMI.fit(::Probe, verbosity, X, y)
    push!(SEEN, (X = map(copy, X), y = copy(y)))
    return (nothing, nothing, NamedTuple())
end
MMI.predict(m::Probe, fitresult, Xnew) = collect(Float64, getproperty(Xnew, m.col))
MMI.input_scitype(::Type{Probe}) = MMI.Table(MMI.Continuous)
MMI.target_scitype(::Type{Probe}) = AbstractVector{MMI.Continuous}

T = 12
z = collect(1.0:T)
x = 100 .+ z
data = (ds = Date(2022, 1, 1) .+ Day.(0:T-1), y = z, price = x)

function refusal(f)
    try f(); return "(no error)" catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
end
nothing # hide
```

## Training pairs

`Recursive` trains one model on every usable row. The pair of row ``t`` holds the features of
that row and its target:

```math
\mathcal D = \bigl\{ (\varphi_t,\; z_t) : t = t_{\text{first}}, \dots, T \bigr\}.
```

There are ``T - t_{\text{first}} + 1`` pairs. A target-history feature of row ``t`` ends at
``z_{t-1}``, so the model learns to predict one step beyond the history it sees.

For a feature set `Lag(2)` and `Calendar(:dayofyear)` and no transform we have
``t_{\text{first}} = 3``. The calendar value of row ``t`` is ``t`` (the series starts on
1 January), and with ``z_i = i`` the target of row ``t`` is ``t``. The pair of row 3 is
therefore the lag value 1, the day 3 and the target 3.

**Check it.** The probe fits one model and keeps its pairs. The block writes the pairs from
the formula, ``(z_{t-2}, t; z_t)`` for ``t = 3, \dots, 12``, and compares. A second fit with
`Difference(1)` drops one row (``d = 1``), so the first pair is that of row 4.

```@example strat
function pairs_of(strategy; transform = NoTransform())
    empty!(SEEN)
    spec = Forecaster(Probe(:y_lag_2); features = FeatureSet(Lag(2), Calendar(:dayofyear)),
                      strategy = strategy, freq = Day(1), transform = transform)
    fit(spec, data)
    return copy(SEEN)
end

frame = only(pairs_of(Recursive()))
t = 3:T
@assert frame.X.y_lag_2 == z[t .- 2]
@assert frame.X.dayofyear == t
@assert frame.y == z[t]

dropped = only(pairs_of(Recursive(); transform = Difference(1)))
@assert dropped.X.dayofyear == 4:T                  # t_first = 1 + 2 + 1
(lag_2 = frame.X.y_lag_2[1:3], dayofyear = frame.X.dayofyear[1:3], target = frame.y[1:3])
```

## Forecasting step by step

A forecast from the origin ``T`` applies the model to a feature row for each step ``h = 1, 2,
\dots``. A `Recursive` forecast puts every forecast into the history, so the next step reads it:

```math
\hat z_{T+h} = f\bigl(\varphi(z_{d+1}, \dots, z_T, \hat z_{T+1}, \dots, \hat z_{T+h-1};\; T+h)\bigr),
```

and then ``\hat y = \text{untransform}(\hat z)``. At step 1 the features hold only observed
values, as in training. From step 2 on a lag reaches a forecast, and the model, which learnt
on observed values, reads a value it has produced itself. An error at step ``h`` becomes an
input at step ``h + 1``: this is the sense in which the errors of a `Recursive` forecast
accumulate. `Direct` does not do this: its history stays at ``z_{d+1}, \dots, z_T`` for every
step, as the next section shows.

**Check it.** The probe returns `y_lag_3`, the value three rows before the row it predicts.
The recursion of the formula is a three-line loop on the history, and `forecast` must give
the same four numbers. After the three observed values ``z_{10}, z_{11}, z_{12}`` the
sequence starts again with the first forecast.

```@example strat
feats3 = FeatureSet(Lag(3), Calendar(:dayofyear))
served(strategy, col, h; feats = feats3) =
    forecast(fit(Forecaster(Probe(col); features = feats, strategy = strategy,
                            freq = Day(1)), data), h).y_hat

hist = copy(z)
for h in 1:4
    push!(hist, hist[end - 2])           # the model returns the lag 3 of the row it predicts
end
@assert served(Recursive(), :y_lag_3, 4) == hist[(T + 1):end]
hist[(T + 1):end]
```

## Direct: pairs and anchors

`Direct(H)` trains ``H`` models. Model ``h`` predicts the row ``h`` steps after the last row
of its history. The features of a row now come from two different rows. The columns that
describe the history before the row are `AtOrigin`: lags, differences, rolling statistics,
`EWM`, `ExogenousLag` and your own `TargetFeature`s. The columns that describe the row being
predicted are `AtTarget`: `Calendar`, `Fourier` and `Exogenous`. Write ``\varphi^{\text{hist}}``
for the first group and ``\varphi^{\text{row}}`` for the second. For the pair whose history
ends at row ``j - 1``,

```math
\mathcal D_h = \Bigl\{ \bigl(\varphi^{\text{hist}}(z_{d+1}, \dots, z_{j-1}),\;
\varphi^{\text{row}}_{j+h-1};\; z_{j+h-1}\bigr) : j = t_{\text{first}}, \dots, T - h + 1 \Bigr\},
\qquad h = 1, \dots, H.
```

The history features are those of row ``j`` and the target is ``h - 1`` rows later; the
calendar belongs to the target row. At forecast time the same split holds, now with the
history that ends at the origin:

```math
\hat z_{T+h} = f_h\bigl(\varphi^{\text{hist}}(z_{d+1}, \dots, z_T),\; \varphi^{\text{row}}_{T+h}\bigr),
\qquad h = 1, \dots, H.
```

The history features are those of row ``T + 1``, the first row after the origin, at every
step. In both the pair and the forecast, the last value of the history lies ``h`` rows
before the target, so the model of step ``h`` sees at serving the same gap as in training.
Taking the calendar from row ``j`` instead of row ``j + h - 1`` would train the model on a
date that is not the date of its target, and serve it a different one: a skew that damages
every step after the first. Model ``h`` has ``T - t_{\text{first}} - h + 2`` pairs, ``h - 1``
fewer than `Recursive`, and `Direct` fits ``H`` models where `Recursive` fits one. Forecasting
costs the same number of predictions: one per step. A series needs ``h`` usable rows (rows
from ``t_{\text{first}}`` on) to give model ``h`` a pair. On a panel, a series with fewer than
``H`` usable rows trains only the step models it has rows for, and `fit` warns; a single
series with fewer is refused.

**Check it.** The same data and features as in the first check, now with `Direct(3)`. For
model ``h`` the history ends at row ``j - 1`` and the pair's target is row ``j + h - 1``,
for ``j = 3, \dots, 12 - h + 1``. The block compares the three models with the formula, and
asserts that a target lies ``h + 1`` rows after the lag-2 value it is paired with (the gap
of ``h`` rows from the last history row ``j - 1``, plus one, because `Lag(2)` reads row
``j - 2``).

```@example strat
models = pairs_of(Direct(3))
@assert length(models) == 3
for (h, m) in enumerate(models)
    j = 3:(T - h + 1)
    @assert m.X.y_lag_2 == z[j .- 2]                 # history ends at row j - 1
    @assert m.X.dayofyear == j .+ (h - 1)            # the calendar of the target row
    @assert m.y == z[j .+ (h - 1)]
    @assert m.y .- m.X.y_lag_2 == fill(h + 1.0, length(j))
end
[(model = h, pairs = length(m.y), first_pair = (lag_2 = m.X.y_lag_2[1],
  dayofyear = m.X.dayofyear[1], target = m.y[1])) for (h, m) in enumerate(models)]
```

The second check goes through the whole path and asks what a `Direct` forecast actually feeds
its models. The probes return one column each, and the features are `Lag(3)`,
`ExogenousLag(:price, 2)` and `Calendar(:dayofyear)`, with ``T = 12`` and four steps. The
formula says three things.

- `Lag(3)` is ``z_{T+1-3} = z_{10}`` at every step: the history does not grow.
- `ExogenousLag(:price, 2)` is ``x_{T+1-2} = x_{11}`` at every step.
- The calendar is that of the target row: day ``T + h`` at step ``h``.

Each line fails for a different wrong implementation. A `Direct` that read the history up to
the target row would return ``z_{T+h-3}``, 11 at step 2, and one that fed its forecasts back
would return the sequence 10, 11, 12, 10 of the `Recursive` check; both differ from the
constant at step 2. A calendar taken from the feature row, ``T + 1``, would return day 13 at
every step.

**Check it.**

```@example strat
H = 4
feats = FeatureSet(Lag(3), ExogenousLag(:price, 2), Calendar(:dayofyear))
lag3  = served(Direct(H), :y_lag_3, H; feats)
price = served(Direct(H), :price_lag_2, H; feats)
day   = served(Direct(H), :dayofyear, H; feats)

@assert lag3 == fill(z[T + 1 - 3], H)
@assert lag3[2] != z[T + 2 - 3]                        # not the history up to the target row
@assert lag3 != served(Recursive(), :y_lag_3, H)       # nor fed back: 10, 11, 12, 10
@assert price == fill(x[T + 1 - 2], H)
@assert day == [T + h for h in 1:H]
(lag_3 = lag3, price_lag_2 = price, dayofyear = day)
```

## The `Lag` phase rule

Under `Direct` one `Lag(k)` reads ``z_{T+1-k}`` at every step, and the target of step ``h`` is
row ``T + h``. They are ``h + k - 1`` rows apart. In a series of period ``m`` the lagged value
sits at the same position in the season as the target when ``m`` divides that gap:

```math
h + k - 1 \equiv 0 \pmod m.
```

For ``k = m`` this is ``h \equiv 1 \pmod m``: `Lag(m)` is in phase at the first step, at
step ``m + 1`` and so on, and out of phase between. `Lag.(1:m)` repairs it. For every ``h``
exactly one ``k`` in ``1, \dots, m`` solves the congruence, namely ``k \equiv 1 - h \pmod m``,
so the set holds an in-phase lag at every step, and a model that learns which column to read
at each step can use it. Under `Recursive` the lag is always ``m`` rows from the target,
because it reads the history that includes the forecasts, so `Lag(m)` is in phase at every
step.

**Check it.** The series repeats 10, 20, 30, 40, so the true value at any row is known and a
lag is in phase exactly when it equals that value. One probe per lag ``k = 1, \dots, 4``
forecasts eight steps with `Direct(8)`. The block lists the steps at which each lag is in
phase and compares with the congruence. The last assertion runs `Lag(4)` under `Recursive`,
which is in phase at all eight steps.

```@example strat
m, Tp, Hp = 4, 24, 8
season(i) = 10.0 * mod1(i, m)
pdata = (ds = Date(2022, 1, 1) .+ Day.(0:Tp-1), y = season.(1:Tp))
lagged(k; strategy = Direct(Hp)) =
    forecast(fit(Forecaster(Probe(Symbol(:y_lag_, k)); features = FeatureSet(Lag(k)),
                            strategy = strategy, freq = Day(1)), pdata), Hp).y_hat

in_phase = Dict(k => [h for (h, v) in enumerate(lagged(k)) if v == season(Tp + h)] for k in 1:m)
rule(k) = [h for h in 1:Hp if mod(h + k - 1, m) == 0]
@assert all(in_phase[k] == rule(k) for k in 1:m)
@assert in_phase[m] == [h for h in 1:Hp if mod(h, m) == 1]
@assert all(count(k -> h in in_phase[k], 1:m) == 1 for h in 1:Hp)   # one lag per step
@assert lagged(m; strategy = Recursive()) == season.((Tp + 1):(Tp + Hp))
sort(collect(in_phase))
```

## Covariates under each strategy

The [features page](features.md#Covariates) defines `Exogenous` and `ExogenousLag` and
checks the context that `Direct` passes. Only the strategy side is new. `Exogenous` is read at
the target row under both strategies: `forecast` takes it from `future`, and `backtest` from
the realised held-out rows, so its scores are ex-post
([ex-ante and ex-post](evaluation.md#Ex-ante-and-ex-post)). `ExogenousLag(c, k)` is
`AtOrigin`: under `Direct` it is ``x_{T+1-k}`` at every step. Under `Recursive` step ``h``
would read ``x_{T+h-k}``, and only the values up to ``x_T`` are known:

```math
h \le \min_{\text{ExogenousLag}(c,\,k)} k .
```

`forecast` and `backtest` refuse a longer horizon before they fit or predict anything, and
the message offers the way out: `Direct`, a lag of at least ``h``, or `Exogenous` with the
values known in the future. `Direct(H)` refuses ``h > H``, because the model of step ``H + 1``
was never trained.

**Check it.** The first call asks for the limit itself, two steps with `ExogenousLag(:price,
2)`, which works and returns ``x_{T+h-2}``, that is ``x_{11}`` and ``x_{12}``. The next two
calls are refused, and the block shows the texts.

```@example strat
limited = fit(Forecaster(Probe(:price_lag_2);
                         features = FeatureSet(Lag(1), ExogenousLag(:price, 2)),
                         strategy = Recursive(), freq = Day(1)), data)
@assert forecast(limited, 2).y_hat == [x[T + 1 - 2], x[T + 2 - 2]]
too_far = refusal(() -> forecast(limited, 3))
@assert occursin("limits Recursive forecasts to 2 steps", too_far)

direct3 = fit(Forecaster(Probe(:y_lag_1); features = FeatureSet(Lag(1)),
                         strategy = Direct(3), freq = Day(1)), data)
too_long = refusal(() -> forecast(direct3, 4))
@assert occursin("Refit with Direct(4)", too_long)
println(too_far, "\n", too_long)
```

## Recursive or Direct

The two strategies trade bias against variance. The argument is the one in the literature
(Marcellino, Stock and Watson 2006; Ben Taieb et al. 2012, both under
[References](../references.md)).

- **`Recursive` fits one model, to the one-step loss.** It uses all its pairs for a single
  estimate, which keeps the variance low. But the one-step loss is not the loss at step
  ``h``. When the model cannot represent the one-step relation, its error at step ``h``
  is not what is best for step ``h``, and it is amplified by the feedback. This is bias.
- **`Direct` fits one model per step, to the loss at that step.** Each model is trained on the
  quantity it is asked for, and nothing is fed back. It is therefore more robust to a
  misspecified model and to non-stationarity such as unit roots (Chevillon 2007). But each
  model has its own estimation error: ``H`` estimates instead of one, each on fewer pairs, and
  the forecasts at neighbouring steps need not fit together (they may jump from one step to
  the next). This is variance.
- **In practice** neither wins everywhere. Marcellino, Stock and Watson (2006) compared
  iterated and direct autoregressions on a large set of US monthly macroeconomic series, and
  the iterated forecasts were usually more accurate than the direct ones, more so at longer
  horizons. `Recursive` is the default; compare the two on your own series.

| | `Recursive` | `Direct(H)` |
|---|---|---|
| models fitted | 1 | ``H`` |
| pairs of a model | ``T - t_{\text{first}} + 1`` | ``T - t_{\text{first}} - h + 2`` for model ``h`` |
| feedback of forecasts | yes | no |
| history at every step | grows with the forecasts | ends at the origin |
| longest horizon | any, unless a lagged covariate limits it | ``H`` |
| `Lag(m)` at step ``h`` | in phase | in phase when ``h \equiv 1 \pmod m`` |

To decide for your series, compare both with [`backtest`](@ref), or let [`tune`](@ref)
search over `strategy`. The block does the first on the monthly series of
[guide chapter 5](../guide/transforms.md) (a trend, a yearly season and pseudo-noise, 120 rows) with a
small tree and a seasonal difference. The scores and the number of folds are the build's
own; which strategy wins depends on the series and the features, and nothing here says it
will on yours.

```@example strat
using MLJDecisionTreeInterface: DecisionTreeRegressor

M(i) = 50 + 10sin(2π * i / 12) + 0.2i + sin(i^2)
monthly = (ds = collect(Date(2012, 1, 1):Month(1):Date(2021, 12, 1)), y = [M(i) for i in 1:120])

for (name, strategy) in (("Recursive", Recursive()), ("Direct(12)", Direct(12)))
    spec = Forecaster(DecisionTreeRegressor(max_depth = 4, rng = 1);
                      features = FeatureSet(Lag(1), Lag(12), Calendar(:month)),
                      strategy = strategy, freq = Month(1), transform = Difference(12))
    bt = backtest(spec, monthly; horizon = 12, initial = 72, step = 12, metrics = (mae,))
    s = summarize(bt)
    println(rpad(name, 11), "mae = ", round(only(s.mean); digits = 2), " over ", only(s.nfolds), " folds")
end
```

## How the training frame is built

The pairs above belong to one series. Training turns the pairs of all series into the table
that a model sees, in a fixed order. For each series the transform and the features give its
pairs. A `Direct` model of step ``h`` shifts them as above. `max_rows` then keeps the last
pairs of each series, the pairs of all series are stacked into one table, and the weights are
computed for the pairs that are kept. `Recursive` fits one model to this table, `Direct` one
for each step. The page adds these symbols:

- ``i = 1, \dots, I``, the series that have at least one pair in the model, and ``N_i``, the
  number of pairs of series ``i`` in the model, counted after the shift and the cap.
  ``N = \sum_i N_i`` is the size of the table. ``I`` and ``N_i`` can change with the step:
  under `Direct` a series with fewer than ``h`` usable rows has no pair in the model of
  step ``h`` and is not counted.
- ``\omega_k``, the weight of pair ``k``: the model minimises
  ``\sum_k \omega_k\, \text{loss}_k``, with ``\text{loss}_k`` the loss of the pair. It is
  the weight of the MLJ convention; without weights, ``\omega_k = 1``.
- ``a``, the age of a row: the number of steps of `freq` from the row to the last training
  row of its own series, so ``a = 0`` for the last row.

The weights need a model that takes them. The tree used elsewhere on this site declares no
weight support, so the examples use a weighted mean, the model of the
[updating recipes](../howto/updating.md#Choose-which-rows-the-models-learn-from), here also
keeping what it is given. The block sets up this model and a helper that returns the weights
that each model of a fit received. It reuses the twelve days of the first block.

```@example strat
using Statistics

const SEENW = Any[]                      # what every weighted fit received, in order
mutable struct WeightedMean <: MMI.Deterministic end
function MMI.fit(::WeightedMean, verbosity, X, y, w = ones(length(y)))
    push!(SEENW, (y = copy(y), w = copy(w)))
    return (sum(w .* y) / sum(w), nothing, NamedTuple())
end
MMI.predict(::WeightedMean, level, Xnew) = fill(level, MMI.nrows(Xnew))
MMI.input_scitype(::Type{WeightedMean}) = MMI.Table(MMI.Continuous)
MMI.target_scitype(::Type{WeightedMean}) = AbstractVector{MMI.Continuous}
MMI.supports_weights(::Type{WeightedMean}) = true

function received(; weights, table = data, strategy = Recursive(), max_rows = nothing,
                  id = nothing)
    empty!(SEENW)
    fit(Forecaster(WeightedMean(); features = FeatureSet(Lag(1)), strategy, freq = Day(1),
                   weights, max_rows, id), table)
    return copy(SEENW)
end
nothing # hide
```

### One global model on a panel

The features are computed within each series: a lag never reaches across a series boundary,
and the state of a transform is fitted for each series. Only then are the pairs stacked, the
series one after the other, and the model is fitted once to the table of ``N`` pairs. One
set of parameters learns from all the series. This is what you get from a global model and
what it costs.

- Short or noisy series borrow strength from the rest. This works when the series look
  alike once the transform has taken out their level and scale, which is what `MeanScale()`
  is for.
- The model is not given the series. The id is not a feature, so a per-series constant has
  to come in as a covariate ([`StaticCovariate`](@ref)).
- The loss is a sum over the pairs, so a series with ``N_i`` pairs counts ``N_i`` times
  as much as a series with one. Long series dominate, and the weights below can undo this.

**Check it.** Series `long` is the twelve days of the first block, with values ``1, \dots, 12``,
and series `short` has eight days with values ``101, \dots, 108``. The probe records the pairs
for `Lag(1)`. The formula says: the pairs of `long`, then those of `short`; the first pair of
`short` has the lag ``101``, its own first value, and not ``12``; with `MeanScale()` every series
is divided by its own mean.

```@example strat
long = z
short = 100.0 .+ (1:8)
two = (id = vcat(fill("long", 12), fill("short", 8)), ds = vcat(data.ds, data.ds[1:8]),
       y = vcat(long, short))

function pooled(transform)
    empty!(SEEN)
    fit(Forecaster(Probe(:y_lag_1); features = FeatureSet(Lag(1)), freq = Day(1),
                   id = :id, transform), two)
    return only(SEEN)
end

plain = pooled(NoTransform())
@assert plain.y == vcat(long[2:end], short[2:end])        # 11 pairs of long, then 7
@assert plain.X.y_lag_1[12] == short[1]                   # its first lag is its own
@assert plain.X.y_lag_1[12] != long[end]
@assert pooled(MeanScale()).y ≈ vcat(long[2:end] ./ mean(long), short[2:end] ./ mean(short))
(first_of_short = (lag_1 = plain.X.y_lag_1[12], target = plain.y[12]), pairs = length(plain.y))
```

A model that lagged the stacked series would give `short` the lag 12 and fail the second
assertion, and a mean taken over both series would fail the last.

### Weights

A weight changes how much a pair counts in the loss. It does not touch the features, the
transform, the history or the forecast rule; it only changes the model that is fitted. Three
specs build weights from the pairs.

**`Recency(τ)`** discounts old rows. A pair gets the weight of its target row, and the row
of age ``a`` has the raw weight

```math
\tilde\omega = 2^{-a/\tau},
\qquad
\omega_k = \frac{\tilde\omega_k}{\tfrac1N \sum_{l} \tilde\omega_l}.
```

The last row has the raw weight 1 and the row ``\tau`` steps before it has 1/2: ``\tau``
is a halflife in steps of `freq`. This is discounted least squares, the regression form of
simple exponential smoothing (Brown 1963). The second formula scales the weights to mean
1, so that a model's regularisation, which is measured in sums of weights, means what it
does without weights. The age counts from the own last row of each series: a series that
ended long ago still gives its last rows the full weight, and for a calendar clock you give the
weights in a column with `ColumnWeights`.

**`EqualPerSeries()`** gives each series of a panel the same total weight:

```math
\omega_k = \frac{N}{I\,N_i} \quad\text{for every pair } k \text{ of series } i,
\qquad
\sum_{k \in i} \omega_k = \frac{N}{I}.
```

The mean is 1 again, and a series of 300 pairs weighs as much as one of 40. It is the
inverse cluster-size weighting of clustered data when the cluster size is informative
(Williamson, Datta and Satten 2003). ``I`` and ``N_i`` are those of the model being fitted,
after the shift and the cap: under `Direct` they change with the step.

**`ColumnWeights(:w)`** takes the weight of each row from the data column, as given and
without rescaling. The column is yours, so the package cannot check what it was built from:
a weight that uses information from after its row leaks that information into the fit.

The updating recipes show how to choose the halflife and the cap with `tune` ([Follow a
change of level](../howto/updating.md#Follow-a-change-of-level)). The checks below are
about what the formulas say.

**Check it.** The first block takes `Recency(3)` on the twelve days. With `Lag(1)` there are
eleven pairs, with the ages ``10, \dots, 0``. It builds the raw weights from the formula, scales
them, and compares them with what the model received. Then it checks that two rows ``\tau``
steps apart differ by the factor 2, and that the scaling is done over the pairs that
`max_rows` keeps.

```@example strat
τ = 3
ages = (T - 2):-1:0                           # Lag(1): eleven pairs, ages 10 down to 0
raw = 2.0 .^ (-ages ./ τ)

w = only(received(weights = Recency(τ))).w
@assert length(w) == T - 1
@assert mean(w) ≈ 1
@assert w ≈ raw ./ mean(raw)
@assert all(w[(τ + 1):end] ./ w[1:(end - τ)] .≈ 2)    # τ rows older, half the weight

kept = (T - 1 - 4):(T - 1)                    # the last five pairs
w5 = only(received(weights = Recency(τ), max_rows = 5)).w
@assert length(w5) == 5 && mean(w5) ≈ 1
@assert w5 ≈ raw[kept] ./ mean(raw[kept])
@assert !(w5 ≈ w[kept])                       # not the weights of the full fit, cut
(oldest_three = round.(w[1:3]; digits = 3), last = round(w[end]; digits = 2))
```

A base of ``e`` instead of 2 gives a ratio of ``e`` and fails the formula and the factor 2;
an age counted from the first row instead of the last fails the formula; a missing
scaling fails the mean; and a scaling over all pairs before the cap fails the three
assertions after the cap.

Under `Direct` the weight of a pair is that of its target row, since the loss being weighted
is the loss on that observation. Within one model, the age of the target row and the age of
the feature row differ by ``h - 1`` for every pair. For `Recency` that is a common factor,
which the scaling to mean 1 removes, so the weights of a `Recency` model cannot show which of
the two rows is meant. What they do show is that the same row has the same weight in every
model, up to the factor of the scaling. `ColumnWeights` is not scaled and shows the rule in
full: if the weight of row ``t`` is ``t``, the weights of the model of step ``h`` are ``h+1,
\dots, 12`` in the example, the values at the target rows, and not ``2, \dots, 13 - h`` those
at the feature rows.

**Check it.** The `ColumnWeights` assertion is the one that tells the target row from the
feature row. The `Recency` lines below it are a consistency check of the factor.

```@example strat
with_w = merge(data, (w = z,))                      # the weight of row t is t
by_step = received(weights = ColumnWeights(:w), table = with_w, strategy = Direct(3))
for (h, got) in enumerate(by_step)
    @assert got.w == collect(Float64, (h + 1):T)    # the target rows
end

rec = received(weights = Recency(τ), strategy = Direct(3))
@assert all(mean(r.w) ≈ 1 for r in rec)
shared = 4:T                                        # the target rows of models 1 and 3
ratio = rec[1].w[shared .- 1] ./ rec[3].w[shared .- 3]
@assert all(ratio .≈ first(ratio))                  # same row, same weight up to a factor
(model_3 = by_step[3].w, factor_of_the_scaling = round(first(ratio); digits = 3))
```

On a panel `Recency` counts the age from the own last row of each series, and
`EqualPerSeries` needs the counts ``N_i`` of the model. The block uses `long` and `short`
again, which end on days 12 and 8 of the same calendar. Both last rows have age 0 and the
same weight, where a calendar clock would discount `short`. For `EqualPerSeries` it asserts the
formula under `Recursive` and under `Direct(3)`, where the counts are those after the shift,
and once more with `max_rows = 9`, which cuts `long` to 9 pairs.

```@example strat
rag = only(received(weights = Recency(τ), table = two, id = :id)).w
raw_long, raw_short = 2.0 .^ (-(10:-1:0) ./ τ), 2.0 .^ (-(6:-1:0) ./ τ)   # 11 pairs, 7 pairs
@assert rag ≈ vcat(raw_long, raw_short) ./ mean(vcat(raw_long, raw_short))
@assert rag[11] ≈ rag[end]                          # both end at age 0

for (h, strategy) in ((1, Recursive()), (3, Direct(3)))
    got = last(received(weights = EqualPerSeries(), table = two, strategy = strategy,
                        id = :id)).w
    N_i = [12, 8] .- h                              # pairs of long and short in the model of step h
    N = sum(N_i)
    @assert length(got) == N
    @assert got ≈ vcat(fill(N / (2 * N_i[1]), N_i[1]), fill(N / (2 * N_i[2]), N_i[2]))
    @assert mean(got) ≈ 1
    @assert sum(got[1:N_i[1]]) ≈ sum(got[(N_i[1] + 1):end]) ≈ N / 2    # equal totals
end

cap9 = only(received(weights = EqualPerSeries(), table = two, id = :id, max_rows = 9)).w
@assert cap9 ≈ vcat(fill(16 / (2 * 9), 9), fill(16 / (2 * 7), 7))   # N_i = 9 and 7
```

The formula of `EqualPerSeries` fails for a weight of ``1/N_i`` (the mean is not 1), for
counts taken before the shift (the `Direct(3)` pass) or before the cap (the last line), and
for weights in proportion to ``N_i``.

What the weights do to a fit can be read off with the weighted mean, whose forecast is the
weighted mean of the targets of the pairs. With equal weights it is the mean of the 18
pairs, which lies nearer the series that has more of them. With `EqualPerSeries` it is the
mean of the two series' means.

```@example strat
level(weights) = only(unique(forecast(fit(Forecaster(WeightedMean();
    features = FeatureSet(Lag(1)), freq = Day(1), id = :id, weights), two), 1).y_hat))

targets_long, targets_short = long[2:end], short[2:end]
@assert level(EqualWeights()) ≈ mean(vcat(targets_long, targets_short))
@assert level(EqualPerSeries()) ≈ mean([mean(targets_long), mean(targets_short)])
(equal_weights = round(level(EqualWeights()); digits = 2),
 equal_per_series = round(level(EqualPerSeries()); digits = 2))
```

### Keeping only the last rows

`max_rows` keeps the last `max_rows` pairs of each series, and all of them for a series that
has fewer. It is a hard window on the training pairs, applied after the features were built
from the whole history and, under `Direct`, after the shift, so every step model keeps the
pairs whose target is among the last `max_rows` rows of its series. Nothing else shrinks:
the transform state, the lags, the rolling windows and the step counter of `Fourier` still
describe the whole history, so the oldest kept pair has lags that reach before the kept rows.
The weights are computed for the kept pairs, as the first check showed.

**Check it.** The probe records the pairs of `Lag(2)` and the day of the year, on the twelve
days, with a cap of 5. The pairs of row ``t`` are those of ``t = 3, \dots, 12``, so the kept
ones are the targets ``z_8, \dots, z_{12}``, and their lags reach back to ``z_6``. Under
`Direct(3)` every step model keeps the same five targets, ``z_8, \dots, z_{12}``, with the
lag that belongs to its own history.

```@example strat
function capped(strategy, cap)
    empty!(SEEN)
    fit(Forecaster(Probe(:y_lag_2); features = FeatureSet(Lag(2), Calendar(:dayofyear)),
                   strategy, freq = Day(1), max_rows = cap), data)
    return copy(SEEN)
end

one_model = only(capped(Recursive(), 5))
@assert one_model.y == z[8:T]
@assert one_model.X.y_lag_2 == z[6:(T - 2)]         # the lags reach before the kept rows
@assert one_model.X.dayofyear == 8:T
for (h, model) in enumerate(capped(Direct(3), 5))
    @assert model.y == z[8:T]                       # the same targets in every model
    @assert model.X.y_lag_2 == z[(8:T) .- (h - 1) .- 2]
    @assert model.X.dayofyear == 8:T
end
@assert only(capped(Recursive(), 50)).y == z[3:T]   # a cap above the pairs changes nothing
(targets = one_model.y, lag_2 = one_model.X.y_lag_2)
```

A cut of the data before the features would leave three pairs instead of five, with
the lags of the first two rows missing, and a cut before the `Direct` shift would leave
fewer pairs in every model of a step after the first.
