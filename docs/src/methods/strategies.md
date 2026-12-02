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
therefore the lag 1, the day 3 and the target 3.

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
the realised held-out rows, so its scores are ex-post. `ExogenousLag(c, k)` is `AtOrigin`: under
`Direct` it is ``x_{T+1-k}`` at every step. Under `Recursive` step ``h`` would read
``x_{T+h-k}``, and only the values up to ``x_T`` are known:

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
- **In practice** neither wins in general. Marcellino, Stock and Watson (2006) compared
  iterated and direct autoregressions on a large set of US monthly macroeconomic series, and
  the iterated forecasts were often at least as accurate as the direct ones. `Recursive` is the default; compare the two on your own series.

| | `Recursive` | `Direct(H)` |
|---|---|---|
| models fitted | 1 | ``H`` |
| pairs of a model | ``T - t_{\text{first}} + 1`` | ``T - t_{\text{first}} - h + 2`` for model ``h`` |
| feedback of forecasts | yes | no |
| history at every step | grows with the forecasts | ends at the origin |
| longest horizon | any, unless a lagged covariate limits it | ``H`` |
| `Lag(m)` at step ``h`` | in phase | in phase when ``h \equiv 1 \pmod m`` |

To decide for your series, compare both with [`backtest`](@ref), or let [`tune`](@ref) search
over `strategy`. The block does the first on the monthly series **M** (a trend, a yearly season and
pseudo-noise, 120 rows) with a small tree and a seasonal difference. The scores and the
number of folds are the build's own; which strategy wins depends on the series and the
features, and nothing here says it will on yours.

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
