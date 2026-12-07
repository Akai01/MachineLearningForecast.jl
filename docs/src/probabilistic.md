# Probabilistic forecasts

This page shows how to get prediction intervals and predictive samples from
[`SplitConformal`](@ref) and [`ConformalSeasonalPool`](@ref), and how to score the result.
It marks our own choices as ours. The formulas of the methods, the limits and the scores are
on [the conformal page](methods/conformal.md). Every code block runs when the documentation
is built, and the output shown is what it prints; the sentences that quote an output are
checked by assertions that the page hides. The random draws of CSP can differ on other Julia
versions (see [The draws and the random generator](@ref)), so the assertions on them allow
for that. Sources are listed under [References](references.md).

The package gives intervals in two ways. [`SplitConformal`](@ref) puts intervals around any
model, and [`SeasonalConformal`](@ref) is its variant for an error scale that follows the
season; the next section covers both. Conformal Seasonal Pools (CSP; Manokhin 2026) train
nothing and draw around the seasonal naive forecast; the sections from
[A worked example](#A-worked-example) on cover CSP.

## Intervals for any model

Any model can be the base model of a [`Forecaster`](@ref). The recipes build on each other:
read them in order, or run the first block and the common case before the one you need. The
series is monthly with 240 rows, a yearly cycle and some noise (no randomness is involved in
building it); the model is a small decision tree. `msg` runs a call that is expected to be
refused and prints the message of the `ArgumentError` (`errmsg` returns it); `spec(c; kw...)`
is the forecaster below with `holdout = c`:

```@example sc
using MachineLearningForecast, Dates, Random, Statistics
using MLJDecisionTreeInterface: DecisionTreeRegressor

errmsg(f) = try f(); "(no error)" catch e
    e isa ArgumentError ? e.msg : rethrow()
end
msg(f) = println(errmsg(f))

t = collect(Date(2000, 1, 1):Month(1):Date(2019, 12, 1))
y = [50 + 10 * sin(2π * i / 12) + sin(i^2) for i in 1:240]
df = (ds = t, y = y)
model = DecisionTreeRegressor(max_depth = 4, rng = Random.Xoshiro(1))
features = FeatureSet(Lag(1), Lag(12))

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
plain_fcast = forecast(fit(Forecaster(model; features, freq = Month(1)), df), 12)
@assert plain_fcast.y_hat != fcast.y_hat # hide
@assert length(forecast_samples(fitted, 12).y_hat) == 12 * (60 - 12 + 1) # hide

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
number of errors the level needs. The rule makes the interval computable. It does not make
it accurate: with `K` close to `need(L)` the interval is at or near the sample minimum and
maximum. The coverage of one fit is random given its calibration set, with a standard
deviation that falls slowly with `K` (our computation for exchangeable errors, printed below
the table):

```@example sc
need(L) = cld(200, 100 - L) - 1

@assert all((cell(fit(spec(c), df), L, h) == "ok") == (c - h + 1 >= need(L)) for c in (20, 60, 120), h in (1, 12), L in (80, 95, 99)) # hide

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
maes = Float64[]
for c in (20, 60, 120)
    fc = Forecaster(model; features, freq = Month(1),
                    intervals = SplitConformal(holdout = c))
    bt = backtest(fc, df; horizon = 1, initial = 200, step = 1, metrics = (mae,))
    push!(maes, only(summarize(bt).mean))
    println("holdout = ", lpad(c, 3), "  mae = ", round(maes[end]; digits = 2))
end
plain = Forecaster(model; features, freq = Month(1))
r_plain = backtest(plain, df; horizon = 1, initial = 200, step = 1, metrics = (mae,))
mae_plain = only(summarize(r_plain).mean)
@assert length(r_plain.forecasts.y) == 40 # hide
@assert maximum(abs.(maes .- mae_plain)) < 0.15 * mae_plain # hide
println("no intervals   mae = ", round(mae_plain; digits = 2))
```

On this series the differences are small and within the noise of 40 one-step errors.

There is no default rule. Make `holdout` at least `need(L) + h - 1`. For a start, take 20
to 30 % of the series, but never fewer rows than that rule. The simulations behind this
advice (the point error and the interval score by share) and the cost of the calibration,
about `holdout^2 / 2` predict rows per series under `Recursive`, are in the docstring of
[`SplitConformal`](@ref). A trending series is not helped by any share: transform it first
(see [A target transform](@ref)).

### Several levels

`levels` takes any number of levels in (1, 100). The columns follow the order you give, a
level with a decimal part gets an underscore (`97.5` gives `lo_97_5`), and a fraction is
refused. If a level is refused, the message names it and the highest level that the errors
support:

```@example sc
f120 = Forecaster(model; features, freq = Month(1),
                  intervals = SplitConformal(holdout = 120))
keys(forecast(fit(f120, df), 12; levels = (50, 80, 95, 97.5)))
```

```@example sc
m_high = errmsg(() -> forecast(fitted, 12; levels = (80, 95, 99)))
m_fraction = errmsg(() -> forecast(fitted, 12; levels = 0.95))
@assert occursin("levels=(99,)", m_high) && occursin("up to 96.00", m_high) # hide
@assert occursin("percentage in (1, 100)", m_fraction) # hide
println(m_high)
println(m_fraction)
```

### Short and long horizons

A call of `h` steps uses the origins that have all `h` actuals, so a longer call uses fewer,
older errors at every step: the step-1 interval of `forecast(fitted, 12)` is not the one of
`forecast(fitted, 1)`.

```@example sc
short = forecast(fitted, 1; levels = (95,))
long = forecast(fitted, 12; levels = (95,))
@assert (short.lo_95[1], short.hi_95[1]) != (long.lo_95[1], long.hi_95[1]) # hide
(h1 = round.((short.lo_95[1], short.hi_95[1]); digits = 2),
 h12 = round.((long.lo_95[1], long.hi_95[1]); digits = 2))
```

The deepest horizon with intervals or samples is `holdout - 8` (9 errors at least). A plain
`forecast(fitted, h)` has no intervals and is never refused by this rule:

```@example sc
length(forecast(fitted, 60).y_hat)
```

```@example sc
m_53 = errmsg(() -> forecast(fitted, 53; levels = (80,)))
m_52 = errmsg(() -> forecast(fitted, 52; levels = (95,)))
@assert length(forecast(fitted, 52; levels = (80,)).y_hat) == 52 # hide
@assert occursin("at least 9", m_53) && m_52 != "(no error)" # hide
println(m_53)
println(m_52)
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
@assert all(errmsg(bad) != "(no error)" for (_, bad, _) in fixes) # hide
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

@assert a_aligned != a_ragged # hide
(aligned = round.(a_aligned; digits = 2), ragged = round.(a_ragged; digits = 2))
```

A series that ended long ago pulls the cutoff back for every series. Leave out the series
that ends earliest, or lower `holdout`; trimming the later series does not help. A series
with too few rows to be calibrated is refused by name; the call without it is the aligned
panel above:

```@example sc
with_short = (id = vcat(aligned.id, fill("D", 60)), ds = vcat(aligned.ds, t[181:240]),
              y = vcat(aligned.y, y[181:240]))
m_short = errmsg(() -> fit(pf, with_short))
@assert occursin("id=\"D\"", m_short) # hide
println(m_short)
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
m_deep = errmsg(() -> forecast(fitted_direct, 24; levels = (80,)))
@assert m_deep != "(no error)" && occursin("12", m_deep) # hide
println(m_deep)
```

`D` is the deepest call, and the head fits `D` models, one per step. A smaller `D` is a
cheaper fit with intervals for fewer steps. It does not change the interval of a step: the
width of step 1 depends on the call, because a call of `h` steps uses the `holdout - h + 1`
origins that have all `h` actuals, so a longer call uses fewer origins, as under
`Recursive` (see [Short and long horizons](@ref)). The block prints the step-1 width of the
95 % interval for calls of `h` steps, first at `h = 1` for the three `D`, then for
`Direct(12)` at `h = 1, 3, 12`:

```@example sc
width_1 = Dict{Tuple{Int,Int},Float64}()
for D in (1, 3, 12), h in (1, 3, 12)
    h <= D || continue
    fd = D == 12 ? fitted_direct : fit(spec(60; strategy = Direct(D)), df)
    out_d = forecast(fd, h; levels = (95,))
    @assert length(out_d.y_hat) == h && all(out_d.lo_95 .< out_d.y_hat .< out_d.hi_95) # hide
    width_1[(D, h)] = out_d.hi_95[1] - out_d.lo_95[1]
end
@assert width_1[(1, 1)] ≈ width_1[(3, 1)] ≈ width_1[(12, 1)] # hide
@assert width_1[(3, 3)] ≈ width_1[(12, 3)] # hide
@assert width_1[(12, 1)] < width_1[(12, 3)] < width_1[(12, 12)] # hide

(h1_for_D_1_3_12 = round.([width_1[(D, 1)] for D in (1, 3, 12)]; digits = 2),
 D12_for_h_1_3_12 = round.([width_1[(12, h)] for h in (1, 3, 12)]; digits = 2))
```

In our simulations the intervals under the two strategies covered alike (within 1 point) on
a short-memory series for trees and a correctly specified linear model; a linear model that
cannot represent the season covered better under `Direct` (0.935 against 0.903 at 12
steps). On a random walk a `Direct` head covered 0 to 7 points less at 12 steps. `fit`
under `Recursive` costs about `holdout^2 / 2` predict rows per series; under `Direct(D)`
about `holdout * D`, which is linear in `holdout`.

### A target transform

A tree does not extrapolate, so on a series with a trend its errors in the holdout are not
the errors of the forecast. The series of this section has no trend on purpose; this one
has. Without a transform the interval is wide and still misses. `Difference(1)` fixes it
here. The rows below are backtest folds, scored on the 95 % level:

```@example sc
yt = [50 + 0.5i + 10 * sin(2π * i / 12) + sin(i^2) for i in 1:240]
trend = (ds = t, y = yt)

scores_by = Dict{String,Vector{Float64}}()
for (name, fc) in (("no transform", spec(60)),
                   ("Difference(1)", spec(60; transform = Difference(1))))
    bt = backtest(fc, trend; horizon = 12, initial = 120, step = 12, levels = (95,),
                  metrics = (Coverage(95), IntervalWidth(95)))
    sm = summarize(bt)
    scores_by[name] = sm.mean
    println(rpad(name, 14), "coverage ", round(sm.mean[1]; digits = 2),
            "  width ", round(sm.mean[2]; digits = 1))
end
@assert scores_by["no transform"][1] < 0.7 && scores_by["Difference(1)"][1] > 0.85 # hide
@assert scores_by["no transform"][2] > 2 * scores_by["Difference(1)"][2] # hide
```

The intervals of a forecaster with a transform are on the original scale, and a panel
takes one transform per series. This block forecasts the series above, and then a panel of
two series made from it, with `Difference(1)`:

```@example sc
f_diff = spec(60; transform = Difference(1))
fc_diff = forecast(fit(f_diff, trend), 12; levels = (80, 95))
trend_panel = (id = repeat(["A", "B"], inner = 240), ds = repeat(t, 2),
               y = vcat(yt, yt .+ 10))
pd = Forecaster(model; features, freq = Month(1), id = :id, transform = Difference(1),
                intervals = SplitConformal(holdout = 60))
fc_panel = forecast(fit(pd, trend_panel), 12; levels = (95,))
@assert all(fc_diff.lo_95 .< fc_diff.lo_80 .< fc_diff.y_hat .< fc_diff.hi_80 .< fc_diff.hi_95) # hide
@assert fc_diff.lo_95[1] < fc_diff.y_hat[1] < fc_diff.hi_95[1] && abs(fc_diff.y_hat[1] - yt[end]) < 20 # hide
@assert length(fc_panel.y_hat) == 24 && all(fc_panel.lo_95 .< fc_panel.y_hat .< fc_panel.hi_95) # hide

(single = round.((fc_diff.lo_95[1], fc_diff.y_hat[1], fc_diff.hi_95[1]); digits = 1),
 panel_keys = keys(fc_panel), panel_rows = length(fc_panel.y_hat))
```

The coverage of a tree without a transform on a trend or a random walk, and with
`Difference(1)` or `LastScale(12)`, in our simulations, is in the "Limits" of the docstring
of [`SplitConformal`](@ref), with the level shift that the holdout does not follow. The lower
bound can fall below zero for positive data: the errors are added on the original scale, so
clamp at zero yourself if that matters.

### An error scale that follows the season

`SplitConformal` pools the errors of all seasons. If the series is noisy in one phase and
quiet in the others, every phase gets about the same width, and the coverage is uneven.
`SeasonalConformal(holdout = c, period = m)` divides each error by the mean absolute
seasonal difference of its phase. It multiplies the quantile back by the scale of the
forecast's phase ([the maths](methods/conformal.md#seasonal-conformal)). The head model, the
holdout and every call are those of `SplitConformal`.

It needs at least 20 seasonal differences in every phase, so `21 * period` rows before the
holdout. The monthly series of this page has 180 rows before a holdout of 60. For
`period = 12` it needs 252, so the fit is refused and the message names the fix:

```@example sc
f_month = Forecaster(model; features, freq = Month(1),
                     intervals = SeasonalConformal(holdout = 60, period = 12))
refusal = try fit(f_month, df); nothing catch e; e end
@assert refusal isa ArgumentError && occursin("has 180", refusal.msg) && occursin("252 rows before the holdout", refusal.msg) # hide
println(refusal.msg)
```

A daily series with a weekly season qualifies. It is quiet except on Thursday, where the
noise is six times larger. [The conformal page](methods/conformal.md#seasonal-conformal)
prints the 80 % widths of the next week for this series. Here both methods are backtested
on it, with the same model and holdout:

```@example sc
dd = collect(Date(2021, 1, 1):Day(1):Date(2022, 12, 31))
dy = [20 + 3 * sin(2π * i / 7) + (mod(i, 7) == 0 ? 3.0 : 0.5) * sin(i^2) for i in eachindex(dd)]
daily = (ds = dd, y = dy)
dmodel = DecisionTreeRegressor(max_depth = 4, rng = Random.Xoshiro(1))
dfeat = FeatureSet(Lag(1), Lag(7), Calendar(:dayofweek))
nothing
```

`SeasonalConformal` divides the errors by the scale of the weekday, the mean absolute
difference `y[t] - y[t - 7]` of the rows before the holdout that fall on that weekday. The
scales, from the formula of the conformal page:

```@example sc
T0 = length(dy) - 100
phase_scale(p) = mean(abs(dy[t] - dy[t - 7]) for t in 8:T0 if mod1(t, 7) == p)
scales = phase_scale.(1:7)
n_diff = count(t -> mod1(t, 7) == 2, 8:T0)
quiet = scales[1:6]
@assert dayname(dd[7]) == "Thursday" && argmax(scales) == 7 # hide
@assert scales[7] > 4 * maximum(quiet) # hide
@assert 1.05 < maximum(quiet) / minimum(quiet) < 1.25 # hide
@assert sort(sortperm(quiet)[1:2]) == [2, 3] && dayname.(dd[2:3]) == ["Saturday", "Sunday"] # hide

(weekday = dayname.(dd[1:7]), scale = round.(scales; digits = 2), differences = n_diff,
 quiet_max_over_min = round(maximum(quiet) / minimum(quiet); digits = 2))
```

Thursday's scale is several times that of the other days, which is what the method is for.
The six quiet days have the same noise, but their scales differ, because each is a mean of
only about 90 differences of a bounded noise; the last entry prints how much. Each backtest
fold below measures its own scales from its own rows, about 40 to 90 differences per weekday.

The backtest has many folds (each weekday has one point per fold), and the coverage by
weekday comes from `r.forecasts`:

```@example sc
function by_weekday(iv)
    fc = Forecaster(dmodel; features = dfeat, freq = Day(1), intervals = iv)
    r = backtest(fc, daily; horizon = 7, initial = 400, step = 7, levels = (80,),
                 metrics = (Coverage(80), IntervalWidth(80)))
    g = r.forecasts
    inside = g.lo_80 .<= g.y .<= g.hi_80
    by_day = [mean(inside[dayofweek.(g.ds) .== d]) for d in 1:7]
    sm = summarize(r).mean
    return (folds = length(unique(g.fold)), coverage_80 = round(sm[1]; digits = 2),
            width_80 = round(sm[2]; digits = 2),
            coverage_by_weekday = round.(by_day; digits = 2))
end
cov_split = by_weekday(SplitConformal(holdout = 100))
cov_seasonal = by_weekday(SeasonalConformal(holdout = 100, period = 7))
weekday_spread(c) = maximum(c.coverage_by_weekday) - minimum(c.coverage_by_weekday)
@assert cov_split.folds == cov_seasonal.folds == 47 # hide
@assert cov_split.coverage_by_weekday[4] < 0.5 && cov_seasonal.coverage_by_weekday[4] > 0.8 # hide
@assert all(cov_split.coverage_by_weekday[[1, 2, 3, 5, 6, 7]] .> 0.8) # hide
@assert weekday_spread(cov_seasonal) < weekday_spread(cov_split) # hide
@assert minimum(cov_seasonal.coverage_by_weekday) < 0.7 # hide
@assert abs(cov_split.coverage_80 - cov_seasonal.coverage_80) < 0.03 # hide
@assert 1.3 < cov_seasonal.width_80 / cov_split.width_80 < 1.5 # hide
@assert sort(sortperm(cov_seasonal.coverage_by_weekday)[1:2]) == [6, 7] # hide
(weekdays = dayname.(1:7), split = cov_split, seasonal = cov_seasonal)
```

`SplitConformal` covers Thursday far below 80 %, because its interval is as wide for the
loud day as for the quiet ones, and covers every other day above 80 %. `SeasonalConformal`
brings Thursday above 80 %, and the spread between the best and the worst weekday falls. The
price is width: the overall coverage is about the same for the two methods, and the mean
width of the seasonal intervals is about 40 % larger, because of Thursday. The coverage is
also not even: Saturday and Sunday, two of the quiet days, fall clearly short of 80 %. Each
weekday has 47 points here, so its coverage has a standard deviation of about 0.06. The
rest is the scales of the quiet days. They are estimates, and Saturday and Sunday have the
two smallest above although the noise is the same, so their intervals are too narrow. The
noise is bounded, so a few percent of width moves the share of errors inside the interval a
long way. A scale-based interval is to be judged over many series, not one; this is one
series and one model, and the limits below apply.

For `period = 1` the method is `SplitConformal`. It has no coverage guarantee either, and it
does not repair a drift in the seasonal differences or a model that is biased in one phase;
the limits are under
[What `SeasonalConformal` does not promise](@ref seasonal-limits).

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
m_future = errmsg(() -> forecast(fitted_x, 12; levels = (95,)))
@assert occursin("future", m_future) # hide
println(m_future)
```

### Samples

`forecast_samples` returns the error paths in long format: `h * K` rows per series. Sample `i`
is the point forecast plus the errors of calibration origin `i` (1 is the oldest) at every
step, so a sample is a path. There is no rng: the same call gives the same table.

```@example sc
paths = forecast_samples(fitted, 12)
@assert paths == forecast_samples(fitted, 12) && length(paths.y_hat) == 12 * 49 # hide
@assert extrema(paths.sample) == (1, 60 - 12 + 1) # hide

(keys(paths), length(paths.y_hat), extrema(paths.sample))
```

A sum over steps, such as a yearly total, comes from adding the steps of each path:

```@example sc
totals = [sum(paths.y_hat[paths.sample .== i]) for i in 1:maximum(paths.sample)]
total_95 = quantile(totals, [0.025, 0.975]; alpha = 0, beta = 0)

(point = round(sum(forecast(fitted, 12).y_hat); digits = 1),
 interval_95 = round.(total_95; digits = 1))
```

This is the least reliable use: the interval of a sum needs `K` well above `need(L)`. The
coverage of such sums in our simulations is in the docstring of [`SplitConformal`](@ref).
Use the paths, keep `K` high, and never add samples of different series by sample number: in
a panel whose series end at different times, origin `i` is not the same timestamp in every
series.

### `backtest` with sample scores

`backtest` scores the published forecast of every fold: `levels` adds the interval columns,
and the sample metrics are computed on the fold's error paths. Pass the level in `levels`
too: `Coverage(95)` alone does not check that the errors support it.

```@example sc
r = backtest(f, df; horizon = 12, initial = 120, step = 3, levels = (95,),
             metrics = (mae, crps, fair_crps, pinball_loss, Coverage(95),
                        IntervalWidth(95)))
s = summarize(r)
@assert s.mean[2] > s.mean[3] # hide
(metric = s.metric, mean = round.(s.mean; digits = 2))
```

`crps` on the `K` atoms is biased upward by a factor of about `(K + 1) / K`: compare
different `K` with `fair_crps`. Coverage by step comes from `r.forecasts`. Origins three
months apart overlap, so these shares are noisy, and 37 overlapping origins are too few
to tell a shortfall of a few points from noise:

```@example sc
rows = r.forecasts
@assert length(unique(rows.fold)) == 37 # hide
for step in (1, 6, 12)
    g = rows.step .== step
    inside = mean(rows.lo_95[g] .<= rows.y[g] .<= rows.hi_95[g])
    println("step ", lpad(step, 2), ": ", round(inside; digits = 2), " of ", count(g))
end
```

A level the errors cannot support is refused before any fold is fitted:

```@example sc
f40 = spec(40)
m_bt = errmsg(() -> backtest(f40, df; horizon = 12, initial = 140, step = 12,
                             levels = (95,), metrics = (Coverage(95),)))
@assert occursin("calibration errors", m_bt) # hide
println(m_bt)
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
when a model forecasts better than the seasonal naive one, and `SeasonalConformal` when the
error scale of that model follows the season (the section above). To compare them on your data, run
the same `backtest` for both and read the scores with `summarize`:

```@example sc
csp = ConformalSeasonalPool(12; freq = Month(1))
for (name, fc) in (("SplitConformal", f), ("ConformalSeasonalPool", csp))
    bt = backtest(fc, df; horizon = 12, initial = 120, step = 12, levels = (95,),
                  metrics = (crps, Coverage(95), IntervalWidth(95)))
    sm = summarize(bt)
    cells = string.(sm.metric, " ", round.(sm.mean; digits = 2))
    println(rpad(name, 22), join(cells, "  "))
end
```

### Reference: what each call does

| Call | With `SplitConformal` |
|---|---|
| `backtest(...)` | Every fold fits its own head on its own rows, so `y_hat` does not depend on `levels`. Levels, depth and row counts are checked before any fold is fitted. |
| `tune(...)` | Candidates are ranked by head forecasts; `best_fitted` is the calibrated head of the best. A candidate that `fit` would refuse is recorded as failed. |

The other calls are described in the sections above, and the refusal messages are shown in
[Each refusal and its fix](@ref); they are printed by the build, so they are the text the
package throws. The arguments, the refusals and the limits are also in the docstring of
[`SplitConformal`](@ref).

### What `SplitConformal` does not promise

The method has no coverage guarantee: coverage is about `L` when the calibration errors
and the error of the published forecast are exchangeable, and time series in general are not.
A trend, a level shift, a persistent series at long horizons and a season-dependent error
scale are the known failures, and none gives a warning at run time. Measure coverage by step
with `backtest`. [`SeasonalConformal`](@ref) addresses the last one and keeps the rest, with
no guarantee of its own. The literature's guarantee, why it does not carry over and the
limits are under [What the split conformal intervals do not guarantee](@ref sc-limits).

## A worked example

The sections from here on cover [`ConformalSeasonalPool`](@ref). They use one synthetic
monthly series, eight years long, with a yearly cycle, a trend and some noise (no randomness
is involved in building it), and an `errmsg` helper that returns the message of an
`ArgumentError`:

```@example pool
using MachineLearningForecast, Dates, Random, Statistics

errmsg(f) = try f(); "(no error)" catch e
    e isa ArgumentError ? e.msg : rethrow()
end

t = collect(Date(2012, 1, 1):Month(1):Date(2019, 12, 1))
y = [50 + 10 * sin(2π * i / 12) + 0.2i + sin(i^2) for i in 1:96]
df = (ds = t, y = y)
nothing
```

`ConformalSeasonalPool(12; freq=Month(1))` builds a [`Forecaster`](@ref) whose season is 12
steps long. `fit` trains nothing: it keeps each series' history. `forecast` with `levels`
adds the interval columns:

```@example pool
csp = ConformalSeasonalPool(12; freq = Month(1))
fitted = fit(csp, df)
fcast = forecast(fitted, 12; levels = (80, 95))

keys(fcast)
```

```@example pool
first3(x) = round.(x[1:3]; digits = 1)
@assert fcast.y_hat == y[85:96] # hide
@assert all(fcast.lo_95 .< fcast.lo_80 .< fcast.y_hat .< fcast.hi_80 .< fcast.hi_95) # hide
(ds = fcast.ds[1:3], lo_95 = first3(fcast.lo_95), y_hat = first3(fcast.y_hat),
 hi_95 = first3(fcast.hi_95))
```

`y_hat` is the seasonal naive forecast: each step repeats the value one season earlier. It
is not the median of the draws. The interval columns come from 100 draws per step, which
[`forecast_samples`](@ref) returns in long format, one row per step and draw. Reshaped to a
matrix with a row per step, they show how far the median of the draws lies from `y_hat`:

```@example pool
draws = forecast_samples(fitted, 12)
by_step = permutedims(reshape(draws.y_hat, 100, 12))
medians = vec(median(by_step; dims = 2))
@assert length(draws.y_hat) == 12 * 100 && draws.sample[1:3] == [1, 2, 3] # hide
@assert by_step[2, :] == draws.y_hat[101:200] # hide
@assert count(medians .!= fcast.y_hat) >= 4 # hide

(columns = keys(draws), rows = length(draws.y_hat), sample = draws.sample[1:3],
 median_minus_y_hat = round.(medians .- fcast.y_hat; digits = 1))
```

`backtest` scores forecasts of held-out windows. The metrics [`crps`](@ref),
[`Coverage`](@ref) and [`IntervalWidth`](@ref) are scored on the fold's draws, and
`levels` adds the interval columns to `forecasts`:

```@example pool
r = backtest(csp, df; horizon = 12, windows = 3, levels = (95,),
             metrics = (mae, crps, Coverage(95), IntervalWidth(95)))
s = summarize(r)
@assert length(r.forecasts.y) == 36 && s.metric == [:mae, :crps, :coverage_95, :interval_width_95] # hide

(keys(r.forecasts), s.metric, round.(s.mean; digits = 2), round.(s.std; digits = 2))
```

The three folds of 12 steps give 36 held-out values: far too few to judge coverage. They
only show how the calls fit together.

## How the method works

For one series, season length `m` and each step, CSP draws `samples` values (100 by default)
from a mixture of two pools: the seasonal pool, the past values at the same position in the
season with the recent ones more likely, and the residual pool, the seasonal differences of
the last `calibration` share of the series added to the seasonal naive forecast. The mixture
weight, the recency rate and the calibration share are the paper's defaults, and the choices
that are ours (the unit of `recency`, the quantile, the generator) are marked as ours. The
five steps and their formulas are under [Conformal Seasonal Pools](@ref csp-algorithm). The
intervals are read from the draws as described in [Levels and columns](@ref).

## Levels and columns

A level is a percentage in (1, 100): `levels=(80, 95)`. A fraction such as `0.95` is an
`ArgumentError` that names the fix, so it is never read as a 0.95 % interval. A single
number (`levels=95`) is allowed; repeating a level is an error.

```@example pool
m_fraction = errmsg(() -> forecast(fitted, 12; levels = 0.95))
m_twice = errmsg(() -> forecast(fitted, 12; levels = (95, 95)))
@assert occursin("percentage in (1, 100)", m_fraction) && occursin("0.95", m_fraction) # hide
@assert occursin("repeats a level", m_twice) # hide
@assert keys(forecast(fitted, 12; levels = 95)) == (:ds, :y_hat, :lo_95, :hi_95) # hide
println(m_fraction)
```

`forecast` and `backtest` add `lo_<L>` and `hi_<L>` after `y_hat`, in the order the levels
are given. A level with a decimal part uses an underscore, and a Float32 level counts as it
prints (`Float32(99.9)` is 99.9):

```@example pool
(keys(forecast(fitted, 3; levels = (95, 80))),
 keys(forecast(fitted, 3; levels = (99.5,))),
 keys(forecast(fitted, 3; levels = Float32(99.9))))
```

A level that would give the name of an existing column, for example a time column called
`lo_95`, is an error:

```@example pool
clash = (lo_95 = t, y = y)
clash_fit = fit(ConformalSeasonalPool(12; freq = Month(1), time = :lo_95), clash)
m_clash = errmsg(() -> forecast(clash_fit, 3; levels = 95))
@assert occursin("would overwrite a column", m_clash) # hide
nothing
```

The interval is the central one: the type 6 sample quantiles of the step's `B` draws at
`(100 - L) / 200` and `(100 + L) / 200`, which is our choice (the paper names none). The
rule, the positions for 100 draws and the level above which the interval is the smallest
and largest draw are under [Reading an interval from samples](@ref interval-quantile). For
a level of 99 with 100 draws the interval is the range of the draws:

```@example pool
f84 = fit(csp, (ds = t[1:84], y = y[1:84]))
fc99 = forecast(f84, 12; levels = 99)
d84 = forecast_samples(f84, 12)
step_draws = [d84.y_hat[(100 * (k - 1) + 1):(100 * k)] for k in 1:12]
@assert fc99.lo_99 == minimum.(step_draws) && fc99.hi_99 == maximum.(step_draws) # hide

(keys(fc99), fc99.lo_99 == minimum.(step_draws), fc99.hi_99 == maximum.(step_draws))
```

## The draws and the random generator

`ConformalSeasonalPool` and `PoolIntervals` take `rng=Random.Xoshiro(42)`. The seed 42 is
the paper's, but our draws are not the paper's random stream. The method copies the
generator when it is built, and again for every series at every call. So:

- repeated calls give the same draws, and the generator you passed in, or the method's
  own, is never advanced;
- the draws are reproducible on the same Julia version. For draws that also reproduce
  across versions, pass a `StableRNGs.StableRNG`;
- a series' draws do not depend on which other series are fitted with it, or on the order
  of the rows (shown under [Panels](#Panels)).

```@example pool
rng = Random.Xoshiro(7)
seeded = fit(ConformalSeasonalPool(12; freq = Month(1), rng), df)
before = copy(rng)
first_call = forecast_samples(seeded, 12).y_hat
@assert first_call == forecast_samples(seeded, 12).y_hat # hide
@assert rng == before # hide
@assert first_call != draws.y_hat # hide

(same_draws = first_call == forecast_samples(seeded, 12).y_hat,
 generator_advanced = rng != before)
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

```@example pool
seed_scores = map((1, 2, 3, 4, 5, 42)) do seed
    c = ConformalSeasonalPool(12; freq = Month(1), rng = Random.Xoshiro(seed))
    rs = backtest(c, df; horizon = 12, windows = 3, metrics = (Coverage(95),))
    round(only(summarize(rs).mean); digits = 3)
end
@assert all(0.5 .<= seed_scores .<= 1.0) # hide
@assert length(unique(seed_scores)) <= 4 # hide

(seeds = (1, 2, 3, 4, 5, 42), coverage_95 = seed_scores)
```

Horizons are drawn independently. The draws of step 1 and of step 2 with the same sample
number are not parts of one path, so the samples cannot give the distribution of a sum
over steps. The paper states the same limit (p. 12).

## Scores

The scores of sampled forecasts take the actuals `y` and a matrix `S` whose row `i` holds
the draws for `y[i]`; the formulas are under
[The scores of sampled forecasts](@ref sample-scores). The long table of
[`forecast_samples`](@ref) lists the draws of a step one after the other, so a matrix with a
row per step is a reshape and a transpose. Here the first 84 months are the training data
and the last 12 months are held out:

```@example pool
actual = y[85:96]
d = forecast_samples(f84, 12)
S = permutedims(reshape(d.y_hat, 100, 12))

scores = (crps = crps(actual, S), fair_crps = fair_crps(actual, S),
          pinball_loss = pinball_loss(actual, S),
          pinball_loss_3 = pinball_loss(actual, S; quantiles = (0.1, 0.5, 0.9)),
          coverage_95 = Coverage(95)(actual, S), width_95 = IntervalWidth(95)(actual, S))
@assert scores.fair_crps < scores.crps # hide
@assert 0 <= scores.coverage_95 <= 1 && scores.width_95 > 0 # hide
@assert scores.pinball_loss_3 ≈ mean(pinball_loss(actual, S; quantiles = (q,)) for q in (0.1, 0.5, 0.9)) # hide
map(x -> round(x; digits = 2), scores)
```

`quantiles` takes any levels in (0, 1): the default `0.1:0.1:0.9` are the paper's, and
`pinball_loss_3` is the mean of the three losses at 0.1, 0.5 and 0.9. Lower is better for
`crps`, `fair_crps` and `pinball_loss`; for `Coverage` and `IntervalWidth` the reading is
under [Coverage and width](methods/conformal.md#Coverage-and-width).

These are the numbers `backtest` computes. The `crps` above equals the one of the last fold
in `r.scores`, because that fold trains on the same 84 months and draws from the same copy
of the generator. A closure such as `(y, S) -> pinball_loss(y, S; quantiles = ...)` is a
point metric in `backtest`; to score other quantiles there, name the function and say that
it takes samples:

```@example pool
import MachineLearningForecast: metric_inputs, Samples

pinball_3(y, S) = pinball_loss(y, S; quantiles = (0.1, 0.5, 0.9))
metric_inputs(::typeof(pinball_3)) = Samples()

rq = backtest(csp, df; horizon = 12, windows = 3, metrics = (crps, pinball_3))
last_fold = rq.scores.fold .== maximum(rq.scores.fold)
@assert rq.scores.value[last_fold .& (rq.scores.metric .== :crps)] ≈ [scores.crps] # hide
(metric = summarize(rq).metric, mean = round.(summarize(rq).mean; digits = 2))
```

In `backtest`, each sample score is computed on a fold's draws, pooled over all series of
the fold. [`tune`](@ref) refuses these metrics. [`summarize`](@ref) reports the unweighted
mean of the per-fold values. For `Coverage` and `IntervalWidth` that is not the same as the
share or the mean over all rows of `forecasts` when folds have different numbers of rows, as
in a ragged panel (next section). The pooled form, for the single series of `r` above,
where each fold has 12 rows and both agree:

```@example pool
pooled = r.forecasts
inside = mean(pooled.lo_95 .<= pooled.y .<= pooled.hi_95)
@assert inside ≈ s.mean[3] && mean(pooled.hi_95 .- pooled.lo_95) ≈ s.mean[4] # hide

width = mean(pooled.hi_95 .- pooled.lo_95)
(share_inside = round(inside; digits = 3), mean_width = round(width; digits = 2))
```

## Panels

With `id`, every series has its own pools and its own centre; no model is shared (the
seasonal naive model has nothing to learn). Series may differ in length:

```@example pool
yb = y .+ 100
yc = [20 + 5 * cos(2π * i / 12) + 0.1i + cos(i^2) for i in 1:60]
panel = (id = vcat(fill("A", 96), fill("B", 96), fill("C", 60)),
         ds = vcat(t, t, t[1:60]), y = vcat(y, yb, yc))

cp = ConformalSeasonalPool(12; freq = Month(1), id = :id)
fp = fit(cp, panel)

out = forecast(fp, 12; levels = 95)
dp = forecast_samples(fp, 12)
@assert length(out.y_hat) == 36 && length(dp.y_hat) == 3600 # hide
@assert out.y_hat[1:12] == fcast.y_hat # hide

(forecast_columns = keys(out), forecast_rows = length(out.y_hat),
 samples_columns = keys(dp), samples_rows = length(dp.y_hat))
```

Series `B` is series `A` plus 100, and both have 96 values. They use the same random
numbers, so their draws differ by 100, sample by sample (up to rounding). Series `A`
also gets the draws it gets when fitted alone:

```@example pool
a = dp.y_hat[dp.id .== "A"]
b = dp.y_hat[dp.id .== "B"]
@assert b ≈ a .+ 100 && a == forecast_samples(fitted, 12).y_hat # hide

(b_is_a_plus_100 = b ≈ a .+ 100, a_equals_alone = a == forecast_samples(fitted, 12).y_hat)
```

This is the dependence described above. Do not sum `a` and `b` by sample number.

A panel `backtest` pools the sample scores over all series of a fold, as it does for an
unscaled point metric, so the series with large values dominate. With `initial` the folds
are cut on the global time grid. Series `C` ends 36 months before the others, so it has
fewer actuals in the folds. A series backtested alone with the same fold origins gets the
same draws as in the panel. If you need one score per series, coverage and width follow from
`forecasts`:

```@example pool
rp = backtest(cp, panel; horizon = 12, initial = 54, levels = 95,
              metrics = (Coverage(95), IntervalWidth(95)))
f = rp.forecasts
rows_per_fold = [count(==(k), f.fold) for k in unique(f.fold)]
alone = backtest(ConformalSeasonalPool(12; freq = Month(1)), (ds = t, y = y);
                 horizon = 12, initial = 54, levels = 95)
@assert rows_per_fold == [30, 24, 24] # hide
@assert alone.forecasts.lo_95 == f.lo_95[f.id .== "A"] # hide

share_in(g) = mean(f.lo_95[g] .<= f.y[g] .<= f.hi_95[g])
(rows_per_fold = rows_per_fold,
 coverage_by_series = [id => round(share_in(f.id .== id); digits = 2)
                       for id in ("A", "B", "C")])
```

The unweighted mean of the fold values that `summarize` reports differs from the pooled
values over all rows of `forecasts`, because the folds have different numbers of rows:

```@example pool
fold_mean = summarize(rp).mean
pooled_panel = (mean(f.lo_95 .<= f.y .<= f.hi_95), mean(f.hi_95 .- f.lo_95))
@assert abs(fold_mean[2] - pooled_panel[2]) > 0.1 # hide
@assert fold_mean[1] != pooled_panel[1] # hide

(summarize = round.(fold_mean; digits = 3), pooled = round.(pooled_panel; digits = 3))
```

## Settings

| Keyword | Default | Meaning |
|---|---|---|
| `period` | required | season length in steps of `freq`; 1 for none |
| `weight` | `AdaptiveWeight()` | the seasonal-pool weight; `FixedWeight(w)` is a constant, `FixedWeight(0.5)` is the paper's CSP-Fixed |
| `calibration` | 0.5 | the share of each series' end that forms the residual pool, in (0, 1] |
| `recency` | 0.01 | decay per step of the seasonal-pool weights; 0 weighs equally |
| `samples` | 100 | draws per series and step |
| `rng` | `Xoshiro(42)` | the generator, copied as described above |

`AdaptiveWeight` and `FixedWeight` are public but not exported. The defaults are the
paper's. The block builds the forecaster with each keyword changed in turn, on the series
above, and prints the width of the 95 % interval, averaged over the 12 steps:

```@example pool
using MachineLearningForecast: FixedWeight

mean_width(; kw...) = begin
    pool = ConformalSeasonalPool(12; freq = Month(1), kw...)
    fc = forecast(fit(pool, df), 12; levels = 95)
    mean(fc.hi_95 .- fc.lo_95)
end
variants = (default = (), only_residuals = (weight = FixedWeight(0.0),),
            fixed_half = (weight = FixedWeight(0.5),),
            only_season = (weight = FixedWeight(1.0),),
            equal_weights = (recency = 0.0,), fast_decay = (recency = 0.05,),
            short_calibration = (calibration = 0.25,), more_draws = (samples = 1000,))
widths_by_setting = map(kw -> mean_width(; kw...), variants)
@assert widths_by_setting.default == widths_by_setting.fixed_half # hide
@assert widths_by_setting.only_residuals < widths_by_setting.default # hide
@assert length(unique(values(widths_by_setting))) == length(variants) - 1 # hide

map(w -> round(w; digits = 1), widths_by_setting)
```

On a series with at least three values at each position in the season, the adaptive weight
is 0.5, so the default and `FixedWeight(0.5)` give the same draws, as the first and the third
entry show. They differ when a position has one or two values; the weight is then 0.3 for
the adaptive rule. With `FixedWeight(0.0)` the draws come from the residual pool alone, which
here is narrower than the default, because the series trends and the seasonal pool holds old,
lower values. With `FixedWeight(1.0)` they come from the seasonal pool alone.

**Choosing `period`.** It is the number of steps of `freq` in one cycle: 12 for monthly
data with a yearly cycle, 7 for daily data with a weekly cycle, 24 for hourly data with a
daily cycle, 52 for weekly data with a yearly cycle. `period = 1` means no seasonality: the
centre is the last value, the residual pool holds first differences, and the seasonal pool
is not used (`w = 0` with the default weight). A series needs at least `period + 1`
rows; with fewer, `fit` throws an `ArgumentError` that asks for at least `period + 1`
rows. A panel skips such a series with a warning, so it gets no forecast and no intervals.

```@example pool
days = collect(Date(2022, 1, 1):Day(1):Date(2022, 4, 30))
daily = (ds = days,
         y = [20 + 3 * sin(2π * i / 7) + 0.5 * sin(i^2) for i in eachindex(days)])
weekly = forecast(fit(ConformalSeasonalPool(7; freq = Day(1)), daily), 7; levels = 80)
flat = forecast(fit(ConformalSeasonalPool(1; freq = Day(1)), daily), 7; levels = 80)
short = errmsg(() -> fit(ConformalSeasonalPool(12; freq = Month(1)),
                         (ds = t[1:12], y = y[1:12])))
@assert weekly.y_hat == daily.y[(end - 6):end] && flat.y_hat == fill(daily.y[end], 7) # hide
@assert occursin("at least 13 rows", short) # hide

(period_7 = round.(weekly.y_hat[1:3]; digits = 1),
 period_1 = round.(flat.y_hat[1:3]; digits = 1))
```

A series also needs enough values for the residual pool: with the default share, the pool
holds `min(floor(T / 2), T - m)` differences (1 for `T = m + 1`, 8 for `T = 20` and
`m = 12`). If the share is so small that `floor(calibration * T)` is 0, the forecast is an
`ArgumentError` that names the step and the fix:

```@example pool
cs = ConformalSeasonalPool(12; freq = Month(1), calibration = 0.01)
empty_pool = errmsg(() -> forecast(fit(cs, df), 3; levels = 95))
@assert occursin("residual pool for step 1 is empty", empty_pool) # hide
@assert occursin("calibration=0.01", empty_pool) # hide
println(empty_pool)
```

A [`Forecaster`](@ref) built by hand accepts
[`PoolIntervals`](@ref MachineLearningForecast.PoolIntervals) only in the setup
`ConformalSeasonalPool` builds: a [`SeasonalNaive`](@ref) model, `FeatureSet(Lag(period))`,
`Recursive()` and no target transform. Other setups are refused with an error that names
what to change; for any other model use [`SplitConformal`](@ref).

```@example pool
using MachineLearningForecast: PoolIntervals

by_hand = Forecaster(SeasonalNaive(12); features = FeatureSet(Lag(12)), freq = Month(1),
                     intervals = PoolIntervals(12))
refused = errmsg(() -> Forecaster(SeasonalNaive(12); features = FeatureSet(Lag(12)),
                                  freq = Month(1), transform = Difference(1),
                                  intervals = PoolIntervals(12)))
@assert occursin("needs no target transform", refused) # hide

keys(forecast(fit(by_hand, df), 3; levels = 95))
```

## What is not promised

The method has no coverage guarantee: the finite-sample guarantee of split-conformal
calibration, which motivates its residual pool, needs exchangeable data, and the paper
reports coverage only as an empirical property of its benchmark. The intervals repeat with
the season and do not widen with the horizon, the residual pool is not scaled by the series,
and the draws are not paths. Measure coverage on your data with `Coverage(95)` in a
`backtest`. The full list of limits is under
[What Conformal Seasonal Pools do not promise](@ref csp-limits).
