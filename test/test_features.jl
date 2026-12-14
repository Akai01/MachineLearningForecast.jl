module ContractFeatures

using Dates
using MachineLearningForecast: TargetFeature, TrainingSeries
import MachineLearningForecast: outputnames, minhistory, featurevalues!, inputcolumns,
    materialize!

"Written only against the contract: the sum of the last two values."
struct LagSum <: TargetFeature end
outputnames(::LagSum) = [:ysum]
minhistory(::LagSum) = 2
featurevalues!(out, ::LagSum, ctx) = (out[1] = ctx.y[end] + ctx.y[end - 1]; nothing)

"Written against the contract that featurevalues! and materialize! replaced."
struct OldStyle <: TargetFeature end
outputnames(::OldStyle) = [:old]
minhistory(::OldStyle) = 1
featurevalues(::OldStyle, y_hist, t_next, exog_row) = (y_hist[end],)
function materialize!(out, ::OldStyle, y, t, data)
    push!(out, :old => Vector{Union{Missing,Float64}}(y))
    return out
end

"Reports what its context holds: history length, step index and day."
struct Probe <: TargetFeature end
outputnames(::Probe) = [:n_hist, :step_idx, :day]
minhistory(::Probe) = 2
function featurevalues!(out, ::Probe, ctx)
    out[1] = length(ctx.y)
    out[2] = ctx.step
    out[3] = Dates.value(ctx.t - Date(2022, 1, 1))
    return nothing
end

"Reads the user column :x and doubles it."
struct NeedsX <: TargetFeature end
outputnames(::NeedsX) = [:x2]
minhistory(::NeedsX) = 0
inputcolumns(::NeedsX) = [:x]
featurevalues!(out, ::NeedsX, ctx) = (out[1] = 2.0 * ctx.exog[:x]; nothing)

"Declares input columns and fails if a row is ever read."
struct NeverRead <: TargetFeature
    cols::Vector{Symbol}
end
outputnames(::NeverRead) = [:never]
minhistory(::NeverRead) = 0
inputcolumns(f::NeverRead) = f.cols
featurevalues!(out, ::NeverRead, ctx) = error("read a row")

"Has its own training columns, with `out` untyped as an extender writes it."
struct OwnColumns <: TargetFeature end
outputnames(::OwnColumns) = [:own]
minhistory(::OwnColumns) = 0
featurevalues!(out, ::OwnColumns, ctx) = (out[1] = -1.0; nothing)
function materialize!(out, ::OwnColumns, s::TrainingSeries)
    push!(out, :own => Vector{Union{Missing,Float64}}(fill(7.0, length(s.y))))
    return out
end

"Reads :x and fails if it is ever handed a missing value."
struct SawMissing <: TargetFeature end
outputnames(::SawMissing) = [:x_x2]
minhistory(::SawMissing) = 0
inputcolumns(::SawMissing) = [:x]
function featurevalues!(out, ::SawMissing, ctx)
    ismissing(ctx.exog[:x]) && error("saw a missing input")
    out[1] = 2.0 * ctx.exog[:x]
    return nothing
end

end

show_probe(h) = h[end]

# At top level the module is a constant: a static call.
function featurevalues_allocs(f, ctx)
    buf = zeros(length(MachineLearningForecast.outputnames(f)))
    call() = MachineLearningForecast.featurevalues!(buf, f, ctx)
    call()
    return @allocated call()
end

# Same reason: a top-level function calls a constant module.
function materialize_allocs(f, ts)
    call() = MachineLearningForecast.materialize!(
        MachineLearningForecast.ColumnAccumulator(), f, ts)
    call()
    return @allocated call()
end

@testset "features" begin
    # A 10-point series with hand-computable feature values.
    y = Float64.([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
    t = collect(Date(2021, 3, 1):Day(1):Date(2021, 3, 10))
    df = (ds=t, y=y)

    @testset "constructor validation" begin
        @test_throws ArgumentError Lag(0)
        @test_throws "got Lag(0), which would leak the current or a future target. " *
                     "Use Lag(1) or a larger lag." Lag(0)
        @test_throws ArgumentError Lag(-3)
        @test_throws "got Lag(-3), which would leak" Lag(-3)
        @test_throws ArgumentError RollingMean(0)
        @test_throws "RollingMean window must be ≥ 1, got 0. Use e.g. RollingMean(7)." (
            RollingMean(0))
        @test_throws ArgumentError RollingMean(3; lag=0)   # lag=0 would leak
        @test_throws "RollingMean lag must be ≥ 1, got 0, which would include the " *
                     "current or a future target (leakage). Use lag=1, the default." (
            RollingMean(3; lag=0))
        @test_throws ArgumentError RollingStd(1)           # std needs window ≥ 2
        @test_throws "RollingStd window must be ≥ 2, got 1. Use e.g. RollingStd(7)." (
            RollingStd(1))
        @test_throws ArgumentError RollingMin(2; lag=-1)
        @test_throws "RollingMin lag must be ≥ 1, got -1" RollingMin(2; lag=-1)
        @test_throws ArgumentError Diff(0)
        @test_throws "Diff k must be ≥ 1, got 0. Use e.g. Diff(1) for the first " *
                     "difference." Diff(0)
        @test_throws ArgumentError Diff(1; lag=0)
        @test_throws "Diff lag must be ≥ 1, got 0, which would use the current or a " *
                     "future target (leakage). Use lag=1, the default." Diff(1; lag=0)
        @test_throws ArgumentError Fourier(0, 3)
        @test_throws "Fourier period must be > 0 (in freq steps), got 0." Fourier(0, 3)
        @test_throws ArgumentError Fourier(7, 0)
        @test_throws "Fourier order must be ≥ 1, got 0. Use e.g. Fourier(7, 2) for two " *
                     "harmonics." Fourier(7, 0)
        @test_throws "Use e.g. Fourier(365.25, 2)" Fourier(365.25, -1)
        @test_throws ArgumentError Calendar()
        @test_throws "Calendar needs at least one part, e.g. Calendar(:dayofweek)." (
            Calendar())
        @test_throws ArgumentError Calendar(:weekday)
        @test_throws "unknown Calendar part :weekday; valid parts are :dayofmonth" (
            Calendar(:weekday))
        @test_throws ArgumentError Exogenous()
        @test_throws "Exogenous needs at least one column, e.g. Exogenous(:promo)." (
            Exogenous())
        @test_throws ArgumentError CustomFeature(:f, identity, -1)
        @test_throws "CustomFeature minhistory must be ≥ 0, got -1. Pass the number of " *
                     "history values f needs, or 0 if it needs none." (
            CustomFeature(:f, identity, -1))
        # A Bool is an integer, but not a count or an order.
        for bad in (true, false)
            for T in (RollingMean, RollingStd, RollingMin, RollingMax)
                @test_throws "$T window must be a whole number, not the Bool $bad. Use " *
                             "e.g. $T(7)." T(bad)
                @test_throws "$T lag must be a whole number, not the Bool $bad. Use " *
                             "lag=1, the default." T(3; lag=bad)
            end
            @test_throws "Diff k must be a whole number, not the Bool $bad. Use e.g. " *
                         "Diff(1) for the first difference." Diff(bad)
            @test_throws "Diff lag must be a whole number, not the Bool $bad. Use " *
                         "lag=1, the default." Diff(1; lag=bad)
            @test_throws "Fourier order must be a whole number, not the Bool $bad. Use " *
                         "e.g. Fourier(7, 2) for two harmonics." Fourier(7, bad)
            @test_throws "Fourier period must be a number, not the Bool $bad. Use e.g. " *
                         "Fourier(7, 2) for weekly seasonality on daily data." (
                Fourier(bad, 2))
            @test_throws "CustomFeature minhistory must be a whole number, not the " *
                         "Bool $bad. Pass the number of history values f needs, e.g. " *
                         "1." CustomFeature(:f, identity, bad)
        end
        # Wrong argument types fail dispatch (current behaviour).
        for bad in (() -> RollingMean(2.5), () -> Diff(1.5), () -> Fourier(7, 1.5),
                    () -> CustomFeature(:f, mean, 1.5), () -> Calendar("month"),
                    () -> Exogenous("promo"))
            @test_throws MethodError bad()
        end
    end

    @testset "Lag needs a whole number, Fourier a positive period" begin
        for bad in (1.5, "a", missing, Inf)
            @test_throws ArgumentError Lag(bad)
            @test_throws "lag must be a whole number" Lag(bad)
        end
        @test_throws "got Lag(1.5). Use e.g. Lag(7)" Lag(1.5)
        # A Bool is an integer, but not a lag.
        for bad in (true, false)
            @test_throws "lag must be a whole number of steps, got Lag($bad). Use e.g. " *
                         "Lag(7)" Lag(bad)
        end
        @test Lag(7.0) == Lag(7)             # a whole float is still accepted
        @test_throws "lag must be ≥ 1" Lag(0)
        for bad in (-Inf, NaN)
            @test_throws ArgumentError Fourier(bad, 2)
            @test_throws "Fourier period must be > 0" Fourier(bad, 2)
        end
        @test_throws "Fourier(7, 2)" Fourier(-Inf, 2)
        @test Fourier(365.25, 3).period == 365.25
        # An infinite period gives sin 0 and cos 1, as in 0.1.0.
        @test Fourier(Inf, 2).period == Inf
        d30 = (ds=collect(Date(2022, 1, 1):Day(1):Date(2022, 1, 30)), y=Float64.(1:30))
        fs_inf = FeatureSet(Lag(1), Fourier(Inf, 1))
        echo = Forecaster(TestModels.EchoColumn(:fourier_Inf_cos_1); features=fs_inf,
                          freq=Day(1))
        @test forecast(fit(echo, d30), 3).y_hat == ones(3)
        for m in (EvoTreeRegressor(nrounds=5),
                  DecisionTreeRegressor(max_depth=2, rng=StableRNG(1)))
            f = fit(Forecaster(m; features=fs_inf, freq=Day(1)), d30)
            @test f.feature_names == [:y_lag_1, :fourier_Inf_sin_1, :fourier_Inf_cos_1]
            @test all(isfinite, forecast(f, 3).y_hat)
        end
    end

    @testset "equality (features are value objects)" begin
        @test Lag(7) == Lag(7)
        @test Lag(7) != Lag(6)
        @test Calendar(:month) == Calendar(:month)
        @test hash(Calendar(:month)) == hash(Calendar(:month))
        @test RollingMean(7) != RollingMax(7)
        @test FeatureSet(Lag(1), Calendar(:month)) == FeatureSet(Lag(1), Calendar(:month))
        @test FeatureSet(Lag(1)) != FeatureSet(Lag(2))
    end

    @testset "outputnames" begin
        @test MachineLearningForecast.outputnames(Lag(7)) == [:y_lag_7]
        @test MachineLearningForecast.outputnames(RollingMean(7)) == [:y_rollmean_7_lag_1]
        @test MachineLearningForecast.outputnames(RollingStd(28; lag=2)) ==
              [:y_rollstd_28_lag_2]
        @test MachineLearningForecast.outputnames(Diff(7)) == [:y_diff_7_lag_1]
        @test MachineLearningForecast.outputnames(Calendar(:dayofweek, :month)) ==
              [:dayofweek, :month]
        @test MachineLearningForecast.outputnames(Fourier(7, 2)) ==
              [:fourier_7_0_sin_1, :fourier_7_0_sin_2,
               :fourier_7_0_cos_1, :fourier_7_0_cos_2]
        @test MachineLearningForecast.outputnames(Exogenous(:promo, :price)) ==
              [:promo, :price]
        @test MachineLearningForecast.outputnames(CustomFeature(:hm, mean, 1)) == [:hm]
    end

    @testset "minhistory" begin
        @test MachineLearningForecast.minhistory(Lag(7)) == 7
        @test MachineLearningForecast.minhistory(RollingMean(7)) == 7  # window + lag - 1
        @test MachineLearningForecast.minhistory(RollingMean(7; lag=3)) == 9
        @test MachineLearningForecast.minhistory(Diff(7)) == 8         # k + lag
        @test MachineLearningForecast.minhistory(Calendar(:month)) == 0
        @test MachineLearningForecast.minhistory(Fourier(7, 2)) == 0
        @test MachineLearningForecast.minhistory(Exogenous(:promo)) == 0
        @test MachineLearningForecast.minhistory(CustomFeature(:hm, mean, 4)) == 4
        fs = FeatureSet(Lag(1), RollingMean(3; lag=2), Calendar(:month))
        @test MachineLearningForecast.minhistory(fs) == 4
    end

    materialize(f, yv=y, data=df) = (; columns(f, yv, t, data)...)

    @testset "Lag exact values" begin
        col = materialize(Lag(2)).y_lag_2
        @test all(ismissing, col[1:2])
        @test collect(skipmissing(col)) == y[1:8]
    end

    @testset "RollingMean exact values (hand-computed)" begin
        col = materialize(RollingMean(3)).y_rollmean_3_lag_1
        @test all(ismissing, col[1:3])
        # row 4 covers y[1:3], row 10 covers y[7:9]
        @test col[4] ≈ mean(y[1:3])
        @test col[5] ≈ mean(y[2:4])
        @test col[10] ≈ mean(y[7:9])
    end

    @testset "leakage: RollingMean(3) at row t excludes y[t]" begin
        # Make y[t] an outlier; the feature at t must not move.
        y2 = copy(y); y2[6] = 1e6
        for f in (RollingMean(3), Lag(1), RollingStd(3), RollingMin(3), RollingMax(3),
                  Diff(2), CustomFeature(:hm, mean, 1))
            name = only(MachineLearningForecast.outputnames(f))
            @test materialize(f)[name][6] == materialize(f, y2)[name][6]
        end
    end

    @testset "Fourier values repeat exactly every whole period" begin
        for (f, p) in ((Fourier(7, 3), 7), (Fourier(365.25, 2), 1461))
            v(n) = rowvalues(f, Float64[], 0, n)
            @test all(v(n) == v(n + 1000p) for n in 0:(p - 1))
            acc = columns(f, zeros(3p), 1:3p, (;))
            @test all(c[i] == c[i + 2p] for (_, c) in acc, i in 1:p)
        end
    end

    @testset "Fourier training columns equal the row values bit for bit" begin
        for f in (Fourier(7, 3), Fourier(365.25, 3), Fourier(2.5, 1), Fourier(Inf, 2),
                  Fourier(12, 2)), step0 in (0, 5, 1000)
            p = isfinite(f.period) ? ceil(Int, 3 * f.period) : 3
            for n in (p, 1000)
                acc = columns(f, zeros(n), 1:n, (;); step0)
                @test first.(acc) == MachineLearningForecast.outputnames(f)
                @test all(isequal(c[i], rowvalues(f, Float64[], 0, step0 + i - 1)[j])
                          for (j, (_, c)) in enumerate(acc), i in 1:n)
            end
        end
    end

    @testset "every feature: single-row value equals the batch value" begin
        n = 30
        yr = 10 .* randn(StableRNG(10), n)
        # Steps of 29h17m cross a year end and move every part.
        tr = [DateTime(2021, 12, 20, 22, 15) + (i - 1) * Minute(1757) for i in 1:n]
        promo, price = randn(StableRNG(11), n), Float64.(rand(StableRNG(12), 1:9, n))
        data = (ds=tr, y=yr, promo=promo, price=price)
        batch(f, yv; step0=0) = columns(f, yv, tr, merge(data, (y=yv,)); step0)
        row(f, yv, i, step) = rowvalues(f, yv[1:(i - 1)], tr[i], step,
                                        (promo=promo[i], price=price[i]))
        feats = [Lag(1), Lag(3), Lag(7),
                 RollingMean(3), RollingMean(4; lag=2), RollingStd(2),
                 RollingStd(5; lag=3), RollingMin(3), RollingMin(2; lag=4),
                 RollingMax(4), RollingMax(3; lag=2),
                 RollingMedian(3), RollingMedian(4; lag=2), RollingQuantile(5, 0.3),
                 RollingQuantile(3, 0.9; lag=3), EWM(0.3), EWM(0.05; lag=3), EWM(1; lag=2),
                 Diff(1), Diff(2; lag=3), Diff(5), Diff(1; lag=4),
                 Calendar(:year, :quarter, :month, :weekofyear, :dayofweek,
                          :dayofmonth, :dayofyear, :hour, :minute),
                 Fourier(7, 2), Fourier(365.25, 3), Fourier(2.5, 1),
                 Exogenous(:promo, :price),
                 CustomFeature(:hm, mean, 1), CustomFeature(:len, length, 0),
                 CustomFeature(:d2, h -> h[end] - h[end - 1], 2)]
        @testset "$(repr(f))" for f in feats
            acc = batch(f, yr)
            @test first.(acc) == MachineLearningForecast.outputnames(f)
            mh = MachineLearningForecast.minhistory(f)
            @test all(ismissing(c[i]) for (_, c) in acc, i in 1:mh)
            rows = (mh + 1):n
            single = [row(f, yr, i, i - 1) for i in rows]
            @test single == [[c[i] for (_, c) in acc] for i in rows]
            # A panel's shared origin shifts only Fourier's index.
            shifted = batch(f, yr; step0=5)
            @test [[c[i] for (_, c) in shifted] for i in rows] ==
                  [row(f, yr, i, i + 4) for i in rows]
            f isa Fourier || @test isequal(shifted, acc)
            MachineLearningForecast.anchor(f) isa MachineLearningForecast.AtOrigin ||
                continue
            # Leakage: rewriting y[t:end] must leave rows 1:t alone.
            @test all(1:n) do t
                y2 = copy(yr)
                y2[t:end] .= 1e6 .* (1:(n - t + 1))
                all(isequal(a[1:t], b[1:t]) for ((_, a), (_, b)) in zip(acc, batch(f, y2)))
            end
        end
    end

    @testset "rolling std/min/max and Diff exact values" begin
        @test materialize(RollingStd(3)).y_rollstd_3_lag_1[5] ≈ std(y[2:4])
        @test materialize(RollingMin(4)).y_rollmin_4_lag_1[6] == minimum(y[2:5])
        @test materialize(RollingMax(4; lag=2)).y_rollmax_4_lag_2[7] == maximum(y[2:5])
        col = materialize(Diff(3; lag=2)).y_diff_3_lag_2
        @test all(ismissing, col[1:5])
        @test col[6] == y[4] - y[1]
    end

    @testset "RollingMedian and RollingQuantile" begin
        M = MachineLearningForecast
        onames(f) = M.outputnames(f)
        @testset "names, minhistory, equality" begin
            @test onames(RollingMedian(3)) == [:y_rollmedian_3_lag_1]
            @test onames(RollingMedian(5; lag=2)) == [:y_rollmedian_5_lag_2]
            @test onames(RollingQuantile(4, 0.9)) == [:y_rollquantile_4_0_9_lag_1]
            @test onames(RollingQuantile(4, 0.05)) == [:y_rollquantile_4_0_05_lag_1]
            @test onames(RollingQuantile(4, 0)) == [:y_rollquantile_4_0_0_lag_1]
            @test onames(RollingQuantile(4, 1; lag=3)) == [:y_rollquantile_4_1_0_lag_3]
            @test onames(RollingQuantile(4, -0.0)) == [:y_rollquantile_4_0_0_lag_1]
            @test M.minhistory(RollingMedian(7)) == 7
            @test M.minhistory(RollingMedian(7; lag=3)) == 9
            @test M.minhistory(RollingQuantile(5, 0.5; lag=2)) == 6
            @test RollingMedian(3) == RollingMedian(3)
            @test RollingMedian(3) != RollingMedian(3; lag=2)
            @test RollingMedian(3) != RollingMean(3)
            @test RollingQuantile(3, 0.5) == RollingQuantile(3, 0.5)
            @test RollingQuantile(3, 0.5) != RollingQuantile(3, 0.6)
            @test RollingQuantile(3, 0.5) != RollingQuantile(4, 0.5)
            @test RollingQuantile(3, 0.5) != RollingQuantile(3, 0.5; lag=2)
            @test RollingQuantile(3, -0.0) == RollingQuantile(3, 0.0)
            @test hash(RollingQuantile(3, -0.0)) == hash(RollingQuantile(3, 0.0))
            @test hash(RollingQuantile(3, 0.5)) == hash(RollingQuantile(3, 0.5))
            @test RollingMedian(3) isa M.RollingFeature
            @test RollingQuantile(3, 0.5).q === 0.5
            @test RollingQuantile(3, 1).q === 1.0
            @test RollingQuantile(3, 1 // 2).q === 0.5
            @test RollingQuantile(3, 0).q === 0.0
            for f in (RollingMedian(3), RollingQuantile(3, 0.5))
                @test f isa TargetFeature
                @test M.anchor(f) isa M.AtOrigin
            end
            fs = FeatureSet(RollingQuantile(4, 0.1), RollingQuantile(4, 0.9))
            @test M.outputnames(fs) == [:y_rollquantile_4_0_1_lag_1,
                                        :y_rollquantile_4_0_9_lag_1]
            @test onames.(RollingQuantile.(28, [0.1, 0.9])) ==
                  [[:y_rollquantile_28_0_1_lag_1], [:y_rollquantile_28_0_9_lag_1]]
        end

        @testset "exact values (hand-computed)" begin
            col = materialize(RollingMedian(3)).y_rollmedian_3_lag_1
            @test all(ismissing, col[1:3])
            @test col[4] == 3        # median(3, 1, 4)
            @test col[5] == 1        # median(1, 4, 1)
            @test col[6] == 4        # median(4, 1, 5)
            @test col[10] == 5       # median(2, 6, 5) of y[7:9]
            @test materialize(RollingMedian(1)).y_rollmedian_1_lag_1[6] == y[5]
            # An even window averages the two middle values.
            @test materialize(RollingMedian(4)).y_rollmedian_4_lag_1[6] == 2.5
            @test materialize(RollingMedian(3; lag=2)).y_rollmedian_3_lag_2[6] ==
                  median(y[2:4])
            qrow(f, r) = only(last.(columns(f, y, t, df)))[r]
            @test qrow(RollingQuantile(4, 0.25), 6) ≈ 1.0   # of [1, 4, 1, 5]
            @test qrow(RollingQuantile(4, 0.9), 6) ≈ 4.7
            @test qrow(RollingQuantile(4, 0.5), 6) ≈ 2.5
            @test qrow(RollingQuantile(1, 0.3), 6) == y[5]
            @test qrow(RollingQuantile(3, 0.5; lag=2), 6) ≈ median(y[2:4])
            for r in 6:10
                @test qrow(RollingQuantile(4, 0), r) ==
                      only(last.(columns(RollingMin(4), y, t, df)))[r]
                @test qrow(RollingQuantile(4, 1), r) ==
                      only(last.(columns(RollingMax(4), y, t, df)))[r]
                @test isapprox(qrow(RollingQuantile(4, 0.5), r),
                               only(last.(columns(RollingMedian(4), y, t, df)))[r];
                               rtol=1e-14)
            end
            # Oracle: Statistics.quantile on random windows.
            rng = StableRNG(71)
            yr = 5 .* randn(rng, 60)
            tr = collect(Date(2021, 1, 1):Day(1):Date(2021, 3, 1))
            for (w, q, lag) in ((5, 0.3, 1), (7, 0.9, 2), (6, 0.05, 3), (9, 0.5, 1),
                                (2, 0.75, 1))
                f = RollingQuantile(w, q; lag)
                c = only(last.(columns(f, yr, tr, (ds=tr, y=yr))))
                @test all(isapprox(c[i], quantile(yr[(i - lag - w + 1):(i - lag)], q);
                                   rtol=1e-12) for i in (w + lag):60)
                @test all(ismissing, c[1:(w + lag - 1)])
            end
        end

        @testset "constructor errors" begin
            @test_throws ArgumentError RollingMedian(0)
            @test_throws "RollingMedian window must be ≥ 1, got 0. Use e.g. " *
                         "RollingMedian(7)." RollingMedian(0)
            @test_throws "RollingMedian lag must be ≥ 1, got 0, which would include " *
                         "the current or a future target (leakage). Use lag=1, the " *
                         "default." RollingMedian(3; lag=0)
            @test_throws "RollingQuantile window must be ≥ 1, got 0. Use e.g. " *
                         "RollingQuantile(28, 0.9)." RollingQuantile(0, 0.5)
            @test_throws "RollingQuantile lag must be ≥ 1, got 0, which would include " *
                         "the current or a future target (leakage). Use lag=1, the " *
                         "default." RollingQuantile(3, 0.5; lag=0)
            for bad in (true, false)
                @test_throws "RollingMedian window must be a whole number, not the " *
                             "Bool $bad. Use e.g. RollingMedian(7)." RollingMedian(bad)
                @test_throws "RollingMedian lag must be a whole number, not the Bool " *
                             "$bad. Use lag=1, the default." RollingMedian(3; lag=bad)
                @test_throws "RollingQuantile window must be a whole number, not the " *
                             "Bool $bad. Use e.g. RollingQuantile(28, 0.9)." (
                    RollingQuantile(bad, 0.5))
                @test_throws "RollingQuantile lag must be a whole number, not the " *
                             "Bool $bad. Use lag=1, the default." (
                    RollingQuantile(3, 0.5; lag=bad))
                @test_throws "RollingQuantile q must be a number, not the Bool $bad. " *
                             "Use e.g. RollingQuantile(28, 0.9)." RollingQuantile(3, bad)
            end
            for bad in (-0.1, 1.5, NaN, Inf, -Inf)
                @test_throws ArgumentError RollingQuantile(3, bad)
                @test_throws "RollingQuantile q must be in [0, 1], got $bad. Use e.g. " *
                             "RollingQuantile(28, 0.9)." RollingQuantile(3, bad)
            end
            for bad in (() -> RollingMedian(2.5), () -> RollingQuantile(2.5, 0.5),
                        () -> RollingQuantile(3, "0.5"))
                @test_throws MethodError bad()
            end
            # A typed keyword gives a TypeError, as in the family.
            @test_throws TypeError RollingMean(3; lag=1.5)
            @test_throws TypeError RollingMedian(3; lag=1.5)
            @test_throws TypeError RollingQuantile(3, 0.5; lag=1.5)
        end

        @testset "a NaN in the window propagates" begin
            yn = [1.0, 2.0, NaN, 4.0, 5.0, 6.0, 7.0, 8.0]
            for f in (RollingMedian(3), RollingQuantile(3, 0.5), RollingQuantile(3, 0.9),
                      RollingMean(3), RollingStd(3), RollingMin(3), RollingMax(3))
                # The window of row i ends at i - 1.
                @test isnan(only(rowvalues(f, yn[1:4], Date(2021, 3, 5))))
                @test isnan(only(rowvalues(f, yn[1:3], Date(2021, 3, 4))))
                @test isnan(only(rowvalues(f, yn[1:5], Date(2021, 3, 6))))
                @test isfinite(only(rowvalues(f, yn[1:6], Date(2021, 3, 7))))
                @test isfinite(only(rowvalues(f, yn[1:7], Date(2021, 3, 8))))
            end
            # Inf is not guarded: the median ignores a lone Inf.
            @test only(rowvalues(RollingMedian(3), [1.0, 2.0, Inf],
                                 Date(2021, 3, 4))) == 2.0
        end

        @testset "two models, single and panel, both strategies" begin
            n = 60
            ds = collect(Date(2022, 1, 1):Day(1):(Date(2022, 1, 1) + Day(n - 1)))
            yv = 20 .+ 3 .* sin.(2π .* (1:n) ./ 7) .+ randn(StableRNG(72), n)
            single = (ds=ds, y=yv)
            ids = repeat(["a", "b"]; inner=n)
            panel = (id=ids, ds=repeat(ds, 2),
                     y=[yv; 50 .+ 2 .* sin.(2π .* (1:n) ./ 7) .+ randn(StableRNG(73), n)])
            fs = FeatureSet(Lag(1), RollingMedian(5), RollingQuantile(7, 0.9; lag=2))
            makers = (() -> EvoTreeRegressor(nrounds=5),
                      () -> DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)))
            @testset "$(nameof(typeof(make()))), $strat, panel=$ispanel" for make in
                    makers, strat in (Recursive(), Direct(3)), ispanel in (false, true)
                fc = Forecaster(make(); features=fs, strategy=strat, freq=Day(1),
                                id=ispanel ? :id : nothing)
                data = ispanel ? panel : single
                f = fit(fc, data)
                @test f.feature_names == [:y_lag_1, :y_rollmedian_5_lag_1,
                                          :y_rollquantile_7_0_9_lag_2]
                out = forecast(f, 3)
                @test length(out.y_hat) == (ispanel ? 6 : 3)
                @test all(isfinite, out.y_hat)
                r = backtest(fc, data; horizon=3, initial=40, step=5, metrics=(mae,))
                @test all(isfinite, r.forecasts.y_hat)
            end
        end

        @testset "hot paths allocate a bounded amount" begin
            yh, tn = collect(1.0:10.0), Date(2021, 3, 11)
            ctx = M.FeatureContext(yh, tn, 10, nothing)
            for f in (RollingMedian(3), RollingQuantile(3, 0.5))
                @test featurevalues_allocs(f, ctx) ≤ 160
                Ctx = M.FeatureContext{Vector{Float64},Date,Nothing}
                @test Base.return_types(M.featurevalues!,
                                        (Vector{Float64}, typeof(f), Ctx)) == [Nothing]
            end
        end
    end

    @testset "EWM" begin
        M = MachineLearningForecast
        onames(f) = M.outputnames(f)

        @testset "names, minhistory, equality" begin
            @test onames(EWM(0.3)) == [:y_ewm_0_3_lag_1]
            @test onames(EWM(0.05; lag=2)) == [:y_ewm_0_05_lag_2]
            @test onames(EWM(1)) == [:y_ewm_1_0_lag_1]
            @test onames(EWM(1 // 2)) == [:y_ewm_0_5_lag_1]
            @test M.minhistory(EWM(0.3)) == 1
            @test M.minhistory(EWM(0.3; lag=4)) == 4
            @test EWM(0.3) == EWM(0.3)
            @test hash(EWM(0.3)) == hash(EWM(0.3))
            @test EWM(0.3) != EWM(0.4)
            @test EWM(0.3) != EWM(0.3; lag=2)
            @test EWM(0.3, 2) == EWM(0.3; lag=2)
            @test EWM(1).alpha === 1.0
            @test EWM(0.3) isa M.TargetFeature
            @test M.anchor(EWM(0.3)) isa M.AtOrigin
            fs = FeatureSet(EWM(0.1), EWM(0.5))
            @test onames(fs) == [:y_ewm_0_1_lag_1, :y_ewm_0_5_lag_1]
            @test onames.(EWM.([0.1, 0.5])) == [[:y_ewm_0_1_lag_1], [:y_ewm_0_5_lag_1]]
        end

        @testset "exact values (hand-computed, dyadic)" begin
            # The levels of y with alpha = 0.5; the feature at row i is level i-1.
            levels = [3, 2, 3, 2, 3.5, 6.25, 4.125, 5.0625, 5.03125]
            col = materialize(EWM(0.5)).y_ewm_0_5_lag_1
            @test ismissing(col[1])
            @test col[2:10] == levels
            col2 = materialize(EWM(0.5; lag=2)).y_ewm_0_5_lag_2
            @test all(ismissing, col2[1:2])
            @test col2[3:10] == levels[1:8]
            # One value of history is the first level.
            @test rowvalues(EWM(0.5), [7.0], Date(2021, 3, 2)) == [7.0]
            @test rowvalues(EWM(0.2; lag=2), [7.0, 9.0], Date(2021, 3, 3)) == [7.0]
            # alpha = 1 is the lag, exactly.
            for lag in 1:3
                e = only(last.(columns(EWM(1; lag), y, t, df)))
                l = only(last.(columns(Lag(lag), y, t, df)))
                @test isequal(e, l)
            end
        end

        @testset "closed form of the recursion" begin
            # l_J = sum_{i=0}^{J-2} a (1-a)^i y_{J-i} + (1-a)^(J-1) y_1.
            rng = StableRNG(91)
            for _ in 1:20
                a = 0.01 + 0.99 * rand(rng)
                J = rand(rng, 2:60)
                yr = 5 .* randn(rng, J + 3)
                want = sum(a * (1 - a)^i * yr[J - i] for i in 0:(J - 2)) +
                       (1 - a)^(J - 1) * yr[1]
                got = only(rowvalues(EWM(a), yr[1:J], Date(2021, 3, 1)))
                @test isapprox(got, want; rtol=1e-12)
            end
        end

        @testset "constructor errors" begin
            for bad in (0, 0.0, -0.1, 1.5, NaN, Inf, -Inf)
                @test_throws ArgumentError EWM(bad)
                @test_throws "EWM alpha must be in (0, 1], got $bad. Use e.g. EWM(0.3)." (
                    EWM(bad))
            end
            for bad in (true, false)
                @test_throws "EWM alpha must be a number, not the Bool $bad. Use e.g. " *
                             "EWM(0.3)." EWM(bad)
                @test_throws "EWM lag must be a whole number, not the Bool $bad. Use " *
                             "lag=1, the default." EWM(0.3; lag=bad)
            end
            @test_throws ArgumentError EWM(0.3; lag=0)
            @test_throws "EWM lag must be ≥ 1, got 0, which would include the current " *
                         "or a future target (leakage). Use lag=1, the default." (
                EWM(0.3; lag=0))
            @test_throws "EWM lag must be ≥ 1, got -2" EWM(0.3, -2)
            @test_throws MethodError EWM("0.3")
            @test_throws MethodError EWM(0.3, 1.5)
            # A typed keyword gives a TypeError, as in the family.
            @test_throws TypeError EWM(0.3; lag=1.5)
        end

        @testset "a NaN in the history gives NaN from then on" begin
            yn = [1.0, 2.0, NaN, 4.0, 5.0, 6.0, 7.0]
            for lag in (1, 2)
                f = EWM(0.4; lag)
                for i in (lag + 1):7
                    v = only(rowvalues(f, yn[1:(i - 1)], Date(2021, 3, 1) + Day(i)))
                    @test isnan(v) == (i - lag ≥ 3)
                end
            end
        end

        @testset "the batch path is an override and is linear" begin
            M2 = MachineLearningForecast
            gen = which(M2.materialize!, (M2.ColumnAccumulator, M2.Lag, M2.TrainingSeries))
            own = which(M2.materialize!, (M2.ColumnAccumulator, M2.EWM, M2.TrainingSeries))
            @test own != gen
            @test own.sig.parameters[3] === M2.EWM
            n = 1000
            yv, tv = cumsum(randn(StableRNG(92), n)), Date(2022, 1, 1) .+ Day.(0:(n - 1))
            ts = M2.TrainingSeries(yv, tv, (ds=tv, y=yv), 0)
            @test materialize_allocs(EWM(0.3), ts) < 12n
            # The override and the row function agree bit for bit.
            for f in (EWM(0.3), EWM(0.05; lag=3), EWM(1; lag=2))
                col = only(last.(columns(f, yv, tv, (ds=tv, y=yv))))
                mh = M2.minhistory(f)
                @test all(ismissing, col[1:mh])
                @test all(i -> col[i] == only(rowvalues(f, yv[1:(i - 1)], tv[i])),
                          (mh + 1):n)
            end
            # A series no longer than the lag has no value yet.
            short = columns(EWM(0.3; lag=3), yv[1:3], tv[1:3], (ds=tv[1:3], y=yv[1:3]))
            @test all(ismissing, only(last.(short)))
        end

        @testset "two models, single and panel, both strategies" begin
            n = 60
            ds = collect(Date(2022, 1, 1):Day(1):(Date(2022, 1, 1) + Day(n - 1)))
            yv = 20 .+ 3 .* sin.(2π .* (1:n) ./ 7) .+ randn(StableRNG(93), n)
            single = (ds=ds, y=yv)
            ids = repeat(["a", "b"]; inner=n)
            panel = (id=ids, ds=repeat(ds, 2),
                     y=[yv; 50 .+ 2 .* sin.(2π .* (1:n) ./ 7) .+ randn(StableRNG(94), n)])
            fs = FeatureSet(Lag(1), EWM(0.3), EWM(0.05; lag=2))
            makers = (() -> EvoTreeRegressor(nrounds=5),
                      () -> DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)))
            @testset "$(nameof(typeof(make()))), $strat, panel=$ispanel" for make in
                    makers, strat in (Recursive(), Direct(3)), ispanel in (false, true)
                fc = Forecaster(make(); features=fs, strategy=strat, freq=Day(1),
                                id=ispanel ? :id : nothing)
                data = ispanel ? panel : single
                f = fit(fc, data)
                @test f.feature_names == [:y_lag_1, :y_ewm_0_3_lag_1, :y_ewm_0_05_lag_2]
                out = forecast(f, 3)
                @test length(out.y_hat) == (ispanel ? 6 : 3)
                @test all(isfinite, out.y_hat)
                r = backtest(fc, data; horizon=3, initial=40, step=5, metrics=(mae,))
                @test all(isfinite, r.forecasts.y_hat)
            end
        end

        @testset "the row function allocates nothing and infers" begin
            ctx = M.FeatureContext(collect(1.0:10.0), Date(2021, 3, 11), 10, nothing)
            @test featurevalues_allocs(EWM(0.3), ctx) == 0
            Ctx = M.FeatureContext{Vector{Float64},Date,Nothing}
            @test Base.return_types(M.featurevalues!,
                                    (Vector{Float64}, EWM, Ctx)) == [Nothing]
        end
    end

    @testset "Calendar values" begin
        out = materialize(Calendar(:dayofweek, :month, :weekofyear))
        @test out.dayofweek[1] == Dates.dayofweek(Date(2021, 3, 1))
        @test all(out.month .== 3)
        @test out.weekofyear[1] == Dates.week(Date(2021, 3, 1))
    end

    @testset "Fourier values and index continuity" begin
        f = Fourier(7, 2)
        out = materialize(f)
        # training index is 0-based: row i has n = i-1
        @test out.fourier_7_0_sin_1[1] ≈ sin(0.0)
        @test out.fourier_7_0_sin_1[4] ≈ sin(2π * 3 / 7)
        @test out.fourier_7_0_cos_2[4] ≈ cos(2π * 2 * 3 / 7)
        # Same index at the boundary: no phase jump.
        vals = rowvalues(f, y, t[10], 9)
        @test vals ≈ [out[c][10] for c in MachineLearningForecast.outputnames(f)]
    end

    @testset "Exogenous materialization and errors" begin
        dfe = (ds=t, y=y, promo=collect(1:10) .% 2 .== 0)
        out = materialize(Exogenous(:promo), y, dfe)
        @test out.promo == Float64.(dfe.promo)
        @test_throws ArgumentError materialize(Exogenous(:absent), y, dfe)
        @test_throws "column :absent is not present in the training data. Available " *
                     "columns: ds, y, promo. Add column :absent to the data, or remove " *
                     "it from the Exogenous feature." (
            materialize(Exogenous(:absent), y, dfe))
        dfs = (ds=t, y=y, label=fill("a", 10))
        @test_throws ArgumentError materialize(Exogenous(:label), y, dfs)
        @test_throws "exogenous column :label has non-numeric value \"a\" (type String)" (
            materialize(Exogenous(:label), y, dfs))
        @test_throws "(type String). Exogenous columns must be numeric (Real or Bool). " *
                     "Encode categorical columns numerically first." (
            materialize(Exogenous(:label), y, dfs))
        @test_throws ArgumentError rowvalues(Exogenous(:promo), y, t[1], 0, (other=1.0,))
        @test_throws "`future` is missing exogenous column :promo required by Exogenous. " *
                     "Provide it for every forecast timestamp." (
            rowvalues(Exogenous(:promo), y, t[1], 0, (other=1.0,)))
        @test rowvalues(Exogenous(:promo), y, t[1], 0, (promo=true,)) == [1.0]
    end

    @testset "Exogenous rejects infinities but keeps NaN, large and Bool values" begin
        tail = "Infinite values turn into Inf or NaN in the model's arithmetic; " *
               "replace or clip them (NaN is allowed and is passed to the model " *
               "unchanged; some models, such as XGBoost-style learners, read it " *
               "as missing, others fail or mis-train)."
        for bad in (Inf, -Inf)
            promo = Float64.(1:10); promo[4] = bad
            @test_throws ArgumentError materialize(Exogenous(:promo), y,
                                                   (ds=t, y=y, promo=promo))
            @test_throws "exogenous column :promo has the infinite value $bad at time " *
                         "2021-03-04 in the training data. $tail" materialize(
                Exogenous(:promo), y, (ds=t, y=y, promo=promo))
            # The second column is read after the first passes.
            @test_throws "exogenous column :price has the infinite value $bad at time " *
                         "2021-03-04 in the training data" materialize(
                Exogenous(:promo, :price), y,
                (ds=t, y=y, promo=Float64.(1:10), price=promo))
            @test_throws ArgumentError rowvalues(Exogenous(:promo), y, t[2], 1,
                                                 (promo=bad,))
            @test_throws "exogenous column :promo has the infinite value $bad at time " *
                         "2021-03-02 in `future` (or the held-out rows). $tail" rowvalues(
                Exogenous(:promo), y, t[2], 1, (promo=bad,))
            # Every real type is converted before the check.
            @test_throws "has the infinite value $bad" rowvalues(
                Exogenous(:promo), y, t[2], 1, (promo=Float32(bad),))
        end
        for ok in (1e300, -1e300, floatmax(Float64), 5, true, Float32(2.5), 1 // 2)
            @test rowvalues(Exogenous(:promo), y, t[1], 0, (promo=ok,)) == [Float64(ok)]
        end
        @test isnan(only(rowvalues(Exogenous(:promo), y, t[1], 0, (promo=NaN,))))
        promo = Float64.(1:10); promo[4] = NaN; promo[5] = 1e300
        out = materialize(Exogenous(:promo), y, (ds=t, y=y, promo=promo))
        @test isequal(out.promo, promo)
    end

    @testset "forecast-row and Exogenous hot paths are type-stable" begin
        M = MachineLearningForecast
        rt = Base.return_types(M.featurevalues!,
                               (Vector{Float64}, Calendar,
                                M.FeatureContext{Vector{Float64},Date,Nothing}))
        @test rt == [Nothing]
        fs = FeatureSet(Lag(1), RollingMean(3), Diff(1))
        cols = [zeros(1) for _ in 1:3]
        bufs = [zeros(1) for _ in 1:3]
        yh = collect(1.0:10.0)
        tn = Date(2021, 3, 11)
        ctx = M.FeatureContext(yh, tn, 10, nothing)
        fill_row() = M._fill_row!(cols, bufs, fs, ctx)
        fill_row()
        @test @allocated(fill_row()) ≤ 64 * length(fs)
        @test [c[1] for c in cols] == [10.0, 9.0, 1.0]
        # Five element types make data[c] infer as plain Vector.
        n = 1000
        mixed = (uid=fill("a", n), ds=tn .+ Day.(0:(n - 1)), y=ones(n),
                 promo=isodd.(1:n), qty=collect(1:n))
        acc() = M.materialize!(M.ColumnAccumulator(), Exogenous(:promo),
                               M.TrainingSeries(mixed.y, mixed.ds, mixed, 0))
        acc()
        @test @allocated(acc()) < 16n
        @test only(acc()) == (:promo => Float64.(isodd.(1:n)))
    end

    @testset "CustomFeature" begin
        f = CustomFeature(:hist_mean, mean, 2)
        out = materialize(f)
        @test all(ismissing, out.hist_mean[1:2])
        @test out.hist_mean[3] ≈ mean(y[1:2])
        @test out.hist_mean[10] ≈ mean(y[1:9])
        @test rowvalues(f, y, t[1]) == [mean(y)]
    end

    @testset "CustomFeature errors name the feature and the fix" begin
        fv(f, h, tn) = rowvalues(f, h, tn)
        short = CustomFeature(:s, h -> h[end - 2], 1)
        @test_throws ArgumentError materialize(short)
        @test_throws "CustomFeature(:s) indexed past its history at time 2021-03-02, " *
                     "where f sees 1 history value" materialize(short)
        @test_throws "BoundsError" materialize(short)
        @test_throws "raise minhistory (now 1)" materialize(short)
        @test_throws ArgumentError fv(short, y[1:2], t[3])
        @test_throws "at time 2021-03-03, where f sees 2 history values" fv(
            short, y[1:2], t[3])
        # other errors from f pass through unchanged
        @test_throws DomainError materialize(CustomFeature(:d, h -> sqrt(-1.0), 0))
        lookup = [1.0, 2.0]
        @test_throws BoundsError materialize(CustomFeature(:c, h -> lookup[5], 1))
        @test_throws "access 2-element Vector{Float64} at index [5]" materialize(
            CustomFeature(:c, h -> lookup[5], 1))
        @test_throws BoundsError materialize(
            CustomFeature(:c, h -> throw(BoundsError()), 1))
        @test_throws BoundsError fv(CustomFeature(:c, h -> collect(h)[end - 2], 0),
                                    y[1:2], t[3])
        for (ret, shown) in (("x", "\"x\""), (missing, "missing"), ([1.0], "[1.0]"))
            bad = CustomFeature(:r, h -> ret, 0)
            @test_throws ArgumentError materialize(bad)
            msg = "CustomFeature(:r) returned $shown at time 2021-03-01"
            @test_throws msg materialize(bad)
            @test_throws "f must return one real number" fv(bad, y, t[1])
        end
        ok = CustomFeature(:s, h -> h[end - 2], 3)
        @test collect(skipmissing(materialize(ok).s)) == y[1:7]
        @test fv(ok, y, t[1]) == [y[8]]
        @test fv(CustomFeature(:i, length, 0), y, t[1]) == [10.0]
        for m in (EvoTreeRegressor(nrounds=5),
                  DecisionTreeRegressor(max_depth=2, rng=StableRNG(1)))
            bad_fc = Forecaster(m; features=FeatureSet(Lag(1), short), freq=Day(1))
            @test_throws "CustomFeature(:s) indexed past its history" fit(bad_fc, df)
            fc = Forecaster(m; features=FeatureSet(Lag(1), ok), freq=Day(1))
            @test all(isfinite, forecast(fit(fc, df), 3).y_hat)
            # Reads past the captured vector at the second forecast step.
            past = CustomFeature(:p, h -> y[length(h)], 1)
            fp = fit(Forecaster(m; features=FeatureSet(Lag(1), past), freq=Day(1)), df)
            @test_throws BoundsError forecast(fp, 3)
            @test_throws "access 10-element Vector{Float64} at index [11]" forecast(fp, 3)
        end
    end

    @testset "CustomFeature rejects NaN and infinite values" begin
        # std of one value is NaN: minhistory 1 is too small.
        nan1 = CustomFeature(:v, std, 1)
        @test_throws ArgumentError materialize(nan1)
        @test_throws "CustomFeature(:v) returned NaN at time 2021-03-02, where f sees " *
                     "1 history value, but f must return a finite number. Guard the " *
                     "computation (a variance over too few values, 0/0), or raise " *
                     "minhistory (now 1)." materialize(nan1)
        two = CustomFeature(:w, h -> length(h) == 2 ? NaN : 1.0, 0)
        @test_throws "CustomFeature(:w) returned NaN at time 2021-03-03, where f sees " *
                     "2 history values, but f must return a finite number" rowvalues(
            two, y[1:2], t[3])
        @test_throws ArgumentError rowvalues(nan1, y[1:1], t[2])
        @test all(isfinite, materialize(CustomFeature(:v, std, 2)).v[3:end])
        for (name, g, shown) in ((:pinf, h -> h[end] / 0, "Inf"),
                                 (:ninf, h -> -h[end] / 0, "-Inf"),
                                 (:zz, h -> 0 / 0, "NaN"),
                                 (:f32, h -> Float32(NaN), "NaN"))
            bad = CustomFeature(name, g, 1)
            @test_throws "CustomFeature(:$name) returned $shown at time 2021-03-02, " *
                         "where f sees 1 history value, but f must return a finite " *
                         "number." materialize(bad)
            @test_throws "returned $shown at time 2021-03-02" rowvalues(bad, y[1:1], t[2])
        end
        # A non-real value still gets the message that comes first.
        @test_throws "f must return one real number" materialize(
            CustomFeature(:r, h -> "x", 1))
        @test_throws "f must return one real number" rowvalues(
            CustomFeature(:r, h -> missing, 0), y, t[1])
        # Large finite values are fine.
        @test materialize(CustomFeature(:big, h -> 1e300, 0)).big == fill(1e300, 10)
        @test rowvalues(CustomFeature(:big, h -> -1e300, 0), y, t[1]) == [-1e300]
    end

    @testset "CustomFeature NaN stops fit and every strategy's forecast" begin
        n = 50
        ds50 = collect(Date(2022, 1, 1):Day(1):Date(2022, 2, 19))
        y50 = Float64.(1:n)
        d50 = (ds=ds50, y=y50)
        for m in (TestModels.LinAR(1.0, 0.0), EvoTreeRegressor(nrounds=5),
                  DecisionTreeRegressor(max_depth=2, rng=StableRNG(1)))
            # Training: std of one value is NaN.
            fcb = Forecaster(m; features=FeatureSet(Lag(1), CustomFeature(:v, std, 1)),
                             freq=Day(1))
            @test_throws "CustomFeature(:v) returned NaN at time 2022-01-02, where f " *
                         "sees 1 history value" fit(fcb, d50)
            fcd = Forecaster(m; features=FeatureSet(Lag(1), CustomFeature(:v, std, 1)),
                             strategy=Direct(3), freq=Day(1))
            @test_throws "CustomFeature(:v) returned NaN at time" fit(fcd, d50)
            # Forecast only: training sees at most n - 1 values.
            late = CustomFeature(:late, h -> length(h) ≥ n + 2 ? NaN : 1.0, 0)
            fcr = Forecaster(m; features=FeatureSet(Lag(1), late), freq=Day(1))
            fr = fit(fcr, d50)
            @test all(isfinite, forecast(fr, 2).y_hat)
            @test_throws "CustomFeature(:late) returned NaN at time 2022-02-22, where " *
                         "f sees 52 history values, but f must return a finite " *
                         "number" forecast(fr, 3)
            origin = CustomFeature(:origin, h -> length(h) ≥ n ? NaN : 1.0, 0)
            fcd2 = Forecaster(m; features=FeatureSet(Lag(1), origin),
                              strategy=Direct(3), freq=Day(1))
            fd = fit(fcd2, d50)
            @test_throws "CustomFeature(:origin) returned NaN at time" forecast(fd, 3)
        end
        # Only a prediction can push h[end] past 100.
        blow = CustomFeature(:blow, h -> h[end] > 100 ? NaN : h[end], 1)
        fl = fit(Forecaster(TestModels.LinAR(20.0, 0.0);
                            features=FeatureSet(Lag(1), blow), freq=Day(1)), df)
        @test_throws "CustomFeature(:blow) returned NaN at time 2021-03-13, where f " *
                     "sees 12 history values" forecast(fl, 3)
        @test all(isfinite, forecast(fl, 2).y_hat)
        # A NaN prediction in the history is not f's fault.
        dfp = (ds=t, y=y, promo=Float64.(1:10))
        fm = fit(Forecaster(TestModels.EchoColumn(:promo);
                            features=FeatureSet(Lag(1), Exogenous(:promo),
                                                CustomFeature(:m, mean, 1)),
                            freq=Day(1)), dfp)
        futm = (ds=t[end] .+ Day.(1:3), promo=[1.0, NaN, 3.0])
        @test_throws "CustomFeature(:m) returned NaN at time 2021-03-13, where f " *
                     "sees 12 history values, but f must return a finite number. Its " *
                     "history holds a non-finite value. Under Recursive the history " *
                     "includes earlier predictions, so a non-finite prediction (for " *
                     "example from a NaN exogenous value fed to a learner that " *
                     "cannot handle it) is the likely cause. Impute the NaN " *
                     "exogenous values or use a learner that handles missing " *
                     "values." forecast(fm, 3;
                                                                       future=futm)
        @test isequal(forecast(fm, 2; future=futm).y_hat, [1.0, NaN])
    end

    @testset "CustomFeature is typed by its function" begin
        M = MachineLearningForecast
        F = typeof(mean)
        @test CustomFeature(:hm, mean, 1) isa CustomFeature{F}
        @test isconcretetype(fieldtype(CustomFeature{F}, :f))
        @test fieldtype(CustomFeature{F}, :f) === F
        @test fieldtype(CustomFeature{F}, :minhistory) === Int
        @test CustomFeature(:hm, mean, Int8(2)).minhistory === 2
        @test CustomFeature(:a, mean, 1) == CustomFeature(:a, mean, 1)
        @test hash(CustomFeature(:a, mean, 1)) == hash(CustomFeature(:a, mean, 1))
        @test CustomFeature(:a, mean, 1) != CustomFeature(:a, maximum, 1)
        @test CustomFeature(:a, mean, 1) != CustomFeature(:b, mean, 1)
        @test CustomFeature(:a, mean, 1) != CustomFeature(:a, mean, 2)
        @test CustomFeature(:a, x -> 1, 1) != CustomFeature(:a, x -> 1, 1)
        g = x -> 1
        @test CustomFeature(:a, g, 1) == CustomFeature(:a, g, 1)
        @test hash(CustomFeature(:a, g, 1)) == hash(CustomFeature(:a, g, 1))
        @test_throws MethodError CustomFeature(:f, mean, 1.5)
        @test_throws MethodError CustomFeature(:f, 3, 1)
        @test_throws MethodError CustomFeature("f", mean, 1)
        @test_throws "CustomFeature minhistory must be ≥ 0, got -1. Pass the number of " *
                     "history values f needs, or 0 if it needs none." (
            CustomFeature(:f, mean, -1))
        @test sprint(show, CustomFeature(:hm, mean, 1)) ==
              "CustomFeature(:hm, Statistics.mean, 1)"
        @test sprint(show, CustomFeature(:hm, show_probe, 2)) ==
              "CustomFeature(:hm, $(sprint(show, show_probe)), 2)"
        # A hidden type keeps its module prefix, as before.
        @test startswith(
            sprint(show, CustomFeature(:hm, mean, 1); context=:module => Core),
            "MachineLearningForecast.CustomFeature(:hm, ")
        @test sprint(show, FeatureSet(Lag(1), CustomFeature(:hm, mean, 1))) ==
              "FeatureSet(Lag(1), CustomFeature(:hm, Statistics.mean, 1))"
        ctx = M.FeatureContext(y[1:5], t[6], 5, nothing)
        buf = zeros(1)
        @test (@inferred M.featurevalues!(buf, CustomFeature(:hm, mean, 1), ctx)) ===
              nothing
        @test buf == [mean(y[1:5])]
        # The BoundsError translation needs f to get ctx.y itself.
        seen = Ref{Any}(nothing)
        spy = CustomFeature(:spy, h -> (seen[] = h; 1.0), 0)
        M.featurevalues!(buf, spy, ctx)
        @test seen[] === ctx.y
    end

    @testset "FeatureSet" begin
        fs = FeatureSet(Lag(1), Lag(7), Calendar(:month))
        @test length(fs) == 3
        @test collect(fs) == fs.features
        @test MachineLearningForecast.outputnames(fs) == [:y_lag_1, :y_lag_7, :month]
        @test_throws ArgumentError FeatureSet()
        @test_throws "FeatureSet needs at least one feature, e.g. FeatureSet(Lag(1))." (
            FeatureSet())
        @test_throws ArgumentError FeatureSet(Lag(1), Lag(1))
        @test_throws "FeatureSet produces duplicate column name :y_lag_1. Remove the " *
                     "duplicated feature(s)" FeatureSet(Lag(1), Lag(1))
        @test_throws ArgumentError FeatureSet(Calendar(:month), Exogenous(:month))
        @test_throws "duplicate column name :month" FeatureSet(Calendar(:month),
                                                               Exogenous(:month))
        @test occursin("Lag(1)", sprint(show, FeatureSet(Lag(1))))
    end

    @testset "constructors copy their vector arguments" begin
        v = MachineLearningForecast.AbstractFeature[Lag(1)]
        fs = FeatureSet(v)
        push!(v, Lag(1))      # a duplicate the constructor would reject
        @test fs == FeatureSet(Lag(1))
        parts = [:month]
        c = Calendar(parts)
        push!(parts, :bogus)  # an unknown part the constructor would reject
        @test c == Calendar(:month)
        cols = [:promo]
        ex = Exogenous(cols)
        push!(cols, :price)
        @test ex == Exogenous(:promo)
    end

    @testset "build_training_frame" begin
        fs = FeatureSet(Lag(2), RollingMean(2), Calendar(:dayofweek))
        X, ykept, keep = MachineLearningForecast.build_training_frame(fs, df, :y, :ds)
        mh = MachineLearningForecast.minhistory(fs)   # max(2, 2) = 2
        @test mh == 2
        @test length(ykept) == 8
        @test ykept == y[3:end]
        @test keep == [falses(2); trues(8)]
        @test keys(X) == (:y_lag_2, :y_rollmean_2_lag_1, :dayofweek)
        @test all(eltype(X[c]) == Float64 for c in keys(X))
        @test X.y_lag_2 == y[1:8]
        short = (ds=t[1:3], y=y[1:3])
        @test_throws ArgumentError MachineLearningForecast.build_training_frame(
            FeatureSet(Lag(5)), short, :y, :ds)
        @test_throws "needs 5 history rows before the first usable training row, but " *
                     "the data has only 3 rows. Provide at least 6 rows" (
            MachineLearningForecast.build_training_frame(FeatureSet(Lag(5)), short, :y,
                                                         :ds))
        promo = Vector{Union{Missing,Float64}}(1.0:10.0)
        promo[5] = missing
        dfm = (ds=t, y=y, promo=promo)
        @test_throws ArgumentError MachineLearningForecast.build_training_frame(
            FeatureSet(Lag(1), Exogenous(:promo)), dfm, :y, :ds)
        @test_throws "feature column :promo has a missing value at row 5 (time " *
                     "2021-03-05). Missing values in exogenous columns are not " *
                     "supported; impute or drop them" (
            MachineLearningForecast.build_training_frame(
                FeatureSet(Lag(1), Exogenous(:promo)), dfm, :y, :ds))
    end

    @testset "feature contract" begin
        M = MachineLearningForecast
        CF = ContractFeatures
        ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 2, 19))
        single = (ds=ds, y=Float64.(1:50))
        ds_b = collect(Date(2022, 1, 11):Day(1):Date(2022, 2, 19))
        panel = (unique_id=[fill("a", 50); fill("b", 40)], ds=[ds; ds_b],
                 y=[Float64.(1:50); 3 .* Float64.(1:40)])
        panel50 = (unique_id=[fill("a", 50); fill("b", 50)], ds=[ds; ds .+ Day(10)],
                   y=[Float64.(1:50); 3 .* Float64.(1:50)])
        spec(m, feats; strategy=Recursive(), id=nothing) =
            Forecaster(m; features=FeatureSet(feats...), strategy, freq=Day(1), id)
        echo(col, feats; kw...) = spec(TestModels.EchoColumn(col), feats; kw...)

        @testset "the context holds what the constructor was given" begin
            ctx = M.FeatureContext([1.0, 2.0], Date(2022, 1, 3), 7, (promo=1.0,))
            @test ctx.y == [1.0, 2.0] && ctx.t == Date(2022, 1, 3)
            @test ctx.step === 7 && ctx.exog == (promo=1.0,)
            @test fieldnames(M.FeatureContext) == (:y, :t, :step, :exog, :past)
            @test !ismutabletype(M.FeatureContext{Vector{Float64},Date,Nothing})
            s = M.TrainingSeries(single.y, ds, single, 3)
            @test s.y === single.y && s.t === ds && s.data === single && s.step0 === 3
        end

        @testset "a third-party feature written only against the contract" begin
            feats = [CF.LagSum()]
            @test fit(echo(:ysum, feats), single) isa FittedForecaster
            for (data, id) in ((single, nothing), (panel50, :unique_id))
                rec = forecast(fit(echo(:ysum, feats; id), data), 3).y_hat
                dfit = fit(echo(:ysum, feats; strategy=Direct(3), id), data)
                dir = forecast(dfit, 3).y_hat
                if id === nothing
                    @test rec == [99.0, 149.0, 248.0]
                    @test dir == [99.0, 99.0, 99.0]
                else
                    @test rec == [99.0, 149.0, 248.0, 297.0, 447.0, 744.0]
                    @test dir == [99.0, 99.0, 99.0, 297.0, 297.0, 297.0]
                end
            end
            for m in (EvoTreeRegressor(nrounds=5),
                      DecisionTreeRegressor(max_depth=2, rng=StableRNG(1)))
                for (data, id, nfold) in ((single, nothing, 9), (panel50, :unique_id, 18))
                    for strategy in (Recursive(), Direct(3))
                        fc = spec(m, feats; strategy, id)
                        @test all(isfinite, forecast(fit(fc, data), 3).y_hat)
                        bt = backtest(fc, data; horizon=3, windows=3)
                        @test length(bt.forecasts.y_hat) == nfold
                        @test all(isfinite, bt.forecasts.y_hat)
                    end
                end
            end
        end

        @testset "LagSum: single-row value equals the training column; no leakage" begin
            n = 30
            yr = 10 .* randn(StableRNG(21), n)
            tr = Date(2022, 1, 1) .+ Day.(0:(n - 1))
            f = CF.LagSum()
            col = only(columns(f, yr, tr, (;))).second
            @test all(ismissing, col[1:2])
            @test all(rowvalues(f, yr[1:(i - 1)], tr[i], i - 1) == [col[i]]
                      for i in 3:n)
            @test all(1:n) do t
                y2 = copy(yr)
                y2[t:end] .= 1e6 .* (1:(n - t + 1))
                isequal(only(columns(f, y2, tr, (;))).second[1:t], col[1:t])
            end
        end

        @testset "a feature written against the old contract fails clearly" begin
            fc = spec(TestModels.LinAR(1.0, 0.0), [Lag(1), CF.OldStyle()])
            @test_throws ArgumentError fit(fc, single)
            @test_throws "OldStyle does not implement featurevalues!(out, f, ctx)" fit(
                fc, single)
            @test_throws "featurevalues(f, y_hist, t_next, exog_row)" fit(fc, single)
            @test_throws "CONTRIBUTING.md" fit(fc, single)
        end

        @testset "the context carries history, time, step and exog on every path" begin
            feats = [CF.Probe()]
            nh(strategy; id=nothing, data=single) = forecast(
                fit(echo(:n_hist, feats; strategy, id), data), 3).y_hat
            st(strategy; id=nothing, data=single) = forecast(
                fit(echo(:step_idx, feats; strategy, id), data), 3).y_hat
            @test nh(Recursive()) == [50.0, 51.0, 52.0]
            @test st(Recursive()) == [50.0, 51.0, 52.0]
            @test nh(Direct(3)) == [50.0, 50.0, 50.0]
            @test st(Direct(3)) == [50.0, 51.0, 52.0]
            kw = (; id=:unique_id, data=panel)
            @test nh(Recursive(); kw...) == [50.0, 51.0, 52.0, 40.0, 41.0, 42.0]
            @test st(Recursive(); kw...) == [50.0, 51.0, 52.0, 50.0, 51.0, 52.0]
            @test nh(Direct(3); kw...) == [50.0, 50.0, 50.0, 40.0, 40.0, 40.0]
            @test st(Direct(3); kw...) == [50.0, 51.0, 52.0, 50.0, 51.0, 52.0]
            pf = fit(echo(:day, feats; id=:unique_id), panel)
            @test [s.step0 for s in pf.series] == [0, 10]
            @test forecast(pf, 3).y_hat == [50.0, 51.0, 52.0, 50.0, 51.0, 52.0]
            # Recursive pooled training columns: series a, then b.
            keep(data; id=nothing) = fit(spec(TestModels.KeepTrain(), feats; id), data)
            X = only(keep(single).models).fitresult.X
            @test X.n_hist == Float64.(2:49) && X.step_idx == Float64.(2:49)
            @test X.day == Float64.(2:49)
            Xp = only(keep(panel; id=:unique_id).models).fitresult.X
            @test Xp.n_hist == Float64.([2:49; 2:39])
            @test Xp.step_idx == Float64.([2:49; 12:49])
            @test Xp.day == Float64.([2:49; 12:49])
        end

        @testset "a feature reading user columns gets them in the context" begin
            future = (ds=ds[end] .+ Day.(1:3), x=[1.0, 2.0, 3.0])
            fitted = fit(echo(:x2, [CF.NeedsX()]), merge(single, (x=Float64.(1:50),)))
            @test forecast(fitted, 3; future=future).y_hat == [2.0, 4.0, 6.0]
            pdata = merge(panel, (x=Float64.(1:90),))
            pfuture = (unique_id=repeat(["a", "b"], inner=3),
                       ds=[ds[end] .+ Day.(1:3); ds[end] .+ Day.(1:3)],
                       x=repeat([1.0, 2.0, 3.0], 2))
            for strategy in (Recursive(), Direct(3))
                pf = fit(echo(:x2, [CF.NeedsX()]; strategy, id=:unique_id), pdata)
                @test forecast(pf, 3; future=pfuture).y_hat ==
                      repeat([2.0, 4.0, 6.0], 2)
            end
            X = only(fit(spec(TestModels.KeepTrain(), [CF.NeedsX()]),
                         merge(single, (x=Float64.(1:50),))).models).fitresult.X
            @test X.x2 == 2.0 .* (1:50)
        end

        @testset "the predict-time table holds one row per step, in order" begin
            m = TestModels.KeepPredict(Ref(Any[]))
            fitted = fit(spec(m, [Lag(1), Fourier(7, 1)]), single)
            @test isempty(m.calls[])                  # the prototype is untouched
            forecast(fitted, 3)
            calls = only(fitted.models).model.calls[]
            @test length(calls) == 3
            @test [only(c.y_lag_1) for c in calls] == [50.0, 0.0, 0.0]
            @test [only(c.fourier_7_0_sin_1) for c in calls] ≈
                  [sin(2π * mod(n, 7) / 7) for n in 50:52]
        end

        @testset "default materialize!: absent input columns" begin
            tbl = (ds=single.ds, y=single.y, z=ones(50))
            build(feat, data) = M.build_training_frame(FeatureSet(Lag(1), feat), data,
                                                        :y, :ds)
            for feat in (CF.NeverRead([:x]), CF.NeedsX())
                @test_throws ArgumentError build(feat, tbl)
                @test_throws "features contain Exogenous(:x) but column :x is not " *
                             "present in the training data" build(feat, tbl)
                @test_throws "Available columns: ds, y, z" build(feat, tbl)
                @test_throws ArgumentError fit(spec(TestModels.LinAR(1.0, 0.0),
                                                    [Lag(1), feat]), tbl)
            end
            two = CF.NeverRead([:x, :z])
            @test_throws "column :x is not present" build(two, (ds=ds, y=single.y,
                                                                z=ones(50)))
            @test_throws "column :z is not present" build(two, (ds=ds, y=single.y,
                                                                x=ones(50)))
        end

        @testset "default materialize!: missing inputs reach the row check" begin
            x = Vector{Union{Missing,Float64}}(1.0:10.0)
            x[5] = missing
            tbl = (ds=single.ds[1:10], y=single.y[1:10], x=x)
            @test_throws ArgumentError M.build_training_frame(
                FeatureSet(Lag(1), CF.SawMissing()), tbl, :y, :ds, 101:110)
            @test_throws "feature column :x_x2 has a missing value at row 105" (
                M.build_training_frame(FeatureSet(Lag(1), CF.SawMissing()), tbl, :y, :ds,
                                       101:110))
            ok = M.build_training_frame(FeatureSet(Lag(1), CF.NeedsX()),
                                        merge(tbl, (x=Float64.(1:10),)), :y, :ds)
            @test ok[1].x2 == 2.0 .* (2:10)
        end

        @testset "default materialize! hands every feature the history it expects" begin
            n = 12
            yr, tr = Float64.(1:n), Date(2022, 1, 1) .+ Day.(0:(n - 1))
            len = only(columns(CustomFeature(:len, length, 0), yr, tr, (;))).second
            @test len == Float64.(0:(n - 1))
            prev = only(columns(CustomFeature(:prev, h -> h[end], 1), yr, tr, (;))).second
            @test all(ismissing, prev[1:1]) && prev[2:n] == yr[1:(n - 1)]
            # Rows up to minhistory stay missing in every column.
            col = only(columns(Lag(3), yr, tr, (;))).second
            @test all(ismissing, col[1:3]) && col[4:n] == yr[1:(n - 3)]
        end

        @testset "a materialize! written untyped on out beats the default" begin
            n = 12
            yr, tr = Float64.(1:n), Date(2022, 1, 1) .+ Day.(0:(n - 1))
            own = columns(CF.OwnColumns(), yr, tr, (;))
            @test own == [:own => fill(7.0, n)]
            X = only(fit(spec(TestModels.KeepTrain(), [CF.OwnColumns()]), single).models)
            @test X.fitresult.X.own == fill(7.0, 50)
            @test rowvalues(CF.OwnColumns(), yr, tr[1]) == [-1.0]
        end

        @testset "the default row loop allocates little per row" begin
            n = 1000
            yv, tv = Float64.(1:n), Date(2022, 1, 1) .+ Day.(0:(n - 1))
            ts = M.TrainingSeries(yv, tv, (ds=tv, y=yv, x=Float64.(1:n)), 0)
            @test materialize_allocs(Lag(1), ts) < 12n
            @test materialize_allocs(CF.NeedsX(), ts) < 12n
        end

        @testset "single-row hot paths allocate no more than before" begin
            yh, tn = collect(1.0:10.0), Date(2021, 3, 11)
            ctx = M.FeatureContext(yh, tn, 10, nothing)
            allocs(f) = featurevalues_allocs(f, ctx)
            @test allocs(Lag(1)) == 0
            @test allocs(RollingMean(3)) == 0
            @test allocs(Diff(1)) == 0
            @test allocs(Fourier(12, 1)) ≤ 96
            @test allocs(Calendar(:month)) ≤ 128
            @test allocs(CustomFeature(:hm, mean, 1)) == 0
            Ctx = M.FeatureContext{Vector{Float64},Date,Nothing}
            for f in (Lag(1), RollingStd(3), Diff(1), Fourier(7, 1),
                      CustomFeature(:c, mean, 1))
                @test Base.return_types(M.featurevalues!,
                                        (Vector{Float64}, typeof(f), Ctx)) == [Nothing]
            end
            ExCtx = M.FeatureContext{Vector{Float64},Date,NamedTuple{(:a,),Tuple{Float64}}}
            @test Base.return_types(M.featurevalues!,
                                    (Vector{Float64}, Exogenous, ExCtx)) == [Nothing]
        end

        @testset "the context builders infer" begin
            fitted = fit(spec(TestModels.LinAR(1.0, 0.0), [Lag(1), Calendar(:month)]),
                         single)
            st = only(getfield(fitted, :series))
            ctx = @inferred M._context(st, collect(1.0:50.0), Date(2022, 2, 20), 1, nothing)
            @test ctx isa M.FeatureContext{Vector{Float64},Date,Nothing}
            @test ctx.step == 50
            rt = Base.return_types(M._fill_row!,
                                   (Vector{Vector{Float64}}, Vector{Vector{Float64}},
                                    FeatureSet,
                                    M.FeatureContext{Vector{Float64},Date,Nothing}))
            @test rt == [Nothing]
            @test Base.return_types(M._feature_buffers, (FeatureSet,)) ==
                  [Vector{Vector{Float64}}]
        end

        @testset "anchor and anchors" begin
            AtOrigin, AtTarget = M.AtOrigin, M.AtTarget
            P = AnchorProbes
            @test all(M.anchor(f) == AtOrigin() for f in
                      (Lag(1), RollingMean(3), RollingStd(3), RollingMin(3),
                       RollingMax(3), Diff(2), CustomFeature(:c, mean, 1), P.LagOrigin()))
            @test all(M.anchor(f) == AtTarget() for f in
                      (Calendar(:month), Fourier(7, 2), Exogenous(:a), P.DowTarget()))
            @test M.anchor(P.YOrigin()) == AtOrigin()
            @test M.anchor(P.LagAtTarget()) == AtTarget()
            @test AtOrigin <: M.Anchor && AtTarget <: M.Anchor && !(AtOrigin <: AtTarget)
            fs = FeatureSet(Lag(1), Calendar(:month, :year), Fourier(7, 2), Exogenous(:a),
                            CustomFeature(:c, mean, 1))
            got = M.anchors(fs)
            @test got isa Vector{M.Anchor}
            @test got == [AtOrigin(), AtTarget(), AtTarget(), AtTarget(), AtTarget(),
                          AtTarget(), AtTarget(), AtTarget(), AtOrigin()]
            @test length(got) == length(M.outputnames(fs))
            fs2 = FeatureSet(Fourier(7, 2), Lag(1), Calendar(:month, :year), Lag(2))
            @test M.anchors(fs2) == [fill(AtTarget(), 4); AtOrigin(); AtTarget();
                                     AtTarget(); AtOrigin()]
            @test !isdefined(M, :targetcolumnmask)

            msg = "NoAnchor has no anchor. Direct fitting must know whether its columns " *
                  "describe the feature row (target history) or the target row (time, " *
                  "exogenous). Subtype TargetFeature, TimeFeature or ExogenousFeature, " *
                  "or define MachineLearningForecast.anchor(f::NoAnchor) = " *
                  "MachineLearningForecast.AtOrigin() or " *
                  "MachineLearningForecast.AtTarget()."
            @test_throws ArgumentError M.anchor(P.NoAnchor())
            @test_throws msg M.anchor(P.NoAnchor())
            @test_throws msg M.anchors(FeatureSet(Lag(1), P.NoAnchor()))
        end
    end
end
