@testset "strategies" begin
    df = (ds=collect(Date(2022, 1, 1):Day(1):Date(2022, 2, 19)), y=Float64.(1:50))

    @testset "Direct construction" begin
        @test_throws ArgumentError Direct()      # must explain why a horizon is needed
        err = try Direct() catch e; e end
        @test occursin("max_horizon", err.msg)
        @test occursin("one model per horizon step", err.msg)
        @test_throws ArgumentError Direct(0)
        @test_throws "Direct max_horizon must be ≥ 1, got 0. Pass the number of steps " *
                     "to forecast, e.g. Direct(28)." Direct(0)
        @test_throws ArgumentError Direct(-5)
        for bad in (true, false)
            @test_throws "Direct max_horizon must be a whole number, not the Bool " *
                         "$bad. Pass the number of steps to forecast, e.g. " *
                         "Direct(28)." Direct(bad)
        end
        @test_throws "max_horizon must be ≥ 1, got -5" Direct(-5)
        @test Direct(3).max_horizon == 3
    end

    @testset "machine counts" begin
        fs = FeatureSet(Lag(1))
        fc_r = Forecaster(TestModels.LinAR(1.0, 0.0); features=fs, strategy=Recursive(),
                          freq=Day(1))
        @test length(fit(fc_r, df).models) == 1
        fc_d = Forecaster(TestModels.LinAR(1.0, 0.0); features=fs, strategy=Direct(3),
                          freq=Day(1))
        @test length(fit(fc_d, df).models) == 3
    end

    @testset "Direct(3) refuses h=5 with an actionable message" begin
        fc = Forecaster(TestModels.LinAR(1.0, 0.0); features=FeatureSet(Lag(1)),
                        strategy=Direct(3), freq=Day(1))
        fitted = fit(fc, df)
        @test_throws ArgumentError forecast(fitted, 5)
        err = try forecast(fitted, 5) catch e; e end
        @test occursin("max_horizon=3", err.msg)
        @test occursin("forecast(h=5)", err.msg)
        @test occursin("Recursive()", err.msg)
        @test length(forecast(fitted, 2).y_hat) == 2
    end

    @testset "Direct target alignment" begin
        # Echoing y_lag_1, every machine predicts the last value.
        fc = Forecaster(TestModels.EchoColumn(:y_lag_1); features=FeatureSet(Lag(1)),
                        strategy=Direct(4), freq=Day(1))
        fcast = forecast(fit(fc, df), 4)
        @test all(fcast.y_hat .== 50.0)
        tiny = (ds=df.ds[1:4], y=df.y[1:4])
        fc_big = Forecaster(TestModels.LinAR(1.0, 0.0); features=FeatureSet(Lag(2)),
                            strategy=Direct(4), freq=Day(1))
        @test_throws ArgumentError fit(fc_big, tiny)
        @test_throws "not enough data for Direct(4): after dropping the feature set's 2 " *
                     "history rows, only 2 training rows remain" fit(fc_big, tiny)
        @test_throws "Provide at least 6 rows, reduce max_horizon" fit(fc_big, tiny)

        # MeanModel shows the shift: machine i's mean is (51+i)/2.
        fc_mean = Forecaster(TestModels.MeanModel(); features=FeatureSet(Lag(1)),
                             strategy=Direct(4), freq=Day(1))
        @test forecast(fit(fc_mean, df), 4).y_hat ≈ [(51 + i) / 2 for i in 1:4]
        # Distinct per step, so a wrong shift would fail.
        @test length(unique(forecast(fit(fc_mean, df), 4).y_hat)) == 4
    end

    @testset "Direct anchors time/exogenous columns to the target row" begin
        # Machine i must train on its target row's exogenous values.
        n = 60
        dd = (ds = collect(Date(2022, 1, 1):Day(1):Date(2022, 1, 1) + Day(n - 1)),
              y  = Float64.(1:n) .+ 1000,
              promo = Float64.(1:n))              # distinct exogenous values
        fc = Forecaster(TestModels.PairLookup(:promo);
                        features=FeatureSet(Lag(1), Exogenous(:promo)),
                        strategy=Direct(4), freq=Day(1))
        fitted = fit(fc, dd)
        future = (ds = collect(dd.ds[end] + Day(1):Day(1):dd.ds[end] + Day(4)),
                  promo = [10.0, 20.0, 30.0, 40.0])
        got = forecast(fitted, 4; future=future).y_hat
        # Correct anchoring maps promo v to 1000+v on every machine.
        @test got ≈ [1010.0, 1020.0, 1030.0, 1040.0]
        # The old, skewed anchoring produced 1000+v+(i-1) instead:
        @test got != [1010.0, 1021.0, 1032.0, 1043.0]

        # A TimeFeature must be recoverable at every step too.
        dw = (ds = dd.ds, y = Float64.(dayofweek.(dd.ds)))
        fc_cal = Forecaster(TestModels.PairLookup(:dayofweek);
                            features=FeatureSet(Lag(1), Calendar(:dayofweek)),
                            strategy=Direct(4), freq=Day(1))
        fut_ds = collect(dw.ds[end] + Day(1):Day(1):dw.ds[end] + Day(4))
        @test forecast(fit(fc_cal, dw), 4).y_hat ≈ Float64.(dayofweek.(fut_ds))
    end

    @testset "Direct honours anchor, not the supertype" begin
        P = AnchorProbes
        n = 60
        dd = (ds=collect(Date(2022, 1, 1):Day(1):Date(2022, 1, 1) + Day(n - 1)),
              y=Float64.(1000 .+ (1:n)))
        trained(feat) = [m.fitresult for m in fit(
            Forecaster(TestModels.KeepTrain(); features=FeatureSet(feat),
                       strategy=Direct(4), freq=Day(1)), dd).models]
        for feat in (P.LagOrigin(), P.YOrigin())
            for (i, r) in enumerate(trained(feat))
                @test r.X.ylast == 1000 .+ (1:(n - i))
                @test r.y == 1000 .+ ((1 + i):n)
                @test r.y .- r.X.ylast == fill(float(i), length(r.y))
            end
        end
        lag1 = trained(Lag(1))
        for (a, b) in zip(trained(P.YOrigin()), lag1)
            @test a.X.ylast == b.X.y_lag_1 && a.y == b.y
        end
        for (i, r) in enumerate(trained(P.LagAtTarget()))
            @test r.X.ylast == 1000 .+ (i:(n - 1))
            @test r.y == 1001 .+ (i:(n - 1))
            @test r.y .- r.X.ylast == fill(1.0, length(r.y))
        end
        # Calendar keys recur, so the lookup finds the key.
        dw = (ds=dd.ds, y=Float64.(dayofweek.(dd.ds)))
        fc_dow = Forecaster(TestModels.PairLookup(:dayofweek);
                            features=FeatureSet(P.DowTarget()),
                            strategy=Direct(4), freq=Day(1))
        fut_ds = collect(dw.ds[end] + Day(1):Day(1):dw.ds[end] + Day(4))
        @test forecast(fit(fc_dow, dw), 4).y_hat == Float64.(dayofweek.(fut_ds))
    end

    @testset "a feature without an anchor fits under Recursive, not Direct" begin
        P = AnchorProbes
        fs = FeatureSet(P.NoAnchor())
        msg = "NoAnchor has no anchor. Direct fitting must know whether its columns " *
              "describe the feature row (target history) or the target row (time, " *
              "exogenous)."
        fix = "or define MachineLearningForecast.anchor(f::NoAnchor) = " *
              "MachineLearningForecast.AtOrigin() or MachineLearningForecast.AtTarget()."
        rec = Forecaster(TestModels.EchoColumn(:ylast); features=fs, freq=Day(1))
        @test forecast(fit(rec, df), 3).y_hat == [50.0, 50.0, 50.0]
        dir = Forecaster(TestModels.EchoColumn(:ylast); features=fs,
                         strategy=Direct(3), freq=Day(1))
        @test_throws ArgumentError fit(dir, df)
        @test_throws msg fit(dir, df)
        @test_throws fix fit(dir, df)
        for m in (EvoTreeRegressor(nrounds=5),
                  DecisionTreeRegressor(max_depth=2, rng=StableRNG(1)))
            @test all(isfinite, forecast(
                fit(Forecaster(m; features=fs, freq=Day(1)), df), 3).y_hat)
            @test_throws msg fit(Forecaster(m; features=fs, strategy=Direct(3),
                                            freq=Day(1)), df)
        end
    end

    @testset "Direct(1): one machine and horizon 1" begin
        @test_throws MethodError Direct(2.5)
        fc = Forecaster(TestModels.EchoColumn(:y_lag_1); features=FeatureSet(Lag(1)),
                        strategy=Direct(1), freq=Day(1))
        @test forecast(fit(fc, df), 1).y_hat == [50.0]
        for m in (EvoTreeRegressor(nrounds=5),
                  DecisionTreeRegressor(max_depth=2, rng=StableRNG(1)))
            fs = FeatureSet(Lag(1), Lag(7))
            f1 = fit(Forecaster(m; features=fs, strategy=Direct(1), freq=Day(1)), df)
            @test length(f1.models) == 1
            f3 = fit(Forecaster(m; features=fs, strategy=Direct(3), freq=Day(1)), df)
            @test forecast(f1, 1).y_hat == forecast(f3, 3).y_hat[1:1]
            @test_throws ArgumentError forecast(f1, 2)
            @test_throws "strategy=Direct(1) was fit with max_horizon=1 but " *
                         "forecast(h=2) was requested" forecast(f1, 2)
            tiny = (ds=df.ds[1:4], y=df.y[1:4])
            fct = Forecaster(m; features=FeatureSet(Lag(3)), strategy=Direct(1),
                             freq=Day(1))
            @test length(forecast(fit(fct, tiny), 1).y_hat) == 1
            @test_throws "the data has only 3 rows" fit(fct, (ds=tiny.ds[1:3],
                                                              y=tiny.y[1:3]))
        end
    end

    @testset "Fourier under a row-consuming transform" begin
        # Row steps count from the transformed table.
        sin7(steps) = sin.(2π .* mod.(steps, 7) ./ 7)
        cos7(steps) = cos.(2π .* mod.(steps, 7) ./ 7)
        spec(m, feats, strat) = Forecaster(m; features=FeatureSet(feats...),
                                           strategy=strat, freq=Day(1),
                                           transform=Difference(1))
        X = only(fit(spec(TestModels.KeepTrain(), [Fourier(7, 1)], Recursive()),
                     df).models).fitresult.X
        @test length(X.fourier_7_0_sin_1) == 49
        @test X.fourier_7_0_sin_1[1] == 0.0 && X.fourier_7_0_cos_1[1] == 1.0
        @test X.fourier_7_0_sin_1 ≈ sin7(0:48) && X.fourier_7_0_cos_1 ≈ cos7(0:48)
        # Dropped history rows skip their steps.
        X2 = only(fit(spec(TestModels.KeepTrain(), [Lag(2), Fourier(7, 1)], Recursive()),
                      df).models).fitresult.X
        @test X2.fourier_7_0_sin_1 ≈ sin7(2:48)
        # Direct anchors time columns to the target row.
        for (h, m) in enumerate(fit(spec(TestModels.KeepTrain(), [Fourier(7, 1)],
                                         Direct(3)), df).models)
            @test m.fitresult.X.fourier_7_0_sin_1 ≈ sin7((h - 1):48)
        end
        # The forecast continues after the transformed rows.
        for strat in (Recursive(), Direct(3))
            fitted = fit(spec(TestModels.KeepPredict(Ref(Any[])), [Fourier(7, 1)], strat),
                         df)
            forecast(fitted, 3)
            calls = reduce(vcat, [m.model.calls[] for m in fitted.models])
            @test [only(c.fourier_7_0_sin_1) for c in calls] ≈ sin7(49:51)
            @test [only(c.fourier_7_0_cos_1) for c in calls] ≈ cos7(49:51)
        end
    end

    @testset "Fourier on Month(1) freq" begin
        ms = collect(Date(2020, 1, 1):Month(1):Date(2020, 1, 1) + Month(39))
        mdf = (ds=ms, y=Float64.(1:40))
        phase(d) = sin(2π * mod(12 * (year(d) - 2020) + month(d) - 1, 12) / 12)
        for strat in (Recursive(), Direct(3))
            fc = Forecaster(TestModels.EchoColumn(:fourier_12_0_sin_1);
                            features=FeatureSet(Fourier(12, 1)), strategy=strat,
                            freq=Month(1))
            out = forecast(fit(fc, mdf), 3)
            @test out.ds == ms[end] .+ Month.(1:3)
            @test out.y_hat ≈ phase.(out.ds)
        end
    end

    @testset "_pairs against a brute-force pair list" begin
        pairs_of = MachineLearningForecast._pairs
        rng = StableRNG(11)
        single = Forecaster(TestModels.LinAR(1.0, 0.0); features=FeatureSet(Lag(1)),
                            freq=Day(1))
        panel = Forecaster(TestModels.LinAR(1.0, 0.0); features=FeatureSet(Lag(1)),
                           freq=Day(1), id=:unique_id)
        function brute(lens, i)
            bf, bt, bc, o = Int[], Int[], Int[], 0
            for n in lens
                k = max(n - i + 1, 0)
                for j in 1:k
                    push!(bf, o + j)
                    push!(bt, o + j + i - 1)
                end
                push!(bc, k)
                o += n
            end
            return bf, bt, bc
        end
        for n in 1:12, i in 1:5
            from, to, counts = pairs_of(single, [n], i)
            bf, bt, bc = brute([n], i)
            if i == 1
                @test from === nothing && to === nothing && counts == [n]
            else
                @test collect(from) == bf && collect(to) == bt && counts == bc
            end
        end
        for trial in 1:60, i in 1:5
            lens = rand(rng, 1:12, rand(rng, 1:5))
            from, to, counts = pairs_of(panel, lens, i)
            bf, bt, bc = brute(lens, i)
            if i == 1
                @test from === nothing && to === nothing && counts === lens
            else
                @test from == bf && to == bt && counts == bc
            end
        end
        # Series shorter than the shift contribute no pairs.
        from, to, counts = pairs_of(panel, [2, 7, 1], 4)
        @test counts == [0, 4, 0] && from == 3:6 && to == 6:9
    end

    @testset "training pairs: Recursive and Direct(3) against a hand-built oracle" begin
        mkfc(strat, id) = Forecaster(TestModels.KeepTrain();
                                     features=FeatureSet(Lag(1), Exogenous(:promo)),
                                     strategy=strat, freq=Day(1), id=id)
        ys(base, n) = base .+ Float64.(1:n)
        # Frame row r: lag y[r], promo and target y[r+1].
        function expected(series, i)
            xl, xp, yt = Float64[], Float64[], Float64[]
            for (base, n) in series
                y = ys(base, n)
                m = n - 1
                append!(xl, y[1:max(m - i + 1, 0)])
                append!(xp, 3 .* y[(1 + i):max(n, i)][1:max(m - i + 1, 0)])
                append!(yt, y[(1 + i):max(n, i)][1:max(m - i + 1, 0)])
            end
            return xl, xp, yt
        end
        single1 = [(100.0, 30)]
        dd = (ds=collect(Date(2022, 1, 1):Day(1):Date(2022, 1, 30)), y=ys(100.0, 30),
              promo=3 .* ys(100.0, 30))
        ragged = [(100.0, 30), (1000.0, 20), (5000.0, 3)]
        ids, ds, y = String[], Date[], Float64[]
        for (k, (base, n)) in enumerate(ragged)
            append!(ids, fill("s$k", n))
            append!(ds, collect(Date(2022, 1, 1):Day(1):Date(2022, 1, 1) + Day(n - 1)))
            append!(y, ys(base, n))
        end
        pp = (unique_id=ids, ds=ds, y=y, promo=3 .* y)
        for (strat, D) in ((Recursive(), 1), (Direct(3), 3))
            ms = fit(mkfc(strat, nothing), dd).models
            @test length(ms) == D
            for (i, m) in enumerate(ms)
                xl, xp, yt = expected(single1, i)
                @test m.fitresult.X isa NamedTuple{(:y_lag_1, :promo),
                                                   NTuple{2,Vector{Float64}}}
                @test m.fitresult.X.y_lag_1 == xl
                @test m.fitresult.X.promo == xp
                @test m.fitresult.y == yt
            end
            ms = with_logger(NullLogger()) do
                fit(mkfc(strat, :unique_id), pp).models
            end
            @test length(ms) == D
            for (i, m) in enumerate(ms)
                xl, xp, yt = expected(ragged, i)
                @test m.fitresult.X isa NamedTuple{(:y_lag_1, :promo),
                                                   NTuple{2,Vector{Float64}}}
                @test m.fitresult.X.y_lag_1 == xl
                @test m.fitresult.X.promo == xp
                @test m.fitresult.y == yt
            end
        end
    end
end
