@testset "weights" begin
    C = MachineLearningForecast
    TM = TestModels
    Spy = TM.WeightSpy
    day(k) = Date(2022, 1, 1) + Day(k - 1)
    quiet(f) = Logging.with_logger(f, Logging.NullLogger())
    # y = base + t; wt = 5 + y; wt2 = 5 + t; tt = t.
    function sdata(n; base=0.0)
        ts = Float64.(1:n)
        y = base .+ ts
        return (ds=day.(1:n), y=y, wt=5 .+ y, wt2=5 .+ ts, tt=ts)
    end
    # Series i: base 1000 (i - 1), lens[i] days.
    function pdata(lens...)
        parts = [sdata(n; base=1000.0 * (i - 1)) for (i, n) in enumerate(lens)]
        ids = reduce(vcat, [fill("s$i", n) for (i, n) in enumerate(lens)])
        cols = (k => reduce(vcat, [getfield(p, k) for p in parts]) for k in keys(parts[1]))
        return merge((unique_id=ids,), NamedTuple(cols))
    end
    group(y) = Int.(div.(y, 1000))
    mk(model; id=nothing, strategy=Recursive(), features=FeatureSet(Lag(1)), kw...) =
        Forecaster(model; features, strategy, freq=Day(1), id, kw...)
    res(fc, d) = [m.fitresult for m in quiet(() -> fit(fc, d)).models]
    wlog() = copy(TM.WEIGHT_LOG)
    ratio(w, y, h) = isapprox(w ./ w[end], exp2.(-(y[end] .- y) ./ h); rtol=1e-12)

    @testset "spec constructors" begin
        @test Recency(30).halflife === 30.0
        @test Recency(0.5).halflife === 0.5
        @test Recency(3 // 2).halflife === 1.5
        @test Recency(3) == Recency(3.0) && Recency(3) !== Recency(4)
        for bad in (0, -1, 0.0, NaN, Inf, -Inf, "30", missing, 1 + 2im)
            @test_throws ArgumentError Recency(bad)
            @test_throws "Recency halflife must be a positive finite number, got " *
                         "$(repr(bad)). Pass the half-life in steps of freq, e.g. " *
                         "Recency(30)." Recency(bad)
        end
        @test_throws "Recency halflife must be a number, not the Bool true. Pass the " *
                     "half-life in steps of freq, e.g. Recency(30)." Recency(true)
        @test ColumnWeights(:w).column === :w
        @test ColumnWeights(:w) === ColumnWeights(:w)
        for bad in ("w", 1, nothing)
            @test_throws ArgumentError ColumnWeights(bad)
            @test_throws "ColumnWeights needs the column name as a Symbol, got " *
                         "$(repr(bad)). Pass e.g. ColumnWeights(:w)." ColumnWeights(bad)
        end
        @test sprint(show, EqualWeights()) == "EqualWeights()"
        @test sprint(show, EqualPerSeries()) == "EqualPerSeries()"
        @test sprint(show, Recency(30)) == "Recency(30.0)"
        @test sprint(show, ColumnWeights(:w)) == "ColumnWeights(:w)"
        @test isbits(EqualWeights()) && isbits(EqualPerSeries()) && isbits(Recency(3))
        @test EqualWeights() === EqualWeights()
        for T in (EqualWeights, Recency, EqualPerSeries, ColumnWeights)
            @test T isa Type && T <: WeightSpec
        end
        @test isabstracttype(WeightSpec)
        @test !isdefined(MachineLearningForecast, :weights)
    end

    @testset "the Forecaster checks its weights" begin
        for bad in (0.5, :w, "w", nothing)
            @test_throws ArgumentError mk(Spy(); weights=bad)
            @test_throws "weights must be a weight spec such as EqualWeights(), " *
                         "Recency(30), EqualPerSeries() or ColumnWeights(:w), got " *
                         "$(repr(bad)). Pass e.g. weights=Recency(30)." mk(
                Spy(); weights=bad)
        end
        @test_throws "EqualPerSeries() gives every series the same total weight, but " *
                     "this forecaster has a single series (id=nothing). Pass " *
                     "id=:unique_id for a panel, or use weights=EqualWeights()." mk(
            Spy(); weights=EqualPerSeries())
        @test mk(Spy(); id=:unique_id, weights=EqualPerSeries()).weights ===
              EqualPerSeries()
        @test_throws "ColumnWeights(:y) is the target column: a weight equal to the " *
                     "target leaks it into the loss. Pass a separate weight column, " *
                     "e.g. ColumnWeights(:w)." mk(Spy(); weights=ColumnWeights(:y))
        @test_throws "ColumnWeights(:ds) is the time column, not a weight. Pass a " *
                     "numeric weight column, e.g. ColumnWeights(:w)." mk(
            Spy(); weights=ColumnWeights(:ds))
        @test_throws "ColumnWeights(:unique_id) is the series id column, not a weight. " *
                     "Pass a numeric weight column, e.g. ColumnWeights(:w)." mk(
            Spy(); id=:unique_id, weights=ColumnWeights(:unique_id))
        # An exogenous input may also be a weight.
        @test mk(Spy(); features=FeatureSet(Lag(1), Exogenous(:tt)),
                 weights=ColumnWeights(:tt)).weights === ColumnWeights(:tt)
        for m in (TM.LinAR(1.0, 0.0), TM.MeanModel(), SeasonalNaive(12),
                  DecisionTreeRegressor(max_depth=2, rng=StableRNG(1)),
                  EvoTreeRegressor(nrounds=2))
            @test mk(m).weights === EqualWeights()
            @test mk(m; weights=EqualWeights()).weights === EqualWeights()
        end
        for m in (TM.MeanModel(), DecisionTreeRegressor(max_depth=2, rng=StableRNG(1)),
                  RandomForestRegressor(n_trees=2, rng=StableRNG(1)))
            name = nameof(typeof(m))
            for spec in (Recency(30), ColumnWeights(:wt))
                @test_throws ArgumentError mk(m; weights=spec)
                @test_throws "weights=$spec needs a model that supports observation " *
                             "weights, but $name does not declare " *
                             "MLJModelInterface.supports_weights. Use " *
                             "weights=EqualWeights(), use a model that supports " *
                             "weights (e.g. EvoTreeRegressor), or, for your own " *
                             "model, take the weights as the fifth argument of fit, " *
                             "fit(model, verbosity, X, y, w), and declare " *
                             "MLJModelInterface.supports_weights(::Type{$name}) = " *
                             "true." mk(m; weights=spec)
            end
            @test_throws "needs a model that supports observation weights" mk(
                m; id=:unique_id, weights=EqualPerSeries())
        end
        for m in (Spy(), EvoTreeRegressor(nrounds=2), SeasonalNaive(12))
            @test mk(m; weights=Recency(30)).weights === Recency(30)
            @test mk(m; weights=ColumnWeights(:wt)).weights === ColumnWeights(:wt)
            @test mk(m; id=:unique_id, weights=EqualPerSeries()).weights ===
                  EqualPerSeries()
        end
        @test C.MLJModelInterface.supports_weights(EvoTreeRegressor()) === true
        @test C.MLJModelInterface.supports_weights(DecisionTreeRegressor()) === false
        fc = mk(Spy())
        @test !occursin("weights", sprint(show, fc))
        @test occursin(", weights=Recency(30.0)",
                       sprint(show, mk(Spy(); weights=Recency(30))))
        @test occursin(", weights=EqualPerSeries()",
                       sprint(show, mk(Spy(); id=:u, weights=EqualPerSeries())))
        @test fieldnames(Forecaster)[end - 1] === :weights
        @test :weights in C.TUNABLE_FIELDS
    end

    @testset "the default passes no weights" begin
        for (id, d) in ((nothing, sdata(40)), (:unique_id, pdata(40, 25, 12))),
            strat in (Recursive(), Direct(3))
            fits = res(mk(Spy(); id, strategy=strat), d)
            @test length(fits) == (strat isa Recursive ? 1 : 3)
            @test all(r -> r.w === nothing, fits)
            @test all(e -> e.w === nothing, wlog()[(end - length(fits) + 1):end])
            a = quiet(() -> fit(mk(Spy(); id, strategy=strat), d))
            b = quiet(() -> fit(mk(Spy(); id, strategy=strat, weights=EqualWeights()), d))
            @test isequal(forecast(a, 3), forecast(b, 3))
            @test all(isequal(x.fitresult, y.fitresult)
                      for (x, y) in zip(a.models, b.models))
        end
    end

    @testset "each weight sits on the row of its own target" begin
        for strat in (Recursive(), Direct(3)),
            (id, d, counts) in ((nothing, sdata(40), [39]),
                                (:unique_id, pdata(60, 35, 3), [59, 34, 2]))
            fc = mk(Spy(); id, strategy=strat, weights=ColumnWeights(:wt))
            for (i, r) in enumerate(res(fc, d))
                shift = strat isa Direct ? i : 1
                @test !isempty(r.y)
                @test r.w .- 5 == r.y
                @test r.y == r.X.y_lag_1 .+ shift
                @test length(r.y) == sum(max.(counts .- shift .+ 1, 0))
            end
        end
        # Two rows go to the transform and one to the lag.
        for strat in (Recursive(), Direct(3)),
            (id, d, counts) in ((nothing, sdata(40), [37]),
                                (:unique_id, pdata(40, 30, 5), [37, 27, 2]))
            fc = mk(Spy(); id, strategy=strat, transform=Difference(2),
                    features=FeatureSet(Lag(1), Exogenous(:tt)),
                    weights=ColumnWeights(:wt2))
            for (i, r) in enumerate(res(fc, d))
                shift = strat isa Direct ? i : 1
                @test r.w .- 5 == r.X.tt
                @test length(r.y) == sum(max.(counts .- shift .+ 1, 0))
            end
            @test res(fc, d)[1].X.tt[1] == 4.0
        end
    end

    @testset "Recency" begin
        T, h = 60, 10
        d = sdata(T)
        fc = mk(Spy(); weights=Recency(h))
        r = only(res(fc, d))
        @test r.y == collect(2.0:60.0)
        @test isapprox(mean(r.w), 1; rtol=1e-12)
        @test r.w[end] == maximum(r.w)
        @test ratio(r.w, r.y, h)
        @test r.w[end - h] == r.w[end] / 2
        raw = exp2.(-(T .- r.y) ./ h)
        f = quiet(() -> fit(fc, d))
        @test forecast(f, 1).y_hat == [sum(r.w .* r.y) / sum(r.w)]
        @test forecast(f, 1).y_hat[1] ≈ sum(raw .* r.y) / sum(raw) rtol = 1e-12
        # Direct: age of the target row, same for each step.
        for (i, rd) in enumerate(res(mk(Spy(); weights=Recency(h), strategy=Direct(3)), d))
            @test rd.y[end] == T && rd.w[end] == maximum(rd.w)
            @test ratio(rd.w, rd.y, h)
            @test isapprox(mean(rd.w), 1; rtol=1e-12)
        end
        # Panel: the age counts from each series' own last row.
        pd = pdata(60, 40)
        pr = only(res(mk(Spy(); id=:unique_id, weights=Recency(h)), pd))
        g = group(pr.y)
        @test isapprox(mean(pr.w), 1; rtol=1e-12)
        for k in 0:1
            @test pr.w[g .== k][end] == maximum(pr.w[g .== k])
            @test ratio(pr.w[g .== k], pr.y[g .== k], h)
        end
        solo = only(res(mk(Spy(); id=:unique_id, weights=Recency(h)), pdata(60)))
        @test isapprox(solo.w ./ solo.w[end], pr.w[g .== 0] ./ pr.w[g .== 0][end];
                       rtol=1e-12)
        # The frame's own weights are copied, never scaled in place.
        w0 = exp2.(-(10 .- (1:10)) ./ 3)
        keep = copy(w0)
        out = C._model_weights(Recency(3), w0, nothing, [10], "the model", nothing)
        @test w0 == keep && out !== w0 && isapprox(mean(out), 1; rtol=1e-12)
        out = C._model_weights(ColumnWeights(:w), w0, nothing, [10], "the model", nothing)
        @test out == keep
    end

    @testset "EqualPerSeries" begin
        for (strat, lens) in ((Recursive(), (60, 35, 12)), (Recursive(), (60, 35, 3)),
                              (Direct(3), (60, 35, 3)), (Direct(3), (60, 35, 12)))
            fc = mk(Spy(); id=:unique_id, strategy=strat, weights=EqualPerSeries())
            for (i, r) in enumerate(res(fc, pdata(lens...)))
                shift = strat isa Direct ? i : 1
                g = group(r.y)
                present = sort(unique(g))
                sums = [sum(r.w[g .== k]) for k in present]
                @test all(s -> isapprox(s, sums[1]; rtol=1e-12), sums)
                @test isapprox(mean(r.w), 1; rtol=1e-12)
                counts = [max(n - 1 - shift + 1, 0) for n in lens]
                N, S = sum(counts), count(>(0), counts)
                @test present == [k - 1 for k in eachindex(lens) if counts[k] > 0]
                for k in present
                    @test all(r.w[g .== k] .== N / (S * counts[k + 1]))
                end
            end
        end
        for strat in (Recursive(), Direct(3))
            fc = mk(Spy(); id=:unique_id, strategy=strat, weights=EqualPerSeries())
            for r in res(fc, pdata(40))
                @test r.w == ones(length(r.y))
            end
        end
    end

    @testset "ColumnWeights errors at fit" begin
        d = sdata(40)
        cw(col=:wt; kw...) = mk(Spy(); weights=ColumnWeights(col), kw...)
        withwt(d, wt) = merge(d, (wt=wt,))
        @test_throws ArgumentError fit(cw(:nope), d)
        @test_throws "ColumnWeights(:nope) needs a column :nope in the data, but the " *
                     "columns are ds, y, wt, wt2, tt. Add the column, or use another " *
                     "weight spec such as EqualWeights()." fit(cw(:nope), d)
        wm = Union{Missing,Float64}[d.wt...]
        wm[7] = missing
        @test_throws "ColumnWeights(:wt): the weight at row 7 (time $(day(7))) is " *
                     "missing. Impute it, or give it the weight 0 to leave the row out " *
                     "of the loss." fit(cw(), withwt(d, wm))
        @test_throws "ColumnWeights(:wt): the weight at row 2 (time $(day(2))) is " *
                     "\"7.0\", a String; weights must be numbers. Convert the column " *
                     "to numbers, e.g. Float64.(col)." fit(cw(), withwt(d, string.(d.wt)))
        for (bad, text) in ((NaN, "NaN, which is not finite. Replace it with a " *
                                  "finite number."),
                            (Inf, "Inf, which is not finite. Replace it with a " *
                                  "finite number."),
                            (-1.0, "-1.0, which is negative. Weights must be ≥ 0; use " *
                                   "0 to leave a row out of the loss."))
            wv = copy(d.wt)
            wv[9] = bad
            @test_throws "ColumnWeights(:wt): the weight at row 9 (time $(day(9))) is " *
                         text fit(cw(), withwt(d, wv))
        end
        # A panel names the series and the table row.
        pd = pdata(40, 30)
        wv = copy(pd.wt)
        wv[50] = NaN
        @test_throws "series unique_id=\"s2\": ColumnWeights(:wt): the weight at row 50 " *
                     "(time $(day(10))) is NaN" fit(cw(; id=:unique_id), withwt(pd, wv))
        @test_throws "series unique_id=\"s1\": ColumnWeights(:nope) needs a column" fit(
            cw(:nope; id=:unique_id), pd)
        # All zero: refused, and a Direct step names itself.
        zeros_ = "the rows the model trains on are all zero, so it has nothing to " *
                 "learn from. Give some of those rows a positive weight, or use " *
                 "another weight spec."
        @test_throws "ColumnWeights(:wt): the weights of $zeros_" fit(
            cw(), withwt(d, zeros(40)))
        wv = zeros(40)
        wv[1:3] .= 1
        @test_throws "ColumnWeights(:wt): the weights of the rows the step-3 model " *
                     "trains on are all zero" fit(cw(; strategy=Direct(3)), withwt(d, wv))
        # Zero on some rows is allowed, and so is a Bool mask.
        wv = copy(d.wt)
        wv[10] = 0
        r = only(res(cw(), withwt(d, wv)))
        @test r.w[9] == 0 && count(iszero, r.w) == 1
        r = only(res(cw(), withwt(d, d.y .> 10)))
        @test r.w == Float64.(r.y .> 10)
        # Rows the fit never trains on are never read.
        wv = copy(d.wt)
        wv[1], wv[2], wv[3] = NaN, -1.0, Inf
        r = only(res(cw(; features=FeatureSet(Lag(3))), withwt(d, wv)))
        @test r.w == r.y .+ 5
        # Under a transform the error names the user's row.
        wv = copy(d.wt)
        wv[30] = NaN
        @test_throws "ColumnWeights(:wt): the weight at row 30 (time $(day(30))) is " *
                     "NaN" fit(cw(; transform=Difference(2)), withwt(d, wv))
        wv = copy(d.wt)
        wv[3] = NaN
        r = only(res(cw(; transform=Difference(2)), withwt(d, wv)))
        @test length(r.y) == 37
    end

    @testset "forecast time and with_history need no weight column" begin
        d = sdata(40)
        for (id, d) in ((nothing, d), (:unique_id, pdata(40, 30)))
            fc = mk(Spy(); id, weights=ColumnWeights(:wt))
            f = quiet(() -> fit(fc, d))
            lean = id === nothing ? (ds=d.ds, y=d.y) :
                   (unique_id=d.unique_id, ds=d.ds, y=d.y)
            g = with_history(f, lean)
            @test isequal(forecast(f, 3), forecast(g, 3))
        end
        # Only exogenous inputs are needed in a future table.
        d = merge(sdata(40), (promo=Float64.(mod.(1:40, 3)),))
        fc = mk(Spy(); features=FeatureSet(Lag(1), Exogenous(:promo)),
                weights=ColumnWeights(:wt))
        f = fit(fc, d)
        future = (ds=day.(41:43), promo=[2.0, 0.0, 1.0])
        @test length(forecast(f, 3; future).y_hat) == 3
        @test_throws "ColumnWeights(:wt) needs a column :wt" fit(fc, (ds=d.ds, y=d.y,
                                                                      promo=d.promo))
    end

    @testset "backtest refits every fold" begin
        h = 10
        TM.clear_weight_log!()
        fc = mk(Spy(); weights=Recency(h))
        backtest(fc, sdata(60); horizon=10, initial=30, metrics=(mae,))
        log = wlog()
        @test length(log) == 3
        for (e, o) in zip(log, 30:10:50)
            @test e.y[end] == o && e.w[end] == maximum(e.w)
            @test isapprox(mean(e.w), 1; rtol=1e-12)
            @test ratio(e.w, e.y, h)
        end
        # Panel: each series counts from its own last row.
        TM.clear_weight_log!()
        pfc = mk(Spy(); id=:unique_id, weights=Recency(h))
        backtest(pfc, pdata(60, 50, 40); horizon=10, initial=30, metrics=(mae,))
        log = wlog()
        @test length(log) == 3
        for (e, o) in zip(log, 30:10:50)
            g = group(e.y)
            for k in 0:2
                yk, wk = e.y[g .== k], e.w[g .== k]
                @test yk[end] == 1000k + min(o, (60, 50, 40)[k + 1])
                @test wk[end] == maximum(wk) && ratio(wk, yk, h)
            end
            @test isapprox(mean(e.w), 1; rtol=1e-12)
        end
        # A column is read on a fold's own prefix only.
        wv = sdata(60).wt
        wv[45] = NaN
        TM.clear_weight_log!()
        cfc = mk(Spy(); weights=ColumnWeights(:wt))
        d = merge(sdata(60), (wt=wv,))
        @test_throws "ColumnWeights(:wt): the weight at row 45 (time $(day(45))) is " *
                     "NaN" backtest(cfc, d; horizon=10, initial=30, metrics=(mae,))
        @test length(wlog()) == 2
        # A row after the last training row is never read.
        wv = sdata(60).wt
        wv[55] = NaN
        r = backtest(cfc, merge(sdata(60), (wt=wv,)); horizon=10, initial=30,
                     metrics=(mae,))
        @test length(unique(r.forecasts.fold)) == 3
    end

    # A wavy series with a trend, for the real learners.
    wave(n; level, seed) = level .+ 0.2 .* (1:n) .+ 3 .* sin.(2π .* (1:n) ./ 7) .+
                           randn(StableRNG(seed), n)
    wdata(n; level=50.0, seed=1) = (ds=day.(1:n), y=wave(n; level, seed))
    function wpanel(lens...)
        ids = reduce(vcat, [fill("s$i", n) for (i, n) in enumerate(lens)])
        y = reduce(vcat, [wave(n; level=20.0 * i, seed=i) for (i, n) in enumerate(lens)])
        ds = reduce(vcat, [day.(1:n) for n in lens])
        return (unique_id=ids, ds=ds, y=y, wt=ones(length(y)))
    end
    evo() = EvoTreeRegressor(nrounds=5, seed=1)
    feats() = FeatureSet(Lag(1), Lag(2), RollingMean(3), Calendar(:dayofweek))

    @testset "reconstruct and tune carry the weights" begin
        fc = mk(evo(); features=feats(), weights=Recency(30))
        same = C.reconstruct(fc)
        @test same.weights === fc.weights
        @test C.reconstruct(fc; weights=EqualWeights()).weights === EqualWeights()
        @test C.reconstruct(fc; weights=Recency(5)).weights === Recency(5)
        @test C.reconstruct(fc; weights=Recency(5)).model === fc.model
        plain = mk(TM.MeanModel())
        @test_throws "needs a model that supports observation weights" C.reconstruct(
            plain; weights=Recency(5))
        @test_throws "needs a model that supports observation weights" C.reconstruct(
            fc; model=TM.MeanModel())
        df = wdata(120)
        base = mk(evo(); features=feats())
        r = tune(base, df; grid=(weights=[EqualWeights(), Recency(10), Recency(40)],),
                 horizon=14, initial=90)
        @test r.table.weights == [EqualWeights(), Recency(10), Recency(40)]
        @test all(ismissing, r.table.error) && all(isfinite, r.table.mean_score)
        @test r.best.weights in (EqualWeights(), Recency(10), Recency(40))
        # SeasonalNaive ignores weights: no failed candidate.
        sn = mk(evo(); features=FeatureSet(Lag(1), Lag(7)), weights=Recency(10))
        r = tune(sn, df; grid=(model=[evo(), SeasonalNaive(7)],), horizon=14, initial=90)
        @test length(r.table.mean_score) == 2 && all(ismissing, r.table.error)
        # A model without weights fails its own candidates only.
        dt = DecisionTreeRegressor(max_depth=2, rng=StableRNG(1))
        r = tune(base, df; grid=(model=[dt, evo()], weights=[Recency(10)]), horizon=14,
                 initial=90)
        @test ismissing(r.table.mean_score[1]) && isfinite(r.table.mean_score[2])
        @test occursin("needs a model that supports observation weights",
                       r.table.error[1])
        @test ismissing(r.table.error[2])
        @test_throws "all 1 tuning candidates failed to evaluate" tune(
            base, df; grid=(model=[dt], weights=[Recency(10)]), horizon=14, initial=90)
        @test_throws "needs a model that supports observation weights" tune(
            base, df; grid=(model=[dt], weights=[Recency(10)]), horizon=14, initial=90)
    end

    @testset "real learners" begin
        for (id, d) in ((nothing, wdata(100)), (:unique_id, wpanel(100, 80, 60))),
            strat in (Recursive(), Direct(2))
            eq = quiet(() -> fit(mk(evo(); id, strategy=strat, features=feats()), d))
            ones_ = quiet(() -> fit(mk(evo(); id, strategy=strat, features=feats(),
                                       weights=ColumnWeights(:wt)),
                                    id === nothing ? merge(d, (wt=ones(100),)) : d))
            @test isequal(forecast(eq, 2).y_hat, forecast(ones_, 2).y_hat)
            far = quiet(() -> fit(mk(evo(); id, strategy=strat, features=feats(),
                                     weights=Recency(1e12)), d))
            @test isapprox(forecast(far, 2).y_hat, forecast(eq, 2).y_hat; rtol=1e-6)
            rec = quiet(() -> fit(mk(evo(); id, strategy=strat, features=feats(),
                                     weights=Recency(2)), d))
            @test !isequal(forecast(rec, 2).y_hat, forecast(eq, 2).y_hat)
            @test all(isfinite, forecast(rec, 2).y_hat)
            if id !== nothing
                eqp = quiet(() -> fit(mk(evo(); id, strategy=strat, features=feats(),
                                         weights=EqualPerSeries()), d))
                @test all(isfinite, forecast(eqp, 2).y_hat)
                @test !isequal(forecast(eqp, 2).y_hat, forecast(eq, 2).y_hat)
            end
        end
        # A heavy last stretch pulls the fit toward the jump.
        jump = (ds=day.(1:100), y=[zeros(80); fill(10.0, 20)])
        jf = FeatureSet(Calendar(:dayofweek))
        flat = fit(mk(evo(); features=jf), jump)
        near = fit(mk(evo(); features=jf, weights=Recency(5)), jump)
        @test mean(forecast(near, 7).y_hat) > mean(forecast(flat, 7).y_hat)
        dt = DecisionTreeRegressor(max_depth=3, rng=StableRNG(1))
        @test all(isfinite, forecast(fit(mk(dt; features=feats()), wdata(100)), 3).y_hat)
        @test_throws "DecisionTreeRegressor does not declare" mk(dt; weights=Recency(5))
    end

    @testset "SplitConformal weights the head model only" begin
        d = sdata(60)
        TM.clear_weight_log!()
        fc = mk(Spy(); weights=Recency(10), intervals=SplitConformal(holdout=10))
        fit(fc, d)
        e = only(wlog())
        @test e.y[end] == 50 && e.w[end] == maximum(e.w) && ratio(e.w, e.y, 10)
        # A bad weight inside the holdout is never read.
        wv = copy(d.wt)
        wv[55] = NaN
        fcc = mk(Spy(); weights=ColumnWeights(:wt), intervals=SplitConformal(holdout=10))
        f = fit(fcc, merge(d, (wt=wv,)))
        @test length(forecast(f, 3).y_hat) == 3
        wv[45] = NaN
        @test_throws "ColumnWeights(:wt): the weight at row 45" fit(
            fcc, merge(d, (wt=wv,)))
        # Unit weights change neither samples nor calibration.
        w = merge(wdata(100), (wt=ones(100),))
        a = fit(mk(Spy(); features=feats(), intervals=SplitConformal(holdout=20)), w)
        b = fit(mk(Spy(); features=feats(), weights=ColumnWeights(:wt),
                   intervals=SplitConformal(holdout=20)), w)
        @test isequal(getfield(a, :calibration), getfield(b, :calibration))
        @test isequal(forecast_samples(a, 5), forecast_samples(b, 5))
        csp = ConformalSeasonalPool(12; freq=Day(1))
        @test csp.weights === EqualWeights()
    end

    @testset "nothing is mutated, and the weights see only the training rows" begin
        d = merge(wdata(100), (wt=1.0 .+ rand(StableRNG(3), 100),))
        pd = wpanel(100, 80)
        model = evo()
        proto = deepcopy(model)
        for (id, dd, spec) in ((nothing, d, Recency(7)), (nothing, d, ColumnWeights(:wt)),
                               (:unique_id, pd, EqualPerSeries()))
            before = deepcopy(dd)
            fit(mk(model; id, features=feats(), weights=spec), dd)
            @test isequal(dd, before) && model == proto
        end
        full = sdata(60)
        other = merge(full, (y=[full.y[1:50]; fill(-9.0, 10)],))
        fc = mk(Spy(); weights=Recency(7))
        a = only(res(fc, C.row_subset(full, 1:50)))
        b = only(res(fc, C.row_subset(other, 1:50)))
        @test a.w == b.w
        longer = only(res(fc, full))
        @test length(longer.w) == length(a.w) + 10
        # Each fit's weights depend only on its own training rows.
        for (lens, cut) in (((60,), (45,)), ((60, 40), (45, 30)))
            fcw = mk(Spy(); id=:unique_id, weights=Recency(7))
            for ls in (lens, cut)
                TM.clear_weight_log!()
                quiet(() -> fit(fcw, pdata(ls...)))
                r = only(wlog())
                gr = group(r.y)
                for k in 0:length(ls) - 1
                    @test ratio(r.w[gr .== k], r.y[gr .== k], 7)
                end
            end
        end
    end

    @testset "SeasonalNaive accepts a weight spec and ignores it" begin
        MMI = TM.MMI
        sn = SeasonalNaive(12)
        @test MMI.supports_weights(sn) === true
        X, y = (y_lag_12=[1.0, 2.0],), [1.0, 2.0]
        @test MMI.fit(sn, 0, X, y, [1.0, 3.0]) == MMI.fit(sn, 0, X, y)
        d = sdata(80)
        snf(spec; id=nothing) = Forecaster(SeasonalNaive(12); features=FeatureSet(Lag(12)),
                                           freq=Day(1), id, weights=spec)
        for spec in (Recency(5), ColumnWeights(:wt), EqualWeights())
            @test forecast(fit(snf(spec), d), 12) ==
                  forecast(fit(snf(EqualWeights()), d), 12)
        end
        pd = pdata(80, 60)
        for spec in (EqualPerSeries(), Recency(5), ColumnWeights(:wt))
            @test forecast(fit(snf(spec; id=:unique_id), pd), 12) ==
                  forecast(fit(snf(EqualWeights(); id=:unique_id), pd), 12)
        end
    end
end
