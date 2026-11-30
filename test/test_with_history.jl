@testset "with_history" begin
    C = MachineLearningForecast
    day(k) = Date(2022, 1, 1) + Day(k - 1)
    wave(n, level; seed) = level .+ 0.3 .* (1:n) .+ 3 .* sin.(2π .* (1:n) ./ 7) .+
                           randn(StableRNG(seed), n)
    Y = wave(150, 100.0; seed=1)
    PY = Dict("a" => wave(150, 100.0; seed=2), "b" => wave(150, 20.0; seed=3),
              "c" => wave(150, 60.0; seed=4), "d" => wave(150, 40.0; seed=5))
    # Rows a:b of one series, on the day grid.
    sdata(a, b) = (ds=[day(k) for k in a:b], y=Y[a:b])
    # Each part is `id => (first day, last day)`.
    function pdata(parts...)
        ids = String[]; ds = Date[]; y = Float64[]
        for (id, (a, b)) in parts
            append!(ids, fill(id, b - a + 1))
            append!(ds, [day(k) for k in a:b])
            append!(y, PY[id][a:b])
        end
        return (unique_id=ids, ds=ds, y=y)
    end
    promo(ks) = Float64.(mod.(ks, 3))
    daynum(t) = Dates.value(t - day(1)) + 1
    withpromo(d) = merge(d, (promo=promo(daynum.(d.ds)),))
    function futurefor(f, h)
        ds = reduce(vcat, [[s.t_last + Day(i) for i in 1:h] for s in f.series])
        pr = promo(daynum.(ds))
        f.spec.id === nothing && return (ds=ds, promo=pr)
        return (unique_id=reduce(vcat, [fill(s.id, h) for s in f.series]), ds=ds,
                promo=pr)
    end
    spec(model; id=nothing, freq=Day(1),
         features=FeatureSet(Lag(1), Lag(2), RollingMean(3)), kw...) =
        Forecaster(model; features, freq, id, kw...)
    trees() = (DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)),
               EvoTreeRegressor(nrounds=5, seed=1))
    same(a::SeriesState, b::SeriesState) =
        all(isequal(getfield(a, n), getfield(b, n)) for n in fieldnames(SeriesState))
    same(a::Vector{SeriesState}, b::Vector{SeriesState}) =
        length(a) == length(b) && all(same(x, y) for (x, y) in zip(a, b))
    # The state a fit would build, from the transform alone.
    function handstate(f, id, yv, a, b)
        z, st = C.fit_transform(f.spec.transform, yv)
        first_z = day(a + C.dropped_rows(f.spec.transform))
        return SeriesState(id, yv, day(b), day(a), b - a + 1, z, st,
                           Dates.value(first_z - f.origin))
    end
    LinAR, MeanModel = TestModels.LinAR, TestModels.MeanModel
    fixmsg = "Provide a longer history: the trained models fix the feature set."

    @testset "the same data gives the same forecasts and states" begin
        singled = sdata(1, 70)
        paneld = pdata("a" => (1, 70), "b" => (11, 60), "c" => (6, 65))
        for m in trees(), strat in (Recursive(), Direct(3)),
            tr in (NoTransform(), LastScale(3),
                   TransformChain(LastScale(3), Difference(2)))
            hs = strat isa Recursive ? (1, 3, 7) : (1, 3)
            for (id, d) in ((nothing, singled), (:unique_id, paneld))
                f = fit(spec(m; id, strategy=strat, transform=tr), d)
                g = with_history(f, d)
                @test typeof(g) == typeof(f)
                @test same(g.series, f.series)
                @test g.origin == f.origin
                for h in hs
                    @test isequal(forecast(g, h), forecast(f, h))
                end
            end
        end
        # Exogenous: `future` follows the new end.
        for m in trees(), id in (nothing, :unique_id)
            d = withpromo(id === nothing ? singled : paneld)
            f = fit(spec(m; id, features=FeatureSet(Lag(1), Exogenous(:promo))), d)
            g = with_history(f, d)
            @test same(g.series, f.series)
            @test isequal(forecast(g, 3; future=futurefor(g, 3)),
                          forecast(f, 3; future=futurefor(f, 3)))
        end
    end

    @testset "skipped series warn as fit does and the equality holds" begin
        d = pdata("a" => (1, 70), "b" => (11, 60), "d" => (1, 2))
        fc = spec(trees()[1]; id=:unique_id)
        w = (:warn, "skipping 1 series with fewer than 4 rows, which is the minimum " *
             "the feature set needs: unique_id=\"d\" (2 rows)")
        f = @test_logs w fit(fc, d)
        g = @test_logs w with_history(f, d)
        @test nseries(g) == 2 && [s.id for s in g.series] == ["a", "b"]
        @test same(g.series, f.series)
        @test isequal(forecast(g, 3), forecast(f, 3))
    end

    @testset "appended rows equal a hand-built state" begin
        for strat in (Recursive(), Direct(3)),
            tr in (NoTransform(), LastScale(3),
                   TransformChain(LastScale(3), Difference(2)))
            fc = spec(trees()[1]; strategy=strat, transform=tr)
            f = fit(fc, sdata(1, 60))
            g = with_history(f, sdata(1, 90))
            want = FittedForecaster(f.spec, f.models,
                                    [handstate(f, nothing, Y[1:90], 1, 90)],
                                    f.feature_names, Matrix{Float64}[], f.origin)
            @test same(g.series, want.series)
            @test g.n_train == 90 && g.t_last == day(90)
            @test isequal(forecast(g, 3), forecast(want, 3))

            fp = spec(trees()[1]; id=:unique_id, strategy=strat, transform=tr)
            f = fit(fp, pdata("a" => (1, 60), "b" => (11, 50)))
            g = with_history(f, pdata("a" => (1, 90), "b" => (11, 80)))
            want = FittedForecaster(f.spec, f.models,
                                    [handstate(f, "a", PY["a"][1:90], 1, 90),
                                     handstate(f, "b", PY["b"][11:80], 11, 80)],
                                    f.feature_names, Matrix{Float64}[], f.origin)
            @test same(g.series, want.series)
            @test isequal(forecast(g, 3), forecast(want, 3))
        end
        # A frozen mean model: old mean on the new grid.
        fm = fit(spec(MeanModel(); features=FeatureSet(Lag(1))), sdata(1, 60))
        out = forecast(with_history(fm, sdata(1, 90)), 5)
        @test out.y_hat == fill(only(fm.models).fitresult, 5)
        @test out.y_hat ≈ fill(sum(Y[2:60]) / 59, 5)
        @test out.ds == [day(k) for k in 91:95]
        # A linear model reads the new last value.
        fl = fit(spec(LinAR(0.5, 2.0); features=FeatureSet(Lag(1))), sdata(1, 60))
        @test forecast(with_history(fl, sdata(1, 90)), 1).y_hat == [0.5 * Y[90] + 2.0]
        @test forecast(fl, 1).y_hat == [0.5 * Y[60] + 2.0]
    end

    @testset "the models are neither refit nor copied" begin
        for strat in (Recursive(), Direct(3))
            f = fit(spec(TestModels.KeepTrain(); features=FeatureSet(Lag(1)),
                         strategy=strat), sdata(1, 60))
            g = with_history(f, sdata(1, 90))
            @test g.models === f.models
            @test all(g.models[i].fitresult === f.models[i].fitresult
                      for i in eachindex(f.models))
            @test g.feature_names === f.feature_names
            @test g.spec === f.spec
            TestModels.FIT_COUNT[] = 0
            fc = fit(spec(TestModels.CountFit(); features=FeatureSet(Lag(1)),
                          strategy=strat), sdata(1, 60))
            n = TestModels.FIT_COUNT[]
            @test n == (strat isa Recursive ? 1 : 3)
            with_history(fc, sdata(1, 90))
            with_history(fc, sdata(1, 70))
            @test TestModels.FIT_COUNT[] == n
        end
    end

    @testset "the forecast starts at the new end" begin
        f = fit(spec(trees()[1]), sdata(1, 60))
        g = with_history(f, sdata(1, 90))
        @test forecast(g, 3).ds == [day(k) for k in 91:93]
        @test (g.t_start, g.t_last, g.n_train) == (day(1), day(90), 90)
        @test (f.t_start, f.t_last, f.n_train) == (day(1), day(60), 60)
        # A history that starts later moves t_start.
        g = with_history(f, sdata(11, 90))
        @test (g.t_start, g.t_last, g.n_train) == (day(11), day(90), 80)
        @test only(g.series).step0 == 10
        # A month-end grid, from a 31-day month.
        mt(k) = Date(2020, 1, 31) + Month(k - 1)
        ym = wave(60, 50.0; seed=6)
        mdata(a, b) = (ds=[mt(k) for k in a:b], y=ym[a:b])
        for m in trees()
            fm = fit(spec(m; freq=Month(1)), mdata(1, 40))
            g = with_history(fm, mdata(1, 50))
            @test forecast(g, 2).ds == [mt(51), mt(52)] == [Date(2024, 3, 31),
                                                              Date(2024, 4, 30)]
            @test (g.t_start, g.t_last, g.n_train) == (mt(1), mt(50), 50)
            g = with_history(fm, mdata(13, 50))
            @test forecast(g, 2).ds == [mt(51), mt(52)]
            @test only(g.series).step0 == 12
        end
    end

    @testset "the transform is refitted from the new history" begin
        fl = fit(spec(LinAR(1.0, 0.0); features=FeatureSet(Lag(1)),
                      transform=LastScale(3)), sdata(1, 60))
        g = with_history(fl, sdata(1, 90))
        @test g.transform_state ≈ sum(Y[88:90]) / 3
        @test fl.transform_state ≈ sum(Y[58:60]) / 3
        @test g.z_history ≈ Y[1:90] ./ g.transform_state
        @test forecast(g, 2).y_hat ≈ fill(Y[90], 2)
        fm = fit(spec(LinAR(1.0, 0.0); features=FeatureSet(Lag(1)),
                      transform=MeanScale()), sdata(1, 60))
        g = with_history(fm, sdata(1, 90))
        @test g.transform_state ≈ sum(Y[1:90]) / 90
        # A front trim: steps count from the kept origin.
        fd = fit(spec(trees()[1]; features=FeatureSet(Lag(1)),
                      transform=Difference(12)), sdata(1, 60))
        @test fd.origin == day(13)
        for k in (0, 5, 12)
            g = with_history(fd, sdata(1 + k, 90))
            @test only(g.series).step0 == k
            @test length(g.z_history) == 90 - k - 12
            @test g.t_start == day(1 + k) && g.n_train == 90 - k
        end
    end

    @testset "the origin after fit and with_history" begin
        for m in trees()
            f = fit(spec(m; features=FeatureSet(Lag(1))), sdata(1, 60))
            @test f.origin == day(1)
            fd = fit(spec(m; features=FeatureSet(Lag(1)), transform=Difference(12)),
                     sdata(1, 60))
            @test fd.origin == day(13) && fd.origin isa Date
            # Kept, also through a chain.
            g = with_history(fd, sdata(1, 80))
            @test g.origin == fd.origin
            @test with_history(g, sdata(1, 100)).origin == fd.origin
            # Earliest usable series; a skipped one does not move it.
            p = pdata("a" => (6, 60), "b" => (3, 60), "c" => (1, 3))
            fp = @test_logs (:warn, r"skipping 1 series") fit(
                spec(m; id=:unique_id, features=FeatureSet(Lag(1), Lag(2), Lag(3))), p)
            @test fp.origin == day(3)
            gp = @test_logs (:warn, r"skipping 1 series") with_history(fp, p)
            @test gp.origin == day(3)
        end
        fs = fit(spec(MeanModel(); features=FeatureSet(Lag(1)),
                      intervals=SplitConformal(holdout=12)), sdata(1, 60))
        @test fs.origin == day(1)
        monthly = collect(Date(2015, 1, 1):Month(1):Date(2019, 12, 1))
        fcsp = fit(ConformalSeasonalPool(12; freq=Month(1), rng=StableRNG(9)),
                   (ds=monthly, y=wave(60, 50.0; seed=7)))
        @test fcsp.origin == monthly[1]
        # A forecaster built by hand has no origin.
        f = fit(spec(MeanModel(); features=FeatureSet(Lag(1))), sdata(1, 60))
        hand4 = FittedForecaster(f.spec, f.models, f.series, f.feature_names)
        hand5 = FittedForecaster(f.spec, f.models, f.series, f.feature_names,
                                 Matrix{Float64}[])
        @test hand4.origin === nothing && hand5.origin === nothing
        @test_throws MethodError FittedForecaster(f.spec, f.models, f.series, "names")
        msg = "with_history needs the training origin, but this FittedForecaster has " *
              "`origin === nothing` because it was built by hand without one. Fit it " *
              "with `fit`, or pass the origin as the sixth argument of " *
              "FittedForecaster."
        @test_throws msg with_history(hand4, sdata(1, 70))
        @test_throws msg with_history(hand5, sdata(1, 70))
    end

    @testset "exogenous columns are not read from the history" begin
        for m in trees(), id in (nothing, :unique_id)
            fx = spec(m; id, features=FeatureSet(Lag(1), Exogenous(:promo)))
            d0 = id === nothing ? sdata(1, 60) : pdata("a" => (1, 60), "b" => (11, 50))
            d1 = id === nothing ? sdata(1, 90) : pdata("a" => (1, 90), "b" => (11, 80))
            f = fit(fx, withpromo(d0))
            # No exogenous column at all.
            g = with_history(f, d1)
            # A `missing` in it.
            pr = Vector{Union{Missing,Float64}}(promo(daynum.(d1.ds)))
            pr[[2, 5, end]] .= missing
            gm = with_history(f, merge(d1, (promo=pr,)))
            @test same(gm.series, g.series)
            ok = futurefor(g, 3)
            @test isequal(forecast(g, 3; future=ok), forecast(gm, 3; future=ok))
            @test_throws "forecast() was called without `future`" forecast(g, 3)
            # The old grid does not serve the new end.
            old = futurefor(f, 3)
            err = try forecast(g, 3; future=old) catch e e end
            @test err isa ArgumentError
            @test occursin(id === nothing ? "`future` is missing 3 of the 3 timestamps" :
                           "`future` has no row for unique_id=\"a\" at $(day(91))",
                           err.msg)
        end
    end

    @testset "the kept origin is not recomputed" begin
        feats = FeatureSet(Lag(1), Fourier(7, 1))
        fe = spec(TestModels.EchoColumn(:fourier_7_0_sin_1); id=:unique_id,
                  features=feats)
        @test C.outputnames(Fourier(7, 1)) == [:fourier_7_0_sin_1, :fourier_7_0_cos_1]
        f = fit(fe, pdata("a" => (1, 80), "b" => (11, 80), "c" => (6, 80)))
        @test f.origin == day(1)
        # The origin's series is gone; `b` loses 3 front rows.
        trimmed = pdata("b" => (14, 90), "c" => (6, 90))
        g = with_history(f, trimmed)
        @test [s.step0 for s in g.series] == [13, 5]
        @test g.origin == day(1)
        want = [sin(2π * mod(k - 1, 7.0) / 7.0) for k in 91:93]
        out = forecast(g, 3)
        @test out.y_hat ≈ [want; want]
        # Recomputing the origin would shift the phase.
        shifted = [sin(2π * mod(k - 6, 7.0) / 7.0) for k in 91:93]
        @test !(out.y_hat ≈ [shifted; shifted])
        # The same forecast as the untrimmed history.
        gu = with_history(f, pdata("b" => (11, 90), "c" => (6, 90)))
        @test isequal(out, forecast(gu, 3))
        @test [s.step0 for s in gu.series] == [10, 5]
        # A single series trimmed by a period's non-multiple.
        fs = fit(spec(TestModels.EchoColumn(:fourier_7_0_sin_1); features=feats),
                 sdata(1, 60))
        gs = with_history(fs, sdata(4, 80))
        @test only(gs.series).step0 == 3
        want = [sin(2π * mod(k - 1, 7.0) / 7.0) for k in 81:83]
        @test forecast(gs, 3).y_hat ≈ want
    end

    @testset "panels: ragged, new ids, missing ids, order" begin
        d0 = pdata("a" => (1, 60), "b" => (11, 50), "c" => (6, 55))
        for m in trees(), strat in (Recursive(), Direct(3))
            f = fit(spec(m; id=:unique_id, strategy=strat), d0)
            d1 = pdata("a" => (1, 90), "b" => (11, 70), "c" => (6, 100))
            g = with_history(f, d1)
            @test [s.id for s in g.series] == ["a", "b", "c"]
            @test [s.t_last for s in g.series] == [day(90), day(70), day(100)]
            @test same(g.series, fit(f.spec, d1).series)
            # Rows in any order.
            perm = shuffle(StableRNG(3), 1:length(d1.y))
            shuf = map(v -> v[perm], d1)
            # Series come in order of first appearance; compare by id.
            gs = with_history(f, shuf)
            @test sort([s.id for s in gs.series]) == ["a", "b", "c"]
            @test all(same(s, only(filter(t -> t.id == s.id, g.series)))
                      for s in gs.series)
            o1, o2 = forecast(gs, 3), forecast(g, 3)
            @test all(isequal(o1.y_hat[o1.unique_id .== i], o2.y_hat[o2.unique_id .== i]) &&
                      isequal(o1.ds[o1.unique_id .== i], o2.ds[o2.unique_id .== i])
                      for i in ("a", "b", "c"))
            # An id of `f` that `data` lacks is dropped.
            gac = with_history(f, pdata("a" => (1, 90), "c" => (6, 100)))
            @test nseries(gac) == 2
            out = forecast(gac, 3)
            @test unique(out.unique_id) == ["a", "c"]
            full = forecast(g, 3)
            keep = full.unique_id .!= "b"
            @test isequal(out.y_hat, full.y_hat[keep])
            @test isequal(out.ds, full.ds[keep])
        end
        # A new id is a cold start under its own scale.
        fs = fit(spec(LinAR(1.0, 0.0); id=:unique_id, features=FeatureSet(Lag(1)),
                      transform=MeanScale()), pdata("a" => (1, 60), "b" => (11, 50)))
        g = with_history(fs, pdata("a" => (1, 60), "b" => (11, 50), "c" => (1, 40)))
        @test nseries(g) == 3 && [s.id for s in g.series] == ["a", "b", "c"]
        out = forecast(g, 3)
        @test out.y_hat[7:9] ≈ fill(PY["c"][40], 3)
        base = forecast(with_history(fs, pdata("a" => (1, 60), "b" => (11, 50))), 3)
        @test isequal(out.y_hat[1:6], base.y_hat)
        @test g.series[3].transform_state ≈ sum(PY["c"][1:40]) / 40
        # A series of exactly minhistory + 1 rows forecasts.
        for m in trees(), strat in (Recursive(), Direct(3))
            f = fit(spec(m; id=:unique_id, strategy=strat), d0)
            g = with_history(f, pdata("a" => (1, 70), "d" => (1, 4)))
            out = forecast(g, 3)
            @test nseries(g) == 2 && all(isfinite, out.y_hat) && length(out.y_hat) == 6
            @test out.ds[4:6] == [day(5), day(6), day(7)]
            f1 = fit(spec(m; strategy=strat), sdata(1, 60))
            g1 = with_history(f1, sdata(1, 4))
            @test forecast(g1, 3).ds == [day(5), day(6), day(7)]
            @test all(isfinite, forecast(g1, 3).y_hat)
        end
        # Series too short for the feature set are skipped.
        f = fit(spec(trees()[1]; id=:unique_id), d0)
        w = (:warn, "skipping 1 series with fewer than 4 rows, which is the minimum " *
             "the feature set needs: unique_id=\"d\" (3 rows)")
        g = @test_logs w with_history(f, pdata("a" => (1, 70), "d" => (1, 3)))
        @test nseries(g) == 1
        @test_throws("with_history: no series has enough rows to train on: the " *
                     "feature set needs 3 history rows before the first usable row, " *
                     "and the longest series has 3. $fixmsg",
                     with_history(f, pdata("a" => (1, 3), "d" => (1, 2))))
    end

    @testset "intervals" begin
        noise = randn(StableRNG(1), 60)
        monthly = collect(Date(2015, 1, 1):Month(1):Date(2019, 12, 1))
        yseas = [50 + 10 * sin(2π * i / 12) + 0.2i + noise[i] for i in 1:60]
        csp(; kw...) = ConformalSeasonalPool(12; freq=Month(1), rng=StableRNG(9), kw...)
        d = (ds=monthly, y=yseas)
        f = fit(csp(), (ds=monthly[1:48], y=yseas[1:48]))
        g = with_history(f, d)
        r = fit(f.spec, d)
        @test same(g.series, r.series)
        @test isequal(forecast(g, 6; levels=(80, 95)), forecast(r, 6; levels=(80, 95)))
        @test isequal(forecast_samples(g, 6), forecast_samples(r, 6))
        @test forecast(g, 6; levels=(80, 95)).ds[1] == Date(2020, 1, 1)
        pd = (unique_id=[fill("a", 60); fill("b", 50)], ds=[monthly; monthly[11:60]],
              y=[yseas; yseas[11:60] .+ 5])
        pf = fit(csp(id=:unique_id), (unique_id=[fill("a", 48); fill("b", 38)],
                                      ds=[monthly[1:48]; monthly[11:48]],
                                      y=[yseas[1:48]; yseas[11:48] .+ 5]))
        pg = with_history(pf, pd)
        pr = fit(pf.spec, pd)
        @test isequal(forecast(pg, 6; levels=(80, 95)), forecast(pr, 6; levels=(80, 95)))
        @test isequal(forecast_samples(pg, 6), forecast_samples(pr, 6))
        # SplitConformal is refused, single and panel.
        msg = "intervals=SplitConformal(holdout=20) cannot be used with " *
              "`with_history`: its errors measure the head model on the holdout of " *
              "the data it was fitted on, which a new history does not change. Refit " *
              "with `fit(f.spec, data)`."
        for m in (MeanModel(), trees()[1])
            fs = fit(spec(m; features=FeatureSet(Lag(1)),
                          intervals=SplitConformal(holdout=20)), sdata(1, 70))
            @test_throws msg with_history(fs, sdata(1, 90))
            fp = fit(spec(m; id=:unique_id, features=FeatureSet(Lag(1)),
                          intervals=SplitConformal(holdout=20)),
                     pdata("a" => (1, 70), "b" => (1, 70)))
            @test_throws msg with_history(fp, pdata("a" => (1, 90), "b" => (1, 90)))
        end
    end

    @testset "errors name the value and the fix" begin
        feats = FeatureSet(Lag(1), Lag(2), RollingMean(3))
        # The first transformed value must not precede the origin.
        for m in trees()
            f = fit(spec(m), sdata(21, 80))
            @test f.origin == day(21)
            @test with_history(f, sdata(21, 90)) isa FittedForecaster
            @test with_history(f, sdata(30, 90)) isa FittedForecaster
            @test_throws("with_history: the first transformed value is at 2022-01-01 " *
                         "(the series starts at 2022-01-01), before the training " *
                         "origin 2022-01-21, so the step counter would go negative. " *
                         "The earliest allowed first row is 2022-01-21 (the origin " *
                         "minus the 0 rows the transform drops): drop the rows before " *
                         "2022-01-21, or refit with `fit(f.spec, data)`.",
                         with_history(f, sdata(1, 80)))
            fd = fit(spec(m; transform=Difference(12)), sdata(21, 80))
            @test fd.origin == day(33)
            # First row before the origin, first z value on it.
            @test with_history(fd, sdata(21, 80)) isa FittedForecaster
            @test only(with_history(fd, sdata(25, 90)).series).step0 == 4
            @test_throws("with_history: the first transformed value is at 2022-02-01 " *
                         "(the series starts at 2022-01-20), before the training " *
                         "origin 2022-02-02, so the step counter would go negative. " *
                         "The earliest allowed first row is 2022-01-21 (the origin " *
                         "minus the 12 rows the transform drops): drop the rows " *
                         "before 2022-01-21, or refit with `fit(f.spec, data)`.",
                         with_history(fd, sdata(20, 80)))
        end
        # A panel names the series.
        fp = fit(spec(trees()[1]; id=:unique_id), pdata("a" => (21, 80), "b" => (21, 80)))
        @test_throws("with_history: series unique_id=\"b\": the first transformed " *
                     "value is at 2022-01-10 (the series starts at 2022-01-10), " *
                     "before the training origin 2022-01-21",
                     with_history(fp, pdata("a" => (21, 90), "b" => (10, 90))))
        @test with_history(fp, pdata("a" => (30, 90), "b" => (25, 90))) isa
              FittedForecaster
        # The time type must be the trained one.
        f = fit(spec(trees()[1]), sdata(21, 80))
        asdt = (ds=DateTime.(sdata(21, 80).ds), y=Y[21:80])
        @test_throws("with_history: the time column :ds has element type DateTime, " *
                     "but the models were trained on Date timestamps (origin " *
                     "2022-01-21). Convert it (e.g. `Date.(col)` / `DateTime.(col)`) " *
                     "so timestamps compare equal.", with_history(f, asdt))
        fdt = fit(spec(trees()[1]), asdt)
        @test_throws("with_history: the time column :ds has element type Date, but " *
                     "the models were trained on DateTime timestamps (origin " *
                     "2022-01-21T00:00:00).", with_history(fdt, sdata(21, 80)))
        @test_throws("with_history: series unique_id=\"a\": the time column :ds has " *
                     "element type DateTime",
                     with_history(fp, merge(pdata("a" => (21, 80)),
                                            (ds=DateTime.(pdata("a" => (21, 80)).ds),))))
        # Too short: `with_history` and `fit` give other fixes.
        f = fit(spec(trees()[1]), sdata(1, 60))
        shortfit = "not enough data: the feature set needs 3 history rows before the " *
                   "first usable training row, but the data has only 3 rows. Provide " *
                   "at least 4 rows or reduce lags/windows."
        @test_throws shortfit fit(f.spec, sdata(1, 3))
        shortwh = "with_history: " * replace(shortfit, r"Provide at least.*$" => fixmsg)
        @test_throws shortwh with_history(f, sdata(1, 3))
        fdrop = fit(spec(trees()[1]; features=FeatureSet(Lag(1)),
                         transform=Difference(2)), sdata(1, 60))
        @test_throws("with_history: not enough data: the feature set needs 1 history " *
                     "rows and the transform drops 2, so a series needs at least 4 " *
                     "rows, but the data has only 3 rows. $fixmsg",
                     with_history(fdrop, sdata(1, 3)))
        @test with_history(fdrop, sdata(1, 4)) isa FittedForecaster
        # A transform dropping undeclared rows, one series.
        fq = fit(spec(trees()[1]; features=FeatureSet(Lag(1)),
                      transform=TestModels.QuietDrop(3)), sdata(1, 30))
        quiet = "the feature set needs 1 history rows before the first usable " *
                "training row, but the data has only 1 rows after the transform, " *
                "which dropped 3 of the 4 rows and declares 0 in `dropped_rows`."
        @test_throws "not enough data: $quiet Provide at least 5 rows (if the " *
                     "transform always drops 3), reduce lags/windows, or make " *
                     "`dropped_rows` return the rows the transform drops." fit(
            fq.spec, sdata(1, 4))
        @test_throws "with_history: not enough data: $quiet $fixmsg" with_history(
            fq, sdata(1, 4))
        @test with_history(fq, sdata(1, 5)) isa FittedForecaster
        # And on a panel.
        fqp = fit(spec(trees()[1]; id=:unique_id, features=FeatureSet(Lag(1)),
                       transform=TestModels.QuietDrop(3)),
                  pdata("a" => (1, 30), "b" => (1, 30)))
        quietp = "no series has enough rows to train on: the feature set needs 1 " *
                 "history rows before the first usable row, but series " *
                 "unique_id=\"a\" has only 1 rows after the transform, which dropped " *
                 "3 of its 4 rows and declares 0 in `dropped_rows`."
        @test_throws("$quietp Provide at least 5 rows in that series (if the transform " *
                     "always drops 3), reduce lags/windows, or make `dropped_rows` " *
                     "return the rows the transform drops.",
                     fit(fqp.spec, pdata("a" => (1, 4), "b" => (1, 3))))
        @test_throws("with_history: $quietp $fixmsg",
                     with_history(fqp, pdata("a" => (1, 4), "b" => (1, 3))))
        # Without a transform the panel text is the old one in both.
        fpp = fit(spec(trees()[1]; id=:unique_id), pdata("a" => (1, 30), "b" => (1, 30)))
        oldp = "no series has enough rows to train on: the feature set needs 3 " *
               "history rows before the first usable row, and the longest series has 3."
        @test_throws "$oldp Provide longer series or reduce lags/windows." fit(
            fpp.spec, pdata("a" => (1, 3), "b" => (1, 2)))
        @test_throws "with_history: $oldp $fixmsg" with_history(
            fpp, pdata("a" => (1, 3), "b" => (1, 2)))
        # The data must be a table with the columns the spec reads.
        @test_throws "time column :ds not found in the data" with_history(
            f, (t=sdata(1, 70).ds, y=Y[1:70]))
        @test_throws "target column :y not found in the data" with_history(
            f, (ds=sdata(1, 70).ds, v=Y[1:70]))
        @test_throws "id column :unique_id not found in the data" with_history(
            fpp, sdata(1, 70))
        @test_throws "time column :ds not found in the data" with_history(
            fpp, (unique_id=["a"], t=[day(1)], y=[1.0]))
        @test_throws "expected a Tables.jl-compatible table" with_history(f, 1)
        @test_throws "time column :ds is empty" with_history(
            f, (ds=Date[], y=Float64[]))
        @test_throws "the panel is empty: no rows found in the id column :unique_id" (
            with_history(fpp, (unique_id=String[], ds=Date[], y=Float64[])))
        # Targets and time columns are checked as `fit` checks them.
        d = sdata(1, 70)
        ym = Vector{Union{Missing,Float64}}(d.y); ym[5] = missing
        @test_throws "with_history: target column :y contains missing values (first " *
                     "at row 5)" with_history(f, (ds=d.ds, y=ym))
        yn = copy(d.y); yn[5] = NaN
        @test_throws "with_history: target column :y contains the non-finite value " *
                     "NaN at row 5" with_history(f, (ds=d.ds, y=yn))
        @test_throws "with_history: target column :y has element type String" with_history(
            f, (ds=d.ds, y=string.(d.y)))
        pd = pdata("a" => (1, 70), "b" => (11, 60))
        pn = copy(pd.y); pn[75] = NaN
        @test_throws("with_history: series unique_id=\"b\": target column :y contains " *
                     "the non-finite value NaN at row 75",
                     with_history(fpp, merge(pd, (y=pn,))))
        swapped = copy(d.ds); swapped[3], swapped[4] = swapped[4], swapped[3]
        @test_throws "time column :ds is not sorted; row 4" with_history(
            f, (ds=swapped, y=d.y))
        dup = copy(d.ds); dup[4] = dup[3]
        @test_throws "time column :ds has 1 duplicate timestamp" with_history(
            f, (ds=dup, y=d.y))
        gap = [d.ds[1:9]; d.ds[11:70]]
        @test_throws "time column :ds has 1 gap for freq=1 day; first gap after " *
                     "2022-01-09" with_history(f, (ds=gap, y=Y[[1:9; 11:70]]))
        week(k) = day(1) + Week(k - 1)
        fw = fit(spec(trees()[1]; freq=Week(1)), (ds=[week(k) for k in 1:30], y=Y[1:30]))
        off = [week(k) for k in 1:20]; off[5] += Day(1)
        @test_throws "does not lie on the freq=1 week grid" with_history(
            fw, (ds=off, y=Y[1:20]))
        # A panel names the series.
        hole = setdiff(1:length(pd.y), 75)
        @test_throws "series unique_id=\"b\": time column :ds has 1 gap" with_history(
            fpp, map(v -> v[hole], pd))
        # The horizon and `future` are checked at forecast time.
        fdir = fit(spec(trees()[1]; strategy=Direct(3)), sdata(1, 60))
        gdir = with_history(fdir, sdata(1, 90))
        @test_throws "strategy=Direct(3) was fit with max_horizon=3 but forecast(h=4) " *
                     "was requested. Refit with Direct(4) or use Recursive()." forecast(
            gdir, 4)
        fx = fit(spec(trees()[1]; features=FeatureSet(Lag(1), Exogenous(:promo))),
                 withpromo(sdata(1, 60)))
        @test_throws "forecast() was called without `future`" forecast(
            with_history(fx, sdata(1, 90)), 3)
    end

    @testset "f is unchanged, data is not kept, f's history is not read" begin
        for m in trees(), id in (nothing, :unique_id)
            d0 = id === nothing ? sdata(1, 60) : pdata("a" => (1, 60), "b" => (11, 50))
            d1 = id === nothing ? sdata(1, 90) : pdata("a" => (1, 90), "b" => (11, 80))
            f = fit(spec(m; id, transform=LastScale(3)), d0)
            f0 = deepcopy(f)
            g = with_history(f, d1)
            @test same(f.series, f0.series) && f.origin == f0.origin
            @test isequal(forecast(f, 3), forecast(f0, 3))
            # The history is copied: changing `data` later spares g.
            data = map(copy, d1)
            g = with_history(f, data)
            @test isequal(data, d1)
            want = forecast(g, 3)
            nstates = deepcopy(g.series)
            data.y .= NaN
            @test same(g.series, nstates) && isequal(forecast(g, 3), want)
            @test all(s -> s.y_history !== data.y, g.series)
            @test all(isfinite, g.series[1].y_history)
            # Another series' values do not reach this one.
            if id !== nothing
                jb = copy(d1.y); jb[d1.unique_id .== "b"] .*= 1e3
                o1 = forecast(with_history(f, merge(d1, (y=jb,))), 3)
                o2 = forecast(with_history(f, d1), 3)
                @test isequal(o1.y_hat[o1.unique_id .== "a"],
                              o2.y_hat[o2.unique_id .== "a"])
                @test !isequal(o1.y_hat[o1.unique_id .== "b"],
                               o2.y_hat[o2.unique_id .== "b"])
            end
            # f's own history is not read.
            junk_states = [SeriesState(s.id, fill(NaN, length(s.y_history)), s.t_last,
                                       s.t_start, s.n_train,
                                       fill(NaN, length(s.z_history)), nothing, s.step0)
                           for s in f.series]
            jf = FittedForecaster(f.spec, f.models, junk_states, f.feature_names,
                                  Matrix{Float64}[], f.origin)
            gj = with_history(jf, d1)
            @test same(gj.series, with_history(f, d1).series)
            @test isequal(forecast(gj, 3), forecast(with_history(f, d1), 3))
        end
        # A history that ends before the training end is allowed.
        f = fit(spec(trees()[1]), sdata(1, 80))
        g = with_history(f, sdata(1, 60))
        @test g.t_last == day(60) < f.t_last
        @test forecast(g, 2).ds == [day(61), day(62)]
        # show reports the history's rows.
        gs = with_history(fit(spec(trees()[1]), sdata(1, 60)), sdata(1, 90))
        @test occursin("trained on 90 rows ending $(day(90))", sprint(show, gs))
    end
end
