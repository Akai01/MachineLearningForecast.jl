@testset "MonthEnd" begin
    C = MachineLearningForecast
    LinAR = TestModels.LinAR
    # The oracle: month ends from the calendar, not from MonthEnd.
    eom(d::Date) = lastdayofmonth(d)
    eom(d::DateTime) = DateTime(lastdayofmonth(Date(d)), Time(d))
    grid(t0, n; k=1) = [eom(firstdayofmonth(t0) + Month(g * k)) for g in 0:(n - 1)]
    grid(t0::DateTime, n; k=1) =
        [eom(DateTime(firstdayofmonth(Date(t0)) + Month(g * k), Time(t0)))
         for g in 0:(n - 1)]
    wave(n, level; seed) = level .+ 0.2 .* (1:n) .+ 3 .* sin.(2π .* (1:n) ./ 12) .+
                           randn(StableRNG(seed), n)
    trees() = (DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)),
               EvoTreeRegressor(nrounds=5, seed=1))
    spec(model; id=nothing, freq=MonthEnd(1), features=FeatureSet(Lag(1), Lag(2)), kw...) =
        Forecaster(model; features, freq, id, kw...)
    same(a::SeriesState, b::SeriesState) =
        all(isequal(getfield(a, n), getfield(b, n)) for n in fieldnames(SeriesState))
    errtext(f) = try f(); "(no error)" catch e
        e isa ArgumentError ? e.msg : rethrow()
    end

    @testset "construction and show" begin
        @test MonthEnd() == MonthEnd(1) && MonthEnd().k == 1 && MonthEnd(3).k == 3
        @test MonthEnd(Int8(2)) == MonthEnd(2) && MonthEnd(2).k isa Int
        @test hash(MonthEnd(3)) == hash(MonthEnd(3)) && MonthEnd(1) != MonthEnd(2)
        @test sprint(show, MonthEnd(3)) == "MonthEnd(3)"
        @test string(MonthEnd()) == "MonthEnd(1)"
        @test !(MonthEnd(1) isa Dates.Period)
        @test_throws ArgumentError MonthEnd(true)
        @test_throws "MonthEnd k must be a whole number, not the Bool true. Pass e.g. " *
                     "MonthEnd(1)." MonthEnd(true)
        @test_throws MethodError MonthEnd(2.5)
        @test_throws "MonthEnd k must be a whole number between " *
                     "$(typemin(Int)) and $(typemax(Int)), got $(big(2)^70). Pass e.g. " *
                     "MonthEnd(1)." MonthEnd(big(2)^70)
        # Like Month(-1): built here, refused by Forecaster.
        @test MonthEnd(0).k == 0 && MonthEnd(-2).k == -2
        @test 3 * MonthEnd(2) == MonthEnd(6) && 0 * MonthEnd(1) == MonthEnd(0)
        @test Date(2021, 1, 31) .+ MonthEnd(1) == Date(2021, 2, 28)
        @test [Date(2021, 1, 31), Date(2021, 3, 31)] .+ MonthEnd(1) ==
              [Date(2021, 2, 28), Date(2021, 4, 30)]
        fcm = spec(LinAR(1.0, 0.0))
        @test occursin("freq=MonthEnd(1)", sprint(show, fcm))
        ff = fit(fcm, (ds=grid(Date(2021, 2, 28), 12), y=collect(1.0:12)))
        @test occursin("freq=MonthEnd(1)", sprint(show, ff))
    end

    @testset "arithmetic on Date" begin
        plus(t, g, k=1) = t + g * MonthEnd(k)
        # From Feb 28: Mar 31, Apr 30 (Month gives Mar 28).
        @test [plus(Date(2021, 2, 28), g) for g in 0:4] ==
              [Date(2021, 2, 28), Date(2021, 3, 31), Date(2021, 4, 30),
               Date(2021, 5, 31), Date(2021, 6, 30)]
        @test Date(2021, 2, 28) + Month(1) == Date(2021, 3, 28)
        @test [plus(Date(2021, 4, 30), g) for g in 0:2] ==
              [Date(2021, 4, 30), Date(2021, 5, 31), Date(2021, 6, 30)]
        @test Date(2021, 4, 30) + Month(1) == Date(2021, 5, 30)
        # Leap years, in both directions.
        @test plus(Date(2020, 1, 31), 1) == Date(2020, 2, 29)
        @test plus(Date(2021, 1, 31), 1) == Date(2021, 2, 28)
        @test plus(Date(2020, 2, 29), 12) == Date(2021, 2, 28)
        @test plus(Date(2023, 2, 28), 12) == Date(2024, 2, 29)
        @test plus(Date(2023, 2, 28), 24) == Date(2025, 2, 28)
        @test plus(Date(2019, 2, 28), 12) == Date(2020, 2, 29)
        # k > 1: quarter end and year end.
        @test [plus(Date(2021, 3, 31), g, 3) for g in 0:4] ==
              [Date(2021, 3, 31), Date(2021, 6, 30), Date(2021, 9, 30),
               Date(2021, 12, 31), Date(2022, 3, 31)]
        @test [plus(Date(2019, 12, 31), g, 12) for g in 0:2] ==
              [Date(2019, 12, 31), Date(2020, 12, 31), Date(2021, 12, 31)]
        # Negative steps are exact where Month clamps.
        @test Date(2021, 3, 31) - MonthEnd(1) == Date(2021, 2, 28)
        @test Date(2021, 2, 28) - MonthEnd(1) == Date(2021, 1, 31)
        @test Date(2021, 5, 31) - MonthEnd(1) == Date(2021, 4, 30)
        @test Date(2021, 2, 28) - 12 * MonthEnd(1) == Date(2020, 2, 29)
        @test Date(2021, 3, 31) + (-1) * MonthEnd(1) == Date(2021, 2, 28)
        @test Date(2021, 2, 28) + 0 * MonthEnd(1) == Date(2021, 2, 28)
        @test Date(2021, 2, 28) - 0 * MonthEnd(5) == Date(2021, 2, 28)
        # A long walk equals the calendar.
        @test [Date(2019, 1, 31) + g * MonthEnd(1) for g in 0:60] ==
              grid(Date(2019, 1, 31), 61)
        @test [Date(2019, 2, 28) + g * MonthEnd(2) for g in 0:30] ==
              grid(Date(2019, 2, 28), 31; k=2)
    end

    @testset "arithmetic on DateTime keeps the time of day" begin
        t0 = DateTime(2021, 1, 31, 13, 30)
        @test t0 + MonthEnd(1) == DateTime(2021, 2, 28, 13, 30)
        @test t0 + 2 * MonthEnd(1) == DateTime(2021, 3, 31, 13, 30)
        @test t0 + 12 * MonthEnd(1) == DateTime(2022, 1, 31, 13, 30)
        @test DateTime(2021, 2, 28, 7, 5, 9) + MonthEnd(1) == DateTime(2021, 3, 31, 7, 5, 9)
        @test DateTime(2021, 3, 31, 13, 30) - MonthEnd(1) == DateTime(2021, 2, 28, 13, 30)
        # lastdayofmonth truncates the time, so it is unused.
        @test lastdayofmonth(DateTime(2021, 2, 10, 13, 30)) == DateTime(2021, 2, 28)
        @test [t0 + g * MonthEnd(1) for g in 0:24] == grid(t0, 25)
    end

    @testset "the month-end start check" begin
        ok(t) = C.validate_time_column(t, :ds, MonthEnd(1)) === nothing
        for t0 in (Date(2021, 1, 31), Date(2021, 2, 28), Date(2020, 2, 29),
                   Date(2021, 4, 30), DateTime(2021, 2, 28, 13, 30))
            @test ok(grid(t0, 30))
        end
        # Month(1) rejects these grids from Feb 28 or Apr 30.
        @test_throws ArgumentError C.validate_time_column(
            grid(Date(2021, 2, 28), 6), :ds, Month(1))
        @test_throws ArgumentError C.validate_time_column(
            grid(Date(2021, 4, 30), 6), :ds, Month(1))
        for (t0, txt) in ((Date(2021, 1, 15), "2021-01-15"),
                          (Date(2021, 2, 27), "2021-02-27"),
                          (Date(2020, 2, 28), "2020-02-28"),
                          (DateTime(2021, 1, 30, 13, 30), "2021-01-30T13:30:00"))
            @test_throws "time column :ds starts at $txt, which is not a month end, but " *
                         "freq=MonthEnd(1) steps from month end to month end. Start the " *
                         "series at a month end, or use freq=Month(1) to step from the " *
                         "same day of each month." (
                C.validate_time_column([t0, t0 + Month(1)], :ds, MonthEnd(1)))
        end
        # One row fails; the freq checks come first.
        @test_throws "is not a month end" C.validate_time_column(
            [Date(2021, 1, 15)], :ds, MonthEnd(1))
        @test_throws "freq=MonthEnd(0) does not advance the time column; the frequency " *
                     "must be a positive period, e.g. Day(1) or Month(1)." (
            C.validate_time_column(grid(Date(2021, 1, 31), 3), :ds, MonthEnd(0)))
        @test_throws "has element type Int64, which does not support `+ MonthEnd(1)`" (
            C.validate_time_column([1, 2, 3], :ds, MonthEnd(1)))
        @test_throws "supporting `+` with MonthEnd" C.validate_time_column(
            [1, 2, 3], :ds, MonthEnd(1))
        @test_throws "has element type Time, which does not support `+ MonthEnd(1)`" (
            C.validate_time_column([Time(1), Time(2)], :ds, MonthEnd(1)))
    end

    @testset "gap, duplicate, unsorted and off-grid texts" begin
        v(t) = C.validate_time_column(t, :ds, MonthEnd(1))
        g = grid(Date(2021, 1, 31), 8)
        @test_throws "time column :ds has 1 gap for freq=MonthEnd(1); first gap after " *
                     "2021-03-31. Reindex your data or resample before fitting." (
            v(g[[1, 2, 3, 5, 6]]))
        @test_throws "time column :ds has 1 duplicate timestamp; first duplicate at " *
                     "2021-02-28. Aggregate" v(g[[1, 2, 2, 3]])
        @test_throws "time column :ds is not sorted; row 3 (2021-02-28) comes after " *
                     "2021-03-31. Sort your data by :ds before fitting." v(g[[1, 3, 2]])
        off = [Date(2021, 1, 31), Date(2021, 2, 28), Date(2021, 3, 30)]
        @test_throws "time column :ds has the timestamp 2021-03-30 at row 3, which " *
                     "does not lie on the freq=MonthEnd(1) grid starting at 2021-01-31. " *
                     "Resample your data onto a regular grid, or pass the freq the data " *
                     "actually uses." v(off)
        # Not a hint to itself.
        @test !occursin("use freq=MonthEnd", errtext(() -> v(off)))
        # MonthEnd(2) skipping a month is a gap, not an off-grid row.
        @test_throws "has 1 gap for freq=MonthEnd(2)" C.validate_time_column(
            grid(Date(2021, 1, 31), 6; k=2)[[1, 2, 4]], :ds, MonthEnd(2))
    end

    @testset "the Month(1) hint" begin
        v(t, f) = C.validate_time_column(t, :ds, f)
        hint = " If the data are month ends, use freq=MonthEnd(1)."
        # Month(1) from Feb 28 expects Mar 28, not Mar 31.
        err = errtext(() -> v(grid(Date(2021, 2, 28), 5), Month(1)))
        @test occursin("time column :ds has the timestamp 2021-03-31 at row 2, which " *
                       "does not lie on the freq=1 month grid starting at 2021-02-28. " *
                       "Resample your data onto a regular grid, or pass the freq the " *
                       "data actually uses.", err)
        @test endswith(err, hint)
        err = errtext(() -> v(grid(Date(2021, 3, 31), 6; k=3), Month(3)))
        @test err == "(no error)"
        err = errtext(() -> v(grid(Date(2021, 4, 30), 6; k=3), Month(3)))
        @test endswith(err, " If the data are month ends, use freq=MonthEnd(3).")
        # No hint off a month end, or for another period.
        err = errtext(() -> v([Date(2021, 1, 15), Date(2021, 2, 20)], Month(1)))
        @test occursin("does not lie on the freq=1 month grid", err) &&
              !occursin("MonthEnd", err)
        err = errtext(() -> v([Date(2021, 1, 31), Date(2021, 2, 7), Date(2021, 2, 20)],
                              Week(1)))
        @test occursin("does not lie on the freq=1 week grid", err) &&
              !occursin("MonthEnd", err)
        # A valid Month(1) series from a Jan 31 start still passes.
        @test v(grid(Date(2020, 1, 31), 24), Month(1)) === nothing
    end

    @testset "future_grid and _steps_between" begin
        @test C.future_grid(Date(2021, 2, 28), MonthEnd(1), 10, 4) ==
              grid(Date(2021, 2, 28), 14)[11:14] ==
              [Date(2021, 12, 31), Date(2022, 1, 31), Date(2022, 2, 28),
               Date(2022, 3, 31)]
        @test C.future_grid(Date(2020, 1, 31), MonthEnd(1), 2, 3) ==
              [Date(2020, 3, 31), Date(2020, 4, 30), Date(2020, 5, 31)]
        @test C.future_grid(Date(2020, 1, 31), MonthEnd(3), 1, 2) ==
              [Date(2020, 4, 30), Date(2020, 7, 31)]
        @test C.future_grid(DateTime(2021, 2, 28, 13, 30), MonthEnd(1), 1, 2) ==
              [DateTime(2021, 3, 31, 13, 30), DateTime(2021, 4, 30, 13, 30)]
        steps = C._steps_between
        @test steps(Date(2021, 2, 28), Date(2021, 2, 28), MonthEnd(1)) == 0
        @test steps(Date(2021, 2, 28), Date(2021, 3, 31), MonthEnd(1)) == 1
        @test steps(Date(2021, 2, 28), Date(2023, 3, 31), MonthEnd(1)) == 25
        @test steps(Date(2021, 2, 28), Date(2024, 2, 29), MonthEnd(12)) == 3
        # Between month ends the count rounds down.
        @test steps(Date(2021, 1, 31), Date(2021, 3, 15), MonthEnd(1)) == 1
        @test steps(Date(2021, 1, 31), Date(2021, 3, 30), MonthEnd(1)) == 1
        @test steps(Date(2021, 1, 31), Date(2021, 1, 31), MonthEnd(1)) == 0
        @test steps(Date(2021, 1, 31), Date(2021, 2, 27), MonthEnd(1)) == 0
        @test steps(DateTime(2021, 1, 31, 13, 30), DateTime(2021, 3, 31, 13, 29),
                    MonthEnd(1)) == 1
        @test steps(DateTime(2021, 1, 31, 13, 30), DateTime(2021, 3, 31, 13, 30),
                    MonthEnd(1)) == 2
        @test steps(Date(2021, 3, 31), Date(2022, 9, 30), MonthEnd(3)) == 6
    end

    @testset "Forecaster accepts MonthEnd and refuses the rest" begin
        for m in (LinAR(1.0, 0.0), DecisionTreeRegressor(max_depth=2),
                  EvoTreeRegressor(nrounds=5))
            fcm = Forecaster(m; features=FeatureSet(Lag(1)), freq=MonthEnd(3))
            @test fcm.freq == MonthEnd(3) && fcm.freq isa MonthEnd
            for bad in (MonthEnd(0), MonthEnd(-1))
                @test_throws ArgumentError Forecaster(m; features=FeatureSet(Lag(1)),
                                                      freq=bad)
                @test_throws "freq must be a positive period, got $bad. Pass e.g. " *
                             "freq=Day(1) or freq=Month(1)." Forecaster(
                    m; features=FeatureSet(Lag(1)), freq=bad)
            end
            for bad in (1, "day", Day(1) + Hour(1), :month)
                @test_throws "freq must be a Dates.Period such as Day(1) or Month(1), or " *
                             "MonthEnd(1), got $(repr(bad)); a sum such as Day(1) + " *
                             "Hour(1) is not accepted. Pass e.g. freq=Day(1) or " *
                             "freq=MonthEnd(1)." Forecaster(
                    m; features=FeatureSet(Lag(1)), freq=bad)
            end
        end
    end

    @testset "single series: fit and forecast" begin
        for t0 in (Date(2021, 2, 28), Date(2021, 1, 31), Date(2020, 2, 29),
                   Date(2021, 4, 30), DateTime(2021, 2, 28, 13, 30)),
            m in trees(), strat in (Recursive(), Direct(3))
            n = 48
            ds = grid(t0, n)
            data = (ds=ds, y=wave(n, 50.0; seed=1))
            f = fit(spec(m; strategy=strat), data)
            h = strat isa Recursive ? 5 : 3
            out = forecast(f, h)
            @test out.ds == grid(t0, n + h)[(n + 1):(n + h)]
            @test length(out.y_hat) == h && all(isfinite, out.y_hat)
            # Horizon 1.
            @test forecast(f, 1).ds == [grid(t0, n + 1)[end]]
            @test (f.t_start, f.t_last, f.n_train) == (ds[1], ds[end], n)
        end
        # Across two year ends and a leap February.
        f = fit(spec(LinAR(1.0, 0.0)), (ds=grid(Date(2022, 11, 30), 14),
                                         y=collect(1.0:14)))
        out = forecast(f, 16)
        @test out.ds == grid(Date(2022, 11, 30), 30)[15:30]
        @test Date(2024, 2, 29) in out.ds
        @test out.y_hat == fill(14.0, 16)
    end

    @testset "k > 1 steps" begin
        # Quarter ends from Mar 31, year ends from Dec 31.
        q = grid(Date(2019, 3, 31), 20; k=3)
        f = fit(spec(LinAR(1.0, 0.0); freq=MonthEnd(3)), (ds=q, y=collect(1.0:20)))
        @test forecast(f, 3).ds ==
              [Date(2024, 3, 31), Date(2024, 6, 30), Date(2024, 9, 30)]
        yr = grid(Date(2000, 12, 31), 15; k=12)
        f = fit(spec(LinAR(1.0, 0.0); freq=MonthEnd(12)), (ds=yr, y=collect(1.0:15)))
        @test forecast(f, 2).ds == [Date(2015, 12, 31), Date(2016, 12, 31)]
        # A series that skips a quarter is a gap for MonthEnd(3).
        @test_throws "has 1 gap for freq=MonthEnd(3)" fit(
            spec(LinAR(1.0, 0.0); freq=MonthEnd(3)),
            (ds=q[[1:5; 7:20]], y=collect(1.0:19)))
        @test_throws "is not a month end, but freq=MonthEnd(3) steps from month end " *
                     "to month end. Start the series at a month end, or use " *
                     "freq=Month(3) to step from the same day of each month." fit(
            spec(LinAR(1.0, 0.0); freq=MonthEnd(3)),
            (ds=[Date(2019, 3, 30), Date(2019, 6, 30), Date(2019, 9, 30)],
             y=[1.0, 2.0, 3.0]))
    end

    @testset "panel: ragged series with different month-end starts" begin
        starts = Dict("a" => Date(2021, 1, 31), "b" => Date(2021, 4, 30),
                      "c" => Date(2021, 2, 28))
        lens = Dict("a" => 40, "b" => 30, "c" => 36)
        ids = String[]; ds = Date[]; y = Float64[]
        for (i, id) in enumerate(("a", "b", "c"))
            append!(ids, fill(id, lens[id]))
            append!(ds, grid(starts[id], lens[id]))
            append!(y, wave(lens[id], 20.0 * i; seed=i))
        end
        data = (unique_id=ids, ds=ds, y=y)
        for m in trees(), strat in (Recursive(), Direct(3))
            f = fit(spec(m; id=:unique_id, strategy=strat), data)
            @test nseries(f) == 3
            h = 3
            out = forecast(f, h)
            @test out.unique_id == repeat(["a", "b", "c"]; inner=h)
            for (j, id) in enumerate(("a", "b", "c"))
                want = grid(starts[id], lens[id] + h)[(lens[id] + 1):(lens[id] + h)]
                @test out.ds[(h * (j - 1) + 1):(h * j)] == want
            end
            @test forecast(f, 1).ds == [Date(2024, 5, 31), Date(2023, 10, 31),
                                        Date(2024, 2, 29)]
        end
        # Shuffled rows: each series is sorted by time first.
        perm = shuffle(StableRNG(5), 1:length(ids))
        fs = fit(spec(DecisionTreeRegressor(max_depth=3, rng=StableRNG(1));
                      id=:unique_id), map(c -> c[perm], data))
        fo = fit(spec(DecisionTreeRegressor(max_depth=3, rng=StableRNG(1));
                      id=:unique_id), data)
        @test sort(forecast(fs, 2).ds) == sort(forecast(fo, 2).ds)
        # One series that starts mid-month is named in the error.
        bad = (unique_id=[ids; fill("d", 4)],
               ds=[ds; [Date(2021, 1, 15) + Month(g) for g in 0:3]],
               y=[y; ones(4)])
        @test_throws ArgumentError fit(spec(LinAR(1.0, 0.0); id=:unique_id), bad)
        @test_throws "series unique_id=\"d\": time column :ds starts at 2021-01-15, " *
                     "which is not a month end, but freq=MonthEnd(1) steps from month " *
                     "end to month end." fit(spec(LinAR(1.0, 0.0); id=:unique_id), bad)
    end

    @testset "features that read the calendar and the covariates" begin
        n = 40
        t0 = Date(2021, 2, 28)
        ds = grid(t0, n)
        promo(d) = Float64.(Dates.month.(d))
        data = (ds=ds, y=wave(n, 30.0; seed=2), promo=promo(ds))
        feats = FeatureSet(Lag(1), Calendar(:month), Fourier(12, 2))
        for m in trees()
            f = fit(spec(m; features=feats), data)
            @test forecast(f, 4).ds == grid(t0, n + 4)[(n + 1):(n + 4)]
        end
        fut = grid(t0, n + 3)[(n + 1):(n + 3)]
        for (fe, h, col) in ((Exogenous(:promo), 3, :promo),
                             (ExogenousLag(:promo, 1), 1, :promo_lag_1))
            fx = spec(TestModels.EchoColumn(col); features=FeatureSet(Lag(1), fe))
            f = fit(fx, data)
            kw = fe isa Exogenous ? (; future=(ds=fut[1:h], promo=promo(fut[1:h]))) : (;)
            out = forecast(f, h; kw...)
            @test out.ds == fut[1:h]
        end
        fd = fit(spec(TestModels.EchoColumn(:promo_lag_1); strategy=Direct(3),
                      features=FeatureSet(Lag(1), ExogenousLag(:promo, 1))), data)
        @test forecast(fd, 3).ds == fut
    end

    @testset "with_history" begin
        t0 = Date(2020, 2, 29)
        n = 60
        yv = wave(n + 12, 40.0; seed=3)
        mdata(a, b) = (ds=grid(t0, b)[a:b], y=yv[a:b])
        for m in trees()
            f = fit(spec(m), mdata(1, 40))
            # The same data equals forecast, and so does a longer history.
            g = with_history(f, mdata(1, 40))
            @test forecast(g, 3).y_hat == forecast(f, 3).y_hat
            @test forecast(g, 3).ds == grid(t0, 43)[41:43]
            g = with_history(f, mdata(1, 50))
            @test forecast(g, 2).ds == grid(t0, 52)[51:52]
            g50 = grid(t0, 50)
            @test (g.t_start, g.t_last, g.n_train) == (g50[1], g50[50], 50)
            # A later start keeps the training step counter.
            g = with_history(f, mdata(13, 50))
            @test forecast(g, 2).ds == grid(t0, 52)[51:52]
            @test only(g.series).step0 == 12
            @test g.t_start == Date(2021, 2, 28)
        end
        # Panel: a series the models never saw is a cold start.
        pids = [fill("a", 40); fill("b", 30)]
        pds = [grid(Date(2020, 1, 31), 40); grid(Date(2020, 4, 30), 30)]
        pdata = (unique_id=pids, ds=pds, y=[yv[1:40]; yv[1:30] .+ 5])
        f = fit(spec(DecisionTreeRegressor(max_depth=3, rng=StableRNG(1));
                     id=:unique_id), pdata)
        cold = (unique_id=fill("z", 20), ds=grid(Date(2021, 2, 28), 20), y=yv[1:20])
        g = with_history(f, cold)
        @test nseries(g) == 1
        @test forecast(g, 2).ds == grid(Date(2021, 2, 28), 22)[21:22]
        # A start before the origin names the exact month end.
        fd = fit(spec(LinAR(1.0, 0.0); features=FeatureSet(Lag(1)),
                      transform=Difference(12)), (ds=grid(Date(2020, 2, 29), 40),
                                                   y=yv[1:40]))
        @test fd.origin == Date(2021, 2, 28)
        early = (ds=grid(Date(2020, 1, 31), 40), y=yv[1:40])
        @test_throws "the first transformed value is at 2021-01-31" with_history(fd, early)
        @test_throws "The earliest allowed first row is 2020-02-29 (the origin minus " *
                     "the 12 rows the transform drops)" with_history(fd, early)
        # The earliest start is accepted and forecasts month ends.
        g = with_history(fd, (ds=grid(Date(2020, 2, 29), 45), y=yv[1:45]))
        @test forecast(g, 2).ds == grid(Date(2020, 2, 29), 47)[46:47]
    end

    @testset "backtest" begin
        t0 = Date(2021, 2, 28)
        n = 60
        ds = grid(t0, n)
        data = (ds=ds, y=wave(n, 50.0; seed=4))
        for m in trees(), strat in (Recursive(), Direct(3))
            fc = spec(m; strategy=strat)
            ri = backtest(fc, data; horizon=3, initial=40, step=6, metrics=(mae, rmse))
            @test unique(ri.forecasts.fold) == [1, 2, 3]
            @test all(d -> d in ds, ri.forecasts.ds)
            @test ri.forecasts.ds[1:3] == ds[41:43]
            rw = backtest(fc, data; horizon=3, windows=3, step=6)
            @test unique(rw.forecasts.fold) == [1, 2, 3]
            @test all(d -> d in ds, rw.forecasts.ds)
        end
        # Panel: each series on its own month-end grid.
        ids = [fill("a", 50); fill("b", 40)]
        pds = [grid(Date(2021, 1, 31), 50); grid(Date(2021, 4, 30), 40)]
        pdata = (unique_id=ids, ds=pds, y=[wave(50, 30.0; seed=5); wave(40, 60.0; seed=6)])
        for m in trees()
            fc = spec(m; id=:unique_id)
            r = backtest(fc, pdata; horizon=2, windows=2, step=3)
            @test unique(r.forecasts.fold) == [1, 2]
            @test all(d -> d in pds, r.forecasts.ds)
        end
        # A mid-month start is refused by backtest too.
        @test_throws "time column :ds starts at 2021-01-15, which is not a month " *
                     "end" backtest(
            spec(LinAR(1.0, 0.0)),
            (ds=[Date(2021, 1, 15) + Month(g) for g in 0:19], y=collect(1.0:20));
            horizon=2, windows=2)
    end

    @testset "SplitConformal" begin
        n = 72
        ds = grid(Date(2021, 2, 28), n)
        data = (ds=ds, y=wave(n, 50.0; seed=7))
        for m in trees()
            fc = spec(m; intervals=SplitConformal(holdout=12))
            f = fit(fc, data)
            out = forecast(f, 3; levels=(80,))
            @test out.ds == grid(Date(2021, 2, 28), n + 3)[(n + 1):(n + 3)]
            @test all(out.lo_80 .<= out.hi_80)
        end
        ids = [fill("a", n); fill("b", n - 12)]
        pds = [ds; grid(Date(2021, 8, 31), n - 12)]
        pdata = (unique_id=ids, ds=pds, y=[data.y; wave(n - 12, 70.0; seed=8)])
        f = fit(spec(DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)); id=:unique_id,
                     intervals=SplitConformal(holdout=12)), pdata)
        out = forecast(f, 2; levels=(80,))
        @test out.ds == [grid(Date(2021, 2, 28), n + 2)[(n + 1):(n + 2)];
                         grid(Date(2021, 8, 31), n - 10)[(n - 11):(n - 10)]]
    end

    # Old behaviour guard: from a 31st, Month(1)'s grid.
    @testset "MonthEnd(1) equals Month(1) from a Jan 31 start" begin
        for t0 in (Date(2020, 1, 31), Date(2021, 3, 31), Date(2021, 12, 31))
            @test [t0 + g * MonthEnd(1) for g in 0:47] == [t0 + g * Month(1) for g in 0:47]
        end
        n = 50
        ds = grid(Date(2020, 1, 31), n)
        @test ds == [Date(2020, 1, 31) + g * Month(1) for g in 0:(n - 1)]
        data = (ds=ds, y=wave(n, 50.0; seed=9))
        ids = [fill("a", n); fill("b", n - 11)]
        pdata = (unique_id=ids, ds=[ds; ds[12:end]], y=[data.y; data.y[12:end] .+ 3])
        for m in trees(), strat in (Recursive(), Direct(3)),
            tr in (NoTransform(), LastScale(3))
            for (id, d) in ((nothing, data), (:unique_id, pdata))
                fm = fit(spec(m; id, strategy=strat, transform=tr, freq=MonthEnd(1)), d)
                fo = fit(spec(m; id, strategy=strat, transform=tr, freq=Month(1)), d)
                @test forecast(fm, 3) == forecast(fo, 3)
                @test fm.origin == fo.origin
                @test length(fm.series) == length(fo.series) &&
                      all(same(a, b) for (a, b) in zip(fm.series, fo.series))
                bm = backtest(spec(m; id, strategy=strat, transform=tr, freq=MonthEnd(1)),
                              d; horizon=3, windows=2, step=4)
                bo = backtest(spec(m; id, strategy=strat, transform=tr, freq=Month(1)),
                              d; horizon=3, windows=2, step=4)
                @test bm.forecasts == bo.forecasts
                gm = with_history(fm, d)
                go = with_history(fo, d)
                @test forecast(gm, 3) == forecast(go, 3)
            end
        end
        # From a Feb 28 start Month(1) and MonthEnd(1) part ways.
        fdata = (ds=grid(Date(2021, 2, 28), 30), y=wave(30, 10.0; seed=10))
        @test_throws ArgumentError fit(spec(LinAR(1.0, 0.0); freq=Month(1)), fdata)
        @test forecast(fit(spec(LinAR(1.0, 0.0)), fdata), 2).ds ==
              [Date(2023, 8, 31), Date(2023, 9, 30)]
    end
end
