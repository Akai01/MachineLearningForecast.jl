@testset "covariate history in the feature context" begin
    M = MachineLearningForecast
    P = PastProbes
    PastProbe = P.PastProbe
    day(k) = Date(2022, 1, 1) + Day(k - 1)
    # Dyadic values, so equalities hold exactly.
    yval(k, level) = level + k / 4 + mod(3k, 7)
    xval(k, level) = level + 100 + k / 2 - mod(5k, 11)
    function single(n; level=0.0, x=true)
        base = (ds=[day(k) for k in 1:n], y=[yval(k, level) for k in 1:n])
        return x ? merge(base, (x=[xval(k, level) for k in 1:n],)) : base
    end
    function panel(lens; x=true)
        ids, ds, y, xs = String[], Date[], Float64[], Float64[]
        for (j, n) in enumerate(lens), k in 1:n
            push!(ids, string('a' + j - 1))
            push!(ds, day(k))
            push!(y, yval(k, 10.0 * j))
            push!(xs, xval(k, 10.0 * j))
        end
        base = (unique_id=ids, ds=ds, y=y)
        return x ? merge(base, (x=xs,)) : base
    end
    spec(model; feats=[Lag(1), PastProbe()], strat=Recursive(), id=nothing, kw...) =
        Forecaster(model; features=FeatureSet(feats...), strategy=strat, freq=Day(1),
                   id, kw...)
    echo(col; kw...) = spec(TestModels.EchoColumn(col); kw...)
    # The message of the ArgumentError f throws, else "".
    function msg(f)
        try
            f()
        catch err
            err isa ArgumentError || rethrow()
            return err.msg
        end
        return ""
    end

    @testset "the context has a past field, nothing without covariates" begin
        ctx = M.FeatureContext([1.0, 2.0], day(3), 7, (promo=1.0,))
        @test ctx.past === nothing
        @test ctx.y == [1.0, 2.0] && ctx.step === 7 && ctx.exog == (promo=1.0,)
        full = M.FeatureContext([1.0, 2.0], day(3), 7, nothing, (x=[5.0, 6.0],))
        @test full.past == (x=[5.0, 6.0],) && full.exog === nothing
        @test fieldnames(M.FeatureContext) == (:y, :t, :step, :exog, :past)
        @test !ismutabletype(M.FeatureContext)
        # The three-parameter annotations of the tests still match.
        Ctx = M.FeatureContext{Vector{Float64},Date,Nothing}
        @test ctx isa M.FeatureContext{Vector{Float64},Date,NamedTuple{(:promo,),Tuple{Float64}}}
        @test M.FeatureContext([1.0], day(1), 0, nothing) isa Ctx
        @test Base.return_types(M.featurevalues!, (Vector{Float64}, Lag, Ctx)) == [Nothing]
    end

    @testset "pastcolumns defaults to none and past_columns is the unique union" begin
        for f in (Lag(1), RollingMean(3), Diff(1), Calendar(:month), Fourier(7, 1),
                  Exogenous(:x), CustomFeature(:c, mean, 1), EWM(0.5),
                  RollingMedian(3), RollingQuantile(3, 0.5), P.NoPast())
            @test M.pastcolumns(f) == Symbol[]
        end
        @test M.pastcolumns(PastProbe()) == [:x]
        @test M.pastcolumns(PastProbe(:z)) == [:z]
        @test M.past_columns(FeatureSet(Lag(1), Exogenous(:x))) == Symbol[]
        @test M.past_columns(FeatureSet(Lag(1), PastProbe(), PastProbe(:x, "b_"))) == [:x]
        @test M.past_columns(FeatureSet(PastProbe(:z, "z_"), Lag(1), PastProbe(:x),
                                        PastProbe(:z, "b_"))) == [:z, :x]
        @test M.past_columns(FeatureSet(PastProbe(), PastProbe(:z, "z_"))) == [:x, :z]
        # Internal until a third-party feature needs it.
        @test !Base.isexported(M, :pastcolumns) && !Base.isexported(M, :past_columns)
    end

    @testset "the default materialize! hands a feature the covariate history" begin
        y = Float64.([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
        t = [day(k) for k in 1:10]
        x = 100.0 .+ collect(1:10)
        data = (ds=t, y=y, x=x)
        f = PastProbe()
        out = columns(f, y, t, data)
        names = first.(out)
        @test names == [:p_last, :p_len, :y_len]
        cols = Dict(out)
        for c in values(cols)
            @test all(ismissing, c[1:3])
        end
        for i in 4:10
            @test cols[:p_len][i] == i - 1 == cols[:y_len][i]
            @test cols[:p_last][i] == x[i - 1]
        end
        # Same function as the single row, at a shifted step.
        for step0 in (0, 5), i in 4:10
            row = rowvalues(f, view(y, 1:(i - 1)), t[i], step0 + i - 1, nothing;
                            past=(x=view(x, 1:(i - 1)),))
            @test row == [cols[n][i] for n in names]
        end
        @test rowvalues(f, y[1:4], t[5], 4, nothing; past=(x=x[1:4],)) == [x[4], 4, 4]
        @test columns(PastProbe(:z, "z_"), y, t, (ds=t, y=y, z=2 .* x))[1].first == :z_p_last

        @testset "leakage: rows up to a cut never see the covariate after it" begin
            for cut in 4:9, bad in (1e6, -1e6, NaN)
                x2 = copy(x)
                x2[(cut + 1):end] .= bad
                c2 = Dict(columns(f, y, t, (ds=t, y=y, x=x2)))
                for n in names
                    @test isequal(c2[n][1:(cut + 1)], cols[n][1:(cut + 1)])
                end
            end
        end

        @testset "a NaN, a Bool column and an Integer column pass" begin
            xn = copy(x); xn[5] = NaN
            c = Dict(columns(f, y, t, (ds=t, y=y, x=xn)))
            @test isnan(c[:p_last][6]) && c[:p_last][7] == x[6]
            cb = Dict(columns(f, y, t, (ds=t, y=y, x=isodd.(1:10))))
            @test cb[:p_last][4:10] == Float64.(isodd.(3:9))
            ci = Dict(columns(f, y, t, (ds=t, y=y, x=collect(1:10))))
            @test ci[:p_last][4:10] == Float64.(3:9)
        end

        @testset "training views come from the float-converted column" begin
            kind = columns(P.PastKind(), y, t, (ds=t, y=y, x=collect(1:10)))
            @test Dict(kind)[:is_float][2:10] == ones(9)
            @test Dict(kind)[:is_view][2:10] == ones(9)
            xi = collect(1:10)
            c = Dict(columns(f, y, t, (ds=t, y=y, x=xi)))
            xi[5] = 99
            @test c[:p_last][6] == 5.0
        end

        @testset "errors name the feature, the column and the fix" begin
            m = msg(() -> columns(f, y, t, (ds=t, y=y)))
            @test occursin("PastProbe(", m)
            @test occursin("reads the history of column :x, which is not present in " *
                           "the data. Available columns: ds, y. Add column :x to the " *
                           "data (with_history needs it too), or remove the feature.", m)
            @test_throws ArgumentError columns(f, y, t, (ds=t, y=y))
            xm = Union{Missing,Float64}[x...]; xm[3] = missing
            m = msg(() -> columns(f, y, t, (ds=t, y=y, x=xm)))
            @test occursin("column :x, read by ", m) && occursin("PastProbe(", m)
            @test occursin("has a missing value at time 2022-01-03. A lagged covariate " *
                           "column must be complete: impute it first (NaN is allowed).", m)
            # A missing in the first rows is refused, unlike Exogenous.
            xm1 = Union{Missing,Float64}[x...]; xm1[1] = missing
            @test msg(() -> columns(f, y, t, (ds=t, y=y, x=xm1))) != ""
            @test occursin("has a missing value at time 2022-01-01",
                           msg(() -> columns(f, y, t, (ds=t, y=y, x=xm1))))
            xs = Any[x...]; xs[4] = "a"
            @test_throws "non-numeric value \"a\" (type String)" columns(
                f, y, t, (ds=t, y=y, x=xs))
            for bad in (Inf, -Inf)
                xb = copy(x); xb[4] = bad
                @test_throws "has the infinite value $bad at time 2022-01-04 in the " *
                             "training data" columns(f, y, t, (ds=t, y=y, x=xb))
            end
            # The Exogenous text is untouched.
            @test_throws "features contain Exogenous(:c) but column :c is not present " *
                         "in the training data. Available columns: ds, y. Add column " *
                         ":c to the data, or remove it from the Exogenous feature." columns(
                Exogenous(:c), y, t, (ds=t, y=y))
        end

        @testset "a feature without pastcolumns is untouched" begin
            c = Dict(columns(P.NoPast(), y, t, (ds=t, y=y, x=x)))
            @test c[:no_past][2:10] == ones(9)
            c = Dict(columns(P.NoPast(), y, t, (ds=t, y=y)))
            @test c[:no_past][2:10] == ones(9)
            @test columns(Lag(2), y, t, (ds=t, y=y))[1].second[3:10] == y[1:8]
            # Next to a past reader: 1.0 in training, 0.0 forecasting.
            feats = [Lag(1), PastProbe(), P.NoPast()]
            X, _, _ = M.build_training_frame(FeatureSet(feats...), single(40), :y, :ds)
            @test X.no_past == ones(length(X.no_past))
            @test forecast(fit(echo(:no_past; feats), single(40)), 3).y_hat == zeros(3)
        end
    end

    @testset "SeriesState.past after fit" begin
        st0 = only(fit(spec(TestModels.MeanModel()), single(40)).series)
        @test st0.past isa Dict{Symbol,Vector{Float64}}
        @test collect(keys(st0.past)) == [:x] && st0.past[:x] == single(40).x

        @testset "single series: aligned with z_history, whatever the transform" begin
            d = single(40)
            for tr in (NoTransform(), Difference(2), LastScale(3), Deseasonalize(4),
                       TransformChain(LastScale(3), Difference(2)))
                st = only(fit(spec(TestModels.MeanModel(); transform=tr), d).series)
                dz = length(d.y) - length(st.z_history)
                @test st.past[:x] == d.x[(dz + 1):end]
                @test length(st.past[:x]) == length(st.z_history)
            end
            st = only(fit(spec(TestModels.MeanModel(); transform=Difference(2)),
                          d).series)
            @test st.past[:x] == d.x[3:end]
            # The covariate itself is not transformed.
            @test st.z_history != st.past[:x]
        end

        @testset "ragged panel: one vector per series, in its own length" begin
            d = panel((40, 33, 28))
            for tr in (NoTransform(), Difference(2))
                f = fit(spec(TestModels.MeanModel(); id=:unique_id, transform=tr), d)
                for (j, st) in enumerate(f.series)
                    xs = d.x[d.unique_id .== st.id]
                    dz = length(xs) - length(st.z_history)
                    @test dz == (tr isa Difference ? 2 : 0)
                    @test st.past[:x] == xs[(dz + 1):end]
                    @test length(st.past[:x]) == length(st.z_history)
                end
            end
        end

        @testset "a copy: the user's column and forecast never touch it" begin
            d = single(40)
            xcopy = copy(d.x)
            f = fit(spec(TestModels.MeanModel()), d)
            st = only(f.series)
            @test st.past[:x] !== d.x && st.past[:x] == xcopy
            d.x[1] = -1.0
            d.x[end] = -1.0
            @test st.past[:x] == xcopy
            before = copy(st.past[:x])
            forecast(f, 3)
            forecast(fit(spec(TestModels.MeanModel(); strat=Direct(3)), single(40)), 3)
            @test st.past[:x] == before
            # The forecast's history is a copy of the stored covariate.
            fr = fit(echo(:p_last), single(40))
            forecast(fr, 3)
            @test only(fr.series).past[:x] == single(40).x
        end

        @testset "without a past feature the Dict is empty" begin
            f = fit(spec(TestModels.MeanModel(); feats=[Lag(1), Lag(2)]), single(40))
            @test only(f.series).past == Dict{Symbol,Vector{Float64}}()
            fp = fit(spec(TestModels.MeanModel(); feats=[Lag(1), Exogenous(:x)],
                          id=:unique_id), panel((30, 20)))
            @test all(isempty(st.past) for st in fp.series)
            # A covariate column that no feature reads is not stored.
            f = fit(spec(TestModels.MeanModel(); feats=[Lag(1)]), single(40))
            @test isempty(only(f.series).past)
        end

        @testset "the eight-argument constructor gives an empty past" begin
            st = M.SeriesState("a", [1.0], day(1), day(1), 1, [1.0], nothing, 0)
            @test st.past == Dict{Symbol,Vector{Float64}}()
            @test st.past isa Dict{Symbol,Vector{Float64}}
            st2 = M.SeriesState("a", [1.0], day(1), day(1), 1, [1.0], nothing, 0,
                                Dict(:x => [2.0]))
            @test st2.past[:x] == [2.0] && st2.step0 == 0
        end

        @testset "errors at fit name the series and the feature" begin
            d = single(40, x=false)
            m = msg(() -> fit(spec(TestModels.MeanModel()), d))
            @test occursin("reads the history of column :x, which is not present in " *
                           "the data. Available columns: ds, y.", m)
            @test !occursin("series", m)
            m = msg(() -> fit(spec(TestModels.MeanModel(); id=:unique_id),
                              panel((30, 20), x=false)))
            @test startswith(m, "series unique_id=\"a\": feature ")
            @test occursin("Available columns: unique_id, ds, y.", m)
            xm = Union{Missing,Float64}[single(40).x...]; xm[10] = missing
            m = msg(() -> fit(spec(TestModels.MeanModel()),
                              merge(single(40, x=false), (x=xm,))))
            @test occursin("has a missing value at time $(day(10))", m)
            # A missing in a row the transform drops is not checked.
            xm = Union{Missing,Float64}[single(40).x...]; xm[1:2] .= missing
            f = fit(spec(TestModels.MeanModel(); transform=Difference(2)),
                    merge(single(40, x=false), (x=xm,)))
            @test only(f.series).past[:x] == single(40).x[3:end]
            # A missing in a kept row of a panel names its series.
            d = panel((30, 20))
            xp = Union{Missing,Float64}[d.x...]; xp[35] = missing
            m = msg(() -> fit(spec(TestModels.MeanModel(); id=:unique_id),
                              merge(d, (x=xp,))))
            @test startswith(m, "series unique_id=\"b\": column :x, read by ")
        end

        @testset "the past check runs on a series that is later skipped" begin
            # b has 6 rows, cut to 2 by QuietDrop(4), but checked first.
            # c has 3 rows, the raw minimum: skipped before any check.
            d = panel((40, 6, 3))
            mk() = spec(TestModels.MeanModel(); id=:unique_id,
                        transform=TestModels.QuietDrop(4))
            f = @test_logs (:warn, r"skipping 2 series") fit(mk(), d)
            @test [s.id for s in f.series] == ["a"]
            xm = Union{Missing,Float64}[d.x...]
            xm[46] = missing
            m = msg(() -> fit(mk(), merge(d, (x=xm,))))
            @test startswith(m, "series unique_id=\"b\": column :x, read by ")
            xm = Union{Missing,Float64}[d.x...]
            xm[49] = missing
            f = @test_logs (:warn, r"skipping 2 series") fit(mk(), merge(d, (x=xm,)))
            @test [s.id for s in f.series] == ["a"]
        end
    end

    @testset "forecast contexts" begin
        n = 40
        d = single(n)
        for strat in (Recursive(), Direct(3))
            ylen = strat isa Recursive ? [n, n + 1, n + 2] : [n, n, n]
            @test forecast(fit(echo(:p_len; strat), d), 3).y_hat == fill(Float64(n), 3)
            @test forecast(fit(echo(:y_len; strat), d), 3).y_hat == Float64.(ylen)
            @test forecast(fit(echo(:p_last; strat), d), 3).y_hat == fill(d.x[end], 3)
            # The stored vector itself (not a view), already Float64.
            kind = spec(TestModels.EchoColumn(:is_view); feats=[Lag(1), P.PastKind()],
                        strat)
            @test forecast(fit(kind, d), 3).y_hat == zeros(3)
            # Ragged panel: each series has its own vector.
            dp = panel((40, 33, 28))
            ns = [40, 33, 28]
            @test forecast(fit(echo(:p_len; strat, id=:unique_id), dp), 3).y_hat ==
                  Float64.(repeat(ns, inner=3))
            fy = forecast(fit(echo(:y_len; strat, id=:unique_id), dp), 3).y_hat
            @test fy == Float64.(reduce(vcat, [strat isa Recursive ? m .+ (0:2) :
                                               fill(m, 3) for m in ns]))
            lastx = [xval(40, 10.0), xval(33, 20.0), xval(28, 30.0)]
            @test forecast(fit(echo(:p_last; strat, id=:unique_id), dp), 3).y_hat ==
                  repeat(lastx, inner=3)
        end

        @testset "shorter horizons per series (backtest-style hs)" begin
            fp = fit(echo(:y_len; id=:unique_id), panel((40, 33, 28)))
            hs = [3, 1, 2]
            grids = M._grids(fp.series, fp.spec.freq, hs)
            out = M._forecast_states(fp, fp.series, hs, grids, nothing)
            @test out == [[40.0, 41, 42], [33.0], [28.0, 29]]
        end

        @testset "future is ignored with a warning when only past features read data" begin
            fut = (ds=[day(41), day(42), day(43)], promo=[1.0, 2.0, 3.0])
            f = fit(echo(:p_len), d)
            r = @test_logs (:warn, r"`future` was passed but the feature set has no " *
                                   r"Exogenous features; it will be ignored.") forecast(
                f, 3; future=fut)
            @test r.y_hat == fill(Float64(n), 3)
        end

        @testset "the forecast never changes the stored history" begin
            f = fit(echo(:p_last), d)
            a = forecast(f, 3)
            b = forecast(f, 3)
            @test a == b
            @test only(f.series).past[:x] == d.x
            @test length(only(f.series).z_history) == n
        end
    end

    @testset "_StepRun and _context stay concrete" begin
        d = single(40)
        f0 = fit(spec(TestModels.LinAR(0.9, 1.0); feats=[Lag(1), RollingMean(3)]), d)
        fp = fit(echo(:p_len), d)
        hs = [3]
        grids(f) = M._grids(f.series, f.spec.freq, hs)
        fset(f) = (f.spec.features, f.spec.strategy, f.feature_names, f.series, hs,
                   grids(f), nothing)

        run0 = @inferred M._StepRun(fset(f0)..., nothing)
        @test all(isconcretetype, fieldtypes(typeof(run0)))
        @test run0.pasts === nothing
        @test typeof(run0).parameters[4] === Nothing
        @test M._past_rows(f0.spec.features, f0.series) === nothing

        run1 = M._StepRun(fset(fp)..., M._past_rows(fp.spec.features, fp.series))
        @test all(isconcretetype, fieldtypes(typeof(run1)))
        @test run1.pasts isa Vector{<:NamedTuple} && isconcretetype(eltype(run1.pasts))
        @test typeof(run1).parameters[4] === typeof(run1.pasts)
        # The stored vector itself, never a copy.
        @test run1.pasts[1].x === only(fp.series).past[:x]
        @test M._past_rows(fp.spec.features, fp.series) isa Vector{<:NamedTuple}

        st = only(f0.series)
        y = collect(1.0:50.0)
        ctx = @inferred M._context(st, y, day(51), 1, nothing)
        @test ctx.past === nothing && ctx.step == 40
        pst = only(fp.series)
        ctx = @inferred M._context(pst, y, day(51), 1, nothing, (x=pst.past[:x],))
        @test ctx.past.x === pst.past[:x]
        @test ctx isa M.FeatureContext{Vector{Float64},Date,Nothing,
                                       NamedTuple{(:x,),Tuple{Vector{Float64}}}}
        # With no past the fill allocates what it did.
        fs = FeatureSet(Lag(1), RollingMean(3), Diff(1))
        cols = [zeros(1) for _ in 1:3]
        bufs = [zeros(1) for _ in 1:3]
        c0 = M.FeatureContext(collect(1.0:10.0), day(11), 10, nothing)
        fill0() = M._fill_row!(cols, bufs, fs, c0)
        fill0()
        @test @allocated(fill0()) ≤ 64 * length(fs)
        # With a past, a probe row allocates a bounded amount.
        fsp = FeatureSet(PastProbe())
        colsp = [zeros(1) for _ in 1:3]
        bufsp = [zeros(3)]
        c1 = M.FeatureContext(collect(1.0:10.0), day(11), 10, nothing,
                              (x=collect(1.0:10.0),))
        fillp() = M._fill_row!(colsp, bufsp, fsp, c1)
        fillp()
        @test @allocated(fillp()) ≤ 64 * 4
        @test [c[1] for c in colsp] == [10.0, 10.0, 10.0]
    end

    @testset "with_history rebuilds the covariate history" begin
        d = single(40)
        dp = panel((40, 33, 28))
        for strat in (Recursive(), Direct(3))
            f = fit(echo(:p_last; strat), d)
            g = with_history(f, d)
            @test forecast(g, 3) == forecast(f, 3)
            @test only(g.series).past == only(f.series).past
            # A newer history: the vector is the new one.
            newer = single(46)
            h = with_history(f, newer)
            @test only(h.series).past[:x] == newer.x
            @test forecast(h, 3).y_hat == fill(newer.x[end], 3)
            @test forecast(h, 3).ds == [day(47), day(48), day(49)]
            # A shorter, later-starting history is its own vector too.
            win = (ds=newer.ds[11:46], y=newer.y[11:46], x=newer.x[11:46])
            @test only(with_history(f, win).series).past[:x] == win.x

            fp = fit(echo(:p_len; strat, id=:unique_id), dp)
            @test forecast(with_history(fp, dp), 3) == forecast(fp, 3)
            # A series the models never saw: its own history and vector.
            grown = panel((40, 33, 28, 25))
            gp = with_history(fp, grown)
            @test [s.id for s in gp.series] == ["a", "b", "c", "d"]
            @test forecast(gp, 3).y_hat == Float64.(repeat([40, 33, 28, 25], inner=3))
            @test length(gp.series[4].past[:x]) == 25
            # An id of the models that the data lacks is dropped.
            @test [s.id for s in with_history(fp, panel((40, 33, 28))).series] ==
                  ["a", "b", "c"]
        end

        @testset "the covariate column is required, behind the with_history prefix" begin
            f = fit(echo(:p_last), d)
            m = msg(() -> with_history(f, single(40, x=false)))
            @test startswith(m, "with_history: feature ")
            @test occursin("reads the history of column :x, which is not present in " *
                           "the data. Available columns: ds, y. Add column :x to the " *
                           "data (with_history needs it too), or remove the feature.", m)
            fp = fit(echo(:p_last; id=:unique_id), panel((30, 20)))
            m = msg(() -> with_history(fp, panel((30, 20), x=false)))
            @test startswith(m, "with_history: series unique_id=\"a\": feature ")
            xm = Union{Missing,Float64}[single(40).x...]; xm[40] = missing
            m = msg(() -> with_history(f, merge(single(40, x=false), (x=xm,))))
            @test startswith(m, "with_history: column :x, read by ")
        end

        @testset "a set without a past feature does not need the column" begin
            f = fit(spec(TestModels.LinAR(0.9, 1.0); feats=[Lag(1)]), single(40))
            g = with_history(f, single(45, x=false))
            @test isempty(only(g.series).past)
            @test forecast(g, 2).ds == [day(46), day(47)]
        end
    end

    @testset "SplitConformal: pseudo-states and calibration carry the history" begin
        n = 60
        d = single(n)
        c = 15
        iv = SplitConformal(holdout=c)
        function prepared(fc, data)
            usable, _ = M._prepare_all(fc, M._series_groups(fc, M.normalize_table(data)))
            return only(usable)
        end

        @testset "head fit and intervals run, Recursive and Direct" begin
            for strat in (Recursive(), Direct(3)),
                m in (DecisionTreeRegressor(max_depth=2, rng=StableRNG(1)),
                      TestModels.LinAR(0.9, 1.0))

                fc = spec(m; feats=[Lag(1), Lag(2), PastProbe()], strat,
                          intervals=iv)
                f = fit(fc, d)
                out = forecast(f, 3; levels=[80])
                @test length(out.y_hat) == 3 && all(isfinite, out.y_hat)
                @test all(out.lo_80 .< out.hi_80)
                @test only(f.series).past[:x] == d.x
            end
            dp = panel((60, 50, 45))
            fc = spec(DecisionTreeRegressor(max_depth=2, rng=StableRNG(1));
                      feats=[Lag(1), PastProbe()], strat=Direct(3), id=:unique_id,
                      intervals=iv)
            f = fit(fc, dp)
            @test all(isfinite, forecast(f, 3; levels=[80]).y_hat)
            @test [length(s.past[:x]) for s in f.series] == [60, 50, 45]
        end

        @testset "pseudo-states equal the prefix slices, aligned with z" begin
            for tr in (NoTransform(), Difference(2), LastScale(3))
                fc = spec(TestModels.MeanModel(); transform=tr, intervals=iv)
                p = prepared(fc, d)
                dz = length(p.yraw) - length(p.z)
                for o in (n - c):(n - 1)
                    s = M._pseudo_state(iv, fc, p, o, 0)
                    @test length(s.past[:x]) == length(s.z_history)
                    @test s.past[:x] == d.x[(dz + 1):o]
                end
            end
            # Published states and end pseudo-states agree.
            fc = spec(TestModels.MeanModel(); transform=Difference(2))
            p = prepared(fc, d)
            pub = only(M._published_states([p], [0]))
            @test pub.past == only(fit(fc, d).series).past
            @test M._pseudo_state(iv, fc, p, n, 0).past == pub.past
        end

        @testset "a calibration chunk forecasts from the prefix history" begin
            tr = TestModels.LengthDrop(8, -1)
            fc = spec(TestModels.MeanModel(); transform=tr, intervals=iv, strat=Direct(3))
            p = prepared(fc, d)
            os = [35, 45, 55]
            states = [M._pseudo_state(iv, fc, p, o, 0) for o in os]
            hs = fill(3, 3)
            grids = M._grids(states, Day(1), hs)
            head1 = (ds=d.ds[1:40], y=d.y[1:40], x=d.x[1:40])
            # EchoColumn reads the prefix's last covariate, x at row o.
            head = fit(echo(:p_last; strat=Direct(3), transform=tr), head1)
            out = M._forecast_states(head, states, hs, grids, nothing)
            @test [first(v) for v in out] == [d.x[o] for o in os]
            # And its length: the rows left after the prefix's own drop.
            head = fit(echo(:p_len; strat=Direct(3), transform=tr), head1)
            out = M._forecast_states(head, states, hs, grids, nothing)
            @test [first(v) for v in out] == Float64.([o - (8 - o ÷ 10) for o in os])
        end

        @testset "the slice is end-aligned at row o, never reaching beyond it" begin
            # A prefix may drop fewer rows than the series.
            tr = TestModels.LengthDrop(8, -1)
            fc = spec(TestModels.MeanModel(); transform=tr, intervals=iv)
            p = prepared(fc, d)
            dz = length(p.yraw) - length(p.z)
            @test dz == 8 - n ÷ 10 == 2
            for o in (n - c):(n - 1)
                k = 8 - o ÷ 10
                s = M._pseudo_state(iv, fc, p, o, 0)
                zlen = o - k
                @test length(s.z_history) == zlen == length(s.past[:x])
                @test s.past[:x] == p.past[:x][(o - dz - zlen + 1):(o - dz)]
                # The last element is the covariate of row o.
                @test s.past[:x][end] == d.x[o]
                @test s.past[:x] == d.x[(k + 1):o]
                @test s.z_history == d.y[(k + 1):o]
            end
            # A fit through SplitConformal uses these states.
            f = fit(spec(DecisionTreeRegressor(max_depth=2, rng=StableRNG(1));
                         feats=[Lag(1), PastProbe()], strat=Direct(3), transform=tr,
                         intervals=iv), d)
            @test all(isfinite, forecast(f, 3; levels=[80]).y_hat)

            # A prefix that drops fewer rows needs rows before row 1.
            tr = TestModels.LengthDrop(0, 1)
            fc = spec(TestModels.MeanModel(); transform=tr, intervals=iv)
            p = prepared(fc, d)
            @test length(p.yraw) - length(p.z) == 6
            for o in (n - c):(n - 1)
                m = msg(() -> M._pseudo_state(iv, fc, p, o, 0))
                @test startswith(m, "intervals=$iv, calibrating the origin at row $o: ")
                @test occursin("LengthDrop(0, 1)", m)
                @test occursin("drops $(o ÷ 10) rows of this prefix but the whole " *
                               "series drops 6,", m)
            end
            # The whole series is its own prefix.
            @test length(M._pseudo_state(iv, fc, p, n, 0).past[:x]) == n - 6
            m = msg(() -> fit(spec(DecisionTreeRegressor(max_depth=2, rng=StableRNG(1));
                                   feats=[Lag(1), PastProbe()], strat=Direct(3),
                                   transform=tr, intervals=iv), d))
            @test occursin("calibrating the origin at row ", m) &&
                  occursin("LengthDrop(0, 1)", m)
            # A panel names its series.
            dp = panel((60, 62))
            fcp = spec(TestModels.MeanModel(); transform=tr, intervals=iv, id=:unique_id)
            usable, _ = M._prepare_all(fcp, M._series_groups(fcp, M.normalize_table(dp)))
            # Row 110 of the table is row 50 of series b.
            m = msg(() -> M._pseudo_state(iv, fcp, usable[2], 50, 0))
            @test startswith(m, "series unique_id=\"b\": intervals=$iv, calibrating " *
                                "the origin at row 110: ")
            # Without a past feature the same transform is fine.
            fc0 = spec(TestModels.MeanModel(); feats=[Lag(1)], transform=tr,
                       intervals=iv)
            p0 = prepared(fc0, d)
            s0 = M._pseudo_state(iv, fc0, p0, 50, 0)
            @test isempty(s0.past) && length(s0.z_history) == 45
        end
    end

    @testset "no behaviour change for sets without covariate history" begin
        d = single(40)
        for strat in (Recursive(), Direct(3)),
            m in (TestModels.LinAR(0.9, 1.0),
                  DecisionTreeRegressor(max_depth=2, rng=StableRNG(1)))

            fa = fit(spec(m; feats=[Lag(1), RollingMean(3)], strat), d)
            @test isempty(only(fa.series).past)
            @test all(isfinite, forecast(fa, 3).y_hat)
        end
        # A hand-built state without a past still forecasts.
        f = fit(spec(TestModels.LinAR(0.9, 1.0); feats=[Lag(1)]), single(40, x=false))
        st = only(f.series)
        hand = M.SeriesState(st.id, st.y_history, st.t_last, st.t_start, st.n_train,
                             st.z_history, st.transform_state, st.step0)
        g = M.FittedForecaster(f.spec, f.models, [hand], f.feature_names)
        @test forecast(g, 3) == forecast(f, 3)
        # ... and refuses a set with past columns, naming the column.
        fq = fit(echo(:p_last), single(40))
        gq = M.FittedForecaster(fq.spec, fq.models, [hand], fq.feature_names)
        m = msg(() -> forecast(gq, 2))
        @test occursin("column :x", m) && occursin("SeriesState", m)
        @test occursin("the SeriesState holds no history of column :x", m)
        @test !occursin("series nothing", m)
    end
end
