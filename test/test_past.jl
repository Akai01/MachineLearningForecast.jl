# Uses only the documented API, as third-party code would.
module ThirdPartyPast

using MachineLearningForecast: AbstractFeature, AtOrigin, TimeFeature
import MachineLearningForecast: outputnames, minhistory, featurevalues!, pastcolumns,
    anchor

"The covariate `col` seen `k` rows back from the row's own position."
struct LagOfX <: AbstractFeature
    col::Symbol
    k::Int
end
outputnames(f::LagOfX) = [Symbol(f.col, "_back_", f.k)]
minhistory(f::LagOfX) = f.k
pastcolumns(f::LagOfX) = [f.col]
anchor(::LagOfX) = AtOrigin()
function featurevalues!(out, f::LagOfX, ctx)
    p = ctx.past[f.col]
    out[1] = p[length(ctx.y) + 1 - f.k]
    return nothing
end

"The `p[end]` trap: the covariate at the origin when forecasting."
struct EndOfX <: AbstractFeature end
outputnames(::EndOfX) = [:x_end]
minhistory(::EndOfX) = 1
pastcolumns(::EndOfX) = [:x]
anchor(::EndOfX) = AtOrigin()
featurevalues!(out, ::EndOfX, ctx) = (out[1] = ctx.past[:x][end]; nothing)

"Declares what `pastcolumns` returns, whatever it is."
struct Declares{T} <: AbstractFeature
    cols::T
end
outputnames(::Declares) = [:declares]
minhistory(::Declares) = 1
pastcolumns(f::Declares) = f.cols
anchor(::Declares) = AtOrigin()
featurevalues!(out, ::Declares, ctx) = (out[1] = 0.0; nothing)

"A date feature that wrongly reads a covariate history."
struct AtTargetPast <: TimeFeature end
outputnames(::AtTargetPast) = [:at_target_past]
pastcolumns(::AtTargetPast) = [:x]
featurevalues!(out, ::AtTargetPast, ctx) = (out[1] = ctx.past[:x][end]; nothing)

"Reads a covariate history and declares no anchor."
struct NoAnchorPast <: AbstractFeature end
outputnames(::NoAnchorPast) = [:no_anchor_past]
minhistory(::NoAnchorPast) = 1
pastcolumns(::NoAnchorPast) = [:x]
featurevalues!(out, ::NoAnchorPast, ctx) = (out[1] = 0.0; nothing)

end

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
            @test occursin("has a missing value at time 2022-01-03. A covariate " *
                           "column read from its history must be complete: impute it " *
                           "first (NaN is allowed).", m)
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

@testset "ExogenousLag" begin
    M = MachineLearningForecast
    day(k) = Date(2022, 1, 1) + Day(k - 1)
    # Dyadic values, so equalities hold exactly.
    yval(k, level) = level + k / 4 + mod(3k, 7)
    xval(k, level) = level + 100 + k / 2 - mod(5k, 11)
    pval(k, level) = level + 50 + k / 4 + mod(7k, 5)
    function single(n)
        return (ds=[day(k) for k in 1:n], y=[yval(k, 0.0) for k in 1:n],
                x=[xval(k, 0.0) for k in 1:n], price=[pval(k, 0.0) for k in 1:n],
                promo=Float64[mod(k, 3) for k in 1:n])
    end
    function panel(lens)
        ids, ds, y, xs, pr, pm = String[], Date[], Float64[], Float64[], Float64[],
                                 Float64[]
        for (j, n) in enumerate(lens), k in 1:n
            push!(ids, string('a' + j - 1))
            push!(ds, day(k))
            push!(y, yval(k, 10.0 * j))
            push!(xs, xval(k, 10.0 * j))
            push!(pr, pval(k, 10.0 * j))
            push!(pm, mod(k + j, 3))
        end
        return (unique_id=ids, ds=ds, y=y, x=xs, price=pr, promo=pm)
    end
    without(d, c) = NamedTuple{Tuple(filter(!=(c), collect(keys(d))))}(d)
    spec(model; feats=[Lag(1), ExogenousLag(:x, 3)], strat=Recursive(), id=nothing,
         kw...) = Forecaster(model; features=FeatureSet(feats...), strategy=strat,
                             freq=Day(1), id, kw...)
    echo(col; kw...) = spec(TestModels.EchoColumn(col); kw...)
    function msg(f)
        try
            f()
        catch err
            err isa ArgumentError || rethrow()
            return err.msg
        end
        return ""
    end
    limit(feat, h, what, fix=h) = "$feat limits Recursive forecasts to " *
        "$(feat.k) step$(feat.k == 1 ? "" : "s"), but $what was requested. Use " *
        "Direct($fix), a lag of at least $fix, or Exogenous with the values known in " *
        "the future, passed in future."

    @testset "the feature object" begin
        f = ExogenousLag(:price, 7)
        @test M.outputnames(f) == [:price_lag_7]
        @test M.outputnames(ExogenousLag(:price, 1)) == [:price_lag_1]
        @test M.outputnames(ExogenousLag(:y, 3)) == [:y_lag_3]
        many = ExogenousLag.(:price, 1:3)
        @test many isa Vector{ExogenousLag}
        @test [only(M.outputnames(g)) for g in many] ==
              [:price_lag_1, :price_lag_2, :price_lag_3]
        @test allunique(vcat(M.outputnames.(many)...))
        for k in (1, 3, 7)
            @test M.minhistory(ExogenousLag(:x, k)) == k
        end
        @test ExogenousLag(:x, 3) == ExogenousLag(:x, 3)
        @test hash(ExogenousLag(:x, 3)) == hash(ExogenousLag(:x, 3))
        @test ExogenousLag(:x, 3) != ExogenousLag(:x, 4)
        @test ExogenousLag(:x, 3) != ExogenousLag(:z, 3)
        @test hash(ExogenousLag(:x, 3)) != hash(ExogenousLag(:x, 4))
        @test ExogenousLag(:x, Int8(3)) == ExogenousLag(:x, 3)
        @test M.anchor(f) == M.AtOrigin()
        @test M.inputcolumns(f) == Symbol[]
        @test M.pastcolumns(f) == [:price]
        @test f isa M.AbstractFeature
        @test !(f isa TargetFeature) && !(f isa TimeFeature) && !(f isa ExogenousFeature)
        @test fieldtype(ExogenousLag, :k) === Int
        @test fieldtype(ExogenousLag, :col) === Symbol
        @test repr(f) == "ExogenousLag(:price, 7)"
        fc = spec(TestModels.MeanModel(); feats=[Lag(1), ExogenousLag(:x, 3)])
        @test occursin("2 features", repr(fc))
        @test occursin("ExogenousLag(:x, 3)", repr(fc.features))
        @test M.past_columns(FeatureSet(Lag(1), ExogenousLag(:price, 1),
                                        ExogenousLag(:x, 2), ExogenousLag(:price, 3))) ==
              [:price, :x]
        @test M.exogenous_columns(FeatureSet(Lag(1), f)) == Symbol[]
        @test Base.isexported(M, :ExogenousLag)
    end

    @testset "constructor errors" begin
        @test_throws ArgumentError ExogenousLag(:x, 0)
        @test_throws "ExogenousLag k must be ≥ 1, got 0 in ExogenousLag(:x, 0), which " *
                     "would use the current row's covariate, unknown when forecasting " *
                     "(leakage). Use k ≥ 1, or Exogenous(:x) with the value known in " *
                     "the future, passed in future." ExogenousLag(:x, 0)
        @test_throws "ExogenousLag k must be ≥ 1, got -2 in ExogenousLag(:x, -2)" (
            ExogenousLag(:x, -2))
        for bad in (true, false)
            @test_throws "ExogenousLag k must be a whole number, not the Bool $bad. " *
                         "Use e.g. ExogenousLag(:price, 7)." ExogenousLag(:x, bad)
        end
        for bad in (() -> ExogenousLag(:x, 2.5), () -> ExogenousLag(:x, 3.0),
                    () -> ExogenousLag("x", 3), () -> ExogenousLag(:x, "3"),
                    () -> ExogenousLag(:x), () -> ExogenousLag(3, :x))
            @test_throws MethodError bad()
        end
    end

    @testset "exact values" begin
        y = Float64.([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
        t = [day(k) for k in 1:10]
        x = 100.0 .+ collect(1:10)
        data = (ds=t, y=y, x=x)
        col = first(columns(ExogenousLag(:x, 2), y, t, data))
        @test col.first == :x_lag_2
        @test all(ismissing, col.second[1:2])
        @test col.second[3:10] == x[1:8]
        # Lag applied to the covariate itself.
        by_hand = first(columns(Lag(2), x, t, (ds=t, y=x))).second
        @test isequal(col.second, by_hand)
        for k in (1, 3, 9)
            c = first(columns(ExogenousLag(:x, k), y, t, data)).second
            @test c[(k + 1):10] == x[1:(10 - k)] && all(ismissing, c[1:k])
        end

        @testset "on the target column it is Lag, also under a transform" begin
            for k in (1, 3)
                a = first(columns(ExogenousLag(:y, k), y, t, data))
                b = first(columns(Lag(k), y, t, data))
                @test a.first == b.first && isequal(a.second, b.second)
            end
            d = single(40)
            for tr in (NoTransform(), Difference(1), LastScale(3), Deseasonalize(4))
                fa = fit(spec(TestModels.KeepTrain(); feats=[ExogenousLag(:y, 2)],
                              transform=tr), d)
                fb = fit(spec(TestModels.KeepTrain(); feats=[Lag(2)], transform=tr), d)
                Xa, Xb = fa.models[1].fitresult.X, fb.models[1].fitresult.X
                @test keys(Xa) == keys(Xb) == (:y_lag_2,)
                @test Xa == Xb
                @test fa.models[1].fitresult.y == fb.models[1].fitresult.y
                @test forecast(fit(echo(:y_lag_3; feats=[ExogenousLag(:y, 3)],
                                       transform=tr), d), 3).y_hat ==
                      forecast(fit(echo(:y_lag_3; feats=[Lag(3)], transform=tr), d),
                               3).y_hat
            end
            @test_throws "duplicate column name :y_lag_1" FeatureSet(
                Lag(1), ExogenousLag(:y, 1))
            @test_throws ArgumentError FeatureSet(Lag(1), ExogenousLag(:y, 1))
        end
    end

    @testset "single row equals the materialised column" begin
        n = 30
        d = single(n)
        t, y, x = d.ds, d.y, d.x
        for k in (1, 3, 7), step0 in (0, 5)
            f = ExogenousLag(:x, k)
            col = first(columns(f, y, t, (ds=t, y=y, x=x); step0)).second
            for i in (k + 1):n
                row = rowvalues(f, view(y, 1:(i - 1)), t[i], step0 + i - 1, nothing;
                                past=(x=view(x, 1:(i - 1)),))
                @test row == [col[i]]
                # The stored vector at forecast time, Direct's convention.
                @test rowvalues(f, y[1:(i - 1)], t[i], step0 + i - 1, nothing;
                                past=(x=x[1:(i - 1)],)) == [x[i - k]]
            end
        end
        # No guard: out of range is a BoundsError, like Lag.
        @test_throws BoundsError rowvalues(ExogenousLag(:x, 1), y[1:5], t[6], 5, nothing;
                                           past=(x=x[1:3],))
        @test_throws BoundsError rowvalues(ExogenousLag(:x, 7), y[1:5], t[6], 5, nothing;
                                           past=(x=x[1:5],))
        # The step does not matter.
        f = ExogenousLag(:x, 2)
        @test rowvalues(f, y[1:9], t[10], 0, nothing; past=(x=x[1:9],)) ==
              rowvalues(f, y[1:9], t[10], 99, nothing; past=(x=x[1:9],))
    end

    @testset "Recursive limit" begin
        d = single(40)
        T = 40
        for model in (echo(:x_lag_3), echo(:x_lag_3; id=:unique_id))
            data = model.id === nothing ? d : panel((40, 33, 28))
            f = fit(model, data)
            out = forecast(f, 3).y_hat
            if model.id === nothing
                @test out == [d.x[T - 2], d.x[T - 1], d.x[T]]
            else
                ns = (40, 33, 28)
                @test out == reduce(vcat, [[xval(n - 2, 10.0j), xval(n - 1, 10.0j),
                                            xval(n, 10.0j)]
                                           for (j, n) in enumerate(ns)])
            end
            f3 = ExogenousLag(:x, 3)
            @test_throws ArgumentError forecast(f, 4)
            @test msg(() -> forecast(f, 4)) == limit(f3, 4, "forecast(h=4)")
            @test msg(() -> forecast(f, 4)) ==
                  "ExogenousLag(:x, 3) limits Recursive forecasts to 3 steps, but " *
                  "forecast(h=4) was requested. Use Direct(4), a lag of at least 4, or " *
                  "Exogenous with the values known in the future, passed in future."
            @test M._check_horizon(f, 3) === nothing
            @test M._check_horizon(model, 3) === nothing
            @test msg(() -> M._check_horizon(f, 9)) == limit(f3, 9, "forecast(h=9)")
            @test msg(() -> M._check_horizon(model, 4)) ==
                  limit(f3, 4, "backtest horizon=4")
            @test_throws "but backtest horizon=4 was requested. Use Direct(4)" (
                M._check_horizon(model, 4))
        end

        @testset "no model call before the error" begin
            for (data, id) in ((d, nothing), (panel((40, 33, 28)), :unique_id))
                probe = TestModels.ColumnProbe(Ref(Any[]))
                f = fit(spec(probe; id), data)
                @test_throws "ExogenousLag(:x, 3) limits Recursive forecasts to 3 steps" (
                    forecast(f, 4))
                @test isempty(f.models[1].model.calls[])
                forecast(f, 3)
                @test length(f.models[1].model.calls[]) == 3
            end
        end

        @testset "horizon 1, the tightest limit" begin
            f = fit(echo(:x_lag_1; feats=[Lag(1), ExogenousLag(:x, 1)]), d)
            @test forecast(f, 1).y_hat == [d.x[T]]
            @test msg(() -> forecast(f, 2)) ==
                  limit(ExogenousLag(:x, 1), 2, "forecast(h=2)")
            @test occursin("limits Recursive forecasts to 1 step, but", msg(
                () -> forecast(f, 2)))
        end

        @testset "the smallest k names the feature, the first of equals" begin
            feats = [Lag(1), ExogenousLag(:x, 5), ExogenousLag(:price, 3),
                     ExogenousLag(:x, 4)]
            f = fit(echo(:x_lag_5; feats), d)
            @test forecast(f, 3).y_hat == [d.x[T - 4], d.x[T - 3], d.x[T - 2]]
            @test msg(() -> forecast(f, 4)) ==
                  limit(ExogenousLag(:price, 3), 4, "forecast(h=4)")
            equal = [Lag(1), ExogenousLag(:x, 3), ExogenousLag(:price, 3)]
            f = fit(echo(:x_lag_3; feats=equal), d)
            @test msg(() -> forecast(f, 4)) ==
                  limit(ExogenousLag(:x, 3), 4, "forecast(h=4)")
        end

        @testset "other features set no limit" begin
            f = fit(spec(TestModels.MeanModel(); feats=[Lag(1), RollingMean(3),
                                                        Exogenous(:promo)]), d)
            @test M._check_horizon(f, 10^6) === nothing
            @test M.horizon_limit(Recursive(), FeatureSet(Lag(1), Exogenous(:promo))) ==
                  typemax(Int)
        end

        @testset "Direct has no such limit" begin
            for data in (d, panel((40, 33, 28)))
                id = data === d ? nothing : :unique_id
                f = fit(echo(:x_lag_3; strat=Direct(5), id), data)
                out = forecast(f, 5).y_hat
                if id === nothing
                    @test out == fill(d.x[T - 2], 5)
                else
                    @test out == reduce(vcat, [fill(xval(n - 2, 10.0j), 5)
                                               for (j, n) in enumerate((40, 33, 28))])
                end
                # Direct's own texts stand.
                @test_throws "strategy=Direct(5) was fit with max_horizon=5 but " *
                             "forecast(h=6)" forecast(f, 6)
            end
            @test M.horizon_limit(Direct(5), FeatureSet(Lag(1), ExogenousLag(:x, 3))) == 5
            @test M.horizon_limit(Recursive(), FeatureSet(Lag(1), ExogenousLag(:x, 3))) == 3
            @test M.horizon_limit(Recursive()) == typemax(Int)
            @test M.horizon_limit(Direct(5)) == 5
        end

        @testset "backtest fails up front, without a fold prefix" begin
            for (data, id) in ((single(60), nothing), (panel((60, 50, 45)), :unique_id))
                fc = spec(TestModels.CountFit(); id)
                TestModels.FIT_COUNT[] = 0
                m = msg(() -> backtest(fc, data; horizon=4, initial=30, step=5))
                @test m == limit(ExogenousLag(:x, 3), 4, "backtest horizon=4")
                @test !occursin("backtest fold", m)
                @test TestModels.FIT_COUNT[] == 0
                r = backtest(fc, data; horizon=3, initial=30, step=5)
                @test TestModels.FIT_COUNT[] > 0
                @test length(unique(r.forecasts.fold)) > 1
            end
            # Direct is fine with the same horizon.
            r = backtest(spec(TestModels.CountFit(); strat=Direct(4)), single(60);
                         horizon=4, initial=30, step=5)
            @test length(unique(r.forecasts.fold)) > 1
        end

        @testset "SplitConformal: depth caps the triangle" begin
            fs = FeatureSet(Lag(1), ExogenousLag(:x, 3))
            plain = FeatureSet(Lag(1))
            @test M._depth(Recursive(), fs, 60) == 3
            @test M._depth(Recursive(), plain, 60) == 52
            @test M._depth(Recursive(), plain, 60) == M._depth(Recursive(), 60)
            @test M._depth(Recursive(), fs, 9) == 1
            @test M._depth(Recursive(), FeatureSet(Lag(1), ExogenousLag(:x, 40)), 30) ==
                  22
            @test M._depth(Direct(12), fs, 60) == 12
            @test M._depth(Direct(12), fs, 15) == 7
            @test M._depth(Direct(12), fs, 60) == M._depth(Direct(12), 60)
            fc = spec(TestModels.MeanModel(); intervals=SplitConformal(holdout=30))
            @test M._features(fc) === fc.features
            f = fit(fc, single(70))
            @test M._features(f) === fc.features
            @test M._features(f) == fs
            @test M._depth(M._strategy(f), M._features(f), 30) == 3
            @test M._depth(M._strategy(fc), M._features(fc), 30) == 3
        end

        @testset "SplitConformal: fit, forecast and the limit message" begin
            iv = SplitConformal(holdout=30)
            for strat in (Recursive(), Direct(3))
                fc = spec(DecisionTreeRegressor(max_depth=3, rng=StableRNG(1));
                          strat, intervals=iv)
                f = fit(fc, single(70))
                E = getfield(f, :calibration)
                @test size(only(E)) == (30, 3)
                out = forecast(f, 3; levels=[80])
                @test all(isfinite, out.y_hat) && all(out.lo_80 .< out.hi_80)
                m = msg(() -> forecast(f, 4; levels=[80]))
                if strat isa Recursive
                    @test m == limit(ExogenousLag(:x, 3), 4, "forecast(h=4)")
                else
                    @test startswith(m, "strategy=Direct(3) was fit with max_horizon=3")
                end
            end
            # Direct(3): the head is x at o - 2, whatever the step.
            n = 70
            d70 = single(n)
            E = only(getfield(fit(echo(:x_lag_3; strat=Direct(3),
                                       intervals=SplitConformal(holdout=30)), d70),
                              :calibration))
            for i in 1:30, j in 1:3
                o = n - 30 + i - 1
                if o + j ≤ n
                    @test E[i, j] == d70.y[o + j] - d70.x[o - 2]
                else
                    @test isnan(E[i, j])
                end
            end
            # Without a lagged feature, the depth is holdout - 8.
            fc = spec(TestModels.MeanModel(); feats=[Lag(1)], intervals=iv)
            @test size(only(getfield(fit(fc, single(70)), :calibration))) == (30, 22)
            # A panel: one triangle per series, 3 deep.
            fc = spec(TestModels.MeanModel(); id=:unique_id, intervals=iv)
            fp = fit(fc, panel((70, 60, 50)))
            @test [size(E) for E in getfield(fp, :calibration)] == fill((30, 3), 3)
            @test length(forecast(fp, 3; levels=[80]).y_hat) == 9
            # backtest with levels fails before any fold.
            TestModels.FIT_COUNT[] = 0
            fc = spec(TestModels.CountFit(); intervals=iv)
            @test msg(() -> backtest(fc, single(100); horizon=4, initial=60, step=5,
                                     levels=(80,))) ==
                  limit(ExogenousLag(:x, 3), 4, "backtest horizon=4")
            @test TestModels.FIT_COUNT[] == 0
        end
    end

    @testset "errors" begin
        d = single(40)
        nox = without(d, :x)
        m = msg(() -> fit(spec(TestModels.MeanModel()), nox))
        @test m == "feature ExogenousLag(:x, 3) reads the history of column :x, which " *
                   "is not present in the data. Available columns: ds, y, price, " *
                   "promo. Add column :x to the data (with_history needs it too), or " *
                   "remove the feature."
        @test_throws ArgumentError fit(spec(TestModels.MeanModel()), nox)
        @test !occursin("Exogenous(:x)", m)
        m = msg(() -> fit(spec(TestModels.MeanModel(); id=:unique_id),
                          without(panel((30, 20)), :x)))
        @test startswith(m, "series unique_id=\"a\": feature ExogenousLag(:x, 3) reads ")
        xm = Union{Missing,Float64}[d.x...]; xm[1] = missing
        m = msg(() -> fit(spec(TestModels.MeanModel()), merge(nox, (x=xm,))))
        @test m == "column :x, read by ExogenousLag(:x, 3), has a missing value at " *
                   "time 2022-01-01. A covariate column read from its history " *
                   "must be complete: impute it first (NaN is allowed)."
        xs = Any[d.x...]; xs[7] = "a"
        @test_throws "non-numeric value \"a\" (type String)" fit(
            spec(TestModels.MeanModel()), merge(nox, (x=xs,)))
        for bad in (Inf, -Inf)
            xb = copy(d.x); xb[9] = bad
            @test_throws "has the infinite value $bad at time 2022-01-09 in the " *
                         "training data" fit(spec(TestModels.MeanModel()),
                                             merge(nox, (x=xb,)))
        end
        # with_history without the column, with a missing, with Inf.
        f = fit(spec(TestModels.MeanModel()), d)
        m = msg(() -> with_history(f, nox))
        @test startswith(m, "with_history: feature ExogenousLag(:x, 3) reads the " *
                            "history of column :x, which is not present in the data.")
        xm = Union{Missing,Float64}[d.x...]; xm[40] = missing
        @test startswith(msg(() -> with_history(f, merge(nox, (x=xm,)))),
                         "with_history: column :x, read by ExogenousLag(:x, 3), has a ")
        xb = copy(d.x); xb[40] = Inf
        @test_throws "with_history: " with_history(f, merge(nox, (x=xb,)))
        # A set with no lagged feature needs no such column.
        g = fit(spec(TestModels.MeanModel(); feats=[Lag(1)]), nox)
        @test length(forecast(g, 2).y_hat) == 2
        # The Exogenous text is untouched.
        m = msg(() -> fit(spec(TestModels.MeanModel(); feats=[Lag(1), Exogenous(:x)]),
                          nox))
        @test occursin("features contain Exogenous(:x) but column :x is not present", m)
    end

    @testset "transforms do not touch the covariate" begin
        d = single(40)
        for tr in (Difference(1), Difference(3), LastScale(3), Deseasonalize(4),
                   TransformChain(LastScale(3), Difference(1)))
            dz = M.dropped_rows(tr)
            fc = spec(TestModels.KeepTrain(); feats=[Lag(1), ExogenousLag(:x, 2)],
                      transform=tr)
            f = fit(fc, d)
            X = f.models[1].fitresult.X
            # z row j is data row dz + j; the first usable row is 3.
            @test X.x_lag_2 == d.x[(dz + 1):(40 - 2)]
            @test only(f.series).past[:x] == d.x[(dz + 1):end]
            @test length(only(f.series).past[:x]) == length(only(f.series).z_history)
        end
    end

    @testset "two models end to end: the covariate reaches the model" begin
        rng = StableRNG(7)
        n = 200
        xs = randn(rng, n)
        # y follows x with a delay of 3; x is only observed.
        ys = [i > 3 ? 3 * xs[i - 3] + 0.05 * randn(rng) : 0.0 for i in 1:n]
        data = (ds=[day(k) for k in 1:n], y=ys, x=xs)
        function pdata(m)
            ids, ds, y, x = String[], Date[], Float64[], Float64[]
            for j in 1:m
                r = StableRNG(100j)
                xj = randn(r, n)
                for i in 1:n
                    push!(ids, string(j)); push!(ds, day(i)); push!(x, xj[i])
                    push!(y, i > 3 ? 3 * xj[i - 3] + 0.05 * randn(r) : 0.0)
                end
            end
            return (unique_id=ids, ds=ds, y=y, x=x)
        end
        pan = pdata(3)
        take(d::NamedTuple, o) = NamedTuple{keys(d)}(map(c -> c[1:o], d))
        function takep(d, o)
            keep = reduce(vcat, [findall(==(id), d.unique_id)[1:o]
                                 for id in unique(d.unique_id)])
            return NamedTuple{keys(d)}(map(c -> c[keep], d))
        end
        function tail_error(fc, d, o, panel)
            f = fit(fc, panel ? takep(d, o) : take(d, o))
            out = forecast(f, 3).y_hat
            truth = panel ? reduce(vcat, [d.y[findall(==(id), d.unique_id)][(o + 1):(o + 3)]
                                          for id in unique(d.unique_id)]) :
                    d.y[(o + 1):(o + 3)]
            return sum(abs, out .- truth) / length(truth)
        end
        learners = (() -> DecisionTreeRegressor(max_depth=6, rng=StableRNG(1)),
                    () -> EvoTreeRegressor(nrounds=60, eta=0.3))
        for make in learners, strat in (Recursive(), Direct(3)), panel in (false, true)
            id = panel ? :unique_id : nothing
            d = panel ? pan : data
            # Direct needs every delay up to 3, as Lag.(1:3) would.
            lagged = strat isa Direct ? ExogenousLag.(:x, 1:3) : [ExogenousLag(:x, 3)]
            with = spec(make(); feats=[Lag(1), lagged...], strat, id)
            wout = spec(make(); feats=[Lag(1)], strat, id)
            ew = sum(tail_error(with, d, o, panel) for o in (130, 150, 170))
            eo = sum(tail_error(wout, d, o, panel) for o in (130, 150, 170))
            @test isfinite(ew) && isfinite(eo)
            @test ew < 0.5 * eo
        end
    end

    @testset "a mixed set: known-future and observed covariates" begin
        feats = [Lag(1), Exogenous(:promo), ExogenousLag(:price, 2)]
        d = single(40)
        T = 40
        fut(ds, pm) = (ds=ds, promo=pm)
        fpromo = [7.0, 8.0]
        # future carries promo only, no price.
        f = fit(echo(:promo; feats), d)
        @test forecast(f, 2; future=fut([day(41), day(42)], fpromo)).y_hat == fpromo
        f = fit(echo(:price_lag_2; feats), d)
        @test forecast(f, 2; future=fut([day(41), day(42)], fpromo)).y_hat ==
              [d.price[T - 1], d.price[T]]
        @test msg(() -> forecast(f, 3; future=fut(day.(41:43), [1.0, 2.0, 3.0]))) ==
              limit(ExogenousLag(:price, 2), 3, "forecast(h=3)")
        # future carries the known-future column only.
        @test_throws ArgumentError forecast(f, 2)
        @test_throws "promo" forecast(f, 2; future=(ds=[day(41), day(42)],
                                                     price=[1.0, 2.0]))
        # A ragged panel.
        dp = panel((40, 33, 28))
        ns = (40, 33, 28)
        futp = (unique_id=repeat(["a", "b", "c"], inner=2),
                ds=reduce(vcat, [[day(n + 1), day(n + 2)] for n in ns]),
                promo=Float64[1, 2, 3, 4, 5, 6])
        fp = fit(echo(:promo; feats, id=:unique_id), dp)
        @test forecast(fp, 2; future=futp).y_hat == futp.promo
        fp = fit(echo(:price_lag_2; feats, id=:unique_id), dp)
        @test forecast(fp, 2; future=futp).y_hat ==
              reduce(vcat, [[pval(n - 1, 10.0j), pval(n, 10.0j)]
                            for (j, n) in enumerate(ns)])
        for strat in (Recursive(), Direct(2))
            fm = fit(echo(:price_lag_2; feats, strat, id=:unique_id), dp)
            @test forecast(fm, 2; future=futp).ds == futp.ds
        end

        @testset "SplitConformal: the triangle equals the hand oracle" begin
            c = 15
            iv = SplitConformal(holdout=c)
            n = 60
            d60 = single(n)
            # EchoColumn makes the head exact: E = y - feature.
            for (col, val) in ((:promo, (o, j) -> d60.promo[o + j]),
                               (:price_lag_2, (o, j) -> d60.price[o + j - 2]))
                fc = echo(col; feats, intervals=iv)
                f = fit(fc, d60)
                E = only(getfield(f, :calibration))
                @test size(E) == (c, 2)
                for i in 1:c, j in 1:2
                    o = n - c + i - 1
                    if o + j ≤ n
                        @test E[i, j] == d60.y[o + j] - val(o, j)
                    else
                        @test isnan(E[i, j])
                    end
                end
                # The same numbers through forecast on the prefix.
                for i in (1, 7, c - 1)
                    o = n - c + i - 1
                    pre = (ds=d60.ds[1:o], y=d60.y[1:o], x=d60.x[1:o],
                           price=d60.price[1:o], promo=d60.promo[1:o])
                    g = fit(echo(col; feats), pre)
                    pred = forecast(g, 2; future=fut(day.((o + 1):(o + 2)),
                                                     d60.promo[(o + 1):(o + 2)])).y_hat
                    @test E[i, 1] == d60.y[o + 1] - pred[1]
                    i < c && @test E[i, 2] == d60.y[o + 2] - pred[2]
                end
            end
            # A panel: one triangle per series.
            dpn = panel((60, 50, 45))
            f = fit(echo(:price_lag_2; feats, id=:unique_id, intervals=iv), dpn)
            Es = getfield(f, :calibration)
            @test [size(E) for E in Es] == fill((c, 2), 3)
            for (j, nj) in enumerate((60, 50, 45)), i in 1:c
                o = nj - c + i - 1
                @test Es[j][i, 1] == yval(o + 1, 10.0j) - pval(o - 1, 10.0j)
            end
            @test length(forecast(f, 2; future=(unique_id=repeat(["a", "b", "c"],
                inner=2), ds=reduce(vcat, [[day(m + 1), day(m + 2)] for m in (60, 50, 45)]),
                promo=ones(6)), levels=[80]).y_hat) == 6
        end

        @testset "backtest: promo is held out, price is not" begin
            n = 60
            d60 = single(n)
            dp = panel((60, 50, 45))
            function bt(model, data, id)
                backtest(spec(model; feats, id), data; horizon=2, initial=30, step=5,
                         metrics=(mae,))
            end
            tree() = DecisionTreeRegressor(max_depth=3, rng=StableRNG(1))
            for (data, id) in ((d60, nothing), (dp, :unique_id))
                base = bt(tree(), data, id)
                folds = unique(base.forecasts.fold)
                @test length(folds) > 2
                times = data.ds
                origin(k) = day(30 + 5 * (k - 1))
                for k in folds
                    after = findall(>(origin(k)), times)
                    # The price after the origin is never read.
                    p2 = copy(data.price)
                    p2[after] .= 1e6 .* (-1.0) .^ (1:length(after))
                    alt = bt(tree(), merge(data, (price=p2,)), id)
                    kept = base.forecasts.fold .<= k
                    @test alt.forecasts.y_hat[kept] == base.forecasts.y_hat[kept]
                    # The promo after the origin is held out and used.
                    m2 = copy(data.promo)
                    m2[after] .= 1e6 .* (-1.0) .^ (1:length(after))
                    alt = bt(TestModels.EchoColumn(:promo), merge(data, (promo=m2,)), id)
                    row = base.forecasts.fold .== k
                    @test all(abs.(alt.forecasts.y_hat[row]) .> 1e5)
                    exact = bt(TestModels.EchoColumn(:price_lag_2),
                               merge(data, (price=p2,)), id)
                    ref = bt(TestModels.EchoColumn(:price_lag_2), data, id)
                    @test exact.forecasts.y_hat[kept] == ref.forecasts.y_hat[kept]
                end
            end
        end
    end

    @testset "a NaN covariate reaches the model, missing and Inf are refused" begin
        d = single(40)
        xn = copy(d.x); xn[10] = NaN; xn[40] = NaN
        dn = merge(d, (x=xn,))
        f1 = ExogenousLag(:x, 1)
        y, t = d.y, d.ds
        col = first(columns(f1, y, t, (ds=t, y=y, x=xn))).second
        @test isnan(col[11]) && count(isnan, skipmissing(col)) == 1
        for i in 2:40
            row = rowvalues(f1, view(y, 1:(i - 1)), t[i], i - 1, nothing;
                            past=(x=view(xn, 1:(i - 1)),))
            @test isequal(row, [col[i]])
        end
        fc = echo(:x_lag_1; feats=[Lag(1), f1])
        out = forecast(fit(fc, dn), 1).y_hat
        @test length(out) == 1 && isnan(only(out))
        # A tree runs through the NaN.
        ft = fit(spec(DecisionTreeRegressor(max_depth=3, rng=StableRNG(1));
                      feats=[Lag(1), f1]), dn)
        @test length(forecast(ft, 1).y_hat) == 1
        # EvoTrees trains clean and meets the NaN at forecast.
        fe = fit(spec(EvoTreeRegressor(nrounds=5); feats=[Lag(1), f1]), d)
        @test length(forecast(with_history(fe, dn), 1).y_hat) == 1
        # Under Direct, k = 3: one row is read at every step.
        xn3 = copy(d.x); xn3[38] = NaN
        out = forecast(fit(echo(:x_lag_3; strat=Direct(3)), merge(d, (x=xn3,))), 3).y_hat
        @test all(isnan, out)
        # missing and Inf stay errors.
        xm = Union{Missing,Float64}[d.x...]; xm[20] = missing
        @test_throws "has a missing value at time 2022-01-20" fit(
            spec(TestModels.MeanModel()), merge(d, (x=xm,)))
        xi = copy(d.x); xi[20] = Inf
        @test_throws "has the infinite value Inf at time 2022-01-20" fit(
            spec(TestModels.MeanModel()), merge(d, (x=xi,)))
    end

    @testset "history shorter than k" begin
        k = 5
        feats = [Lag(1), ExogenousLag(:x, k)]
        mk(; kw...) = spec(TestModels.MeanModel(); feats, kw...)
        for n in 1:k
            m = msg(() -> fit(mk(), single(n)))
            @test m == "not enough data: the feature set needs 5 history rows before " *
                       "the first usable training row, but the data has only $n " *
                       "rows. Provide at least 6 rows or reduce " *
                       "lags/windows."
        end
        f = fit(mk(), single(k + 1))
        @test forecast(f, 2).y_hat |> length == 2
        # with_history: the new history is too short.
        full = fit(mk(), single(40))
        m = msg(() -> with_history(full, single(k)))
        @test startswith(m, "with_history: not enough data: the feature set needs 5 " *
                            "history rows before the first usable training row, but " *
                            "the data has only 5 rows.")
        @test with_history(full, single(k + 1)) isa M.FittedForecaster
        # k = 1 at the minimal history.
        f1 = fit(spec(TestModels.MeanModel(); feats=[ExogenousLag(:x, 1)]), single(2))
        @test length(forecast(f1, 1).y_hat) == 1
        f1 = fit(echo(:x_lag_1; feats=[ExogenousLag(:x, 1)]), single(2))
        @test forecast(f1, 1).y_hat == [single(2).x[2]]
        # A panel with one short series skips it with a warning.
        dp = panel((40, 3))
        f = @test_logs (:warn, r"skipping 1 series with fewer than 6 rows, which is " *
                               r"the minimum the feature set needs: unique_id=\"b\" " *
                               r"\(3 rows\)") fit(mk(; id=:unique_id), dp)
        @test [s.id for s in f.series] == ["a"]
        fp = fit(mk(; id=:unique_id), panel((40, 30)))
        g = @test_logs (:warn, r"skipping 1 series") with_history(
            fp, panel((40, 4)))
        @test [s.id for s in g.series] == ["a"]
    end

    @testset "tune reports the limit, Direct wins" begin
        d = single(120)
        base = spec(DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)))
        r = tune(base, d; grid=(strategy=[Recursive(), Direct(5)],), horizon=5,
                 initial=80, step=10, metric=mae)
        @test length(r.table.error) == 2
        @test r.table.error[1] == "ArgumentError: " *
              limit(ExogenousLag(:x, 3), 5, "backtest horizon=5")
        @test ismissing(r.table.error[2])
        @test ismissing(r.table.mean_score[1]) && isfinite(r.table.mean_score[2])
        @test r.best.strategy == Direct(5)
        @test !occursin("backtest fold", r.table.error[1])
        # A horizon within k: both candidates are fine.
        r = tune(base, d; grid=(strategy=[Recursive(), Direct(3)],), horizon=3,
                 initial=80, step=10, metric=mae)
        @test all(ismissing, r.table.error)
    end
end

@testset "StaticCovariate" begin
    M = MachineLearningForecast
    day(k) = Date(2022, 1, 1) + Day(k - 1)
    # Dyadic values, so equalities hold exactly.
    yval(k, level) = level + k / 4 + mod(3k, 7)
    pval(k, level) = level + 50 + k / 4 + mod(7k, 5)
    sizes, regions = (3.0, 5.0, 8.0), (1.0, 2.0, 2.0)
    function single(n; size=3.0)
        return (ds=[day(k) for k in 1:n], y=[yval(k, 0.0) for k in 1:n],
                size=fill(size, n), region=fill(2.0, n),
                price=[pval(k, 0.0) for k in 1:n], promo=Float64[mod(k, 3) for k in 1:n])
    end
    function panel(lens)
        ids, ds, y, sz, rg, pr, pm = String[], Date[], Float64[], Float64[], Float64[],
                                     Float64[], Float64[]
        for (j, n) in enumerate(lens), k in 1:n
            push!(ids, string('a' + j - 1))
            push!(ds, day(k))
            push!(y, yval(k, 10.0 * j))
            push!(sz, sizes[j])
            push!(rg, regions[j])
            push!(pr, pval(k, 10.0 * j))
            push!(pm, mod(k + j, 3))
        end
        return (unique_id=ids, ds=ds, y=y, size=sz, region=rg, price=pr, promo=pm)
    end
    without(d, c) = NamedTuple{Tuple(filter(!=(c), collect(keys(d))))}(d)
    spec(model; feats=[Lag(1), StaticCovariate(:size)], strat=Recursive(), id=nothing,
         kw...) = Forecaster(model; features=FeatureSet(feats...), strategy=strat,
                             freq=Day(1), id, kw...)
    echo(col; kw...) = spec(TestModels.EchoColumn(col); kw...)
    function msg(f)
        try
            f()
        catch err
            err isa ArgumentError || rethrow()
            return err.msg
        end
        return ""
    end
    notconst(feat, c, v1, t1, v2, t2) =
        "column :$c, read by $feat, is not constant: it is $v1 at time $t1 and $v2 " *
        "at time $t2. A static covariate has one value per series. Use Exogenous for " *
        "a covariate known in the future, or ExogenousLag for one observed up to the " *
        "origin."
    # Each series' constant, h times, series after series.
    rep(h, vals) = reduce(vcat, [fill(v, h) for v in vals])
    ns = (40, 33, 28)

    @testset "the feature object" begin
        f = StaticCovariate(:size)
        @test M.outputnames(f) == [:size]
        @test M.outputnames(StaticCovariate(:size, :region)) == [:size, :region]
        @test M.minhistory(f) == 1
        @test M.minhistory(StaticCovariate(:size, :region)) == 1
        @test StaticCovariate(:size, :region) == StaticCovariate([:size, :region])
        @test hash(StaticCovariate(:size, :region)) ==
              hash(StaticCovariate([:size, :region]))
        @test StaticCovariate(:size) != StaticCovariate(:region)
        @test StaticCovariate(:size, :region) != StaticCovariate(:region, :size)
        @test hash(StaticCovariate(:size)) != hash(StaticCovariate(:region))
        @test StaticCovariate(:size) != Exogenous(:size)
        cols = [:a, :b]
        g = StaticCovariate(cols)
        push!(cols, :c)
        @test M.outputnames(g) == [:a, :b]
        @test M.anchor(f) == M.AtOrigin()
        @test M.inputcolumns(f) == Symbol[]
        @test M.pastcolumns(f) == [:size]
        @test M.pastcolumns(StaticCovariate(:size, :region)) == [:size, :region]
        @test f isa M.AbstractFeature
        @test !(f isa TargetFeature) && !(f isa TimeFeature) && !(f isa ExogenousFeature)
        @test fieldtype(StaticCovariate, :cols) === Vector{Symbol}
        @test repr(f) == "StaticCovariate(:size)"
        @test repr(StaticCovariate(:size, :region)) == "StaticCovariate(:size, :region)"
        fc = spec(TestModels.MeanModel())
        @test occursin("StaticCovariate(:size)", repr(fc.features))
        fs = FeatureSet(Lag(1), f, ExogenousLag(:size, 2), ExogenousLag(:price, 1))
        @test M.past_columns(fs) == [:size, :price]
        @test M.exogenous_columns(FeatureSet(Lag(1), f)) == Symbol[]
        @test M.minhistory(FeatureSet(Lag(1), f)) == 1
        @test M.horizon_limit(Recursive(), FeatureSet(Lag(1), f)) == typemax(Int)
        @test Base.isexported(M, :StaticCovariate)
    end

    @testset "constructor and set errors" begin
        @test_throws ArgumentError StaticCovariate()
        @test_throws "StaticCovariate needs at least one column, e.g. " *
                     "StaticCovariate(:size)." StaticCovariate()
        @test_throws "StaticCovariate needs at least one column" StaticCovariate(Symbol[])
        for bad in (() -> StaticCovariate("size"), () -> StaticCovariate(1),
                    () -> StaticCovariate(:size, "region"),
                    () -> StaticCovariate([:a, "b"]))
            @test_throws MethodError bad()
        end
        # The name clash is the set's own error.
        @test_throws "duplicate column name :size" FeatureSet(
            Lag(1), StaticCovariate(:size), Exogenous(:size))
        @test_throws "duplicate column name :size" FeatureSet(
            Lag(1), StaticCovariate(:size, :size))
        @test_throws "duplicate column name :y_lag_1" FeatureSet(
            Lag(1), StaticCovariate(:y_lag_1))
        @test FeatureSet(Lag(1), StaticCovariate(:size)) isa FeatureSet
    end

    @testset "exact values" begin
        n = 10
        y = Float64.([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
        t = [day(k) for k in 1:n]
        data = (ds=t, y=y, size=fill(4.5, n), region=fill(2.0, n))
        f = StaticCovariate(:size, :region)
        for step0 in (0, 7)
            acc = columns(f, y, t, data; step0)
            @test first.(acc) == [:size, :region]
            @test ismissing(acc[1].second[1]) && ismissing(acc[2].second[1])
            @test acc[1].second[2:n] == fill(4.5, n - 1)
            @test acc[2].second[2:n] == fill(2.0, n - 1)
        end
        @test length(columns(f, y, t, data)[1].second) == n
        # Integer and Bool columns are numbers.
        int = columns(StaticCovariate(:size), y, t, (ds=t, y=y, size=fill(3, n)))
        @test int[1].second[2:n] == fill(3.0, n - 1)
        flag = columns(StaticCovariate(:size), y, t, (ds=t, y=y, size=fill(true, n)))
        @test flag[1].second[2:n] == fill(1.0, n - 1)
        # 0.0 and -0.0 are equal.
        zs = [0.0, -0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0]
        z = columns(StaticCovariate(:size), y, t, (ds=t, y=y, size=zs))
        @test all(==(0.0), z[1].second[2:n])
    end

    @testset "single row equals the materialised column" begin
        n = 30
        y = [yval(k, 0.0) for k in 1:n]
        t = [day(k) for k in 1:n]
        sz, rg = fill(6.25, n), fill(-2.0, n)
        f = StaticCovariate(:size, :region)
        for step0 in (0, 5)
            acc = columns(f, y, t, (ds=t, y=y, size=sz, region=rg); step0)
            for i in 2:n
                row = rowvalues(f, view(y, 1:(i - 1)), t[i], step0 + i - 1, nothing;
                                past=(size=view(sz, 1:(i - 1)), region=view(rg, 1:(i - 1))))
                @test row == [acc[1].second[i], acc[2].second[i]]
                # The stored history at forecast time, any length.
                @test rowvalues(f, y[1:(i - 1)], t[i], step0 + i - 1, nothing;
                                past=(size=sz, region=rg)) == [6.25, -2.0]
            end
        end
        # The step does not matter, one row of history is enough.
        @test rowvalues(f, y[1:1], t[2], 0, nothing; past=(size=sz[1:1], region=rg[1:1])) ==
              rowvalues(f, y[1:1], t[2], 99, nothing; past=(size=sz[1:1], region=rg[1:1]))
        # A NaN constant.
        nn = fill(NaN, n)
        acc = columns(StaticCovariate(:size), y, t, (ds=t, y=y, size=nn))
        @test all(isnan, acc[1].second[2:n])
        @test isequal(rowvalues(StaticCovariate(:size), y[1:5], t[6], 5, nothing;
                                past=(size=nn[1:5],)), [NaN])
    end

    @testset "errors: a column that is not constant" begin
        d = single(40)
        feat = "StaticCovariate(:size)"
        mean_fc = spec(TestModels.MeanModel())
        sz = fill(3.0, 40); sz[17] = 5.0
        m = msg(() -> fit(mean_fc, merge(d, (size=sz,))))
        @test m == notconst(feat, :size, 3.0, "2022-01-01", 5.0, "2022-01-17")
        @test_throws ArgumentError fit(mean_fc, merge(d, (size=sz,)))
        # The last row, and the first.
        sz = fill(3.0, 40); sz[40] = 3.5
        @test msg(() -> fit(mean_fc, merge(d, (size=sz,)))) ==
              notconst(feat, :size, 3.0, "2022-01-01", 3.5, "2022-02-09")
        sz = fill(3.0, 40); sz[1] = 4.0
        @test msg(() -> fit(mean_fc, merge(d, (size=sz,)))) ==
              notconst(feat, :size, 4.0, "2022-01-01", 3.0, "2022-01-02")
        # A NaN among numbers, either way round.
        sz = fill(3.0, 40); sz[10] = NaN
        @test msg(() -> fit(mean_fc, merge(d, (size=sz,)))) ==
              notconst(feat, :size, 3.0, "2022-01-01", NaN, "2022-01-10")
        sz = fill(NaN, 40); sz[10] = 3.0
        @test msg(() -> fit(mean_fc, merge(d, (size=sz,)))) ==
              notconst(feat, :size, NaN, "2022-01-01", 3.0, "2022-01-10")
        # Also under Direct, with a second column that is fine.
        for strat in (Recursive(), Direct(3))
            feats = [Lag(1), StaticCovariate(:region, :size)]
            fc = spec(TestModels.MeanModel(); feats, strat)
            sz = fill(3.0, 40); sz[2] = 4.0
            @test msg(() -> fit(fc, merge(d, (size=sz,)))) ==
                  notconst("StaticCovariate(:region, :size)", :size, 3.0, "2022-01-01",
                           4.0, "2022-01-02")
        end
        # The target column is refused by the set's own guard.
        @test_throws "the feature set produces a column named :y, which is the target " *
                     "column" fit(spec(TestModels.MeanModel();
                                       feats=[Lag(1), StaticCovariate(:y)]), d)
        # A panel names the series.
        dp = panel(ns)
        sz = copy(dp.size)
        idx = findall(==("b"), dp.unique_id)
        sz[idx[5]] = 9.0
        m = msg(() -> fit(spec(TestModels.MeanModel(); id=:unique_id),
                          merge(dp, (size=sz,))))
        @test m == "series unique_id=\"b\": " *
                   notconst(feat, :size, 5.0, "2022-01-01", 9.0, "2022-01-05")
        # Series constant at different values are fine.
        @test fit(spec(TestModels.MeanModel(); id=:unique_id), dp) isa M.FittedForecaster
        # Dropped rows are not seen by the model or the check.
        sz = fill(3.0, 40); sz[1] = 9.0
        fc = spec(TestModels.MeanModel(); transform=Difference(1))
        @test fit(fc, merge(d, (size=sz,))) isa M.FittedForecaster
        sz[2] = 9.0
        @test_throws "is not constant: it is 9.0 at time 2022-01-02 and 3.0" fit(
            fc, merge(d, (size=sz,)))
        # A lagged twin of the column listed first hides nothing.
        both = spec(TestModels.MeanModel(); feats=[Lag(1), ExogenousLag(:size, 2),
                                                   StaticCovariate(:size)])
        sz = fill(3.0, 40); sz[17] = 5.0
        @test msg(() -> fit(both, merge(d, (size=sz,)))) ==
              notconst(feat, :size, 3.0, "2022-01-01", 5.0, "2022-01-17")
        @test fit(both, d) isa M.FittedForecaster
    end

    @testset "errors: missing, Inf, text, a column that is absent" begin
        d = single(40)
        mean_fc = spec(TestModels.MeanModel())
        sm = Union{Missing,Float64}[d.size...]; sm[20] = missing
        @test msg(() -> fit(mean_fc, merge(d, (size=sm,)))) ==
              "column :size, read by StaticCovariate(:size), has a missing value at " *
              "time 2022-01-20. A covariate column read from its history must be " *
              "complete: impute it first (NaN is allowed)."
        sm = Union{Missing,Float64}[fill(missing, 40)...]
        @test_throws "has a missing value at time 2022-01-01" fit(
            mean_fc, merge(d, (size=sm,)))
        for bad in (Inf, -Inf)
            sz = fill(3.0, 40); sz[9] = bad
            @test_throws "has the infinite value $bad at time 2022-01-09 in the " *
                         "training data" fit(mean_fc, merge(d, (size=sz,)))
            @test_throws "has the infinite value $bad at time 2022-01-01" fit(
                mean_fc, merge(d, (size=fill(bad, 40),)))
        end
        # Categories need numeric encoding, even when constant.
        @test_throws "non-numeric value :big (type Symbol)" fit(
            mean_fc, merge(d, (size=fill(:big, 40),)))
        @test_throws "non-numeric value \"large\"" fit(
            mean_fc, merge(d, (size=Any[fill(3.0, 39); "large"],)))
        @test_throws "non-numeric value \"large\" (type String)" fit(
            mean_fc, merge(d, (size=fill("large", 40),)))
        @test_throws "Encode categorical columns numerically first." fit(
            mean_fc, merge(d, (size=fill("large", 40),)))
        # The column is absent.
        nos = without(d, :size)
        m = msg(() -> fit(mean_fc, nos))
        @test m == "feature StaticCovariate(:size) reads the history of column :size, " *
                   "which is not present in the data. Available columns: ds, y, region, " *
                   "price, promo. Add column :size to the data (with_history needs it " *
                   "too), or remove the feature."
        m = msg(() -> fit(spec(TestModels.MeanModel(); id=:unique_id),
                          without(panel((30, 20)), :size)))
        @test startswith(m, "series unique_id=\"a\": feature StaticCovariate(:size) " *
                            "reads the history of column :size, which is not present")
        # Other columns of the set may be absent.
        @test fit(spec(TestModels.MeanModel(); feats=[Lag(1), StaticCovariate(:size)]),
                  without(d, :price)) isa M.FittedForecaster
    end

    @testset "history too short" begin
        mk(; kw...) = spec(TestModels.MeanModel(); kw...)
        m = msg(() -> fit(mk(), single(1)))
        @test startswith(m, "not enough data: the feature set needs 1 history row")
        # Two rows are one training row.
        f = fit(echo(:size), single(2))
        @test forecast(f, 1).y_hat == [3.0]
        @test forecast(f, 5).y_hat == fill(3.0, 5)
        f = fit(echo(:size; strat=Direct(2)), single(3))
        @test forecast(f, 2).y_hat == fill(3.0, 2)
        # Only StaticCovariate in the set: still one row lost.
        f = fit(echo(:size; feats=[StaticCovariate(:size)]), single(2))
        @test forecast(f, 2).y_hat == fill(3.0, 2)
        @test startswith(msg(() -> fit(echo(:size; feats=[StaticCovariate(:size)]),
                                       single(1))), "not enough data:")
        # A panel skips the one-row series, with the warning.
        dp = panel((40, 1))
        f = @test_logs (:warn, r"skipping 1 series") fit(mk(; id=:unique_id), dp)
        @test [s.id for s in f.series] == ["a"]
        # A constant is checked even on two rows.
        @test_throws "is not constant: it is 3.0 at time 2022-01-01 and 4.0 at time " *
                     "2022-01-02" fit(mk(), merge(single(2), (size=[3.0, 4.0],)))
    end

    @testset "forecast: no future, Recursive and Direct, single and panel" begin
        d = single(40)
        dp = panel(ns)
        for strat in (Recursive(), Direct(3))
            f = fit(echo(:size; strat), d)
            @test forecast(f, 3).y_hat == fill(3.0, 3)
            @test forecast(f, 1).y_hat == [3.0]
            fp = fit(echo(:size; strat, id=:unique_id), dp)
            @test forecast(fp, 3).y_hat == rep(3, sizes)
            @test forecast(fp, 1).y_hat == collect(sizes)
            # Two columns.
            fr = fit(echo(:region; feats=[Lag(1), StaticCovariate(:size, :region)], strat,
                          id=:unique_id), dp)
            @test forecast(fr, 3).y_hat == rep(3, regions)
        end
        # Recursive has no horizon limit, unlike ExogenousLag.
        f = fit(echo(:size), d)
        @test forecast(f, 50).y_hat == fill(3.0, 50)
        # The constant of a series is its own, whatever its length.
        fp = fit(echo(:size; id=:unique_id), dp)
        @test forecast(fp, 40).y_hat == rep(40, sizes)
        # A NaN constant reaches the model.
        fnan = fit(echo(:size), merge(d, (size=fill(NaN, 40),)))
        @test all(isnan, forecast(fnan, 2).y_hat)
    end

    @testset "forecast ignores a future table, with the warning" begin
        d = single(40)
        f = fit(echo(:size), d)
        fut = (ds=[day(41), day(42)], size=[99.0, 99.0])
        out = @test_logs (:warn, "`future` was passed but the feature set has no " *
                                 "Exogenous features; it will be ignored.") forecast(
            f, 2; future=fut)
        @test out.y_hat == fill(3.0, 2)
        @test forecast(f, 2).y_hat == out.y_hat
    end

    @testset "a mixed set with Exogenous and ExogenousLag" begin
        feats = [Lag(1), Exogenous(:promo), ExogenousLag(:price, 2), StaticCovariate(:size)]
        d = single(40)
        fut(ds, pm) = (ds=ds, promo=pm)
        fpromo = [7.0, 8.0]
        for strat in (Recursive(), Direct(2))
            f = fit(echo(:size; feats, strat), d)
            @test forecast(f, 2; future=fut([day(41), day(42)], fpromo)).y_hat ==
                  fill(3.0, 2)
            f = fit(echo(:promo; feats, strat), d)
            @test forecast(f, 2; future=fut([day(41), day(42)], fpromo)).y_hat == fpromo
            # future carries promo only, not size or price.
            @test_throws ArgumentError forecast(f, 2)
            @test_throws "promo" forecast(f, 2; future=(ds=[day(41), day(42)],
                                                         size=[3.0, 3.0]))
        end
        # ExogenousLag keeps its limit; StaticCovariate adds none.
        f = fit(echo(:size; feats), d)
        @test_throws "ExogenousLag(:price, 2) limits Recursive forecasts to 2 steps" (
            forecast(f, 3; future=fut(day.(41:43), [1.0, 2.0, 3.0])))
        # A ragged panel.
        dp = panel(ns)
        futp = (unique_id=repeat(["a", "b", "c"], inner=2),
                ds=reduce(vcat, [[day(n + 1), day(n + 2)] for n in ns]),
                promo=Float64[1, 2, 3, 4, 5, 6])
        for strat in (Recursive(), Direct(2))
            fp = fit(echo(:size; feats, strat, id=:unique_id), dp)
            @test forecast(fp, 2; future=futp).y_hat == rep(2, sizes)
            fp = fit(echo(:price_lag_2; feats, strat, id=:unique_id), dp)
            # Direct reads x[T+1-2] at every step, Recursive moves on.
            want = [strat isa Direct ? [pval(n - 1, 10.0j), pval(n - 1, 10.0j)] :
                    [pval(n - 1, 10.0j), pval(n, 10.0j)] for (j, n) in enumerate(ns)]
            @test forecast(fp, 2; future=futp).y_hat == reduce(vcat, want)
        end
        # The same column read by both kinds of feature.
        both = [Lag(1), ExogenousLag(:size, 1), StaticCovariate(:size)]
        f = fit(echo(:size_lag_1; feats=both), d)
        @test forecast(f, 1).y_hat == [3.0]
    end

    @testset "with_history" begin
        d = single(40)
        dp = panel(ns)
        for strat in (Recursive(), Direct(3))
            f = fit(echo(:size; strat), d)
            @test forecast(with_history(f, d), 3).y_hat == forecast(f, 3).y_hat
            longer = single(55; size=3.0)
            @test forecast(with_history(f, longer), 3).y_hat == fill(3.0, 3)
            # A new history may carry another constant.
            g = with_history(f, single(55; size=7.0))
            @test forecast(g, 3).y_hat == fill(7.0, 3)
            @test only(g.series).past[:size] == fill(7.0, 55)
            # But not a changing one.
            sz = fill(3.0, 55); sz[50] = 4.0
            m = msg(() -> with_history(f, merge(longer, (size=sz,))))
            @test m == "with_history: " *
                       notconst("StaticCovariate(:size)", :size, 3.0, "2022-01-01", 4.0,
                                "2022-02-19")
            # The column is missing from the history.
            m = msg(() -> with_history(f, without(longer, :size)))
            @test startswith(m, "with_history: feature StaticCovariate(:size) reads the " *
                                "history of column :size, which is not present")
            # The lagged twin listed first hides nothing.
            fb = fit(echo(:size; feats=[Lag(1), ExogenousLag(:size, 2),
                                        StaticCovariate(:size)], strat), d)
            @test startswith(msg(() -> with_history(fb, merge(longer, (size=sz,)))),
                             "with_history: column :size, read by " *
                             "StaticCovariate(:size), is not constant")
            # Panel.
            fp = fit(echo(:size; strat, id=:unique_id), dp)
            @test forecast(with_history(fp, dp), 3).y_hat == forecast(fp, 3).y_hat
            sp = copy(dp.size)
            sp[findall(==("c"), dp.unique_id)[7]] = 1.0
            m = msg(() -> with_history(fp, merge(dp, (size=sp,))))
            @test m == "with_history: series unique_id=\"c\": " *
                       notconst("StaticCovariate(:size)", :size, 8.0, "2022-01-01", 1.0,
                                "2022-01-07")
            # Each series follows its own new constant.
            g = with_history(fp, merge(dp, (size=dp.size .+ 10,)))
            @test forecast(g, 2).y_hat == rep(2, sizes .+ 10)
        end

        @testset "a new id is a cold start under its own constant" begin
            fp = fit(echo(:size; id=:unique_id), panel((40, 33)))
            hist = panel((40, 33, 20))
            g = with_history(fp, hist)
            @test nseries(g) == 3 && [s.id for s in g.series] == ["a", "b", "c"]
            @test forecast(g, 3).y_hat == rep(3, sizes)
            # A new id with a changing constant is refused, named.
            sp = copy(hist.size)
            sp[findall(==("c"), hist.unique_id)[10]] = 0.0
            m = msg(() -> with_history(fp, merge(hist, (size=sp,))))
            @test startswith(m, "with_history: series unique_id=\"c\": column :size, " *
                                "read by StaticCovariate(:size), is not constant")
            # A new id of two rows (one training row) forecasts.
            g = with_history(fp, panel((40, 33, 2)))
            @test forecast(g, 2).y_hat == rep(2, sizes)
        end
    end

    @testset "backtest, single series" begin
        n = 60
        d = single(n)
        bt(fc, data; kw...) = backtest(fc, data; horizon=2, initial=30, step=5,
                                       metrics=(mae,), kw...)
        for strat in (Recursive(), Direct(2))
            base = bt(echo(:size; strat), d)
            folds = unique(base.forecasts.fold)
            @test length(folds) > 4
            @test all(==(3.0), base.forecasts.y_hat)
            # A column that differs after the last origin is unread.
            last_origin = 30 + 5 * (length(folds) - 1)
            late = copy(d.size); late[(last_origin + 1):n] .= 9.0
            alt = bt(echo(:size; strat), merge(d, (size=late,)))
            @test alt.forecasts.y_hat == base.forecasts.y_hat
            # Non-vacuity: a different constant reaches the forecasts.
            @test all(==(4.5), bt(echo(:size; strat), single(n; size=4.5)).forecasts.y_hat)
        end
        # A change inside a fold's training rows refuses that fold.
        TestModels.FIT_COUNT[] = 0
        mid = fill(3.0, n); mid[33:end] .= 4.0
        fc = spec(TestModels.CountFit())
        m = msg(() -> bt(fc, merge(d, (size=mid,))))
        @test startswith(m, "backtest fold 2 (origin 2022-02-04): column :size, read by " *
                            "StaticCovariate(:size), is not constant: it is 3.0 at time " *
                            "2022-01-01 and 4.0 at time 2022-02-02.")
        @test TestModels.FIT_COUNT[] == 1
        # Held-out rows may differ from the training rows.
        held = fill(3.0, n); held[31:end] .= 8.0
        r = backtest(echo(:size), merge(d, (size=held,)); horizon=2, initial=30, step=30)
        @test length(r.forecasts.y_hat) == 2 && r.forecasts.y_hat == fill(3.0, 2)
        # Two models and a transform.
        for make in (() -> DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)),
                     () -> EvoTreeRegressor(nrounds=5))
            r = bt(spec(make(); transform=LastScale(3)), d)
            @test all(isfinite, r.forecasts.y_hat)
        end
    end

    @testset "backtest, panel" begin
        dp = panel((60, 50, 45))
        bt(fc, data; kw...) = backtest(fc, data; horizon=2, initial=30, step=5,
                                       metrics=(mae,), kw...)
        for strat in (Recursive(), Direct(2))
            base = bt(echo(:size; strat, id=:unique_id), dp)
            folds = unique(base.forecasts.fold)
            @test length(folds) > 2
            ids = base.forecasts.unique_id
            @test base.forecasts.y_hat == [sizes[findfirst(==(i), ("a", "b", "c"))]
                                           for i in ids]
            # A rewrite after a series' last fold changes nothing.
            late = copy(dp.size)
            late[(dp.unique_id .== "a") .& (dp.ds .> day(56))] .= 9.0
            alt = bt(echo(:size; strat, id=:unique_id), merge(dp, (size=late,)))
            @test alt.forecasts.y_hat == base.forecasts.y_hat
        end
        # A change in b's training rows names the fold and series.
        TestModels.FIT_COUNT[] = 0
        mid = copy(dp.size)
        mid[(dp.unique_id .== "b") .& (dp.ds .> day(33))] .= 1.0
        cf = spec(TestModels.CountFit(); id=:unique_id)
        m = msg(() -> bt(cf, merge(dp, (size=mid,))))
        @test startswith(m, "backtest fold 2 (origin 2022-02-04): series unique_id=" *
                            "\"b\": column :size, read by StaticCovariate(:size), is not " *
                            "constant: it is 5.0 at time 2022-01-01 and 1.0 at time " *
                            "2022-02-03.")
        @test TestModels.FIT_COUNT[] == 1
        # Two models.
        for make in (() -> DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)),
                     () -> EvoTreeRegressor(nrounds=5))
            r = bt(spec(make(); id=:unique_id), dp)
            @test all(isfinite, r.forecasts.y_hat)
        end
    end

    @testset "SplitConformal and SeasonalConformal" begin
        c = 15
        iv = SplitConformal(holdout=c)
        for strat in (Recursive(), Direct(2))
            n = 60
            d = single(n)
            f = fit(echo(:size; strat, intervals=iv), d)
            E = only(getfield(f, :calibration))
            @test size(E, 1) == c
            for i in 1:c, j in 1:size(E, 2)
                o = n - c + i - 1
                if o + j ≤ n
                    @test E[i, j] == d.y[o + j] - 3.0
                else
                    @test isnan(E[i, j])
                end
            end
            out = forecast(f, 2; levels=[80])
            @test out.y_hat == fill(3.0, 2) && all(out.lo_80 .< out.hi_80)
            # One triangle per series, each against its own constant.
            dp = panel((60, 50, 45))
            fp = fit(echo(:size; strat, id=:unique_id, intervals=iv), dp)
            Es = getfield(fp, :calibration)
            @test length(Es) == 3
            for (j, nj) in enumerate((60, 50, 45)), i in 1:c
                o = nj - c + i - 1
                @test Es[j][i, 1] == yval(o + 1, 10.0j) - sizes[j]
            end
            @test forecast(fp, 2; levels=[80]).y_hat == rep(2, sizes)
            # A changing column is refused at fit.
            sz = fill(3.0, n); sz[n - 3] = 4.0
            @test_throws "is not constant" fit(echo(:size; strat, intervals=iv),
                                               merge(d, (size=sz,)))
        end
        for make in (() -> DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)),
                     () -> EvoTreeRegressor(nrounds=5))
            f = fit(spec(make(); intervals=iv), single(70))
            out = forecast(f, 3; levels=[80])
            @test all(isfinite, out.y_hat) && all(out.lo_80 .< out.hi_80)
        end
        # SeasonalConformal needs 21 * period rows plus the holdout.
        sc = SeasonalConformal(holdout=15, period=2)
        f = fit(echo(:size; intervals=sc), single(80))
        out = forecast(f, 2; levels=[80])
        @test out.y_hat == fill(3.0, 2) && all(out.lo_80 .<= out.hi_80)
        fp = fit(echo(:size; id=:unique_id, intervals=sc), panel((80, 70, 60)))
        @test forecast(fp, 2; levels=[80]).y_hat == rep(2, sizes)
        # With a transform that drops rows.
        ft = fit(spec(TestModels.KeepTrain(); transform=TransformChain(LastScale(3),
                                                                       Difference(1)),
                      intervals=iv), single(60))
        @test only(ft.series).past[:size] == fill(3.0, length(only(ft.series).z_history))
    end

    @testset "a transform does not touch the covariate" begin
        d = single(40)
        for tr in (Difference(1), Difference(3), LastScale(3), Deseasonalize(4),
                   TransformChain(LastScale(3), Difference(1)))
            dz = M.dropped_rows(tr)
            f = fit(spec(TestModels.KeepTrain(); transform=tr), d)
            X = f.models[1].fitresult.X
            @test X.size == fill(3.0, 40 - dz - 1)
            @test only(f.series).past[:size] == fill(3.0, 40 - dz)
        end
    end

    @testset "two models: the constant reaches the model" begin
        n, m = 120, 6
        sz = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
        ids, ds, ys, ss = String[], Date[], Float64[], Float64[]
        for j in 1:m
            r = StableRNG(50j)
            for i in 1:n
                push!(ids, string(j)); push!(ds, day(i)); push!(ss, sz[j])
                push!(ys, 10 * sz[j] + 0.05 * randn(r))
            end
        end
        train = (unique_id=ids, ds=ds, y=ys, size=ss)
        truth = reduce(vcat, [fill(10 * sz[j], 3) for j in 1:m])
        learners = (() -> DecisionTreeRegressor(max_depth=6, rng=StableRNG(1)),
                    () -> EvoTreeRegressor(nrounds=60, eta=0.3))
        for make in learners, strat in (Recursive(), Direct(3))
            kw = (; strat, id=:unique_id)
            with = fit(spec(make(); feats=[StaticCovariate(:size)], kw...), train)
            blind = fit(spec(make(); feats=[Calendar(:dayofweek)], kw...), train)
            e1 = sum(abs, forecast(with, 3).y_hat .- truth)
            e0 = sum(abs, forecast(blind, 3).y_hat .- truth)
            @test e1 < 0.5 * e0
        end
    end

    @testset "the docstring says what it does not check" begin
        doc = replace(string(@doc(StaticCovariate)), r"\s+" => " ")
        @test occursin("StaticCovariate(cols...)", doc) && occursin("# Example", doc)
        @test occursin("whole series", doc) && occursin("backtest", doc)
        @test occursin("Lim", doc) && occursin("ExogenousLag", doc)
    end
end

@testset "a covariate-history feature of your own" begin
    M = MachineLearningForecast
    TP = ThirdPartyPast
    day(k) = Date(2022, 1, 1) + Day(k - 1)
    # Dyadic values, so equalities hold exactly.
    yval(k, level) = level + k / 4 + mod(3k, 7)
    xval(k, level) = level + 100 + k / 2 - mod(5k, 11)
    function single(n; x=true)
        base = (ds=[day(k) for k in 1:n], y=[yval(k, 0.0) for k in 1:n])
        return x ? merge(base, (x=[xval(k, 0.0) for k in 1:n],)) : base
    end
    spec(model; feats, strat=Recursive(), id=nothing, kw...) =
        Forecaster(model; features=FeatureSet(feats...), strategy=strat, freq=Day(1),
                   id, kw...)
    echo(col; kw...) = spec(TestModels.EchoColumn(col); kw...)
    function msg(f)
        try
            f()
        catch err
            err isa ArgumentError || rethrow()
            return err.msg
        end
        return ""
    end
    T = 40
    pre = single(T)
    full = single(T + 3)
    trained(f, d=full; step0=0) = Dict(columns(f, d.y, d.ds, d; step0))

    @testset "pastcolumns is documented, not exported" begin
        @test !Base.isexported(M, :pastcolumns)
        doc = replace(string(@doc(M.pastcolumns)), r"\s+" => " ")
        @test !occursin("Internal", doc) && !occursin("not an extension point", doc)
        @test occursin("# Example", doc)
        @test occursin("p[length(ctx.y) + 1 - k]", doc) && occursin("p[end]", doc)
        @test occursin("import MachineLearningForecast: pastcolumns", doc)
        ctxdoc = replace(string(@doc(M.FeatureContext)), r"\s+" => " ")
        @test !occursin("cannot ask for columns yet", ctxdoc)
        @test occursin("pastcolumns", ctxdoc)
    end

    @testset "a feature of your own equals ExogenousLag, batch and single row" begin
        for k in (1, 3, 7)
            f = TP.LagOfX(:x, k)
            name = only(M.outputnames(f))
            @test name == Symbol("x_back_", k)
            twin = trained(ExogenousLag(:x, k))[Symbol("x_lag_", k)]
            @test isequal(trained(f)[name], twin)
            @test all(ismissing, trained(f)[name][1:k])
            for step0 in (0, 5), i in (k + 1):(T + 3)
                col = trained(f; step0)[name]
                x = full.x
                row = rowvalues(f, view(full.y, 1:(i - 1)), full.ds[i], step0 + i - 1,
                                nothing; past=(x=view(x, 1:(i - 1)),))
                @test row == [col[i]] == [x[i - k]]
                # The stored vector of a forecast, whatever its length.
                @test rowvalues(f, full.y[1:(i - 1)], full.ds[i], step0 + i - 1, nothing;
                                past=(x=x[1:(i - 1)],)) == [x[i - k]]
            end
        end
        @test M.pastcolumns(TP.LagOfX(:price, 2)) == [:price]
        @test M.past_columns(FeatureSet(Lag(1), TP.LagOfX(:x, 2), TP.LagOfX(:z, 1),
                                        TP.LagOfX(:x, 5))) == [:x, :z]
    end

    @testset "train/serve rule: step s reads the row T + s of the training column" begin
        for k in (1, 3), strat in (Recursive(), Direct(3))
            f = TP.LagOfX(:x, k)
            name = only(M.outputnames(f))
            col = Float64.(trained(f)[name][(T + 1):(T + 3)])
            h = strat isa Recursive ? k : 3
            fit1 = fit(echo(name; feats=[Lag(1), f], strat), pre)
            served = forecast(fit1, h).y_hat
            # Direct serves the origin's row (T + 1) at every horizon.
            @test served == (strat isa Recursive ? col[1:h] : fill(col[1], h))
            @test served == [pre.x[T + (strat isa Recursive ? s : 1) - k] for s in 1:h]
        end
        @testset "Recursive past its lag throws a BoundsError" begin
            feats = [Lag(1), TP.LagOfX(:x, 3)]
            f = fit(echo(:x_back_3; feats), pre)
            @test_throws BoundsError forecast(f, 4)
            @test_throws BoundsError backtest(
                spec(TestModels.MeanModel(); feats), single(100); horizon=4, initial=60,
                step=5)
            fc = spec(TestModels.MeanModel(); feats, intervals=SplitConformal(holdout=30))
            @test_throws BoundsError fit(fc, single(70))
        end
    end

    @testset "p[end] reads the origin at every Recursive step: the trap" begin
        col = Float64.(trained(TP.EndOfX())[:x_end][(T + 1):(T + 3)])
        @test col == full.x[T:(T + 2)]
        for strat in (Recursive(), Direct(3))
            fe = fit(echo(:x_end; feats=[Lag(1), TP.EndOfX()], strat), pre)
            served = forecast(fe, 3).y_hat
            @test served == fill(pre.x[T], 3)
            if strat isa Direct
                @test served == fill(col[1], 3)
            else
                # Training read x_{i-1} at row T + s, serving reads x_T.
                @test served[1] == col[1]
                @test served[2:3] != col[2:3]
            end
        end
    end

    @testset "leakage: rows up to a cut never see the covariate after it" begin
        for k in (1, 3, 7)
            f = TP.LagOfX(:x, k)
            name = only(M.outputnames(f))
            base = trained(f)[name]
            for cut in (k + 2):(T - 2), bad in (1e6, -1e6, NaN)
                x2 = copy(full.x)
                x2[(cut + 1):end] .= bad
                c2 = trained(f, merge(full, (x=x2,)))[name]
                @test isequal(c2[1:(cut + 1)], base[1:(cut + 1)])
            end
            # A feature that peeks is caught by the same rewrite.
            leaky = PastProbes.LeakyLag(:x, k)
            lbase = trained(leaky)[:leaky_lag]
            x2 = copy(full.x)
            x2[(T + 1):end] .= 1e6
            l2 = trained(leaky, merge(full, (x=x2,)))[:leaky_lag]
            @test !isequal(l2[1:(T + 1)], lbase[1:(T + 1)])
        end
        # Forecasting reads only the stored history.
        f = fit(echo(:x_back_2; feats=[Lag(1), TP.LagOfX(:x, 2)], strat=Direct(2)), pre)
        @test only(f.series).past[:x] == pre.x
        @test forecast(f, 2).y_hat == fill(pre.x[T - 1], 2)
    end

    @testset "errors name the feature, the value and the fix" begin
        for bad in (:x, (:x,), ["x"], Any[:x])
            f = TP.Declares(bad)
            expected = "pastcolumns(f) for $(typeof(f)) must return a Vector{Symbol}, " *
                       "got $(repr(bad)). Define MachineLearningForecast.pastcolumns(f::" *
                       "Declares) = [:price], the names of the user columns the " *
                       "feature reads."
            @test msg(() -> FeatureSet(Lag(1), f)) == expected
            @test_throws ArgumentError FeatureSet(Lag(1), f)
            # A feature used without a FeatureSet is checked as well.
            @test msg(() -> columns(f, pre.y, pre.ds, pre)) == expected
        end
        @test M.pastcolumns(TP.Declares(Symbol[])) == Symbol[]
        @test FeatureSet(Lag(1), TP.Declares([:x, :x])) isa FeatureSet

        f = TP.AtTargetPast()
        @test msg(() -> FeatureSet(Lag(1), f)) ==
              "feature $f reads covariate histories (pastcolumns = [:x]) but its anchor " *
              "is AtTarget. An AtTarget feature is served the history fixed at the " *
              "forecast origin while training gives it the history before the target " *
              "row, so its training and forecast values differ (a train/serve " *
              "mismatch). Define MachineLearningForecast.anchor(f::AtTargetPast) = " *
              "MachineLearningForecast.AtOrigin() and read the history as " *
              "p[length(ctx.y) + 1 - k]. If it also reads ctx.t, split it into a " *
              "TimeFeature and a history feature."
        @test_throws ArgumentError FeatureSet(f)
        @test_throws ArgumentError spec(TestModels.MeanModel(); feats=[Lag(1), f])
        # An AtTarget feature that reads no history stays valid.
        @test FeatureSet(Lag(1), Calendar(:dayofweek)) isa FeatureSet
        @test FeatureSet(Lag(1), TP.LagOfX(:x, 2)) isa FeatureSet

        m = msg(() -> FeatureSet(Lag(1), TP.NoAnchorPast()))
        @test occursin("NoAnchorPast has no anchor", m)
        @test occursin("define MachineLearningForecast.anchor(f::NoAnchorPast)", m)

        feats = [Lag(1), TP.LagOfX(:x, 2)]
        for strat in (Recursive(), Direct(2))
            m = msg(() -> fit(spec(TestModels.MeanModel(); feats, strat),
                              single(T; x=false)))
            @test occursin("LagOfX(:x, 2) reads the history of column :x, which is not " *
                           "present in the data. Available columns: ds, y. Add column " *
                           ":x to the data (with_history needs it too), or remove the " *
                           "feature.", m)
            fitted = fit(spec(TestModels.MeanModel(); feats, strat), pre)
            m = msg(() -> with_history(fitted, single(T + 2; x=false)))
            @test occursin("LagOfX(:x, 2) reads the history of column :x, which is not " *
                           "present in the data.", m)
        end
        xm = Union{Missing,Float64}[pre.x...]; xm[7] = missing
        m = msg(() -> fit(spec(TestModels.MeanModel(); feats), merge(pre, (x=xm,))))
        @test occursin("has a missing value at time $(day(7))", m)
        @test occursin("LagOfX(:x, 2)", m)
        xi = copy(pre.x); xi[9] = Inf
        @test_throws "has the infinite value Inf at time $(day(9))" fit(
            spec(TestModels.MeanModel(); feats), merge(pre, (x=xi,)))
        xn = copy(pre.x); xn[9] = NaN
        @test fit(spec(TestModels.MeanModel(); feats), merge(pre, (x=xn,))) isa
              M.FittedForecaster
    end

    @testset "two models, single and panel, both strategies" begin
        n = 120
        function series(seed, len)
            r = StableRNG(seed)
            xs = randn(r, len)
            ys = [i > 3 ? 3 * xs[i - 3] + 0.05 * randn(r) : 0.0 for i in 1:len]
            return xs, ys
        end
        xs, ys = series(5, n)
        solo = (ds=[day(k) for k in 1:n], y=ys, x=xs)
        # Ragged panel: three series of different lengths.
        lens = (n, n - 17, n - 31)
        ids, ds, y, x = String[], Date[], Float64[], Float64[]
        for (j, len) in enumerate(lens)
            xj, yj = series(100j, len)
            append!(ids, fill(string(j), len))
            append!(ds, [day(k) for k in 1:len])
            append!(y, yj)
            append!(x, xj)
        end
        pan = (unique_id=ids, ds=ds, y=y, x=x)
        learners = (() -> DecisionTreeRegressor(max_depth=6, rng=StableRNG(1)),
                    () -> EvoTreeRegressor(nrounds=40, eta=0.3))
        for make in learners, strat in (Recursive(), Direct(3)), panel in (false, true)
            id = panel ? :unique_id : nothing
            d = panel ? pan : solo
            own = strat isa Direct ? [TP.LagOfX(:x, k) for k in 1:3] : [TP.LagOfX(:x, 3)]
            built = strat isa Direct ? ExogenousLag.(:x, 1:3) : [ExogenousLag(:x, 3)]
            a = forecast(fit(spec(make(); feats=[Lag(1), own...], strat, id), d), 3)
            b = forecast(fit(spec(make(); feats=[Lag(1), built...], strat, id), d), 3)
            w = forecast(fit(spec(make(); feats=[Lag(1)], strat, id), d), 3)
            @test isequal(a, b)
            @test all(isfinite, a.y_hat) && a.y_hat != w.y_hat
            @test length(a.y_hat) == (panel ? 9 : 3)
        end
    end
end
