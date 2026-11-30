@testset "max_rows" begin
    C = MachineLearningForecast
    TM = TestModels
    Spy, Keep = TM.WeightSpy, TM.KeepTrain
    day(k) = Date(2022, 1, 1) + Day(k - 1)
    quiet(f) = Logging.with_logger(f, Logging.NullLogger())
    # y = base + t; wt = 5 + y; tt = t.
    function sdata(n; base=0.0)
        ts = Float64.(1:n)
        y = base .+ ts
        return (ds=day.(1:n), y=y, wt=5 .+ y, tt=ts)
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
    tail(x, k) = x[(end - k + 1):end]
    fix = "Pass the number of last training rows to keep, e.g. max_rows=365, or " *
          "nothing for no cap."

    @testset "the Forecaster checks max_rows" begin
        for bad in (0, -3)
            @test_throws ArgumentError mk(Keep(); max_rows=bad)
            @test_throws "max_rows must be a whole number ≥ 1 or nothing, got $bad. " *
                         fix mk(Keep(); max_rows=bad)
        end
        for bad in (2.5, 1.0, "5", missing, :a, 1 + 2im)
            @test_throws ArgumentError mk(Keep(); max_rows=bad)
            @test_throws "max_rows must be a whole number, got $(repr(bad)). $fix" mk(
                Keep(); max_rows=bad)
        end
        @test_throws "max_rows must be a whole number, not the Bool true. $fix" mk(
            Keep(); max_rows=true)
        @test mk(Keep()).max_rows === nothing
        @test mk(Keep(); max_rows=nothing).max_rows === nothing
        @test mk(Keep(); max_rows=1).max_rows === 1
        @test mk(Keep(); max_rows=Int32(7)).max_rows === 7
        @test fieldnames(Forecaster)[end] === :max_rows
        @test :max_rows in C.TUNABLE_FIELDS
        @test !occursin("max_rows", sprint(show, mk(Keep())))
        @test occursin(", max_rows=30)", sprint(show, mk(Keep(); max_rows=30)))
        @test occursin(", weights=Recency(5.0), max_rows=30)",
                       sprint(show, mk(Spy(); weights=Recency(5), max_rows=30)))
        fc = mk(Keep(); max_rows=10)
        @test C.reconstruct(fc).max_rows === 10
        @test C.reconstruct(fc; max_rows=20).max_rows === 20
        @test C.reconstruct(fc; max_rows=nothing).max_rows === nothing
        @test C.reconstruct(mk(Keep()); max_rows=5).max_rows === 5
        @test_throws "max_rows must be a whole number ≥ 1 or nothing, got 0." (
            C.reconstruct(fc; max_rows=0))
        # A model without weights still takes a cap.
        @test mk(TM.MeanModel(); max_rows=3).max_rows === 3
        @test mk(DecisionTreeRegressor(max_depth=2, rng=StableRNG(1));
                 max_rows=3).max_rows === 3
    end

    @testset "_pairs keeps the last n pairs" begin
        pairs_of = C._pairs
        rng = StableRNG(7)
        function brute(lens, i, cap)
            bf, bt, bc, o = Int[], Int[], Int[], 0
            for n in lens
                k = max(n - i + 1, 0)
                js = cap === nothing ? (1:k) : (max(1, k - cap + 1):k)
                for j in js
                    push!(bf, o + j)
                    push!(bt, o + j + i - 1)
                end
                push!(bc, length(js))
                o += n
            end
            return bf, bt, bc
        end
        for cap in (nothing, 1, 3, 20), n in 1:12, i in 1:5
            fc = mk(TM.LinAR(1.0, 0.0); max_rows=cap)
            lens = [n]
            from, to, counts = pairs_of(fc, lens, i)
            bf, bt, bc = brute(lens, i, cap)
            if i == 1 && (cap === nothing || cap >= n)
                @test from === nothing && to === nothing && counts === lens
            else
                @test collect(from) == bf && collect(to) == bt && counts == bc
            end
            @test lens == [n]
        end
        for cap in (nothing, 1, 4, 9, 30), trial in 1:25, i in 1:5
            fc = mk(TM.LinAR(1.0, 0.0); id=:unique_id, max_rows=cap)
            lens = rand(rng, 1:12, rand(rng, 1:5))
            keep = copy(lens)
            from, to, counts = pairs_of(fc, lens, i)
            bf, bt, bc = brute(lens, i, cap)
            if i == 1 && (cap === nothing || cap >= maximum(lens))
                @test from === nothing && to === nothing && counts === lens
            else
                @test from == bf && to == bt && counts == bc
            end
            @test lens == keep
        end
        # Recursive gathers at i == 1 under a cap, with any anchor.
        fs = FeatureSet(Lag(1), Calendar(:month, :year))
        @test C._anchors(Recursive(), fs) == fill(C.AtTarget(), 3)
        @test C._anchors(Direct(2), fs) == C.anchors(fs)
    end

    @testset "the default trains on every row" begin
        for (id, d) in ((nothing, sdata(40)), (:unique_id, pdata(40, 25, 12))),
            strat in (Recursive(), Direct(3))
            a = res(mk(Keep(); id, strategy=strat), d)
            b = res(mk(Keep(); id, strategy=strat, max_rows=nothing), d)
            @test a == b
            @test sum(length(r.y) for r in a) > 0
            # A cap that bites nothing is the default too.
            c = res(mk(Keep(); id, strategy=strat, max_rows=1000), d)
            @test a == c
        end
        TM.clear_weight_log!()
        res(mk(Spy(); max_rows=nothing), sdata(40))
        @test length(only(wlog()).y) == 39
    end

    @testset "Recursive trains on the last n rows" begin
        d = sdata(40)
        full = only(res(mk(Keep()), d))
        @test full.y == collect(2.0:40.0)
        for n in (1, 2, 10, 38, 39, 40, 100)
            r = only(res(mk(Keep(); max_rows=n), d))
            k = min(n, 39)
            @test r.y == collect(Float64, (41 - k):40)
            @test r.y == tail(full.y, k) && r.X.y_lag_1 == tail(full.X.y_lag_1, k)
            @test r.X.y_lag_1 == r.y .- 1
        end
        # n at the frame length is the uncapped fit.
        @test only(res(mk(Keep(); max_rows=39), d)) == full
        # One row.
        one = only(res(mk(Keep(); max_rows=1), d))
        @test one.y == [40.0] && one.X.y_lag_1 == [39.0]
        # Through a model: the mean of the kept targets.
        f = quiet(() -> fit(mk(TM.MeanModel(); max_rows=10), d))
        @test forecast(f, 1).y_hat == [35.5]
        # A window wider than n still sees the whole history.
        wide = mk(Keep(); features=FeatureSet(RollingMean(5)), max_rows=3)
        r = only(res(wide, d))
        @test r.y == [38.0, 39.0, 40.0] && r.X[1] == [35.0, 36.0, 37.0]
    end

    @testset "Direct: every step trains on the last n target rows" begin
        d = sdata(40)
        for n in (1, 10, 36, 38, 39, 100), (i, r) in enumerate(res(
            mk(Keep(); strategy=Direct(3), max_rows=n), d))
            k = min(n, 40 - i)
            @test length(r.y) == k
            @test r.y == collect(Float64, (41 - k):40)
            @test r.X.y_lag_1 == r.y .- i
        end
        # A step model with fewer pairs than n uses all of them.
        rs = res(mk(Keep(); strategy=Direct(3), max_rows=38), d)
        @test length.(getfield.(rs, :y)) == [38, 38, 37]
        full = res(mk(Keep(); strategy=Direct(3)), d)
        @test rs[3] == full[3]
        fs = FeatureSet(Lag(1), Lag(2), Calendar(:dayofweek), Exogenous(:tt))
        uncapped = res(mk(Keep(); strategy=Direct(3), features=fs), d)
        for n in (5, 20), (a, b) in zip(
            res(mk(Keep(); strategy=Direct(3), features=fs, max_rows=n), d), uncapped)
            @test a.y == tail(b.y, n)
            for c in eachindex(a.X)
                @test a.X[c] == tail(b.X[c], n)
            end
        end
    end

    @testset "Direct keeps time and exogenous columns on the target row" begin
        n = 60
        dd = (ds=collect(Date(2022, 1, 1):Day(1):Date(2022, 1, 1) + Day(n - 1)),
              y=Float64.(1:n) .+ 1000, promo=Float64.(1:n))
        fc = mk(TM.PairLookup(:promo); features=FeatureSet(Lag(1), Exogenous(:promo)),
                strategy=Direct(4), max_rows=10)
        f = fit(fc, dd)
        # Only targets in rows 51 to 60 were trained; 3 was not.
        future = (ds=dd.ds[end] .+ Day.(1:4), promo=[55.0, 60.0, 3.0, 52.0])
        got = forecast(f, 4; future).y_hat
        @test got[1] == 1055.0 && got[2] == 1060.0 && isnan(got[3]) && got[4] == 1052.0
        # Calendar keys recur and hide a shift; the shape shows it.
        for (i, r) in enumerate(res(mk(Keep(); strategy=Direct(4),
                                       features=FeatureSet(Lag(1), Exogenous(:promo)),
                                       max_rows=10), dd))
            @test r.X.promo == r.y .- 1000 && r.X.y_lag_1 == r.y .- i
        end
    end

    @testset "a feature without an anchor fits under Recursive with a cap" begin
        P = AnchorProbes
        fc = mk(Keep(); features=FeatureSet(P.NoAnchor()), max_rows=5)
        r = only(res(fc, sdata(40)))
        @test r.y == collect(36.0:40.0) && r.X.ylast == collect(35.0:39.0)
        @test_throws "NoAnchor has no anchor" fit(
            mk(Keep(); features=FeatureSet(P.NoAnchor()), strategy=Direct(2),
               max_rows=5), sdata(40))
    end

    @testset "a panel caps each series on its own" begin
        d = pdata(60, 35, 12)
        r = only(res(mk(Keep(); id=:unique_id, max_rows=30), d))
        g = group(r.y)
        @test [count(==(k), g) for k in 0:2] == [30, 30, 11]
        for (k, len, c) in ((0, 60, 30), (1, 35, 30), (2, 12, 11))
            @test r.y[g .== k] == 1000.0k .+ collect(Float64, (len - c + 1):len)
            @test r.X.y_lag_1[g .== k] == r.y[g .== k] .- 1
        end
        # Direct(3) with a series that has fewer rows than the step.
        d = pdata(60, 35, 3)
        for (i, r) in enumerate(res(mk(Keep(); id=:unique_id, strategy=Direct(3),
                                        max_rows=30), d))
            g = group(r.y)
            cs = [30, 30, max(2 - i + 1, 0)]
            @test [count(==(k), g) for k in 0:2] == cs
            for (k, len) in ((0, 60), (1, 35), (2, 3))
                cs[k + 1] == 0 && continue
                @test r.y[g .== k] == 1000.0k .+ collect(Float64, (len - cs[k + 1] + 1):len)
                @test r.X.y_lag_1[g .== k] == r.y[g .== k] .- i
            end
        end
        # n at the longest series' frame length is the uncapped fit.
        full = res(mk(Keep(); id=:unique_id), pdata(60, 35, 12))
        @test res(mk(Keep(); id=:unique_id, max_rows=59), pdata(60, 35, 12)) == full
    end

    @testset "the transform state and the origin see the whole history" begin
        d = sdata(60)
        for tr in (LastScale(3), MeanScale())
            a = quiet(() -> fit(mk(Keep(); transform=tr), d))
            b = quiet(() -> fit(mk(Keep(); transform=tr, max_rows=10), d))
            for fld in (:transform_state, :z_history, :y_history, :n_train, :t_start,
                        :t_last)
                @test getproperty(b, fld) == getproperty(a, fld)
            end
            @test b.origin == a.origin && b.series[1].step0 == a.series[1].step0 == 0
            @test b.n_train == 60 && length(b.models[1].fitresult.y) == 10
            @test b.models[1].fitresult.y == tail(a.models[1].fitresult.y, 10)
        end
        # A hand fit on the cut data has other state, by design.
        a = quiet(() -> fit(mk(Keep(); transform=MeanScale()), d))
        s = quiet(() -> fit(mk(Keep(); transform=MeanScale()), C.row_subset(d, 51:60)))
        @test s.transform_state != a.transform_state && s.n_train == 10
        # The Fourier phase of the kept rows is the uncapped one.
        fs = FeatureSet(Lag(1), Fourier(7, 2))
        a = quiet(() -> fit(mk(Keep(); features=fs), d))
        b = quiet(() -> fit(mk(Keep(); features=fs, max_rows=10), d))
        @test b.origin == a.origin && b.series[1].step0 == 0
        for c in eachindex(a.models[1].fitresult.X)
            @test b.models[1].fitresult.X[c] == tail(a.models[1].fitresult.X[c], 10)
        end
    end

    # A wavy series for the real learners.
    wave(n; level, seed) = level .+ 0.2 .* (1:n) .+ 3 .* sin.(2π .* (1:n) ./ 7) .+
                           randn(StableRNG(seed), n)
    wdata(n; level=50.0, seed=1) = (ds=day.(1:n), y=wave(n; level, seed))
    function wpanel(lens...)
        ids = reduce(vcat, [fill("s$i", n) for (i, n) in enumerate(lens)])
        y = reduce(vcat, [wave(n; level=20.0 * i, seed=i) for (i, n) in enumerate(lens)])
        ds = reduce(vcat, [day.(1:n) for n in lens])
        return (unique_id=ids, ds=ds, y=y)
    end
    evo() = EvoTreeRegressor(nrounds=5, seed=1)
    dtree() = DecisionTreeRegressor(max_depth=3, rng=StableRNG(1))
    feats() = FeatureSet(Lag(1), Lag(2), RollingMean(3), Calendar(:dayofweek))

    @testset "a capped fit is a fit on the last rows" begin
        N, n = 120, 40
        d = wdata(N)
        mh = C.minhistory(feats())
        for mk_model in (TM.MeanModel, dtree, evo)
            fc = mk(mk_model(); features=feats())
            cap = mk(mk_model(); features=feats(), max_rows=n)
            a = quiet(() -> fit(cap, d))
            b = quiet(() -> fit(fc, C.row_subset(d, (N - n - mh + 1):N)))
            @test forecast(a, 5) == forecast(b, 5)
            # The strategy is the dispatch, not a flag.
            fd = mk(mk_model(); features=feats(), strategy=Direct(3))
            capd = mk(mk_model(); features=feats(), strategy=Direct(3), max_rows=n)
            ad = quiet(() -> fit(capd, d))
            for i in 1:3
                bi = quiet(() -> fit(fd, C.row_subset(d, (N - n - mh - i + 2):N)))
                @test forecast(ad, 3).y_hat[i] == forecast(bi, 3).y_hat[i]
            end
        end
        # The same oracle on KeepTrain's fitresults, step by step.
        fd = mk(Keep(); features=feats(), strategy=Direct(3))
        capd = mk(Keep(); features=feats(), strategy=Direct(3), max_rows=n)
        for (i, r) in enumerate(res(capd, d))
            @test r == res(fd, C.row_subset(d, (N - n - mh - i + 2):N))[i]
        end
        # A panel: every series cut to its own last rows.
        lens = (100, 70, 25)
        pd = wpanel(lens...)
        cut = [(s, C.row_subset(pd, findall(==("s$s"), pd.unique_id))) for s in 1:3]
        pieces = [C.row_subset(p, (max(len - n - mh, 0) + 1):len)
                  for ((_, p), len) in zip(cut, lens)]
        sliced = map(k -> reduce(vcat, [getfield(p, k) for p in pieces]), keys(pd))
        sliced = NamedTuple{keys(pd)}(sliced)
        for mk_model in (TM.MeanModel, dtree, evo)
            a = quiet(() -> fit(mk(mk_model(); id=:unique_id, features=feats(),
                                   max_rows=n), pd))
            b = quiet(() -> fit(mk(mk_model(); id=:unique_id, features=feats()), sliced))
            @test forecast(a, 3) == forecast(b, 3)
        end
    end

    @testset "with weights" begin
        h, n, T = 10, 12, 40
        d = sdata(T)
        # The age counts from the last row, whatever the cap.
        full = only(res(mk(Spy(); weights=Recency(h)), d))
        capd = only(res(mk(Spy(); weights=Recency(h), max_rows=n), d))
        @test capd.y == collect(Float64, (T - n + 1):T)
        @test isapprox(mean(capd.w), 1; rtol=1e-12) && capd.w[end] == maximum(capd.w)
        @test ratio(capd.w, capd.y, h)
        @test isapprox(capd.w ./ capd.w[end], tail(full.w, n) ./ full.w[end]; rtol=1e-12)
        for (i, r) in enumerate(res(mk(Spy(); weights=Recency(h), strategy=Direct(3),
                                       max_rows=n), d))
            @test r.y == collect(Float64, (T - n + 1):T) && ratio(r.w, r.y, h)
            @test isapprox(mean(r.w), 1; rtol=1e-12)
        end
        # EqualPerSeries: the weight is N / (S n) after the cap.
        eqs(strat, lens, cap) = res(mk(Spy(); id=:unique_id, strategy=strat,
                                       weights=EqualPerSeries(), max_rows=cap),
                                    pdata(lens...))
        for strat in (Recursive(), Direct(3)), r in eqs(strat, (60, 45, 40), 30)
            @test r.w == ones(length(r.y)) && length(r.y) == 90
        end
        for (strat, lens) in ((Recursive(), (60, 35, 12)), (Direct(3), (60, 35, 12)),
                              (Direct(3), (60, 35, 3)))
            for (i, r) in enumerate(eqs(strat, lens, 30))
                shift = strat isa Direct ? i : 1
                counts = [min(30, max(len - 1 - shift + 1, 0)) for len in lens]
                N, S = sum(counts), count(>(0), counts)
                g = group(r.y)
                @test [count(==(k), g) for k in 0:2] == counts
                sums = [sum(r.w[g .== k]) for k in 0:2 if counts[k + 1] > 0]
                @test all(s -> isapprox(s, sums[1]; rtol=1e-12), sums)
                @test isapprox(mean(r.w), 1; rtol=1e-12)
                for k in 0:2
                    counts[k + 1] == 0 && continue
                    @test all(r.w[g .== k] .== N / (S * counts[k + 1]))
                end
            end
        end
        # ColumnWeights is checked on every frame row, kept or not.
        cw(; kw...) = mk(Spy(); weights=ColumnWeights(:wt), kw...)
        wv = copy(d.wt)
        wv[5] = NaN
        @test_throws "ColumnWeights(:wt): the weight at row 5 (time $(day(5))) is NaN" fit(
            cw(; max_rows=10), merge(d, (wt=wv,)))
        # Zero weights in the rows the cap drops are fine.
        wv = copy(d.wt)
        wv[1:30] .= 0
        r = only(res(cw(; max_rows=10), merge(d, (wt=wv,))))
        @test r.y == collect(31.0:40.0) && r.w == r.y .+ 5
        # All zero in the kept rows names the cap and the fix.
        wv = copy(d.wt)
        wv[31:40] .= 0
        base = "ColumnWeights(:wt): the weights of the rows "
        @test_throws base * "the model trains on are all zero, so it has nothing to " *
                           "learn from. Give some of those rows a positive weight, " *
                           "raise max_rows (now 5), or use another weight spec." fit(
            cw(; max_rows=5), merge(d, (wt=wv,)))
        @test_throws base * "the step-1 model trains on are all zero, so it has " *
                           "nothing to learn from. Give some of those rows a positive " *
                           "weight, raise max_rows (now 5), or use another weight " *
                           "spec." fit(cw(; strategy=Direct(3), max_rows=5),
                                       merge(d, (wt=wv,)))
        # A bigger cap cannot help when the whole column is zero.
        @test_throws r"positive weight, or use another weight spec\.$" fit(
            cw(; max_rows=5), merge(d, (wt=zeros(40),)))
        err = try
            fit(cw(; max_rows=5), merge(d, (wt=zeros(40),)))
        catch e
            e
        end
        @test err isa ArgumentError && !occursin("max_rows", err.msg)
        # The text without a cap is the one without the cap.
        @test_throws "Give some of those rows a positive weight, or use another weight " *
                     "spec." fit(cw(), merge(d, (wt=zeros(40),)))
        wv = copy(d.wt)
        wv[36:40] .= 0
        @test length(only(res(cw(; max_rows=10), merge(d, (wt=wv,)))).y) == 10
        for strat in (Recursive(), Direct(3))
            fc = mk(Spy(); id=:unique_id, strategy=strat, weights=ColumnWeights(:wt),
                    features=FeatureSet(Lag(1), Exogenous(:wt)), max_rows=20)
            for (i, r) in enumerate(res(fc, pdata(60, 12, 3)))
                shift = strat isa Direct ? i : 1
                @test !isempty(r.y)
                @test r.w .- 5 == r.y && r.X.wt == r.w
                @test r.y == r.X.y_lag_1 .+ shift
                @test length(r.y) ==
                      sum(min(20, max(len - 1 - shift + 1, 0)) for len in (60, 12, 3))
            end
        end
    end

    @testset "backtest and tune refit with the cap per fold" begin
        n, h = 12, 10
        TM.clear_weight_log!()
        backtest(mk(Spy(); max_rows=n), sdata(60); horizon=h, initial=30, metrics=(mae,))
        log = wlog()
        @test length(log) == 3
        for (e, o) in zip(log, 30:10:50)
            @test e.y == collect(Float64, (o - n + 1):o)
        end
        TM.clear_weight_log!()
        pfc = mk(Spy(); id=:unique_id, max_rows=n)
        backtest(pfc, pdata(60, 50, 40); horizon=h, initial=30, metrics=(mae,))
        log = wlog()
        @test length(log) == 3
        for (e, o) in zip(log, 30:10:50)
            g = group(e.y)
            for (k, len) in enumerate((60, 50, 40))
                c = min(o, len)
                want = 1000.0 * (k - 1) .+ collect(Float64, (c - n + 1):c)
                @test e.y[g .== k - 1] == want
            end
        end
        TM.clear_weight_log!()
        backtest(pfc, pdata(60, 50, 40); horizon=h, windows=2, step=h, metrics=(mae,))
        log = wlog()
        @test length(log) == 2
        for (f, e) in enumerate(log)
            g = group(e.y)
            for (k, len) in enumerate((60, 50, 40))
                c = len - h - h * (2 - f)
                want = 1000.0 * (k - 1) .+ collect(Float64, (c - n + 1):c)
                @test e.y[g .== k - 1] == want
            end
        end
        # The first training target moves with the origin.
        @test [e.y[1] for e in log] == [29.0, 39.0]
        # tune over the cap, with two models.
        df = wdata(120)
        for mdl in (TM.MeanModel(), evo())
            base = mk(mdl; features=feats())
            r = tune(base, df; grid=(max_rows=[nothing, 40, 80],), horizon=14, initial=90)
            @test r.table.max_rows == [nothing, 40, 80]
            @test all(ismissing, r.table.error) && all(isfinite, r.table.mean_score)
            @test length(unique(r.table.mean_score)) == 3
            @test r.best.max_rows in (nothing, 40, 80)
        end
        r = tune(mk(Spy(); features=feats(), weights=Recency(20)), df;
                 grid=(max_rows=[30, 60], weights=[EqualWeights(), Recency(20)]),
                 horizon=14, initial=90)
        @test length(r.table.mean_score) == 4 && all(ismissing, r.table.error)
        @test_throws "all 1 tuning candidates failed to evaluate" tune(
            mk(TM.MeanModel(); features=feats()), df; grid=(max_rows=[0],), horizon=14,
            initial=90)
        @test_throws "max_rows must be a whole number ≥ 1 or nothing, got 0." tune(
            mk(TM.MeanModel(); features=feats()), df; grid=(max_rows=[0],), horizon=14,
            initial=90)
    end

    @testset "SplitConformal caps the head model" begin
        d = sdata(60)
        TM.clear_weight_log!()
        fit(mk(Spy(); intervals=SplitConformal(holdout=10), max_rows=20), d)
        e = only(wlog())
        @test e.y == collect(31.0:50.0)
        # The calibration triangle keeps its shape.
        w = wdata(100)
        a = fit(mk(Spy(); features=feats(), intervals=SplitConformal(holdout=20)), w)
        b = fit(mk(Spy(); features=feats(), intervals=SplitConformal(holdout=20),
                   max_rows=15), w)
        @test size.(getfield(a, :calibration)) == size.(getfield(b, :calibration))
        @test length(forecast(b, 5).y_hat) == 5
        # The cap is not a weight, so a model without them works.
        c = fit(mk(TM.MeanModel(); features=feats(), intervals=SplitConformal(holdout=20),
                   max_rows=15), w)
        @test size.(getfield(c, :calibration)) == size.(getfield(a, :calibration))
    end

    @testset "SeasonalNaive and ConformalSeasonalPool ignore the cap" begin
        d = sdata(80)
        snf(; kw...) = Forecaster(SeasonalNaive(12); features=FeatureSet(Lag(12)),
                                  freq=Day(1), kw...)
        @test forecast(fit(snf(max_rows=5), d), 12) == forecast(fit(snf(), d), 12)
        pd = pdata(80, 60)
        @test forecast(fit(snf(max_rows=5, id=:unique_id), pd), 12) ==
              forecast(fit(snf(id=:unique_id), pd), 12)
        @test ConformalSeasonalPool(12; freq=Day(1)).max_rows === nothing
    end

    @testset "with_history shares the models of a capped fit" begin
        d = sdata(40)
        f = quiet(() -> fit(mk(Keep(); max_rows=10), d))
        g = with_history(f, C.row_subset(d, 1:30))
        @test getfield(g, :models) === getfield(f, :models)
        @test f.n_train == 40 && g.n_train == 30
        @test length(g.models[1].fitresult.y) == 10
        @test forecast(g, 2).ds == day.(31:32)
    end

    @testset "nothing is mutated" begin
        d = sdata(40)
        pd = pdata(40, 30, 5)
        for model in (Keep(), dtree(), evo())
            proto = deepcopy(model)
            for (id, dd) in ((nothing, d), (:unique_id, pd)),
                strat in (Recursive(), Direct(3))

                before = deepcopy(dd)
                quiet(() -> fit(mk(model; id, strategy=strat, max_rows=7), dd))
                @test isequal(dd, before) && model == proto
            end
        end
        fc = mk(Keep(); max_rows=7)
        quiet(() -> fit(fc, d))
        @test fc.max_rows === 7
    end
end
