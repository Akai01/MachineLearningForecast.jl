@testset "leakage" begin
    M = MachineLearningForecast
    n = 36
    rng = StableRNG(2027)
    t = collect(Date(2022, 1, 3):Day(1):(Date(2022, 1, 3) + Day(n - 1)))
    y = 10 .+ cumsum(randn(rng, n))
    promo = Float64.(rand(rng, 0:1, n))
    xcov = 5 .+ randn(rng, n)

    # Reads only h, so only its argument can leak.
    customs = [CustomFeature(:hist_mean, mean, 1),
               CustomFeature(:last_step, h -> h[end] - h[end - 1], 2),
               CustomFeature(:recent_max, h -> maximum(h[max(1, end - 3):end]), 1)]
    # parent(h) is the whole series in training only.
    peek(h) = (p = parent(h); length(p) > length(h) ? p[length(h) + 1] : 0.0)
    leaky = CustomFeature(:peek, peek, 0)
    # Leaks through a minimum, so only a low rewrite exposes it.
    function peekmin(h)
        w = minimum(h[max(1, end - 9):end])
        return h isa SubArray ? min(w, parent(h)[length(h) + 1]) : w
    end
    leaky_min = CustomFeature(:peekmin, peekmin, 1)
    # A one-sided rewrite hides a leak through min or max.
    junk = (1e6, -1e6)
    feats = [Lag(1), Lag(5), RollingMean(3), RollingStd(4; lag=2), RollingMin(2),
             RollingMax(3; lag=3), RollingMedian(3), RollingMedian(4; lag=2),
             RollingQuantile(5, 0.3), RollingQuantile(3, 0.9; lag=3),
             EWM(0.3), EWM(0.7; lag=3),
             Diff(2; lag=2), Diff(1; lag=1),
             Calendar(:dayofweek, :month), Fourier(7, 2), Exogenous(:promo), customs...]

    batch(f, yv) = columns(f, yv, t, (ds=t, y=yv, promo=promo))
    row(f, yv, i) = rowvalues(f, yv[1:(i - 1)], t[i], i - 1, (promo=promo[i],))

    function leaks(f, signs=junk)
        acc = batch(f, y)
        mh = M.minhistory(f)
        truncated, rewritten = Int[], Int[]
        for t0 in mh:(n - 1)
            isequal(row(f, y, t0 + 1), [c[t0 + 1] for (_, c) in acc]) ||
                push!(truncated, t0)
            changed = false
            for v in signs
                y2 = copy(y)
                y2[(t0 + 1):end] .= v
                alt = batch(f, y2)
                changed |= !all(isequal(a[1:(t0 + 1)], b[1:(t0 + 1)])
                                for ((_, a), (_, b)) in zip(acc, alt))
            end
            changed && push!(rewritten, t0)
        end
        return (; truncated, rewritten)
    end

    @testset "feature at every cut: $(repr(f))" for f in feats
        r = leaks(f)
        @test r.truncated == Int[]
        @test r.rewritten == Int[]
    end

    @testset "the feature checks catch a feature that peeks" begin
        r = leaks(leaky)
        @test r.truncated == collect(0:(n - 1))
        @test r.rewritten == collect(0:(n - 1))
        @test only(last.(batch(leaky, y))) == y
        mh = M.minhistory(leaky_min)
        r = leaks(leaky_min)
        @test r.rewritten == collect(mh:(n - 1))
    end

    mh_all = M.minhistory(FeatureSet(feats...))
    spy() = TestModels.KeepPredict(Ref(Any[]))

    function table(series, ranges; panel, withy=true)
        cols = (ds=reduce(vcat, [s.t[r] for (s, r) in zip(series, ranges)]),
                promo=reduce(vcat, [s.promo[r] for (s, r) in zip(series, ranges)]),
                x=reduce(vcat, [s.x[r] for (s, r) in zip(series, ranges)]))
        withy && (cols = merge(cols,
            (y=reduce(vcat, [s.y[r] for (s, r) in zip(series, ranges)]),)))
        panel || return cols
        ids = reduce(vcat, [fill(k, length(r)) for (k, r) in enumerate(ranges)])
        return merge((id=ids,), cols)
    end

    forecaster(model, fs, strat, panel) = Forecaster(model; features=fs, strategy=strat,
        freq=Day(1), id=panel ? :id : nothing)

    function skewed_cuts(fs, strat, series, cuts; panel)
        mh = M.minhistory(fs)
        full = fit(forecaster(TestModels.KeepTrain(), fs, strat, panel),
                   table(series, [1:length(s.y) for s in series]; panel))
        nX = [length(s.y) - mh for s in series]
        hmax = strat isa Direct ? strat.max_horizon : 1
        bad = Int[]
        for (c, cut) in enumerate(cuts)
            pre = fit(forecaster(spy(), fs, strat, panel),
                      table(series, [1:k for k in cut]; panel))
            forecast(pre, 3; future=table(series, [(k + 1):(k + 3) for k in cut];
                                          panel, withy=false))
            ok = true
            for i in 1:hmax
                X = full.models[strat isa Direct ? i : 1].fitresult.X
                call = pre.models[strat isa Direct ? i : 1].model.calls[][1]
                shift = strat isa Direct ? i - 1 : 0
                for k in eachindex(series)
                    j = sum(nX[1:(k - 1)] .- shift) + cut[k] + 1 - mh
                    ok &= all(isequal(call[name][panel ? k : 1], X[name][j])
                              for name in keys(X))
                end
            end
            ok || push!(bad, c)
        end
        return bad
    end

    function rewritten_cuts(fs, strat, series, cuts; panel, col=:y)
        mh = M.minhistory(fs)
        ranges = [1:length(s.y) for s in series]
        spec(m) = forecaster(m, fs, strat, panel)
        full = fit(spec(TestModels.KeepTrain()), table(series, ranges; panel))
        nX = [length(s.y) - mh for s in series]
        hmax = strat isa Direct ? strat.max_horizon : 1
        bad = Int[]
        for (c, cut) in enumerate(cuts)
            ok = true
            for v in junk
                alt_series = [merge(s, NamedTuple{(col,)}(
                                  ([s[col][1:k]; fill(v, length(s.y) - k)],)))
                              for (s, k) in zip(series, cut)]
                alt = fit(spec(TestModels.KeepTrain()), table(alt_series, ranges; panel))
                for i in 1:hmax
                    shift = strat isa Direct ? i - 1 : 0
                    X = full.models[strat isa Direct ? i : 1].fitresult.X
                    X2 = alt.models[strat isa Direct ? i : 1].fitresult.X
                    for k in eachindex(series)
                        o = sum(nX[1:(k - 1)] .- shift)
                        rows = (o + 1):(o + cut[k] + 1 - mh)
                        ok &= all(isequal(X[name][rows], X2[name][rows])
                                  for name in keys(X))
                    end
                end
            end
            ok || push!(bad, c)
        end
        return bad
    end

    fs_all = FeatureSet(feats...)
    single = [(t=t, y=y, promo=promo, x=xcov)]
    lens, starts, offs = (34, 31, 27), (0, 2, 5), (0, 2, -3)
    ragged = map(1:3) do k
        r = StableRNG(40 + k)
        tk = collect((Date(2022, 1, 3) + Day(starts[k])):Day(1):(Date(2022, 1, 3) +
                      Day(starts[k] + lens[k] - 1)))
        (t=tk, y=5k .+ cumsum(randn(r, lens[k])), promo=Float64.(rand(r, 0:1, lens[k])),
         x=5 .+ randn(r, lens[k]))
    end
    cuts_single = [[c] for c in (mh_all + 4):(n - 3)]
    cuts_ragged = [[c + o for o in offs] for c in (mh_all + 6):26]

    kinds = [(s, p) for s in (Recursive(), Direct(3)) for p in (false, true)]
    @testset "end to end, $(nameof(typeof(strat))), panel=$panel" for (strat, panel) in
            kinds
        series, cuts = panel ? (ragged, cuts_ragged) : (single, cuts_single)
        @test length(cuts) > 10
        @test skewed_cuts(fs_all, strat, series, cuts; panel) == Int[]
        @test rewritten_cuts(fs_all, strat, series, cuts; panel) == Int[]
    end

    @testset "the end-to-end checks catch a feature that peeks" begin
        fs = FeatureSet(Lag(1), leaky, Exogenous(:promo))
        fs_min = FeatureSet(Lag(1), leaky_min, Exogenous(:promo))
        shapes = ((single, cuts_single, false), (ragged, cuts_ragged, true))
        for strat in (Recursive(), Direct(3)), (series, cuts, panel) in shapes
            all_cuts = collect(eachindex(cuts))
            @test skewed_cuts(fs, strat, series, cuts; panel) == all_cuts
            @test rewritten_cuts(fs, strat, series, cuts; panel) == all_cuts
            @test rewritten_cuts(fs_min, strat, series, cuts; panel) == all_cuts
        end
    end

    @testset "backtest forecasts ignore the held-out and later actuals" begin
        fs = FeatureSet(Lag(1), Lag(5), RollingMean(3), Diff(1), Calendar(:dayofweek),
                        Fourier(7, 1), Exogenous(:promo), customs[1])
        data(yv) = (ds=t, y=yv, promo=promo)
        bt(m, strat, yv) = backtest(Forecaster(m; features=fs, strategy=strat,
                                               freq=Day(1)), data(yv);
                                    horizon=3, initial=20, step=5, metrics=(mae,))
        learners = (() -> EvoTreeRegressor(nrounds=5),
                    () -> DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)))
        combos = [(make, strat) for make in learners for strat in (Recursive(), Direct(3))]
        @testset "$(nameof(typeof(make()))), $strat" for (make, strat) in combos
            base = bt(make(), strat, y)
            @test unique(base.forecasts.fold) == [1, 2, 3]
            for k in 1:3
                y2 = copy(y)
                after = (20 + 5 * (k - 1) + 1):n
                y2[after] .= 1e6 .* (-1.0) .^ (1:length(after))
                alt = bt(make(), strat, y2)
                kept = base.forecasts.fold .<= k
                @test base.forecasts.y_hat[kept] == alt.forecasts.y_hat[kept]
                # The rewrite does reach the later folds that train on it.
                k < 3 && @test base.forecasts.y_hat[.!kept] != alt.forecasts.y_hat[.!kept]
            end
        end
    end

    @testset "panel backtest forecasts ignore the held-out and later actuals" begin
        fs = FeatureSet(Lag(1), Lag(5), RollingMean(3), Diff(1), Calendar(:dayofweek),
                        Fourier(7, 1), Exogenous(:promo), customs[1])
        tbl = table(ragged, [1:length(s.y) for s in ragged]; panel=true)
        bt(strat, yv) = backtest(
            Forecaster(DecisionTreeRegressor(max_depth=3, rng=StableRNG(1));
                       features=fs, strategy=strat, freq=Day(1), id=:id),
            merge(tbl, (y=yv,)); horizon=3, initial=18, step=5, metrics=(mae,))
        @testset "$strat" for strat in (Recursive(), Direct(3))
            base = bt(strat, tbl.y)
            @test unique(base.forecasts.fold) == [1, 2, 3]
            for k in 1:3
                origin = t[1] + Day(18 + 5 * (k - 1) - 1)
                later = findall(>(origin), tbl.ds)
                y2 = copy(tbl.y)
                y2[later] .= 1e6 .* (-1.0) .^ (1:length(later))
                alt = bt(strat, y2)
                kept = base.forecasts.fold .<= k
                @test base.forecasts.y_hat[kept] == alt.forecasts.y_hat[kept]
                k < 3 && @test base.forecasts.y_hat[.!kept] != alt.forecasts.y_hat[.!kept]
            end
        end
    end

    @testset "ExogenousLag reads the covariate strictly before the row" begin
        LeakyLag = PastProbes.LeakyLag
        batchx(f, xv) = columns(f, y, t, (ds=t, y=y, x=xv))
        rowx(f, xv, i) = rowvalues(f, y[1:(i - 1)], t[i], i - 1, nothing;
                                   past=(x=xv[1:(i - 1)],))

        function leaksx(f)
            acc = batchx(f, xcov)
            truncated, rewritten = Int[], Int[]
            for t0 in M.minhistory(f):(n - 1)
                isequal(rowx(f, xcov, t0 + 1), [c[t0 + 1] for (_, c) in acc]) ||
                    push!(truncated, t0)
                changed = false
                for v in junk
                    x2 = copy(xcov)
                    x2[(t0 + 1):end] .= v
                    alt = batchx(f, x2)
                    changed |= !all(isequal(a[1:(t0 + 1)], b[1:(t0 + 1)])
                                    for ((_, a), (_, b)) in zip(acc, alt))
                end
                changed && push!(rewritten, t0)
            end
            return (; truncated, rewritten)
        end

        @testset "feature at every cut: $(repr(f))" for f in
                (ExogenousLag(:x, 1), ExogenousLag(:x, 2), ExogenousLag(:x, 7))
            r = leaksx(f)
            @test r.truncated == Int[]
            @test r.rewritten == Int[]
        end

        @testset "the feature checks catch a twin that reads the current row" begin
            r = leaksx(LeakyLag(:x, 2))
            @test r.truncated == collect(2:(n - 1))
            @test r.rewritten == collect(2:(n - 1))
            @test only(last.(batchx(LeakyLag(:x, 2), xcov)))[3:end] == xcov[3:end]
        end

        fs_x = FeatureSet(Lag(1), ExogenousLag(:x, 3), ExogenousLag(:x, 5),
                          Exogenous(:promo))
        fs_leak = FeatureSet(Lag(1), LeakyLag(:x, 3), Exogenous(:promo))
        mh_x = M.minhistory(fs_x)
        cuts_x1 = [[c] for c in (mh_x + 4):(n - 3)]
        cuts_xr = [[c + o for o in offs] for c in (mh_x + 8):26]
        shapes = ((single, cuts_x1, false), (ragged, cuts_xr, true))

        @testset "end to end, $(nameof(typeof(strat))), panel=$panel" for
                (strat, panel) in kinds
            series, cuts, _ = panel ? shapes[2] : shapes[1]
            @test length(cuts) > 10
            @test skewed_cuts(fs_x, strat, series, cuts; panel) == Int[]
            @test rewritten_cuts(fs_x, strat, series, cuts; panel, col=:x) == Int[]
        end

        @testset "the end-to-end checks catch a twin that reads the current row" begin
            for strat in (Recursive(), Direct(3)), (series, cuts, panel) in shapes
                all_cuts = collect(eachindex(cuts))
                @test skewed_cuts(fs_leak, strat, series, cuts; panel) == all_cuts
                @test rewritten_cuts(fs_leak, strat, series, cuts; panel,
                                     col=:x) == all_cuts
            end
        end

        @testset "a fit on a prefix forecasts the exact lagged covariate" begin
            fs = FeatureSet(Lag(1), ExogenousLag(:x, 3))
            for strat in (Recursive(), Direct(3)), cut in 9:(n - 3)
                f = fit(Forecaster(TestModels.EchoColumn(:x_lag_3); features=fs,
                                   strategy=strat, freq=Day(1)),
                        (ds=t[1:cut], y=y[1:cut], x=xcov[1:cut]))
                want = strat isa Direct ? fill(xcov[cut - 2], 3) : xcov[(cut - 2):cut]
                @test forecast(f, 3).y_hat == want
            end
        end

        @testset "backtest ignores the covariate after the origin, single series" begin
            fs = FeatureSet(Lag(1), ExogenousLag(:x, 3), Calendar(:dayofweek))
            data(xv) = (ds=t, y=y, x=xv)
            bt(m, strat, xv) = backtest(Forecaster(m; features=fs, strategy=strat,
                                                   freq=Day(1)), data(xv);
                                        horizon=3, initial=20, step=5, metrics=(mae,))
            learners = (() -> EvoTreeRegressor(nrounds=5),
                        () -> DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)))
            combos = [(make, strat) for make in learners
                      for strat in (Recursive(), Direct(3))]
            @testset "$(nameof(typeof(make()))), $strat" for (make, strat) in combos
                base = bt(make(), strat, xcov)
                @test unique(base.forecasts.fold) == [1, 2, 3]
                for k in 1:3
                    x2 = copy(xcov)
                    after = (20 + 5 * (k - 1) + 1):n
                    x2[after] .= 1e6 .* (-1.0) .^ (1:length(after))
                    alt = bt(make(), strat, x2)
                    kept = base.forecasts.fold .<= k
                    @test base.forecasts.y_hat[kept] == alt.forecasts.y_hat[kept]
                    k < 3 && @test base.forecasts.y_hat[.!kept] !=
                                   alt.forecasts.y_hat[.!kept]
                end
            end

            @testset "the forecast is the covariate before the origin: $strat" for
                    strat in (Recursive(), Direct(3))
                echo(xv) = bt(TestModels.EchoColumn(:x_lag_3), strat, xv)
                origins = (20, 25, 30)
                want(xv) = reduce(vcat, [strat isa Direct ? fill(xv[o - 2], 3) :
                                         xv[(o - 2):o] for o in origins])
                base = echo(xcov)
                @test base.forecasts.y_hat == want(xcov)
                for (k, o) in enumerate(origins)
                    x2 = copy(xcov)
                    x2[o - 2] = 9999.0
                    alt = echo(x2).forecasts
                    @test alt.y_hat == want(x2)
                    mine = alt.fold .== k
                    @test alt.y_hat[mine] != base.forecasts.y_hat[mine]
                    @test alt.y_hat[.!mine] == base.forecasts.y_hat[.!mine]
                    # The covariate after the origin changes nothing.
                    x3 = copy(xcov)
                    x3[(o + 1):end] .= 4242.0
                    @test echo(x3).forecasts.y_hat[alt.fold .<= k] ==
                          base.forecasts.y_hat[alt.fold .<= k]
                end
            end
        end

        @testset "backtest ignores the covariate after the origin, panel" begin
            fs = FeatureSet(Lag(1), ExogenousLag(:x, 3), Calendar(:dayofweek))
            tbl = table(ragged, [1:length(s.y) for s in ragged]; panel=true)
            bt(m, strat, xv) = backtest(
                Forecaster(m; features=fs, strategy=strat, freq=Day(1), id=:id),
                merge(tbl, (x=xv,)); horizon=3, initial=18, step=5, metrics=(mae,))
            learners = (() -> EvoTreeRegressor(nrounds=5),
                        () -> DecisionTreeRegressor(max_depth=3, rng=StableRNG(1)))
            combos = [(make, strat) for make in learners
                      for strat in (Recursive(), Direct(3))]
            @testset "$(nameof(typeof(make()))), $strat" for (make, strat) in combos
                base = bt(make(), strat, tbl.x)
                @test unique(base.forecasts.fold) == [1, 2, 3]
                for k in 1:3
                    origin = t[1] + Day(18 + 5 * (k - 1) - 1)
                    later = findall(>(origin), tbl.ds)
                    x2 = copy(tbl.x)
                    x2[later] .= 1e6 .* (-1.0) .^ (1:length(later))
                    alt = bt(make(), strat, x2)
                    kept = base.forecasts.fold .<= k
                    @test base.forecasts.y_hat[kept] == alt.forecasts.y_hat[kept]
                    k < 3 && @test base.forecasts.y_hat[.!kept] !=
                                   alt.forecasts.y_hat[.!kept]
                end
            end

            @testset "the forecast is the covariate before the origin" begin
                echo(xv) = bt(TestModels.EchoColumn(:x_lag_3), Direct(3), xv).forecasts
                base = echo(tbl.x)
                for k in 1:3
                    origin = t[1] + Day(18 + 5 * (k - 1) - 1)
                    x2 = copy(tbl.x)
                    x2[findall(==(origin - Day(2)), tbl.ds)] .= 7777.0
                    alt = echo(x2)
                    mine = alt.fold .== k
                    @test all(==(7777.0), alt.y_hat[mine])
                    @test base.y_hat[mine] != alt.y_hat[mine]
                    x3 = copy(tbl.x)
                    x3[findall(>(origin), tbl.ds)] .= 4242.0
                    @test echo(x3).y_hat[alt.fold .<= k] == base.y_hat[alt.fold .<= k]
                end
            end
        end
    end

    @testset "StaticCovariate reads only the covariate before the row" begin
        f = StaticCovariate(:x)
        cst = fill(4.0, n)
        col = only(last.(columns(f, y, t, (ds=t, y=y, x=cst))))
        @testset "each training value is a function of the earlier rows" begin
            for i in 2:n
                row = rowvalues(f, y[1:(i - 1)], t[i], i - 1, nothing;
                                past=(x=cst[1:(i - 1)],))
                @test row == [col[i]]
            end
            @test ismissing(col[1])
        end

        @testset "a rewrite after any cut is refused, never absorbed" begin
            for t0 in 1:(n - 1), v in junk
                x2 = copy(cst)
                x2[(t0 + 1):end] .= v
                @test_throws "is not constant" columns(f, y, t, (ds=t, y=y, x=x2))
            end
        end

        fs = FeatureSet(Lag(1), StaticCovariate(:x), Exogenous(:promo))
        mh = M.minhistory(fs)
        const1 = [(t=t, y=y, promo=promo, x=cst)]
        constr = [merge(s, (x=fill(2.0k, length(s.y)),)) for (k, s) in enumerate(ragged)]
        shapes = ((const1, [[c] for c in (mh + 4):(n - 3)], false),
                  (constr, [[c + o for o in offs] for c in (mh + 6):26], true))
        @testset "end to end, $(nameof(typeof(strat))), panel=$panel" for
                strat in (Recursive(), Direct(3)), (series, cuts, panel) in shapes
            @test length(cuts) > 10
            @test skewed_cuts(fs, strat, series, cuts; panel) == Int[]
        end

        @testset "a constant computed from the whole series is the caller's leak" begin
            whole = columns(f, y, t, (ds=t, y=y, x=fill(mean(y), n)))
            prefix = columns(f, y[1:20], t[1:20], (ds=t[1:20], y=y[1:20],
                                                   x=fill(mean(y[1:20]), 20)))
            @test only(last.(whole))[5] != only(last.(prefix))[5]
        end
    end
end
