# A trivial model lets the workload run fit and forecast.
struct _PrecompileMean <: MLJModelInterface.Deterministic end
MLJModelInterface.fit(::_PrecompileMean, verbosity, X, y) =
    (Statistics.mean(y), nothing, NamedTuple())
MLJModelInterface.predict(::_PrecompileMean, m, Xnew) = fill(m, length(first(Xnew)))
MLJModelInterface.target_scitype(::Type{_PrecompileMean}) =
    AbstractVector{MLJModelInterface.Continuous}

function _precompile_workload()
    t = collect(Date(2000, 1, 1):Month(1):Date(2004, 12, 1))
    y = [10 + sin(2π * i / 12) + i / 10 for i in eachindex(t)]
    single = (ds=t, y=y)
    panel = (unique_id=[fill("a", 60); fill("b", 48)], ds=[t; t[13:60]],
             y=[y; y[13:60] .+ 1])
    feats = FeatureSet(Lag(1), Lag(12), RollingMean(3), RollingStd(3), Diff(1),
                       Calendar(:month), Fourier(12, 1))
    chain = TransformChain(LastScale(12), Deseasonalize(12), LogRatio(12))
    for strategy in (Recursive(), Direct(3)), transform in (NoTransform(), chain),
        id in (nothing, :unique_id)
        data = id === nothing ? single : panel
        fc = Forecaster(_PrecompileMean(); features=feats, freq=Month(1), strategy,
                        transform, id)
        forecast(fit(fc, data), 3)
        metrics = id === nothing ? (mae, smape, mase, Mase(12)) :
                  (mae=mae, smape=smape, mase=mase, mase_12=Mase(12))
        backtest(fc, data; horizon=3, windows=2, metrics)
    end
    d = collect(Date(2020, 1, 1):Day(1):Date(2020, 3, 31))
    daily = (ds=d, y=[10 + sin(i) + i / 10 for i in eachindex(d)],
             promo=[Float64(i % 7 == 0) for i in eachindex(d)])
    ahead = d[end] .+ Day.(1:3)
    future = (ds=ahead, promo=zeros(3))
    dfeats = FeatureSet(Lag(1), Lag(7), RollingMean(7), Diff(1), Calendar(:dayofweek),
                        Fourier(7, 1), Exogenous(:promo))
    for strategy in (Recursive(), Direct(3))
        fc = Forecaster(_PrecompileMean(); features=dfeats, freq=Day(1), strategy)
        forecast(fit(fc, daily), 3; future)
    end
    csp = ConformalSeasonalPool(12; freq=Month(1))
    cf = fit(csp, single)
    forecast(cf, 3; levels=(80, 95))
    forecast_samples(cf, 3)
    backtest(csp, single; horizon=3, windows=2, levels=(95,),
             metrics=(crps, Coverage(95), pinball_loss, IntervalWidth(95)))
    cspp = ConformalSeasonalPool(12; freq=Month(1), id=:unique_id)
    forecast(fit(cspp, panel), 3; levels=(95,))
    backtest(cspp, panel; horizon=3, windows=2, levels=(95,), metrics=(crps,))
    ts = collect(Date(2000, 1, 1):Month(1):Date(2009, 12, 1))
    ys = [10 + sin(2π * i / 12) + i / 10 for i in eachindex(ts)]
    long = (ds=ts, y=ys)
    longp = (unique_id=[fill("a", 120); fill("b", 96)], ds=[ts; ts[25:120]],
             y=[ys; ys[25:120] .+ 1])
    sc = SplitConformal(holdout=60)
    scf = Forecaster(_PrecompileMean(); features=feats, freq=Month(1), intervals=sc)
    sf = fit(scf, long)
    forecast(sf, 3; levels=(80, 95))
    forecast_samples(sf, 3)
    backtest(scf, long; horizon=3, windows=2, levels=(95,),
             metrics=(crps, Coverage(95)))
    scfp = Forecaster(_PrecompileMean(); features=feats, freq=Month(1), intervals=sc,
                      id=:unique_id)
    forecast(fit(scfp, longp), 3; levels=(95,))
    backtest(scfp, longp; horizon=3, windows=2, levels=(95,), metrics=(crps,))
    return nothing
end

PrecompileTools.@compile_workload _precompile_workload()
