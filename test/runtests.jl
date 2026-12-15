using Test
using Logging
using MachineLearningForecast
using Dates
using Tables
using Statistics: mean, std, quantile, median
using Random: Random, shuffle
using StableRNGs: StableRNG
using EvoTrees: EvoTreeRegressor, EvoTreeGaussian
using MLJDecisionTreeInterface: DecisionTreeRegressor, RandomForestRegressor
import Aqua

include("testmodels.jl")
using .TestModels
using .FeatureHelpers

@testset "MachineLearningForecast" begin
    @testset "Aqua quality checks" begin
        Aqua.test_all(MachineLearningForecast; ambiguities=false)
        Aqua.test_ambiguities(MachineLearningForecast)
    end

    include("test_features.jl")
    include("test_past.jl")
    include("test_strategies.jl")
    include("test_forecaster.jl")
    include("test_monthend.jl")
    include("test_metrics.jl")
    include("test_backtest.jl")
    include("test_tune.jl")
    include("test_validation.jl")
    include("test_panel.jl")
    include("test_transforms.jl")
    include("test_dropped_rows.jl")
    include("test_integration.jl")
    include("test_leakage.jl")
    include("test_conformal.jl")
    include("test_splitconformal.jl")
    include("test_with_history.jl")
    include("test_weights.jl")
    include("test_max_rows.jl")
end
