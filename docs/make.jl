# Unregistered: develop the package so docs resolve.
using Pkg
Pkg.develop(PackageSpec(path = dirname(@__DIR__)))

using Documenter
using MachineLearningForecast

const REPO_URL = "https://github.com/Akai01/MachineLearningForecast.jl"

# Source links need a git commit; skip them without one.
const HAS_COMMIT = try
    success(`git -C $(dirname(@__DIR__)) rev-parse --verify --quiet HEAD`)
catch
    false
end

const format = HAS_COMMIT ?
    Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true",
                    canonical = "https://Akai01.github.io/MachineLearningForecast.jl",
                    repolink = REPO_URL) :
    Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true",
                    edit_link = nothing, repolink = nothing)

const repo_kwargs = HAS_COMMIT ?
    (repo = "$(REPO_URL)/blob/{commit}{path}#{line}",) :
    (remotes = nothing,)

makedocs(;
    sitename = "MachineLearningForecast.jl",
    modules = [MachineLearningForecast],
    authors = "Resul Akay and contributors",
    format,
    pages = ["Home" => "index.md",
             "Forecaster's guide" => ["Overview" => "guide/index.md",
                                       "1\\. Your first forecast" => "guide/first.md",
                                       "2\\. Is the forecast any good?" => "guide/accuracy.md",
                                       "3\\. Teaching the model about time" => "guide/features.md",
                                       "4\\. One step or many" => "guide/horizons.md",
                                       "5\\. Trends and seasons" => "guide/transforms.md",
                                       "6\\. Covariates and many series" => "guide/covariates-panels.md",
                                       "7\\. How sure are we?" => "guide/uncertainty.md",
                                       "8\\. Improving and maintaining" => "guide/improving.md"],
             "How-to recipes" => ["Features and transforms" => "howto/features.md",
                                  "Covariates" => "howto/covariates.md",
                                  "Evaluation" => "howto/evaluation.md",
                                  "Updating" => "howto/updating.md"],
             "Probabilistic forecasts" => "probabilistic.md",
             "The mathematics" => ["Notation" => "methods/index.md",
                                    "Features" => "methods/features.md",
                                    "Strategies" => "methods/strategies.md",
                                    "Transforms" => "methods/transforms.md",
                                    "Metrics and backtest" => "methods/evaluation.md",
                                    "Conformal methods and scores" => "methods/conformal.md"],
             "Leakage and conventions" => "conventions.md",
             "Using different models" => "models.md", "Tuning the models" => "tuning.md",
             "API reference" => ["Forecasting" => "api/forecasting.md",
                                 "Features" => "api/features.md",
                                 "Target transforms" => "api/transforms.md",
                                 "Backtesting and metrics" => "api/backtesting.md",
                                 "Intervals and scores" => "api/probabilistic.md",
                                 "Tuning" => "api/tuning.md"],
             "References" => "references.md"],
    checkdocs = :exports,
    repo_kwargs...,
)

# Deploys only in CI with a deploy key or token.
deploydocs(
    repo = "github.com/Akai01/MachineLearningForecast.jl.git",
    devbranch = "main",
    push_preview = true,
)
