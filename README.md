# JackknifePlus.jl

A Julia package for distribution-free predictive inference and unvertainty quantification. It implements the Jackknife+ framework ([Barber et al., 2021](https://projecteuclid.org/journals/annals-of-statistics/volume-49/issue-1/Predictive-inference-with-the-jackknife/10.1214/20-AOS1965.pdf)) with OLS leverage-score optimization.

## Authors

* Saulo Bosquez
* Adrian Muli

## Overview

`JackknifePlus.jl` provides non-asymptotic prediction intervals with theoretical guaranteed coverage floors ($1 - 2\alpha$) without requiring distribution or parametric assumptions. 

A prediction interval should contain the true outcome a stated fraction of the time, say 90%. Classical intervals only deliver that if the model's assumptions hold. **Jackknife+** ([Barber et al., 2021](https://projecteuclid.org/journals/annals-of-statistics/volume-49/issue-1/Predictive-inference-with-the-jackknife/10.1214/20-AOS1965.pdf)) keeps the guarantee without those assumptions. The cost is that it needs a "leave-one-out" fit for every training point, which is slow.

For linear models, the refitting is skipped with a closed-form shortcut. This package implements:

1. **OLS Jackknife+** with the shortcut, checked against a naive version that refits $n$ times.
2. **Ridge Jackknife+:** The SVD of the data is computed once, and then intervals for *any* penalty $\lambda$ come cheaply, so a whole grid of $\lambda$ values costs little more than one. The intercept is not penalized and handled exactly.

## Installation

To install and activate the package in your local Julia environment:

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

## Quick start

```julia
using JackknifePlus, Random
Random.seed!(28)

X = randn(100, 5)
y = X * [2, -1, 0.5, 0, 0] .+ randn(100)
Xnew = randn(3, 5)

# Ordinary least squares (OLS): one row per new point, columns are [lower, upper]
model = fit_jackknife_plus(X, y)
predict_intervals(model, Xnew; alpha = 0.1) # 90% intervals

# Ridge: fit once, then get intervals for several penalties
ridge = fit_ridge_svd(X, y)
lambdas = [0.1, 1.0, 10.0]
paths = predict_intervals_ridge_path(ridge, Xnew, lambdas; alpha = 0.1)
paths[:, :, 2] # intervals for lambda = 1.0
```

## Main functions

| Function                                               | Operation / Purpose                                    |
|--------------------------------------------------------| ------------------------------------------------------ |
| `fit_jackknife_plus(X, y)`                             | Fits OLS and precomputes the leave-one-out quantities  |
| `predict_intervals(model, Xnew; alpha)`                | Jackknife+ intervals for OLS                           |
| `fit_ridge_svd(X, y)`                                  | Computes the SVD once for ridge                        |
| `predict_intervals_ridge(ridge, Xnew, λ; alpha)`       | Intervals for one ridge penalty                        |
| `predict_intervals_ridge_path(ridge, Xnew, λs; alpha)` | Intervals for many penalties                           |
| `predict_naive_loo`, `predict_naive_ridge`             | Naive reference versions for tests and benchmarks only |

Use `?function_name` in the Julia REPL for details.

## Notes

- **The guarantee assumes exchangeable data**, meaning the new points look like
  the training points. If the test data comes from a different source (for
  example, different artists), coverage can drop below the target. The report
  shows this on a real dataset.
- **Ridge is not scale-invariant.** Put features on a common scale before
  calling `fit_ridge_svd`. If you scale using the whole training set, that is a
  small approximation to the exact method.
- **Choosing `λ` from the same data** weakens the exact guarantee for that
  choice. See the docstring of `predict_intervals_ridge_path`.
- With very small `n` or `alpha`, a bound is `±Inf`. That is what the theory
  requires, not a bug.

## Run the tests and the report

```bash
julia --project=. test/runtests.jl # tests
cd report
julia --project=. -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'
quarto preview final_report.qmd # builds and renders the report
```

The report downloads the YearPredictionMSD dataset (about 200 MB) the first
time it runs. The data is not stored in this repository.

## Layout

```
JackknifePlus/
├── README.md
├── Project.toml
├── .gitignore
├── data/ # git-ignored
│   ├── YearPredictionMSD.txt
│   └── YearPredictionMSD.txt.zip
├── src/
│   ├── JackknifePlus.jl
│   └── ridge.jl
├── test/
│   └── runtests.jl
└── report/
    ├── Project.toml
    ├── final_report.qmd
    ├── benchmark_msd.jl
    └── results/
        ├── msd_intervals_sample.csv
        ├── msd_leverage_sample.csv
        └── msd_scaling.csv
```

## Credit

- The Jackknife+ method and its coverage guarantee are from Barber et al. (2021).
- The idea of extending it to ridge regression with the SVD and handling the intercept exactly came from Prof. Landeros's feedback.
- The implementation, tests, and experiments are our own work. 
  - `Saulo Bosquez` wrote the starting JK+ OLS implementation, codebase, and qmd. 
  - `Adrian Muli` worked on Ridge implementation, repo organization, and markdown improvements.

## References

Barber, R. F., Candès, E. J., Ramdas, A., and Tibshirani, R. J. (2021). Predictive inference with the jackknife+. *Annals of Statistics*, 49(1), 486–507.