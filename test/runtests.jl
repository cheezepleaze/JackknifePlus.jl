using Test
using Random
using LinearAlgebra
using Statistics

if !@isdefined(JackknifePlus)
    include("JackknifePlus.jl")
end
using .JackknifePlus

@testset "Jackknife+ Exactness and Coverage Tests" begin
    Random.seed!(42)

    @testset "Rank-1 Update vs. Naive Refit Equivalence" begin
        n, p, m = 60, 4, 10
        X_train = randn(n, p)
        y_train = X_train * [1.5, -2.0, 0.5, -1.0] .+ randn(n) .* 0.5
        X_test  = randn(m, p)

        # 1. Fast Rank-1 Model
        model_fast = fit_jackknife_plus(X_train, y_train; fit_intercept=true)
        intervals_fast = predict_intervals(model_fast, X_test; alpha=0.10)

        # 2. Naive LOO Model
        intervals_naive = predict_naive_loo(X_train, y_train, X_test; alpha=0.10)

        # Max difference should be at machine precision limits
        max_diff = maximum(abs.(intervals_fast .- intervals_naive))
        @info "Numerical tolerance check" MaxAbsoluteDifference=max_diff
        @test max_diff < 1e-12
    end

    @testset "Monte Carlo Empirical Coverage Verification" begin
        n_sims = 1000
        n_train = 50
        p = 3
        alpha = 0.10 # Target 90% coverage; theoretical bound is >= 80%
        true_beta = [2.0, -1.5, 0.8]

        covered = 0
        widths = Float64[]

        for _ in 1:n_sims
            X_tr = randn(n_train, p)
            y_tr = X_tr * true_beta .+ randn(n_train)

            # Draw a single unseen test point
            X_te = randn(1, p)
            y_te = (X_te * true_beta)[1] + randn()

            model = fit_jackknife_plus(X_tr, y_tr; fit_intercept=true)
            interval = predict_intervals(model, X_te; alpha=alpha)

            low, high = interval[1, 1], interval[1, 2]
            push!(widths, high - low)

            if low <= y_te <= high
                covered += 1
            end
        end

        empirical_coverage = covered / n_sims
        avg_width = mean(widths)

        @info "Simulation Results" Nominal=(1.0 - alpha) Empirical=empirical_coverage TheoreticalBound=(1.0 - 2*alpha) MeanWidth=avg_width

        # Theoretical guarantee: coverage must be >= 1 - 2*alpha (80%)
        @test empirical_coverage >= (1.0 - 2.0 * alpha)
        # Typically empirical coverage is very close to nominal (1 - alpha = 90%)
        @test empirical_coverage >= 0.88
    end
end

# tests for ridge reference extension
@testset "Ridge reference implementation" begin
    Random.seed!(28)
    # mean != 0 for X and y to expose centering errors
    X = randn(28, 3) .+ 5
    y = X * [1.0, -2.0, 0.5] .+ 10 .+ randn(28)
    Xt = randn(6, 3) .+ 5

    # when lambda = 0, ridge + free intercept reduces to plain OLS + intercept
    # verify both independent naive implementations match
    @test isapprox(
        predict_naive_ridge(X, y, Xt, 0.0),
        predict_naive_loo(X, y, Xt);
        rtol = 1e-6
    )

    # very small n: theory says the bounds are infinite
    @test all(isinf, predict_naive_ridge(randn(8, 2), randn(8), randn(3, 2), 1.0))

    @test_throws ArgumentError predict_naive_ridge(X, y, Xt, -1.0)
end

# signed LOO error for point i computed by refitting without i
function loo_error_by_refit(X, y, lambda, i)
    keep = [k for k in axes(X, 1) if k != i]
    xbar = vec(mean(X[keep, :], dims = 1)); ybar = mean(y[keep])
    Xc = X[keep, :] .- xbar'
    beta = (Xc' * Xc + lambda * I) \ (Xc' * (y[keep] .- ybar))

    return y[i] - (ybar + dot(X[i, :] .- xbar, beta))
end

@testset "RidgeSVD fit, leverage and LOO errors" begin
    Random.seed!(28)

    X = randn(50, 4) .+ 3
    y = X * [1.0, -1.0, 2.0, 0.0] .+ 10 .+ randn(50)
    model = fit_ridge_svd(X, y)

    for lambda in (0.0, 0.5, 20.0)
        q = JackknifePlus._loo_quantities(model, lambda)
        f, _ = JackknifePlus._filters(model.s, lambda)

        # verify hat matrix trace == effective dof
        @test isapprox(sum(q.h), 1 + sum(f))

        # compare Sherman-Morrison LOO shortcut vs explicit LOO refits
        for i in (1, 17, 50)
            @test isapprox(q.w[i], loo_error_by_refit(X, y, lambda, i); rtol = 1e-8)
        end
    end

    # at lambda == 0: RidgeSVD agree with OLS 
    ols = fit_jackknife_plus(X, y)
    q0 = JackknifePlus._loo_quantities(model, 0.0)

    @test isapprox(q0.h, ols.leverage)
    @test isapprox(q0.w, ols.weighted_errors)

    # reject negative regularization + mismatched training dims
    @test_throws ArgumentError JackknifePlus._loo_quantities(model, -1.0)
    @test_throws DimensionMismatch fit_ridge_svd(X, y[1:10])
end

@testset "Ridge intervals: fast SVD vs naive refit" begin
    Random.seed!(28)

    X = randn(50, 4) .+ 3
    y = X * [1.0, -2.0, 0.5, 0.0] .+ 10 .+ randn(50)
    Xt = randn(7, 4) .+ 3

    model = fit_ridge_svd(X, y)
    close(a, b) = isapprox(a, b; rtol = 1e-8, atol = 1e-10)

    # verify that SVD-based implementation reproduces reference intervals across regularization strengths
    for lambda in (0.1, 1.0, 10.0, 100.0)
        @test close(
            predict_intervals_ridge(model, Xt, lambda), 
            predict_naive_ridge(X, y, Xt, lambda)
        )
    end

    # lambda == 0: ridge reduces to OLS
    @test close(
        predict_intervals_ridge(model, Xt, 0.0),
        predict_intervals(fit_jackknife_plus(X, y), Xt)
    )

    # verify that ridge remains usable when p > n OLS JK+ implementation cannot run
    Xw, yw, Xwt = randn(20, 30), randn(20), randn(4, 30)

    @test close(
        predict_intervals_ridge(fit_ridge_svd(Xw, yw), Xwt, 1.0; alpha = 0.2),
        predict_naive_ridge(Xw, yw, Xwt, 1.0; alpha = 0.2)
    )
    @test_throws ArgumentError predict_intervals_ridge(fit_ridge_svd(Xw, yw), Xwt, 0.0)

    # chunk sizing must not change the answer
    @test predict_intervals_ridge(model, Xt, 1.0; chunk = 2) == predict_intervals_ridge(model, Xt, 1.0; chunk = 64)

    # small n gives infinite bounds when miscoverage needs out-of-range order statistics
    ms = fit_ridge_svd(randn(8, 2), randn(8))
    @test all(isinf, predict_intervals_ridge(ms, randn(3, 2), 1.0))

    # preserve Float32 when fitting + predicting with Float32
    m32 = fit_ridge_svd(Float32.(X), Float32.(y))
    @test eltype(predict_intervals_ridge(m32, Float32.(Xt), 1)) == Float32

    @test_throws ArgumentError predict_intervals_ridge(model, Xt, 1.0; alpha = 1.5)
    @test_throws DimensionMismatch predict_intervals_ridge(model, randn(3, 5), 1.0)
end

@testset "Ridge path" begin
    Random.seed!(28)

    X, Xt = randn(40, 3), randn(5, 3)
    y = X * [1.0, 0.0, -1.0] .+ randn(40)
    model = fit_ridge_svd(X, y)

    lambdas = [0.01, 0.1, 1.0, 10.0]

    # verify that the path returns one pair of prediction bounds per test observation + regularization strength
    P = predict_intervals_ridge_path(model, Xt, lambdas)
    @test size(P) == (5, 2, length(lambdas))

    # each slice should match the corresponding independently evaluated single-lambda prediction intervals
    for (l, lambda) in enumerate(lambdas)
        @test P[:, :, l] == predict_intervals_ridge(model, Xt, lambda)
    end
end