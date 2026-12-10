module JackknifePlus

using LinearAlgebra
using Statistics

export JackknifePlusOLS, fit_jackknife_plus, predict_intervals, predict_naive_loo, predict_naive_ridge, RidgeSVD, fit_ridge_svd, predict_intervals_ridge, predict_intervals_ridge_path

# Immutable container storing precomputed quantities for fast LOO inference.

struct JackknifePlusOLS{T<:AbstractFloat}
    beta::Vector{T}                 # model coefficients (p,)
    XtX_inv::Matrix{T}              # Precomputed (X'X)^(-1) (p x p)
    X_train::Matrix{T}              # Training the design matrix (n x p)
    residuals_loo::Vector{T}        # Absolute LOO residuals (n,)
    weighted_errors::Vector{T}      # (y - y_hat) ./ (1 - h_ii) (n,)
    leverage::Vector{T} # leverage values for training
    n::Int
    p::Int
    fit_intercept::Bool # track model intercept use
end

# Fast OLS Jackknife+ fit in O(np^2 + p^3) using closed-form rank-1 Sherman-Morrison updates
"""
    fit_jackknife_plus(X, y; fit_intercept = true)

Fit OLS and precompute everything needed for Jackknife+ intervals. 
    
Returns a `JackknifePlusOLS`. Needs `n` larger than the number of columns (including the intercept). Throws an `ArgumentError` if a leverage score is close to 1 since the leave-one-out fit is undefined.
"""
function fit_jackknife_plus(X::AbstractMatrix, y::AbstractVector;
                            fit_intercept::Bool = true)
    # compute T once + allow for non-float matrix
    T = float(promote_type(eltype(X), eltype(y)))
    n, p_raw = size(X)
    # both x and y must match
    n == length(y) || throw(DimensionMismatch("X has $n rows but y has $(length(y))"))
    n > p_raw + (fit_intercept ? 1 : 0) || throw(ArgumentError("need n > number of columns"))

    # Augment design matrix with bias column if requested
    X_mat = fit_intercept ? hcat(ones(T, n), Matrix{T}(X)) : Matrix{T}(X)
    p = size(X_mat, 2)

    # Compute (X'X)^(-1) via Cholesky decomposition for numerical stability
    XtX = Hermitian(X_mat' * X_mat)
    chol = cholesky(XtX)
    XtX_inv = Matrix{T}(chol \ I(p))

    # OLS fit
    y = T.(y) # explicit to keep Float32 type in beta
    beta = XtX_inv * (X_mat' * y)
    y_hat = X_mat * beta

    # Exact leverage scores h_ii = diag(X * (X'X)^(-1) * X')
    # Computed row-wise in O(n*p^2) without allocating an (n x n) matrix

    h = zeros(T, n)
    @inbounds for i in 1:n
        xi = view(X_mat, i, :)
        h[i] = dot(xi, XtX_inv * xi)
    end
    # check leverage guards after the loop vs assertion inside
    maximum(h) < 1 - sqrt(eps(T)) || throw(ArgumentError("leverage ~ 1; LOO fit undefined"))

    # Closed-form LOO residuals and weighted error vectors
    raw_res = y .- y_hat
    denom = one(T) .- h # use one(T) vs literal 1.0 to avoid Float64 promotion
    weighted_errors = raw_res ./ denom
    residuals_loo = abs.(weighted_errors)

    return JackknifePlusOLS{T}(beta, XtX_inv, X_mat, residuals_loo, weighted_errors, h, n, p, fit_intercept)
end

# order-statistic indices for both prediction fx - from Barber et al. (2021)
function _quantile_indices(n::Int, alpha::Real)
    # guard against float-point error with 1e-9
    k_lower = floor(Int, alpha * (n + 1) + 1e-9)
    k_upper = ceil(Int, (1 - alpha) * (n + 1) - 1e-9) 
    return k_lower, k_upper
end

# Following function, predict_intervals, calculates (1 - alpha) predicition intervals for X_test
# via exact discrete quantiles of augmented LOO candidates

"""
    predict_intervals(model, X_test; alpha=0.1, chunk=64)

Jackknife+ prediction intervals for each row of `X_test`.

Returns an `m × 2` matrix of `[lower upper]`. A bound is `Inf` when `n` is too
small for the requested `alpha` (required by theory).

`chunk` sets how many test points are processed per matrix multiply.
Peak extra memory is about `8 * n * chunk` bytes.
"""
function predict_intervals(model::JackknifePlusOLS{T}, X_test::AbstractMatrix;
                           alpha::Real = 0.10, chunk::Int = 64) where {T<:AbstractFloat}
    _check_alpha(alpha)

    # guard chunk >= 1                       
    chunk >= 1 || throw(ArgumentError("chunk must be >= 1, got $chunk"))
    n = model.n
    k_lower, k_upper = _quantile_indices(n, alpha)

    # build test design matrix to match training design matrix layout
    m = size(X_test, 1)
    X_eval = model.fit_intercept ? hcat(ones(T, m), Matrix{T}(X_test)) : Matrix{T}(X_test)
    size(X_eval, 2) == model.p || throw(DimensionMismatch("feature count mismatch"))

    mu = X_eval * model.beta # full-data prediction at each test point (length m)
    B  = X_eval * model.XtX_inv # m × p, so x_j'(X'X)⁻¹ is row j of B

    intervals = Matrix{T}(undef, m, 2)
    # reusable buffers for n lower + upper candidates
    lower = Vector{T}(undef, n) 
    upper = Vector{T}(undef, n)

    for idx in Iterators.partition(1:m, chunk) # process test points in chunks
        # compute chunk of test-point predictions with BLAS
        A = model.X_train * B[idx, :]'

        for (c, j) in enumerate(idx)
            @inbounds for i in 1:n
                # LOO prediction at x_j
                center = mu[j] - model.weighted_errors[i] * A[i, c]
                lower[i] = center - model.residuals_loo[i] # lower bound candidate
                upper[i] = center + model.residuals_loo[i] # upper bound candidate
            end

            # partialsort! finds k-th smallest value in O(n) without full sort
            intervals[j, 1] = k_lower >= 1 ? partialsort!(lower, k_lower) : T(-Inf)
            intervals[j, 2] = k_upper <= n ? partialsort!(upper, k_upper) : T(Inf)
        end
    end
    return intervals
end

# Native O(n^2 * p^2) LOO refitting for testing and verification benchmarks
"""
    predict_naive_loo(X_train, y_train, X_test; alpha = 0.1, fit_intercept = true)

Reference Jackknife+ that refits the model `n` times, O(n^2 p^2). It should match `predict_intervals` up to rounding error.

For tests and benchmarks only. 
"""
function predict_naive_loo(X_train::AbstractMatrix, y_train::AbstractVector,
                           X_test::AbstractMatrix; alpha::Real = 0.10,
                           fit_intercept::Bool = true)
    _check_alpha(alpha)
    
    T = float(promote_type(eltype(X_train), eltype(y_train)))
    n = size(X_train, 1)
    m = size(X_test, 1)

    # ensure consistent type promotion for training and test matrices
    X_tr = fit_intercept ? hcat(ones(T, n), Matrix{T}(X_train)) : Matrix{T}(X_train)
    X_te = fit_intercept ? hcat(ones(T, m), Matrix{T}(X_test)) : Matrix{T}(X_test)
    y_train = T.(y_train)

    loo_residuals = zeros(T, n)
    loo_preds = zeros(T, n, m)

    for i in 1:n
        mask = [k != i for k in 1:n]
        b_i = X_tr[mask, :] \ y_train[mask]

        loo_residuals[i] = abs(y_train[i] - dot(X_tr[i, :], b_i))
        loo_preds[i, :] = X_te * b_i
    end

    lower_cands = loo_preds .- loo_residuals
    upper_cands = loo_preds .+ loo_residuals

    # use the corrected indices
    k_lower, k_upper = _quantile_indices(n, alpha)
    intervals = Matrix{T}(undef, m, 2)

    for j in 1:m
        intervals[j, 1] = k_lower >= 1 ? sort(lower_cands[:, j])[k_lower] : T(-Inf)
        intervals[j, 2] = k_upper <= n ? sort(upper_cands[:, j])[k_upper] : T(Inf)
    end
    
    return intervals
end

include("ridge.jl")

end