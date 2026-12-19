"""
    predict_naive_ridge(X, y, X_test, lambda; alpha = 0.1)

Reference implementation of Jackknife+ for ridge regression. Refits the model
`n` times for O(n^2p^2).

Each leave-one-out fit re-centers on the `n-1` points it sees. Fast SVD code must match this exact model vs a version that centers once on all the data.

Needs `lambda > 0` when `p >= n-1` since the normal equations are singular otherwise.
"""
function predict_naive_ridge(X::AbstractMatrix, y::AbstractVector,
                             X_test::AbstractMatrix, lambda::Real; alpha::Real = 0.1)
    lambda >= 0 || throw(ArgumentError("lambda must be non-negative, got $lambda"))
    T = float(promote_type(eltype(X), eltype(y)))
    n, m = size(X, 1), size(X_test, 1)
    n == length(y) || throw(DimensionMismatch("X has $n rows but y has $(length(y))"))

    Xf, yf, Xt = Matrix{T}(X), Vector{T}(y), Matrix{T}(X_test)

    loo_resid = zeros(T, n) # y_i - prediction for x_i from the fit without i
    loo_pred  = zeros(T, n, m) # column j: leave-one-out predictions at test point j

    for i in 1:n
        keep = [k for k in 1:n if k != i]

        # center using only n-1 points this fit is allowed to see
        xbar = vec(mean(Xf[keep, :], dims = 1))
        ybar = mean(yf[keep])
        Xc = Xf[keep, :] .- xbar'

        # ridge on centered data
        beta = (Xc' * Xc + T(lambda) * I) \ (Xc' * (yf[keep] .- ybar))

        loo_resid[i]  = abs(yf[i] - (ybar + dot(Xf[i, :] .- xbar, beta)))
        loo_pred[i, :] = ybar .+ (Xt .- xbar') * beta
    end

    # same order-statistic rule as OLS via shared helper
    k_lower, k_upper = _quantile_indices(n, alpha)
    out = Matrix{T}(undef, m, 2)
    for j in 1:m
        out[j, 1] = k_lower >= 1 ? sort(loo_pred[:, j] .- loo_resid)[k_lower] : T(-Inf)
        out[j, 2] = k_upper <= n ? sort(loo_pred[:, j] .+ loo_resid)[k_upper] : T(Inf)
    end
    return out
end

"""
    RidgeSVD

Store lambda-independent SVD pieces, centering constants, and U^T(y - y). Allows for evaluation of lambda values without refitting. 

Build  with `fit_ridge_svd`.
"""
struct RidgeSVD{T<:AbstractFloat}
    U::Matrix{T}     # n × r left singular vectors of the centered X
    s::Vector{T}     # r singular values (descending)
    V::Matrix{T}     # p × r right singular vectors
    xbar::Vector{T}  # column means of the training X
    ybar::T          # mean of the training y
    Uty::Vector{T}   # Uᵀ(y - ȳ), reused for every lambda
    y::Vector{T}     # training targets (needed for residuals)
    n::Int
    p::Int
end

"""
    fit_ridge_svd(X, y)

Compute the SVD of the centered design matrix once. Cost is O(n p min(n, p)).

The intercept is not penalized: `X` and `y` are centered with their full-data means and only the slopes are shrunk. Do not add a column of ones to `X`.

Scale features before calling for equal penalization. Ridge is not scale-invariant (unlike OLS). Scaling once on the full training set is a small approximation to strict Jackknife+ symmetry because each leave-one-out fit ideally scales without point i.
"""
function fit_ridge_svd(X::AbstractMatrix, y::AbstractVector)
    T = float(promote_type(eltype(X), eltype(y)))
    n, p = size(X)
    n == length(y) || throw(DimensionMismatch("X has $n rows but y has $(length(y))"))
    n >= 3 || throw(ArgumentError("need at least 3 observations, got $n"))

    Xf, yf = Matrix{T}(X), Vector{T}(y)
    xbar = vec(mean(Xf, dims = 1))
    ybar = mean(yf)

    # thin SVD of centered data
    # center first to decouple intercept from the slopes
    F = svd(Xf .- xbar')
    Uty = F.U' * (yf .- ybar)

    return RidgeSVD{T}(F.U, F.S, Matrix(F.V), xbar, ybar, Uty, yf, n, p)
end

# filter factors for a given lambda
function _filters(s::AbstractVector{T}, lambda::Real) where {T<:AbstractFloat}
    lambdaT = T(lambda)

    # ignore near-zero singular values when lambda == 0 to avoid division by zero
    tol = eps(T) * length(s) * maximum(s)

    f = zeros(T, length(s))
    d = zeros(T, length(s))

    for k in eachindex(s)
        if lambdaT > 0 || s[k] > tol
            den = s[k]^2 + lambdaT
            f[k] = s[k]^2 / den # shrinks fit along direction k
            d[k] = s[k] / den # filter for coefficients and test weights
        end
    end
    return f, d
end

# leverage and signed leave-one-out errors for one lambda
function _loo_quantities(model::RidgeSVD{T}, lambda::Real) where {T}
    lambda >= 0 || throw(ArgumentError("lambda must be non-negative, got $lambda"))
    f, d = _filters(model.s, lambda)

    # compute fitted values from intercept + shrunk SVD projection
    yhat = model.ybar .+ model.U * (f .* model.Uty)
    # compute leverage scores + intercept (1/n)
    h = inv(T(model.n)) .+ (model.U .^ 2) * f

    # prevent LOO division by 0 when lambda == 0 and p ≥ n and leverage scores approach 1
    maximum(h) < 1 - sqrt(eps(T)) ||
        throw(ArgumentError("a leverage score is ~1; use lambda > 0 (p = $(model.p), n = $(model.n))"))

    # Sherman–Morrison to compute LOO errors from residuals + leverage scores without refitting
    w = (model.y .- yhat) ./ (one(T) .- h)

    return (d = d, h = h, w = w)
end

# require a valid miscoverage level for the JK+ interval
_check_alpha(alpha) = 0 < alpha < 1 ||
    throw(ArgumentError("alpha must be in (0, 1), got $alpha"))


"""
    _project(model, X_test)

Project test observations onto the right singular-vector basis of thencentered training design matrix.

The resulting coordinates are independent of lambda and can therefore be reused when evaluating multiple regularization strengths.
"""
function _project(model::RidgeSVD{T}, X_test::AbstractMatrix) where {T}
    size(X_test, 2) == model.p ||
        throw(DimensionMismatch("model has $(model.p) features, X_test has $(size(X_test, 2))"))
    
    # center using the training means + express observations
    return (Matrix{T}(X_test) .- model.xbar') * model.V # m × r
end

"""
    _ridge_intervals(model, Z, lambda, alpha, chunk)

Compute Jackknife+ prediction intervals using precomputed test-point projections and the SVD-based LOO quantities.

Process test observations in chunks to bound temporary memory usage and retain matrix-based computations for efficiency.
"""
function _ridge_intervals(model::RidgeSVD{T}, Z::Matrix{T}, lambda::Real,
                          alpha::Real, chunk::Int) where {T}
    n, m = model.n, size(Z, 1)

    # obtain signed LOO residuals + leverage-dependent weights for regularization strength
    q = _loo_quantities(model, lambda)
    R = abs.(q.w)

    # full-data prediction at each test point
    mu = model.ybar .+ Z * (q.d .* model.Uty)        
    k_lower, k_upper = _quantile_indices(n, alpha)
    inv_n = inv(T(n))

    out = Matrix{T}(undef, m, 2)

    # reusable buffers: one slot per training point
    lower = Vector{T}(undef, n)                         
    upper = Vector{T}(undef, n)

    for idx in Iterators.partition(1:m, chunk)
        # compute test-to-training smoother contributions for chunk
        # slope contribution from training obs i to prediction at test obs c
        A = model.U * (q.d .* Z[idx, :]')

        for (c, j) in enumerate(idx)
            @inbounds for i in 1:n
                # recover LOO prediction at test point j using full-data prediction + LOO correction
                center = mu[j] - q.w[i] * (inv_n + A[i, c]) # intercept contributes 1/n

                # construct JK+ candidate bounds with thr absolute signed LOO residual
                lower[i] = center - R[i]
                upper[i] = center + R[i]
            end

            # extract only the required order statistics vs full sorting of bounds
            out[j, 1] = k_lower >= 1 ? partialsort!(lower, k_lower) : T(-Inf)
            out[j, 2] = k_upper <= n ? partialsort!(upper, k_upper) : T(Inf)
        end
    end

    return out
end

"""
    predict_intervals_ridge(model, X_test, lambda; alpha=0.1, chunk=64)

Compute Jackknife+ prediction intervals for ridge regression at regularization strength `lambda`. Returns an `m × 2` matrix containing the lower + upper interval bounds for each `m` test observation.

The implementation reuses the fitted SVD and computes exact LOO ridge quantities without explicitly refitting the model. Bounds are `Inf` when sample size `n` is too small for the requested miscoverage level `alpha`.

Additional memory usage is `O(n × chunk)`, excluding the stored model and input matrices.
"""
function predict_intervals_ridge(model::RidgeSVD{T}, X_test::AbstractMatrix, lambda::Real;
                                 alpha::Real = 0.1, chunk::Int = 64) where {T}
    _check_alpha(alpha)
    chunk > 0 || throw(ArgumentError("chunk must be > 0, got $chunk"))

    Z = _project(model, X_test)

    return _ridge_intervals(model, Z, lambda, alpha, chunk)
end

"""
    predict_intervals_ridge_path(model, X_test, lambdas; alpha = 0.1, chunk = 64)

Compute Jackknife+ intervals across ridge regularization strengths. Compute fitted SVD + projections once and reuse across all `lambdas`. 

Caution: Selecting `lambda` based on best resulting intervals using the same training data invalidates the finite-sample guarantee making it no longer exact.
"""
function predict_intervals_ridge_path(model::RidgeSVD{T}, X_test::AbstractMatrix,
                                      lambdas::AbstractVector{<:Real};
                                      alpha::Real = 0.1, chunk::Int = 64) where {T}
    _check_alpha(alpha)
    chunk > 0 || throw(ArgumentError("chunk must be > 0, got $chunk"))

    # project test observations once
    Z = _project(model, X_test) # once outside the loop
    out = Array{T}(undef, size(Z, 1), 2, length(lambdas))

    # reuse fitted SVD + projected test observations for each penalty
    for (l, lambda) in enumerate(lambdas)
        out[:, :, l] = _ridge_intervals(model, Z, lambda, alpha, chunk)
    end

    return out
end