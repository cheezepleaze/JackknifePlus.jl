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
        throw(ArgumentError("a leverage score is ~1; use lambda > 0 (p = m$(model.p), n = $(model.n))"))

    # Sherman–Morrison to compute LOO errors from residuals + leverage scores without refitting
    w = (model.y .- yhat) ./ (one(T) .- h)

    return (d = d, h = h, w = w)
end