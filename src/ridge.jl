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