using HTTP
using ZipFile
using CSV
using DataFrames
using Random
using LinearAlgebra
using Statistics
using BenchmarkTools

using JackknifePlus

Random.seed!(28)

# ==============================================================================
# 1. Download & Ingest YearPredictionMSD
# ==============================================================================
println("="^60)
println("YEARPREDICTIONMSD BENCHMARK FOR JACKKNIFE+")
println("="^60)

data_dir = joinpath(@__DIR__, "..", "data")
mkpath(data_dir)

local_zip_path = joinpath(data_dir, "YearPredictionMSD.txt.zip")
local_txt_path = joinpath(data_dir, "YearPredictionMSD.txt")

if !isfile(local_txt_path)
    if !isfile(local_zip_path)
        println("--> Downloading YearPredictionMSD from UCI (~200 MB compressed)...")
        uci_url = "https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip"
        HTTP.download(uci_url, local_zip_path)
    end

    println("--> Extracting archive...")
    r = ZipFile.Reader(local_zip_path)
    for f in r.files
        if endswith(f.name, ".txt")
            open(local_txt_path, "w") do out
                write(out, read(f))
            end
            break
        end
    end
    close(r)
end

println("--> Ingesting raw data (CSV parse)...")
df = CSV.read(local_txt_path, DataFrame; header = false, types = Float64)
println("Dataset loaded successfully: $(size(df, 1)) rows x $(size(df, 2)) columns.")

# ==============================================================================
# 2. Standard Train/Test Protocol Partitioning
# ==============================================================================
n_official_train = 463_715
total_rows = size(df, 1)

# Target: Column 1 (Release Year)
# Features: Columns 2 through 91 (90 timbre metrics)
y_all = Vector{Float64}(df[:, 1])
X_all = Matrix{Float64}(df[:, 2:end])

# release YearPredictionMSD df immediately to avoid extra copies for memory management
df = nothing
GC.gc()

# Standardize features based on training statistics
println("--> Normalizing features using training distribution...")
X_train_raw = X_all[1:n_official_train, :]
y_train = y_all[1:n_official_train]

μ_x = mean(X_train_raw, dims=1)
σ_x = std(X_train_raw, dims=1)

# Guard against potential constant features (σ ≈ 0)
σ_x[σ_x .== 0.0] .= 1.0

X_train = (X_train_raw .- μ_x) ./ σ_x

# Prep test set
X_test_raw = X_all[n_official_train+1:end, :]
y_test = y_all[n_official_train+1:end]
X_test = (X_test_raw .- μ_x) ./ σ_x

println("Training dimensions: N = $(size(X_train, 1)), P = $(size(X_train, 2))")
println("Testing dimensions:  M = $(size(X_test, 1))")

# ==============================================================================
# 3. Fit Model Using Fast Rank-1 Updates (N ≈ 463k)
# ==============================================================================

# warmup calls before @elapsed to separate JIT compilation overhead vs real runtime
n_warmup = min(120, size(X_train, 1)) # >= p + 2 rows (#features + intercept + margin)
model_warmup = fit_jackknife_plus(X_train[1:n_warmup, :], y_train[1:n_warmup]; fit_intercept = true)
predict_intervals(model_warmup, X_test[1:5, :]; alpha = 0.10)

println("\n--> Fitting Jackknife+ via Fast Rank-1 Inversion (N = 463,715)...")
t_fit = @elapsed begin
    model = fit_jackknife_plus(X_train, y_train; fit_intercept=true)
end
println("model.p = $(model.p) | length(model.beta) = $(length(model.beta))")

# Verify the fundamental OLS leverage / hat-matrix trace identity: sum(h_ii) == p
@assert isapprox(sum(model.leverage), model.p)
println("Model coefficients computed: $(length(model.beta)) parameters (including intercept).")

# ==============================================================================
# 4. Batched Interval Predictions
# ==============================================================================

# smaller default batch size for memory (50 vs 500)
function predict_intervals_batched(model, X_eval; alpha = 0.10, batch_size = 50) 
    total_m = size(X_eval, 1)
    results = Matrix{Float64}(undef, total_m, 2)
    
    n_batches = Int(ceil(total_m / batch_size))
    for b in 1:n_batches
        start_idx = (b - 1) * batch_size + 1
        end_idx = min(b * batch_size, total_m)
        
        # slice with @view to avoid redundant copies in memory
        X_batch = @view X_eval[start_idx:end_idx, :]
        results[start_idx:end_idx, :] = predict_intervals(model, X_batch; alpha=alpha)
    end
    return results
end

# Evaluate predictive intervals on a subset of test samples
eval_test_size = 2000
println("\n--> Generating 90% Predictive Intervals for $(eval_test_size) test points...")
alpha = 0.10

X_test_sub = X_test[1:eval_test_size, :]
y_test_sub = y_test[1:eval_test_size]

t_pred = @elapsed begin
    intervals = predict_intervals_batched(model, X_test_sub; alpha = alpha, batch_size = 50)
end

println("Inference completed in: $(round(t_pred, digits=3)) seconds")

# ==============================================================================
# 5. Coverage and Efficiency Metrics
# ==============================================================================
lowers = intervals[:, 1]
uppers = intervals[:, 2]

covered_count = count((y_test_sub .>= lowers) .& (y_test_sub .<= uppers))
empirical_coverage = covered_count / eval_test_size
mean_width = mean(uppers .- lowers)

println("\n" * "="^60)
println("YEARPREDICTIONMSD EMPIRICAL VALIDATION")
println("="^60)
println("Nominal Target Coverage (1 - α):       ", round((1.0 - alpha) * 100, digits=1), "%")
println("Barber et al. Theoretical Floor (1 - 2α): ", round((1.0 - 2*alpha) * 100, digits=1), "%")
println("Observed Test Set Coverage:            ", round(empirical_coverage * 100, digits=2), "%")
println("Average Predictive Interval Width:     ", round(mean_width, digits=2), " years")

# ==============================================================================
# 6. Scaling Demonstration: Naive LOO vs. Rank-1 Inversion
# ==============================================================================
println("\n" * "="^60)
println("SCALING TEST ON SUBSET (N = 1,000, P = 90)")
println("="^60)

sub_n = 1_000
X_sub = X_train[1:sub_n, :]
y_sub = y_train[1:sub_n]
X_eval_mini = X_test[1:20, :]

# warmup calls before @elapsed to separate JIT compilation overhead vs real runtime
predict_naive_loo(X_sub[1:50, :], y_sub[1:50], X_eval_mini[1:5, :]; alpha = alpha)
predict_intervals(model_warmup, X_eval_mini[1:5, :]; alpha = alpha)

print("  Naive LOO Refit (1,000 inversions): ")
t_naive = @elapsed predict_naive_loo(X_sub, y_sub, X_eval_mini; alpha=alpha)
println("$(round(t_naive, digits=3)) s")

print("  Fast Rank-1 Inversion:              ")
t_fast = @elapsed begin
    m_mini = fit_jackknife_plus(X_sub, y_sub; fit_intercept=true)
    predict_intervals(m_mini, X_eval_mini; alpha=alpha)
end
println("$(round(t_fast, digits=4)) s")

speedup = t_naive / t_fast
speedup = t_naive / t_fast
est_full_naive_hours = (t_naive * (n_official_train / sub_n)^2) / 3600

println("  >> Speedup on N=1,000: $(round(speedup, digits = 1))x faster")
println("  >> Estimated Naive Time for full N=463,715: ~$(round(est_full_naive_hours, digits = 1)) hours")

# save lightweight metrics summary for direct reads to avoid benchmark reruns
results_dir = joinpath(@__DIR__, "results")
mkpath(results_dir)

CSV.write(
    joinpath(results_dir, "msd_scaling.csv"),
    DataFrame(
        n_sub = [sub_n],
        p = [size(X_sub, 2)],
        eval_test_size = [eval_test_size],
        alpha = [alpha],
        empirical_coverage = [empirical_coverage],
        mean_width = [mean_width],
        t_fit_sec = [t_fit],
        t_pred_sec = [t_pred],
        t_naive_sec = [t_naive],
        t_fast_sec = [t_fast],
        speedup = [speedup],
        est_full_naive_hours = [est_full_naive_hours],
    )
)

# save first 60 test points + intervals for the interval plot
k_plot = min(60, eval_test_size)
CSV.write(
    joinpath(results_dir, "msd_intervals_sample.csv"),
    DataFrame(
        idx = 1:k_plot,
        y_test = y_test_sub[1:k_plot],
        lower = intervals[1:k_plot, 1],
        upper = intervals[1:k_plot, 2],
    ),
)

# save 2000 leverage + LOO residual points for the leverage scatter plot
h_scores = [dot(view(model.X_train, i, :), model.XtX_inv * view(model.X_train, i, :)) for i in 1:model.n]
sample_idx = rand(1:model.n, min(2000, model.n))
CSV.write(
    joinpath(results_dir, "msd_leverage_sample.csv"),
    DataFrame(
        leverage = h_scores[sample_idx],
        abs_loo_residual = model.residuals_loo[sample_idx],
    ),
)